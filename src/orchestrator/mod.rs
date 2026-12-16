//! Operator-side driver for `gauntlet run` and `gauntlet bootstrap`.
//!
//! Control flow of a run:
//!   load config -> resolve the launcher (`transport::resolve_launch`: ssh,
//!   or srun steps inside the current Slurm allocation, whose nodes then
//!   are the fleet) -> open sessions (bounded concurrency, then held open) ->
//!   ensure agent deployed (hash check) -> per-phase:
//!     phases 0-2: spawn `agent run` on every host simultaneously, decode
//!       event streams into the collector;
//!     phase 3: the intra-node NCCL sweep (node-local fan-out, one rank per
//!       local GPU), tournament rounds of `agent peer` pairs, then the
//!       fleet NCCL sweep with the uniqueId relayed from rank 0 by this
//!       process;
//!   -> collector -> analysis -> report to disk + terminal, exit code.
//!
//! Per-host failures (unreachable, agent Fatal, phase timeout from
//! `tests.phase_timeout_secs`) mark that host failed and the run continues;
//! the failure lands in the report instead of aborting the fleet.

mod barrier;
pub mod bootstrap;
pub mod collect;
mod coverage;
pub mod deploy;
pub mod derive;
mod fanout;
mod intranode;
mod nccl;
mod nccl_shim;
mod network_plan;
pub mod session;
pub mod transport;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde::de::DeserializeOwned;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use tracing::{debug, info, warn};

use self::barrier::{RankSubject, emit_barrier_metrics};
use self::collect::{Collector, HostObservations};
use self::network_plan::NetworkPhasePlan;
#[cfg(test)]
use self::session::agent_kill_pattern;
use self::session::{AgentEnv, HostSession};
use self::transport::{AgentChild, Launcher, resolve_launch};
use crate::agent::barrier::TcpBarrierReport;
use crate::agent::net::{BandwidthReport, LatencyReport};
use crate::analysis::schedule::{sampled_rounds, tournament_rounds};
use crate::cli::RunArgs;
use crate::config::FleetConfig;
use crate::launch::LaunchRecord;
use crate::nccl_level::NcclLevelEnvs;
use crate::net_steps::{NetStep, NetSteps, disabled_outcomes};
use crate::proto::{
    AgentEvent, CounterRequest, CounterSnapshot, InventorySnapshot, MetricRecord, Phase, Scope,
    TestId, Unit,
};
use crate::report;
use derive::{InventoryDerivation, derive_inventory_events};

/// How long the orchestrator waits for a peer to acknowledge a graceful
/// shutdown before falling back to killing it remotely.
const PEER_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
/// Slack added to the configured probe durations for a pairwise test.
const PAIR_TIMEOUT_SLACK: Duration = Duration::from_secs(60);
/// Time given to a freshly spawned `agent peer serve` to bind its port.
const PEER_BIND_DELAY: Duration = Duration::from_millis(500);
/// How often the collector publishes a partial snapshot of a run in flight.
const PARTIAL_SNAPSHOT_INTERVAL: Duration = Duration::from_secs(2);
/// Upper bound on one error-counter pass (a handful of sysfs reads and
/// bounded tool probes; nothing like a full phase).
const COUNTER_PASS_TIMEOUT: Duration = Duration::from_secs(60);

// ---------------------------------------------------------------------------
// Observation plumbing
// ---------------------------------------------------------------------------

/// Message from a per-host driver task to the single collector task. Events
/// are boxed: an `AgentEvent` carrying an inventory dwarfs an error string,
/// and every message would otherwise pay for the largest variant.
enum Observation {
    World(coverage::World),
    Event {
        repeat: u32,
        series: Option<crate::proto::SweepSeries>,
        host: String,
        event: Box<AgentEvent>,
    },
    Error {
        repeat: u32,
        dispatch: coverage::Dispatch,
        host: String,
        error: String,
    },
}

impl Observation {
    /// Record the message and report whether the public snapshot changed.
    fn collect(self, collector: &mut Collector, evidence: Option<&mut coverage::Evidence>) -> bool {
        match self {
            Self::World(world) => {
                if let Some(evidence) = evidence {
                    evidence.start(world);
                }
                false
            }
            Self::Event {
                repeat,
                series,
                host,
                event,
            } => {
                if let Some(evidence) = evidence {
                    evidence.observe(repeat, series, &host, &event);
                }
                collector.ingest(&host, *event);
                true
            }
            Self::Error {
                repeat,
                dispatch,
                host,
                error,
            } => {
                if let Some(evidence) = evidence {
                    evidence.error(repeat, dispatch, &host, &error);
                }
                collector.host_error(&host, error);
                true
            }
        }
    }
}

/// Cheap, cloneable handle onto the collector channel. Sends never block and
/// never fail the caller: if the collector is gone the run is already over.
#[derive(Clone)]
struct ObservationSink {
    tx: mpsc::UnboundedSender<Observation>,
    /// `--repeat` iteration stamped onto every metric that flows through.
    repeat: u32,
    dispatch: coverage::Dispatch,
}

impl ObservationSink {
    fn with_repeat(&self, repeat: u32) -> Self {
        Self {
            repeat,
            ..self.clone()
        }
    }

    fn event(&self, host: &str, mut event: AgentEvent) {
        if self.dispatch != coverage::Dispatch::Other
            && let AgentEvent::Fatal { message } = event
        {
            self.error(host, message);
            return;
        }
        if let AgentEvent::Metric { record } = &mut event {
            record.repeat = self.repeat;
        }
        if self
            .tx
            .send(Observation::Event {
                repeat: self.repeat,
                series: self.dispatch.series(),
                host: host.to_string(),
                event: Box::new(event),
            })
            .is_err()
        {
            debug!(host, "collector closed; dropping event");
        }
    }

    fn metric(&self, host: &str, record: MetricRecord) {
        self.event(host, AgentEvent::Metric { record });
    }

    fn error(&self, host: &str, error: impl Into<String>) {
        let error = error.into();
        if self
            .tx
            .send(Observation::Error {
                repeat: self.repeat,
                dispatch: self.dispatch,
                host: host.to_string(),
                error,
            })
            .is_err()
        {
            debug!(host, "collector closed; dropping error");
        }
    }
}

/// Everything the collector task needs to publish an in-flight snapshot of
/// the run to `runs/<run_id>.partial.json`. Present only when the run writes
/// to the default history directory.
struct PartialWriter {
    run_id: String,
    config: FleetConfig,
    started_epoch_secs: u64,
    launch: LaunchRecord,
}

impl PartialWriter {
    /// The in-flight document: the run id onlookers follow, and no
    /// verdict (`RunResults::finalize` is for the final document only).
    fn document(&self, observations: BTreeMap<String, HostObservations>) -> report::RunResults {
        let mut results = report::build(
            &self.config,
            observations,
            self.started_epoch_secs,
            epoch_secs(),
        );
        results.run_id = self.run_id.clone();
        results.launch = Some(self.launch);
        results
    }

    /// Analyse and publish `observations` as they stand. Snapshots are a
    /// convenience for onlookers: a failure here is logged and forgotten,
    /// never propagated into the run.
    fn write(&self, observations: BTreeMap<String, HostObservations>) {
        let results = self.document(observations);
        let dir = Path::new(report::history::DEFAULT_DIR);
        match report::history::save_partial(&results, dir) {
            Ok(path) => {
                debug!(path = %path.display(), run_id = %self.run_id, "partial snapshot written")
            }
            Err(error) => warn!(%error, run_id = %self.run_id, "cannot write partial snapshot"),
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub async fn run(args: RunArgs) -> Result<()> {
    let config = FleetConfig::load_for(&args.config, args.launch)
        .with_context(|| format!("loading {}", args.config.display()))?;
    // srun mode: hosts come from (or are checked against) the allocation.
    let (config, launcher) = resolve_launch(&config, args.launch).await?;
    let plan = config.run_plan(&args.phases, &args.net_steps)?;
    let phases = plan.phases();
    bootstrap::warn_if_debug_build();
    let started_epoch_secs = epoch_secs();
    // Fixed up front so the in-flight snapshots and the final document share
    // one identity: a viewer tailing runs/ can follow a run across completion
    // without re-keying it.
    let host_addrs: Vec<String> = config.hosts().map(|host| host.addr).collect();
    let run_id = report::make_run_id(started_epoch_secs, &host_addrs);

    let (tx, mut rx) = mpsc::unbounded_channel();
    let sink = ObservationSink {
        tx,
        repeat: 0,
        dispatch: coverage::Dispatch::Other,
    };
    let mut evidence = config
        .required_coverage
        .map(|_| coverage::Evidence::default());
    // Snapshots only make sense for the default history directory; an
    // explicit --out is a one-shot destination, not a directory a viewer
    // tails.
    let partials = args.out.is_none().then(|| PartialWriter {
        run_id: run_id.clone(),
        config: config.clone(),
        started_epoch_secs,
        launch: launcher.record(),
    });
    let collector = tokio::spawn(async move {
        let mut collector = Collector::new();
        let mut dirty = false;
        let mut ticker = tokio::time::interval(PARTIAL_SNAPSHOT_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                observation = rx.recv() => match observation {
                    Some(observation) => {
                        dirty |= observation.collect(&mut collector, evidence.as_mut());
                    }
                    None => break,
                },
                _ = ticker.tick() => {
                    if dirty && let Some(partials) = &partials {
                        partials.write(collector.snapshot());
                        dirty = false;
                    }
                }
            }
        }
        (collector.into_observations(), evidence)
    });

    let sessions = connect_fleet(&config, &launcher, config.nccl_levels()?, &sink).await;
    let sessions = deploy_fleet(&config, &launcher, sessions, &sink).await;
    if sessions.is_empty() {
        bail!("no hosts are usable; see the errors above");
    }
    info!(
        hosts = sessions.len(),
        phases = ?phases,
        net_steps = ?plan
            .net_steps()
            .map(|steps| steps.iter().map(NetStep::name).collect::<Vec<_>>()),
        "fleet ready"
    );

    // The libnccl shim lives under remote_dir, which (node-local by
    // default) can lose it on reboot while the agent is re-uploaded; runs
    // that use NCCL rebuild it here instead of relying on a past bootstrap.
    let mut inventories: BTreeMap<String, InventorySnapshot> = if nccl_shim::phases_use_nccl(phases)
    {
        nccl_shim::ensure_fleet_shims(&sessions, config.ssh.max_concurrent).await
    } else {
        BTreeMap::new()
    };
    // Error-counter baselines, taken once before the first load phase; the
    // matching delta pass runs after the last load phase of the last repeat.
    let mut counter_baselines: BTreeMap<String, CounterSnapshot> = BTreeMap::new();
    let mut counters_started = false;
    for repeat in 0..args.repeat {
        let sink = sink.with_repeat(repeat);
        if args.repeat > 1 {
            info!(repeat, of = args.repeat, "repeat start");
        }
        for phase in phases {
            // The inventory is a census, not a measurement.
            if *phase == Phase::Inventory && repeat > 0 {
                continue;
            }
            // Snapshot error counters after any leading inventory and
            // before the first phase that puts the hardware under load.
            if *phase != Phase::Inventory && !counters_started {
                counters_started = true;
                info!("counter baseline");
                counter_baselines = counter_baseline_pass(&config, &sessions).await;
            }
            info!(?phase, "phase start");
            match phase {
                Phase::Inventory | Phase::CpuMem | Phase::Gpu => {
                    let seen = node_phase(&config, &sessions, *phase, &sink).await;
                    inventories.extend(seen);
                }
                // The overlap phase is scheduled after gpu/network so its
                // retention ratios divide isolated baselines from the same
                // run. The node-local fan-out (single process, intra-node
                // NCCL world) runs first; the fleet-wide combined-load step
                // follows on the cross-node fabric.
                Phase::Overlap => {
                    let seen = node_phase(&config, &sessions, *phase, &sink).await;
                    inventories.extend(seen);
                    if config.tests.overlap_fleet {
                        nccl::overlap_fleet_sweep(&config, &sessions, &mut inventories, &sink)
                            .await;
                    }
                }
                Phase::Network => {
                    // `run_plan` resolves a step set whenever the phase
                    // list contains Network.
                    let Some(net_steps) = plan.net_steps() else {
                        bail!("network phase scheduled without a resolved step set");
                    };
                    network_phase(
                        &config,
                        &sessions,
                        &mut inventories,
                        net_steps,
                        args.sample_pairs,
                        &sink,
                    )
                    .await;
                }
            }
            info!(?phase, "phase end");
        }
    }
    if !counter_baselines.is_empty() {
        info!("counter delta pass");
        counter_delta_pass(&config, &sessions, &counter_baselines, &sink).await;
    }

    drop(sink);
    let (observations, evidence) = collector.await.context("collector task")?;
    let finished_epoch_secs = epoch_secs();

    let mut results = report::build(
        &config,
        observations,
        started_epoch_secs,
        finished_epoch_secs,
    );
    // The id the snapshots have been published under wins, so the final
    // document lands where onlookers were already watching.
    results.debug_build = cfg!(debug_assertions);
    results.run_id = run_id.clone();
    results.launch = Some(launcher.record());
    if let (Some(policy), Some(evidence)) = (config.required_coverage, evidence) {
        results.fleet.required_coverage =
            evidence.check(policy, &config, &plan, args.repeat, &inventories);
    }
    results.finalize();
    let path = match &args.out {
        Some(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
            let json = serde_json::to_string_pretty(&results).context("serializing results")?;
            std::fs::write(path, json).with_context(|| format!("writing {}", path.display()))?;
            path.clone()
        }
        None => {
            let dir = Path::new(report::history::DEFAULT_DIR);
            let path = report::history::save(&results, dir).context("saving run history")?;
            // The finished document supersedes the snapshots; a stale partial
            // left behind would show a viewer a run that never ends.
            if let Err(error) = report::history::remove_partial(&run_id, dir) {
                debug!(%error, run_id = %run_id, "leftover partial snapshot not removed");
            }
            path
        }
    };
    info!(path = %path.display(), run_id = %results.run_id, "results written");

    let mut stdout = std::io::stdout();
    report::render_table(&results, &mut stdout)?;
    stdout.flush().context("flushing stdout")?;

    std::process::exit(report::verdict(&results).exit_code());
}

fn epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Session establishment and deploy
// ---------------------------------------------------------------------------

/// Open every session with `ssh.max_concurrent` establishments in flight.
/// Established sessions are held for the whole run (the permit is only for
/// the handshake). Order follows the config so host indices are stable.
async fn connect_fleet(
    config: &FleetConfig,
    launcher: &Launcher,
    nccl: &NcclLevelEnvs,
    sink: &ObservationSink,
) -> Vec<Arc<HostSession>> {
    let permits = Arc::new(Semaphore::new(config.ssh.max_concurrent.max(1)));
    // Set on every agent spawn's command line, per the level the spawned
    // process hosts: the one path by which NCCL tuning reaches every
    // communicator (intra-node and fleet sweeps, barrier, both overlap
    // steps) without the agent ever mutating its own environment.
    let nccl_env = Arc::new(nccl.clone());
    let mut tasks = JoinSet::new();
    let mut count = 0usize;
    for (index, host) in config.hosts().enumerate() {
        count += 1;
        let launcher = launcher.clone();
        let nccl_env = Arc::clone(&nccl_env);
        let permits = Arc::clone(&permits);
        let sink = sink.clone();
        tasks.spawn(async move {
            let _permit = permits.acquire_owned().await.ok();
            let addr = host.addr.clone();
            match launcher.connect(host, nccl_env).await {
                Ok(session) => (index, Some(Arc::new(session))),
                Err(error) => {
                    sink.error(
                        &addr,
                        format!("{} connect failed: {error:#}", launcher.mode()),
                    );
                    (index, None)
                }
            }
        });
    }

    let mut slots: Vec<Option<Arc<HostSession>>> = vec![None; count];
    while let Some(joined) = tasks.join_next().await {
        match joined {
            Ok((index, session)) => slots[index] = session,
            Err(error) => warn!(%error, "connect task did not complete"),
        }
    }
    slots.into_iter().flatten().collect()
}

/// Hash-compare and install the agent everywhere (per host over ssh, one
/// broadcast over srun), dropping hosts that cannot take it. Bounded by the
/// same concurrency limit as connects: uploads are the heavy part of
/// bootstrap.
async fn deploy_fleet(
    config: &FleetConfig,
    launcher: &Launcher,
    sessions: Vec<Arc<HostSession>>,
    sink: &ObservationSink,
) -> Vec<Arc<HostSession>> {
    let timeout = Duration::from_secs(config.tests.phase_timeout_secs.max(1));
    let outcomes =
        deploy::ensure_fleet(launcher, &sessions, config.ssh.max_concurrent, timeout).await;
    sessions
        .into_iter()
        .zip(outcomes)
        .filter_map(|(session, outcome)| match outcome {
            Ok(outcome) => {
                debug!(host = %session.addr(), %outcome, "agent ready");
                Some(session)
            }
            Err(error) => {
                sink.error(session.addr(), format!("agent deploy failed: {error:#}"));
                None
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Phases 0-2: embarrassingly parallel per node
// ---------------------------------------------------------------------------

/// Run one node-local phase on every host at once. Returns the inventories
/// observed on the way through, which phase 3 needs to pick NCCL ranks.
async fn node_phase(
    config: &FleetConfig,
    sessions: &[Arc<HostSession>],
    phase: Phase,
    sink: &ObservationSink,
) -> BTreeMap<String, InventorySnapshot> {
    let spec = config.task_spec(&[phase]);
    let document = match serde_json::to_string(&spec) {
        Ok(document) => document,
        Err(error) => {
            warn!(%error, ?phase, "cannot serialize task spec; skipping phase");
            return BTreeMap::new();
        }
    };
    let timeout = Duration::from_secs(config.tests.phase_timeout_secs.max(1));
    let derivation = Arc::new(InventoryDerivation::from_config(config));
    // One phase per spawn, so the process hosts at most one NCCL level
    // (network: the intra-node sweep; overlap: the node-local overlap).
    let env = phase.nccl_level().map_or(AgentEnv::Base, AgentEnv::Nccl);

    let mut tasks = JoinSet::new();
    for session in sessions {
        let session = Arc::clone(session);
        let sink = sink.clone();
        let document = document.clone();
        let derivation = Arc::clone(&derivation);
        tasks.spawn(async move {
            let addr = session.addr().to_string();
            let mut inventory = None;
            let outcome = tokio::time::timeout(
                timeout,
                session.run_agent(env, &["run"], Some(document), |event| {
                    // Inventory-derived tests (gpu_idle, nccl_nics) need
                    // orchestrator config; they follow the snapshot they
                    // judge through the same sink (`derive`).
                    let derived = match &event {
                        AgentEvent::Inventory { snapshot } => {
                            inventory = Some(snapshot.clone());
                            derive_inventory_events(snapshot, &derivation)
                        }
                        _ => Vec::new(),
                    };
                    sink.event(&addr, event);
                    for event in derived {
                        sink.event(&addr, event);
                    }
                }),
            )
            .await;
            match outcome {
                Ok(Ok(status)) if status.success() => {}
                Ok(Ok(status)) => sink.error(
                    &addr,
                    format!("agent exited with {status} during {phase:?} phase"),
                ),
                Ok(Err(error)) => sink.error(&addr, format!("{phase:?} phase failed: {error:#}")),
                Err(_) => sink.error(
                    &addr,
                    format!("{phase:?} phase timed out after {}s", timeout.as_secs()),
                ),
            }
            (addr, inventory)
        });
    }

    let mut inventories = BTreeMap::new();
    while let Some(joined) = tasks.join_next().await {
        match joined {
            Ok((addr, Some(inventory))) => {
                inventories.insert(addr, *inventory);
            }
            Ok((_, None)) => {}
            Err(error) => warn!(%error, ?phase, "host task did not complete"),
        }
    }
    inventories
}

// ---------------------------------------------------------------------------
// Error-counter passes (baseline before load, deltas after)
// ---------------------------------------------------------------------------

/// Snapshot error counters on every host. Baselines are held here, not sent
/// to the collector: they only exist to be handed back for the delta pass.
/// Failures are logged and the host simply has no baseline (and therefore
/// no deltas) — counter collection never fails a host.
async fn counter_baseline_pass(
    config: &FleetConfig,
    sessions: &[Arc<HostSession>],
) -> BTreeMap<String, CounterSnapshot> {
    let mut spec = config.task_spec(&[]);
    spec.counters = Some(CounterRequest::Baseline);
    let document = match serde_json::to_string(&spec) {
        Ok(document) => document,
        Err(error) => {
            warn!(%error, "cannot serialize the counter baseline spec; skipping counters");
            return BTreeMap::new();
        }
    };

    let mut tasks = JoinSet::new();
    for session in sessions {
        let session = Arc::clone(session);
        let document = document.clone();
        tasks.spawn(async move {
            let addr = session.addr().to_string();
            let mut baseline = None;
            let outcome = tokio::time::timeout(
                COUNTER_PASS_TIMEOUT,
                session.run_agent(AgentEnv::Base, &["run"], Some(document), |event| {
                    if let AgentEvent::CounterBaseline { snapshot } = event {
                        baseline = Some(*snapshot);
                    }
                }),
            )
            .await;
            match outcome {
                Ok(Ok(status)) if status.success() => {}
                Ok(Ok(status)) => {
                    warn!(host = %addr, %status, "counter baseline exited abnormally")
                }
                Ok(Err(error)) => warn!(host = %addr, %error, "counter baseline failed"),
                Err(_) => warn!(host = %addr, "counter baseline timed out"),
            }
            (addr, baseline)
        });
    }

    let mut baselines = BTreeMap::new();
    while let Some(joined) = tasks.join_next().await {
        match joined {
            Ok((addr, Some(baseline))) => {
                baselines.insert(addr, baseline);
            }
            Ok((_, None)) => {}
            Err(error) => warn!(%error, "counter baseline task did not complete"),
        }
    }
    baselines
}

/// Re-snapshot on every baselined host, diff on the agent, and feed the
/// resulting `CounterDeltas` events into the collector.
async fn counter_delta_pass(
    config: &FleetConfig,
    sessions: &[Arc<HostSession>],
    baselines: &BTreeMap<String, CounterSnapshot>,
    sink: &ObservationSink,
) {
    let mut tasks = JoinSet::new();
    for session in sessions {
        let Some(baseline) = baselines.get(session.addr()) else {
            warn!(host = %session.addr(), "no counter baseline; skipping delta pass");
            continue;
        };
        let mut spec = config.task_spec(&[]);
        spec.counters = Some(CounterRequest::Delta {
            baseline: baseline.clone(),
        });
        let document = match serde_json::to_string(&spec) {
            Ok(document) => document,
            Err(error) => {
                warn!(host = %session.addr(), %error, "cannot serialize the counter delta spec");
                continue;
            }
        };
        let session = Arc::clone(session);
        let sink = sink.clone();
        tasks.spawn(async move {
            let addr = session.addr().to_string();
            let outcome = tokio::time::timeout(
                COUNTER_PASS_TIMEOUT,
                session.run_agent(AgentEnv::Base, &["run"], Some(document), |event| {
                    if matches!(&event, AgentEvent::CounterDeltas { .. }) {
                        sink.event(&addr, event);
                    }
                }),
            )
            .await;
            match outcome {
                Ok(Ok(status)) if status.success() => {}
                Ok(Ok(status)) => {
                    warn!(host = %addr, %status, "counter delta pass exited abnormally")
                }
                Ok(Err(error)) => warn!(host = %addr, %error, "counter delta pass failed"),
                Err(_) => warn!(host = %addr, "counter delta pass timed out"),
            }
        });
    }
    while let Some(joined) = tasks.join_next().await {
        if let Err(error) = joined {
            warn!(%error, "counter delta task did not complete");
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 3: pairwise TCP, then the NCCL fleet sweep
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct PairParams {
    latency_secs: u64,
    bandwidth_secs: u64,
    timeout: Duration,
}

async fn network_phase(
    config: &FleetConfig,
    sessions: &[Arc<HostSession>],
    inventories: &mut BTreeMap<String, InventorySnapshot>,
    steps: &NetSteps,
    sample_pairs: Option<usize>,
    sink: &ObservationSink,
) {
    // Deselected steps leave an explicit trace on every host, so a
    // bandwidth-only run reads as "not run", never as "missing".
    let disabled = disabled_outcomes(steps);
    if !disabled.is_empty() {
        info!(
            skipped = ?disabled.iter().map(|(test, _)| *test).collect::<Vec<_>>(),
            "network steps disabled by config"
        );
        for session in sessions {
            for (test, outcome) in &disabled {
                sink.event(
                    session.addr(),
                    AgentEvent::Outcome {
                        test: *test,
                        scope: Scope::Node,
                        outcome: outcome.clone(),
                    },
                );
            }
        }
    }
    // The hierarchy, innermost level first: intra-node (NVLink/PCIe), then
    // node pairs (TCP), then the full fleet (NCCL over the fabric).
    // One pure decision (`NetworkPhasePlan`) covers the step selection and
    // main's structure: the intra-node coverage the one-host fleet-sweep
    // gate needs follows the very step that dispatches the intra-node
    // sweep; deselecting `nccl` drops every world shape, rail and NCCL
    // barrier; deselecting `barrier` suppresses both NCCL placements and
    // the TCP barrier.
    let plan = NetworkPhasePlan::new(steps);
    if plan.intranode {
        intranode::intranode_sweep(config, sessions, inventories, &sink.for_intranode()).await;
    }
    if plan.pairwise {
        pairwise_sweep(config, sessions, sample_pairs, sink).await;
    }
    if let Some(nccl_step) = plan.nccl {
        nccl::nccl_sweep(
            config,
            sessions,
            inventories,
            sink,
            nccl_step.coverage,
            nccl_step.barrier,
        )
        .await;
    }
    if plan.tcp_barrier {
        tcp_barrier_sweep(config, sessions, sink).await;
    }
}

/// Tournament rounds of disjoint pairs: within a round every pair runs
/// concurrently, and no host appears twice, so nothing contends.
async fn pairwise_sweep(
    config: &FleetConfig,
    sessions: &[Arc<HostSession>],
    sample_pairs: Option<usize>,
    sink: &ObservationSink,
) {
    let rounds = match sample_pairs {
        Some(per_host) => sampled_rounds(sessions.len(), per_host),
        None => tournament_rounds(sessions.len()),
    };
    if rounds.is_empty() {
        info!("fewer than two hosts; skipping pairwise network tests");
        return;
    }
    let params = PairParams {
        latency_secs: config.tests.net_latency_secs,
        bandwidth_secs: config.tests.net_bandwidth_secs,
        timeout: Duration::from_secs(
            config.tests.net_latency_secs + config.tests.net_bandwidth_secs,
        ) + PAIR_TIMEOUT_SLACK,
    };

    for (index, round) in rounds.iter().enumerate() {
        debug!(round = index, pairs = round.len(), "pairwise round");
        let mut tasks = JoinSet::new();
        for (slot, (a, b)) in round.iter().enumerate() {
            let (Some(server), Some(client)) = (sessions.get(*a), sessions.get(*b)) else {
                warn!(a, b, "scheduler produced an out-of-range pair");
                continue;
            };
            let Some(port) = port_for_slot(config.tests.net_port_base, slot) else {
                warn!(slot, "no free port for this pair slot");
                continue;
            };
            let server = Arc::clone(server);
            let client = Arc::clone(client);
            let sink = sink.clone();
            tasks.spawn(async move { run_pair(params, server, client, port, sink).await });
        }
        while let Some(joined) = tasks.join_next().await {
            if let Err(error) = joined {
                warn!(%error, "pair task did not complete");
            }
        }
    }
}

fn port_for_slot(base: u16, slot: usize) -> Option<u16> {
    u16::try_from(slot)
        .ok()
        .and_then(|slot| base.checked_add(slot))
}

/// One scheduled pair: serve on `server`, probe from `client`, attribute the
/// results to both, then always tear the listener down.
async fn run_pair(
    params: PairParams,
    server: Arc<HostSession>,
    client: Arc<HostSession>,
    port: u16,
    sink: ObservationSink,
) {
    let server_addr = server.addr().to_string();
    let client_addr = client.addr().to_string();
    let port_text = port.to_string();

    let child = match server
        .spawn_agent(&["peer", "serve", "--port", &port_text])
        .await
    {
        Ok(child) => child,
        Err(error) => {
            sink.error(
                &client_addr,
                format!("peer serve on {server_addr}:{port} failed to start: {error:#}"),
            );
            return;
        }
    };
    tokio::time::sleep(PEER_BIND_DELAY).await;

    // Benchmark traffic goes over the data plane when one is configured;
    // ssh (and therefore `server_addr`) may ride a management NIC.
    let endpoint = server
        .host
        .data_addr
        .clone()
        .unwrap_or_else(|| peer_endpoint(&server_addr).to_string());
    let target = format!("{endpoint}:{port}");
    let outcome = tokio::time::timeout(params.timeout, probe_pair(&client, &target, params)).await;

    stop_peer(&server, &target, port, child).await;

    match outcome {
        Ok(Ok((latency, bandwidth))) => {
            for record in pair_metrics(&latency, &bandwidth, &server_addr) {
                sink.metric(&client_addr, record);
            }
            for record in pair_metrics(&latency, &bandwidth, &client_addr) {
                sink.metric(&server_addr, record);
            }
            debug!(
                client = %client_addr,
                server = %server_addr,
                rtt_p50_us = latency.rtt_p50_us,
                gib_per_sec = bandwidth.gib_per_sec,
                "pair complete"
            );
        }
        Ok(Err(error)) => sink.error(
            &client_addr,
            format!("pair {client_addr} -> {server_addr}:{port} failed: {error:#}"),
        ),
        Err(_) => sink.error(
            &client_addr,
            format!(
                "pair {client_addr} -> {server_addr}:{port} timed out after {}s",
                params.timeout.as_secs()
            ),
        ),
    }
}

async fn probe_pair(
    client: &HostSession,
    target: &str,
    params: PairParams,
) -> Result<(LatencyReport, BandwidthReport)> {
    let latency_secs = params.latency_secs.to_string();
    let latency: LatencyReport = client
        .run_agent_capture(
            &["peer", "latency", target, "--duration-secs", &latency_secs],
            None,
        )
        .await
        .and_then(|output| agent_json(output, "peer latency"))?;

    let bandwidth_secs = params.bandwidth_secs.to_string();
    let bandwidth: BandwidthReport = client
        .run_agent_capture(
            &[
                "peer",
                "bandwidth",
                target,
                "--duration-secs",
                &bandwidth_secs,
            ],
            None,
        )
        .await
        .and_then(|output| agent_json(output, "peer bandwidth"))?;

    Ok((latency, bandwidth))
}

/// Kill a remote agent running `agent <args...>` on `session`'s host,
/// whatever the transport (`HostSession::kill_agent`: `pkill -f` over ssh,
/// `scancel` of the matching step over srun). Every timeout that abandons
/// an agent ends here. Best effort: a failed cleanup is logged, not raised.
async fn kill_remote_agent(session: &HostSession, args: &str) {
    session.kill_agent(args).await;
}

/// Graceful shutdown frame first; a remote kill as the backstop for
/// fleets where the operator cannot reach the peer port directly.
async fn stop_peer(server: &HostSession, target: &str, port: u16, child: AgentChild) {
    match tokio::time::timeout(
        PEER_SHUTDOWN_TIMEOUT,
        crate::agent::net::shutdown_peer(target),
    )
    .await
    {
        Ok(Ok(())) => debug!(target, "peer shut down"),
        Ok(Err(error)) => debug!(target, %error, "graceful peer shutdown failed"),
        Err(_) => debug!(target, "graceful peer shutdown timed out"),
    }
    kill_remote_agent(server, &format!("peer serve --port {port}")).await;
    if tokio::time::timeout(PEER_SHUTDOWN_TIMEOUT, child.wait())
        .await
        .is_err()
    {
        debug!(host = %server.addr(), port, "peer did not exit promptly");
    }
}

/// Pairwise results are attributed to both ends, each recorded against the
/// other host as `Scope::HostPair`.
fn pair_metrics(
    latency: &LatencyReport,
    bandwidth: &BandwidthReport,
    peer: &str,
) -> Vec<MetricRecord> {
    let scope = Scope::HostPair {
        peer: peer.to_string(),
    };
    vec![
        MetricRecord {
            test: TestId::NetLatency,
            scope: scope.clone(),
            name: "rtt_p50".into(),
            value: latency.rtt_p50_us,
            unit: Unit::Micros,
            repeat: 0,
        },
        MetricRecord {
            test: TestId::NetLatency,
            scope: scope.clone(),
            name: "rtt_p99".into(),
            value: latency.rtt_p99_us,
            unit: Unit::Micros,
            repeat: 0,
        },
        MetricRecord {
            test: TestId::NetLatency,
            scope: scope.clone(),
            name: "rtt_max".into(),
            value: latency.rtt_max_us,
            unit: Unit::Micros,
            repeat: 0,
        },
        MetricRecord {
            test: TestId::NetBandwidth,
            scope,
            name: "gib_per_sec".into(),
            value: bandwidth.gib_per_sec,
            unit: Unit::GibPerSec,
            repeat: 0,
        },
    ]
}

/// The address peers use to reach a host: the ssh destination minus the
/// login user and any ssh port.
fn peer_endpoint(ssh_addr: &str) -> &str {
    let host = ssh_addr
        .rsplit_once('@')
        .map(|(_, host)| host)
        .unwrap_or(ssh_addr);
    if let Some((name, port)) = host.rsplit_once(':') {
        // A second colon means a bare IPv6 literal, which has no ssh port.
        if !name.contains(':') && !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) {
            return name;
        }
    }
    host
}

/// TCP star-barrier sweep: the CPU-only barrier-skew probe, run across the
/// whole fleet regardless of GPUs (on GPU fleets it complements the NCCL
/// barrier with a fabric-independent view). Host 0 coordinates; every host
/// — including host 0, as a separate process — joins with its fleet index
/// as rank, so ranks map back to hosts stably.
async fn tcp_barrier_sweep(
    config: &FleetConfig,
    sessions: &[Arc<HostSession>],
    sink: &ObservationSink,
) {
    let iters = config.tests.barrier_iters;
    if iters == 0 {
        info!("barrier_iters is 0; skipping the TCP barrier");
        return;
    }
    if sessions.len() < 2 {
        info!("fewer than two hosts; skipping the TCP barrier");
        return;
    }
    let world = sessions.len() as u32;
    let server = Arc::clone(&sessions[0]);
    let server_addr = server.addr().to_string();
    // The pairwise sweep is over and its listeners are torn down, so the
    // pairwise port base is free again.
    let port = config.tests.net_port_base;
    // Generous ceiling: connect window plus a worst-case per-iteration RTT
    // allowance; a healthy fleet finishes orders of magnitude sooner.
    let timeout =
        Duration::from_secs(60) + Duration::from_millis(u64::from(iters).saturating_mul(50));

    info!(world, coordinator = %server_addr, iters, "TCP barrier sweep");

    let port_text = port.to_string();
    let world_text = world.to_string();
    let iters_text = iters.to_string();
    let serve_task = tokio::spawn({
        let server = Arc::clone(&server);
        let args = [
            "barrier",
            "serve",
            "--port",
            &port_text,
            "--world",
            &world_text,
            "--iters",
            &iters_text,
        ]
        .map(String::from);
        async move {
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            server.run_agent_capture(&args, None).await
        }
    });
    tokio::time::sleep(PEER_BIND_DELAY).await;

    let endpoint = server
        .host
        .data_addr
        .clone()
        .unwrap_or_else(|| peer_endpoint(&server_addr).to_string());
    let target = format!("{endpoint}:{port}");

    let mut joins = JoinSet::new();
    for (rank, session) in sessions.iter().enumerate() {
        let session = Arc::clone(session);
        let sink = sink.clone();
        let target = target.clone();
        let iters_text = iters_text.clone();
        joins.spawn(async move {
            let addr = session.addr().to_string();
            let rank_text = rank.to_string();
            let outcome = tokio::time::timeout(
                timeout,
                session.run_agent_capture(
                    &[
                        "barrier",
                        "join",
                        &target,
                        "--rank",
                        &rank_text,
                        "--iters",
                        &iters_text,
                    ],
                    None,
                ),
            )
            .await;
            match outcome {
                Ok(Ok(output)) if output.success() => {}
                Ok(Ok(output)) => sink.error(
                    &addr,
                    format!("barrier join rank {rank} failed: {}", output.detail()),
                ),
                Ok(Err(error)) => {
                    sink.error(&addr, format!("barrier join rank {rank} failed: {error:#}"))
                }
                Err(_) => sink.error(
                    &addr,
                    format!(
                        "barrier join rank {rank} timed out after {}s",
                        timeout.as_secs()
                    ),
                ),
            }
        });
    }
    while let Some(joined) = joins.join_next().await {
        if let Err(error) = joined {
            warn!(%error, "barrier join task did not complete");
        }
    }

    let report = match tokio::time::timeout(timeout, serve_task).await {
        Ok(Ok(Ok(output))) => agent_json::<TcpBarrierReport>(output, "barrier serve"),
        Ok(Ok(Err(error))) => Err(error),
        Ok(Err(error)) => Err(anyhow::anyhow!("barrier serve task panicked: {error}")),
        Err(_) => {
            // The coordinator is wedged; kill it so the phase can move on.
            kill_remote_agent(&server, &format!("barrier serve --port {port}")).await;
            Err(anyhow::anyhow!(
                "barrier serve timed out after {}s",
                timeout.as_secs()
            ))
        }
    };
    match report {
        Ok(report) => {
            // One TCP rank per host (its fleet index): node-scope subjects.
            let locate = |rank: u32| {
                sessions.get(rank as usize).map(|session| RankSubject {
                    host: session.addr().to_string(),
                    scope: Scope::Node,
                })
            };
            emit_barrier_metrics(
                sink,
                TestId::TcpBarrier,
                &report.skew,
                locate,
                Some(&server_addr),
            );
        }
        Err(error) => sink.error(&server_addr, format!("TCP barrier failed: {error:#}")),
    }
}

/// Hosts with at least one GPU, in fleet order. Inventories collected during
/// phase 0 are reused; hosts without one (e.g. `--phases network`) are probed.
async fn gpu_bearing_hosts(
    sessions: &[Arc<HostSession>],
    inventories: &mut BTreeMap<String, InventorySnapshot>,
) -> Vec<Arc<HostSession>> {
    let missing: Vec<(usize, Arc<HostSession>)> = sessions
        .iter()
        .enumerate()
        .filter(|(_, session)| !inventories.contains_key(session.addr()))
        .map(|(index, session)| (index, Arc::clone(session)))
        .collect();

    if !missing.is_empty() {
        debug!(hosts = missing.len(), "probing hosts for GPU presence");
        let mut tasks = JoinSet::new();
        for (_, session) in missing {
            tasks.spawn(async move {
                let addr = session.addr().to_string();
                let probed = session
                    .run_agent_capture(&["probe"], None)
                    .await
                    .and_then(|output| agent_json::<InventorySnapshot>(output, "probe"));
                (addr, probed)
            });
        }
        while let Some(joined) = tasks.join_next().await {
            match joined {
                Ok((addr, Ok(inventory))) => {
                    inventories.insert(addr, inventory);
                }
                Ok((addr, Err(error))) => debug!(host = %addr, %error, "probe failed"),
                Err(error) => warn!(%error, "probe task did not complete"),
            }
        }
    }

    sessions
        .iter()
        .filter(|session| inventories.get(session.addr()).is_some_and(is_gpu_bearing))
        .map(Arc::clone)
        .collect()
}

/// A host the GPU-only steps (intra-node sweep, fleet NCCL) dispatch to:
/// nvidia-smi lists GPUs. A host whose driver is unavailable lists none,
/// so it is never dispatched — its missing driver is the `gpu_driver`
/// finding, not an NCCL failure.
fn is_gpu_bearing(inventory: &InventorySnapshot) -> bool {
    !inventory.gpus.is_empty()
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parse the JSON document an agent sub-command printed on stdout. The whole
/// stream is tried first (pretty-printed documents span lines); failing that,
/// the last well-formed line wins, so a stray banner cannot break parsing.
fn agent_json<T: DeserializeOwned>(output: session::RemoteOutput, what: &str) -> Result<T> {
    if !output.success() {
        bail!("{what} failed: {}", output.detail());
    }
    parse_json_document(&output.stdout).with_context(|| format!("parsing {what} output"))
}

fn parse_json_document<T: DeserializeOwned>(text: &str) -> Result<T> {
    if let Ok(value) = serde_json::from_str(text.trim()) {
        return Ok(value);
    }
    for line in text.lines().rev() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str(line) {
            return Ok(value);
        }
    }
    bail!("no JSON document on stdout")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosts_with_an_unavailable_driver_are_not_gpu_bearing() {
        // The rebooted node: GPU on the PCI bus, nvidia-smi failing, so the
        // inventory lists no GPU and CUDA could not count.
        let mut inventory: InventorySnapshot = serde_json::from_value(serde_json::json!({
            "hostname": "n1", "kernel": "6.17", "cpu_model": "x", "logical_cores": 8,
            "numa_nodes": 1, "mem_total_bytes": 1, "cpu_governor": null,
            "clock_offset_ms": null, "nvidia_driver": null, "cuda_version": null,
            "gpus": [], "nics": [], "ib_ports": [], "xid_errors": [],
            "cuda_visible_gpus": null,
            "gpu_driver": {
                "state": "driver_unavailable", "pci_gpus": ["0000:01:00.0"],
                "module": {"state": "not_loaded", "kernel": "6.17",
                           "availability": "missing_for_kernel"},
                "nvidia_smi": {"kind": "failed", "message": "NVIDIA-SMI has failed"}
            }
        }))
        .expect("inventory");
        assert!(!is_gpu_bearing(&inventory));
        inventory.gpus = serde_json::from_value(serde_json::json!([{
            "index": 0, "name": "RTX 3090", "uuid": "u", "vbios": "v",
            "mem_total_bytes": 1, "ecc_volatile_errors": null,
            "remapped_rows_pending": null, "pcie_gen_current": null,
            "pcie_gen_max": null, "pcie_width_current": null,
            "pcie_width_max": null, "nvlinks_active": null, "persistence_mode": null
        }]))
        .expect("gpus");
        assert!(is_gpu_bearing(&inventory));
    }

    #[test]
    fn partial_snapshots_carry_no_verdict() {
        let config: FleetConfig = toml::from_str(r#"hosts = ["n1"]"#).expect("config");
        let writer = PartialWriter {
            run_id: "1-abcdef".into(),
            config,
            started_epoch_secs: 1,
            launch: LaunchRecord::Ssh,
        };
        let mut observations = BTreeMap::new();
        let mut obs = HostObservations::default();
        obs.outcomes.push((
            TestId::CpuCorrectness,
            Scope::Node,
            crate::proto::TestOutcome::Failed {
                reason: "mismatch".into(),
            },
        ));
        observations.insert("n1".to_string(), obs);
        let partial = writer.document(observations);
        assert_eq!(partial.run_id, "1-abcdef");
        assert_eq!(partial.verdict, None);
        let json = serde_json::to_value(&partial).expect("serialize");
        assert!(json["verdict"].is_null(), "{json}");

        let mut fin = partial.clone();
        fin.finalize();
        assert_eq!(fin.verdict, Some(report::Verdict::Failures));
    }

    #[test]
    fn peer_endpoints_drop_the_login_user_and_ssh_port() {
        assert_eq!(peer_endpoint("node1"), "node1");
        assert_eq!(peer_endpoint("root@node1"), "node1");
        assert_eq!(peer_endpoint("root@node1:2222"), "node1");
        assert_eq!(peer_endpoint("10.0.0.4:2222"), "10.0.0.4");
        // Bare IPv6 literals keep every colon they came with.
        assert_eq!(peer_endpoint("fd00::1"), "fd00::1");
        assert_eq!(peer_endpoint("user@fd00::1"), "fd00::1");
    }

    #[test]
    fn kill_patterns_match_the_remote_agent_command_line_but_not_pkill() {
        let agent = format!("/scratch/gauntlet/{}", deploy::AGENT_RELPATH);
        for args in [
            "nccl",
            "peer serve --port 29500",
            "barrier serve --port 29500",
        ] {
            let pattern = agent_kill_pattern(args);
            // `[g]` matches a literal `g` in the regex: the effective
            // pattern is the plain text below.
            let effective = pattern.replacen("[g]", "g", 1);
            let cmdline = format!("{agent} agent {args}");
            assert!(cmdline.contains(&effective), "{pattern} vs {cmdline}");
            // The pkill command line carries the bracketed text, which the
            // regex does not match.
            let pkill = format!("pkill -f '{pattern}'");
            assert!(!pkill.contains(&effective), "{pkill}");
        }
    }

    /// The NCCL env words sit before the binary on the remote command line.
    /// `env` execs the binary, so the agent's own argv (what `pkill -f`
    /// matches against) is still `<path> agent <args>`; and while the shell
    /// or `env` itself is alive, its command line contains the same
    /// contiguous text. Either way the kill pattern matches.
    #[test]
    fn kill_patterns_match_spawns_that_carry_an_nccl_env() {
        use crate::nccl_env::NcclEnv;
        use crate::orchestrator::session::{agent_env_words, agent_spawn_args};

        let raw = [
            ("NCCL_IB_HCA", "mlx5_0,mlx5_1"),
            ("NCCL_DEBUG", "INFO"),
            ("NCCL_ALGO", "Ring tree $HOME 'q'"),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
        let env = NcclEnv::resolve(Some("bond0"), &raw).expect("valid env");
        let remote_dir = "/scratch/gauntlet";
        let agent = format!("{remote_dir}/{}", deploy::AGENT_RELPATH);
        let words = agent_env_words(remote_dir, &env);

        for args in [
            vec!["nccl"],
            vec!["run"],
            vec!["peer", "serve", "--port", "29500"],
            vec!["barrier", "serve", "--port", "29500"],
        ] {
            let joined = args.join(" ");
            let effective = agent_kill_pattern(&joined).replacen("[g]", "g", 1);
            let spawn = agent_spawn_args(&words, &agent, &args);
            let remote = format!("env {}", spawn.join(" "));

            // The remote shell parses the words; drop the leading
            // assignments exactly as `env` does before exec.
            let output = std::process::Command::new("sh")
                .arg("-c")
                .arg(format!("printf '%s\\n' {}", spawn.join(" ")))
                .output()
                .expect("run sh");
            assert!(output.status.success(), "{remote}");
            let argv: Vec<String> = String::from_utf8(output.stdout)
                .expect("utf8")
                .lines()
                .map(str::to_string)
                .skip_while(|word| word.contains('=') && !word.starts_with('/'))
                .collect();
            assert_eq!(argv[0], agent, "{remote}");
            let agent_cmdline = argv.join(" ");
            assert!(!agent_cmdline.contains("NCCL_"), "{agent_cmdline}");
            assert!(
                agent_cmdline.contains(&effective),
                "{effective:?} vs agent argv {agent_cmdline:?}"
            );
            // The pre-exec `env` / shell command line matches too.
            let shell_cmdline = String::from_utf8(
                std::process::Command::new("sh")
                    .arg("-c")
                    .arg(format!("printf '%s ' {}", spawn.join(" ")))
                    .output()
                    .expect("run sh")
                    .stdout,
            )
            .expect("utf8");
            assert!(
                shell_cmdline.contains(&effective),
                "{effective:?} vs {shell_cmdline:?}"
            );
        }
    }

    #[test]
    fn pair_slots_get_consecutive_ports_and_stop_at_the_ceiling() {
        assert_eq!(port_for_slot(29500, 0), Some(29500));
        assert_eq!(port_for_slot(29500, 7), Some(29507));
        assert_eq!(port_for_slot(65535, 1), None);
        assert_eq!(port_for_slot(29500, usize::MAX), None);
    }

    #[test]
    fn pair_metrics_cover_the_distribution_and_bandwidth() {
        let latency = LatencyReport {
            samples: 100,
            rtt_p50_us: 12.0,
            rtt_p99_us: 40.0,
            rtt_max_us: 90.0,
        };
        let bandwidth = BandwidthReport {
            bytes_sent: 1 << 30,
            gib_per_sec: 11.5,
        };
        let records = pair_metrics(&latency, &bandwidth, "node2");
        let names: Vec<&str> = records.iter().map(|record| record.name.as_str()).collect();
        assert_eq!(names, ["rtt_p50", "rtt_p99", "rtt_max", "gib_per_sec"]);
        for record in &records {
            assert_eq!(
                record.scope,
                Scope::HostPair {
                    peer: "node2".to_string()
                }
            );
        }
        assert_eq!(records[0].unit, Unit::Micros);
        assert_eq!(records[3].unit, Unit::GibPerSec);
        assert_eq!(records[3].test, TestId::NetBandwidth);
    }

    #[test]
    fn json_documents_survive_pretty_printing_and_leading_noise() {
        #[derive(serde::Deserialize)]
        struct Doc {
            unique_id_b64: String,
        }
        let pretty = "{\n  \"unique_id_b64\": \"abc\"\n}\n";
        let parsed: Doc = parse_json_document(pretty).expect("pretty json");
        assert_eq!(parsed.unique_id_b64, "abc");

        let noisy = "warming up\n{\"unique_id_b64\":\"xyz\"}\n";
        let parsed: Doc = parse_json_document(noisy).expect("last line json");
        assert_eq!(parsed.unique_id_b64, "xyz");

        assert!(parse_json_document::<Doc>("nothing here").is_err());
    }
}
