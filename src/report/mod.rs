//! Results assembly and rendering.
//!
//! `RunResults` is the schema-versioned JSON document `gauntlet run` writes;
//! it is the machine interface for simulation calibration, so field renames
//! bump SCHEMA_VERSION. The terminal table is a projection of it, never a
//! second source of truth.

mod consistency;
pub mod efficiency;
mod fleet_nccl;
pub mod gpu_idle;
pub mod history;
pub mod intranode;
pub mod nccl_env;
pub mod nccl_nics;
pub mod nccl_transport;
mod verdict;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

use anyhow::{Context, Result};
use comfy_table::{ContentArrangement, Table, presets::UTF8_FULL};
use serde::{Deserialize, Serialize};

pub use self::verdict::{EXIT_ERROR, EvidenceTier, Verdict, failed_outcome_tier, verdict};
use crate::analysis::fit::{AlphaBetaFit, FitBound};
use crate::analysis::skew;
use crate::analysis::stats::{self, Moments, Outlier, Sample};
use crate::build_info::BuildInfo;
use crate::cli::ReportArgs;
use crate::config::{Bound, FleetConfig, Thresholds};
use crate::launch::LaunchRecord;
use crate::nccl_env::NcclEnv;
use crate::nccl_level::NcclLevelEnvs;
use crate::orchestrator::collect::HostObservations;
use crate::proto::{
    CounterDeltas, CounterDomain, FailureKind, MetricRecord, Scope, TestId, TestOutcome, Unit,
    nccl_metric, overlap_metric,
};
// The majority vote's unit tests live with the rest of this module's tests.
#[cfg(test)]
use consistency::majority;

// v2: metric `aggregates` (per-subject Moments), `fleet.jitter_outliers`,
// and `repeat` on raw metric records.
// v3: hot SDC screens — `fleet.sdc_failures` plus the `cpu_sdc_hot` /
// `gpu_gemm_sdc` test groups appearing in outcomes and metrics.
// v4: per-host error-counter deltas (`hosts.*.counter_deltas`) and
// `fleet.counter_findings`.
// v5: overlap phase — `overlap_gemm` / `overlap_all_reduce` metrics and
// derived `overlap_retention` records appended to host metric lists.
// v6: `fleet.barrier_stragglers` (slowest-rank tally flags from the
// barrier-skew microbenchmark) and the nccl_barrier / tcp_barrier metric
// groups.
// v7: fleet overlap — overlap_fleet_gemm / overlap_fleet_all_reduce metric
// groups and derived overlap_retention.fleet_gemm_<dtype> /
// overlap_retention.fleet_all_reduce records. No field changed shape, so
// pre-v7 documents decode unchanged (they simply lack the new groups).
// v8: rank-per-GPU fleet NCCL world. Granularity: nccl_barrier p50/p90/
// p99/max_us and overlap_fleet_all_reduce.* / overlap_retention.
// fleet_all_reduce move from `host` to `host:gpuN` (the barrier tally
// slowest_frac/slowest_considered and fleet_span_* stay per host).
// Meaning: the nccl_all_reduce/nccl_all_gather sweep series keep their
// names and node scope but now measure a world of n = total GPUs whose
// ring mixes NVLink with the fabric — not comparable with v7 numbers; the
// fits were renamed nccl_{allreduce,allgather}_fleet ->
// nccl_{allreduce,allgather}_rank_per_gpu so v7-vs-v8 baselines cannot
// line up under one key. Inventory snapshots gain cuda_visible_gpus. No
// field changed shape.
// v9: intra-node NCCL sweep — nccl_intra_all_reduce / nccl_intra_all_gather
// metric groups (per-size series plus the fleet-comparable
// bus_gib_per_sec_peak_<n>gpu headline) and calibration.links classes
// nccl_{allreduce,allgather}_intranode_<n>gpu. No field changed shape.
// v10: run-level `nccl_env` — the resolved NCCL environment every agent
// process (and so every NCCL communicator) in the run was started with.
// Optional: pre-v10 documents decode with it absent ("not recorded"),
// which suppresses drift display.
// v11: GPU occupancy — inventory GPUs carry `occupancy` (memory used/total,
// foreign compute processes, stale gauntlet agents) and hosts gain one
// `gpu_idle` outcome per GPU (Failed fed the verdict as Stragglers; soft
// `outliers` since v15).
// Serde-defaulted: pre-v11 documents decode with occupancy unknown and no
// gpu_idle outcomes.
// v12: link fits are least squares constrained to alpha >= 0, beta >= 0
// (a sweep that plain OLS fitted with a negative alpha now fits through
// the origin), and `calibration.links.*.bound` records which constraint
// was active (`alpha_zero` / `beta_zero` / `both_zero`, null when the fit
// is plain OLS). Serde-defaulted: pre-v12 documents decode with it null.
// v13: per-level NCCL env and transport capture — run-level
// `nccl_level_env` (the effective env of every NCCL level, global <-
// `[nccl.levels.<level>]`; `nccl_env` stays the global map),
// `hosts.*.nccl_transports` (the network/peer transports each NCCL-hosting
// process's communicator used, parsed from NCCL's INFO log, or why
// unknown) and `fleet.socket_fallbacks` (a multi-host communicator on TCP
// sockets without IB disabled; part of the verdict — Stragglers then,
// hard evidence (Failures) since v15).
// Serde-defaulted: pre-v13 documents decode with no level envs ("not
// recorded", which suppresses level drift), no transports and no
// findings.
// v14: fleet-level NCCL sweep headlines and world shapes. The fleet sweep's
// lead emits `nccl_all_{reduce,gather}.bus_gib_per_sec_peak` (max across
// sizes, one value per run, kept out of MAD and jitter — see
// `fleet_nccl`); `[tests] nccl_world = "rank_per_node" | "per_rail"` adds
// the nccl_inter_all_reduce / nccl_inter_all_gather groups (per-size
// series opened by a `ranks` record; `bus_gib_per_sec_peak` for
// rank-per-node; per-rail `bus_gib_per_sec_peak_rail<r>` plus the
// worst-rail `bus_gib_per_sec_peak_min_rail`; one outcome per host per
// test for a per-rail sweep) and the calibration.links classes
// nccl_{allreduce,allgather}_inter_node_<n>rank, keyed by world size. The
// barrier probes' `fleet_span_*` groups follow the same fleet-level rule
// (aggregated, never MAD/jitter-compared). A one-host fleet no longer
// runs the fleet sweep while the intra-node sweep runs (Skipped
// outcomes). No field changed shape.
// v15: run-level `verdict` — "clean" / "outliers" / "host_failures" /
// "failures", the classification behind the exit code (0 / 1 / 2 / 3,
// monotonic in severity; failed tests, counter findings and socket
// fallbacks no longer share exit 1 with statistical outliers; set only on
// the finished document, null in partial snapshots) — and run-level
// `gauntlet_version` (crate version plus build-time git revision of the
// producing binary). Both serde-defaulted: pre-v15 documents decode with
// them null, and `report::verdict` classifies them.
// v16: InfiniBand inventory and the NCCL NIC ceiling — inventory IB ports
// carry a typed `rate` (known / unparseable with its error / unreadable;
// replaces `rate_gbps`), `link_layer`, `phys_state` and `netdevs`;
// inventories list `ib_devices` (PCI placement) and GPUs their `pci`
// placement. `hosts.*.nccl_nics` records, per host, the IB/RoCE ports NCCL
// would use under the run's fleet-level NCCL_NET / NCCL_IB_DISABLE /
// NCCL_IB_HCA (selected and excluded ports with the reason, plus those env
// inputs); hosts gain a node-scope `nccl_nics` outcome (Failed — a
// predicted socket fallback, hard evidence like `fleet.socket_fallbacks` —
// when IB/RoCE ports exist but none is selected) and the
// `nccl_nics.ceiling_gib_per_sec` metric; consistency gains
// nccl_ib_ports / nccl_ib_link_layer / nccl_ib_ceiling_gbps.
// Serde-defaulted: pre-v16 documents decode with no summaries and a bare
// `rate_gbps` lifted into `rate`.
// v17: run-level `launch` — how the agents were started: `{"mode":"ssh"}`
// or `{"mode":"srun","job_id":N}` (srun steps inside Slurm job N).
// Serde-defaulted: pre-v17 documents decode with it null ("not recorded").
// v18: GPU driver state and consistency without arbitrary majorities.
// Inventories carry `gpu_driver` (no NVIDIA hardware / driver ok / driver
// unavailable, with the NVIDIA GPUs on the PCI bus, the nvidia module's
// state and how nvidia-smi failed) and hosts gain a node-scope
// `gpu_driver` outcome (Failed = hard evidence). GPU tests on a host
// without a usable GPU are Skipped instead of Failed, and
// `fleet.sdc_failures` lists only correctness findings, never
// infrastructure errors (a CUDA/driver error, a panicked worker).
// `fleet.consistency` majorities are taken over present values only (a
// missing value never wins and always dissents); a field whose present
// values have no strict plurality goes to `fleet.consistency_splits`
// (every host's value) instead of naming an arbitrary majority.
// Serde-defaulted: pre-v18 documents decode with no driver state and no
// splits.
// v19: additive NCCL reporting fields, serde-defaulted for older runs.
pub const SCHEMA_VERSION: u32 = 19;

/// Metric groups produced by the barrier-skew microbenchmarks; the
/// slowest-rank flagging rule scans exactly these.
const BARRIER_GROUPS: [&str; 2] = ["nccl_barrier", "tcp_barrier"];

/// Bytes per GiB, for turning a GiB/s reading into microseconds per byte.
const BYTES_PER_GIB: f64 = (1u64 << 30) as f64;
/// Microseconds per second.
const MICROS_PER_SEC: f64 = 1_000_000.0;

/// Per-subject distribution summary of one metric group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricAggregate {
    pub unit: Unit,
    pub moments: Moments,
}

/// "<test>.<metric>" group -> sample key -> aggregate. Sweep series (a
/// subject emitting several values within one repeat, e.g. the NCCL
/// message-size sweeps) are excluded; they feed `calibration.links`.
pub type Aggregates = BTreeMap<String, BTreeMap<String, MetricAggregate>>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunResults {
    pub schema_version: u32,
    /// One reference comparison per recorded all-reduce sweep headline.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub all_reduce_efficiency: Vec<efficiency::Comparison>,
    /// "<started epoch secs>-<6 hex chars>"; also the history filename stem.
    pub run_id: String,
    pub started_epoch_secs: u64,
    pub finished_epoch_secs: u64,
    /// True when the orchestrator (and therefore the deployed agent) was
    /// built without optimizations; such numbers are not comparable.
    #[serde(default)]
    pub debug_build: bool,
    /// Crate version and git revision of the orchestrator binary — which
    /// is also the deployed agent (self-deploy, sha256-matched). `None` =
    /// not recorded (pre-v13 documents).
    #[serde(default)]
    pub gauntlet_version: Option<BuildInfo>,
    pub hosts: BTreeMap<String, HostObservations>,
    /// The resolved NCCL environment (`[nccl] env` plus `socket_ifname` as
    /// NCCL_SOCKET_IFNAME) every agent process was started with. Run-level
    /// because it is fleet-uniform by construction; baseline comparisons
    /// diff it (`nccl_env::nccl_env_drift`) since tuning drift makes NCCL
    /// numbers incomparable. `None` = not recorded (pre-v10 documents, via
    /// the serde default, so old history keeps loading); `Some(empty)` =
    /// an untuned run. A plain string map so a document always decodes,
    /// even under a future, different key policy.
    #[serde(default)]
    pub nccl_env: Option<BTreeMap<String, String>>,
    /// How the agents were launched (ssh, or srun inside a named Slurm
    /// job). `None` = not recorded (pre-v17 documents, or a document built
    /// outside `gauntlet run`).
    #[serde(default)]
    pub launch: Option<LaunchRecord>,
    /// `verdict(self)` of the finished run (`finalize`): the same
    /// classification the exit code reports, so consumers never parse the
    /// exit status. `None` = no final verdict: a partial snapshot of a run
    /// still in flight (`*.partial.json`), or a pre-v13 document (serde
    /// default); call `verdict` for a provisional classification.
    #[serde(default)]
    pub verdict: Option<Verdict>,
    /// The effective NCCL env of every level (`[nccl] env` with that
    /// level's `[nccl.levels.<level>]` override layered on top): what each
    /// NCCL-hosting process was started with, minus the debug-log
    /// variables transport capture adds. `None` = not recorded (pre-v13).
    #[serde(default)]
    pub nccl_level_env: Option<nccl_env::LevelEnvMap>,
    pub fleet: FleetAnalysis,
    /// Per-subject distributions; n == 1 everywhere unless the run used
    /// `--repeat`.
    #[serde(default)]
    pub aggregates: Aggregates,
    pub calibration: Calibration,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct FleetAnalysis {
    /// MAD outliers, grouped by "<test>.<metric>".
    pub outliers: BTreeMap<String, Vec<Outlier>>,
    /// Hosts violating absolute thresholds, grouped the same way.
    pub threshold_violations: BTreeMap<String, Vec<String>>,
    /// Inventory consistency findings: field -> (majority value,
    /// dissenting host -> its value).
    pub consistency: BTreeMap<String, ConsistencyFinding>,
    /// Inventory fields with no majority: the present values tie (e.g. two
    /// hosts on two different drivers, a third without one), so no host
    /// can be called the dissenter. Field -> every host's value.
    /// Informational, like `consistency`.
    #[serde(default)]
    pub consistency_splits: BTreeMap<String, ConsistencySplit>,
    /// Hosts that produced errors (Fatal, transport, timeout).
    pub failed_hosts: BTreeMap<String, Vec<String>>,
    /// Subjects whose run-to-run spread (MAD across repeats) is a fleet
    /// outlier on the high side: jitter, not slowness. Informational —
    /// does not affect the verdict. Empty unless the run used `--repeat`.
    #[serde(default)]
    pub jitter_outliers: BTreeMap<String, Vec<Outlier>>,
    /// Silent-data-corruption findings: Failed outcomes from the
    /// correctness screens (isolated and hot), grouped by test display
    /// name; entries are "host[:scope]: reason". Hard failures — these are
    /// absolute findings on a node, never fleet-relative outliers, and any
    /// entry makes the verdict at least `Failures`.
    #[serde(default)]
    pub sdc_failures: BTreeMap<String, Vec<String>>,
    /// Error counters that incremented across the load phases, per host.
    /// Any positive increment is a finding (marginal hardware accumulating
    /// errors under load); zero and negative deltas stay in
    /// `hosts.*.counter_deltas` only.
    #[serde(default)]
    pub counter_findings: BTreeMap<String, Vec<CounterFinding>>,
    /// Hosts flagged by the barrier-skew slowest-rank tally, grouped by
    /// benchmark ("nccl_barrier" / "tcp_barrier"): the host was the late
    /// arriver in more than `thresholds.barrier_slowest_frac` of the
    /// margin-passing iterations. Part of the verdict.
    #[serde(default)]
    pub barrier_stragglers: BTreeMap<String, Vec<BarrierStraggler>>,
    /// Hosts whose multi-host NCCL communicator fell back to TCP sockets
    /// while IB was not disabled by the level's env, per level. Hard
    /// evidence in the verdict (`Failures`, see `report::verdict`).
    #[serde(default)]
    pub socket_fallbacks: BTreeMap<String, Vec<nccl_transport::SocketFallback>>,
    /// Final required NCCL coverage violations. Empty means satisfied,
    /// absent means unchecked (including older runs and partial snapshots).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_coverage: Option<Vec<String>>,
}

/// One flagged subject from the barrier-skew slowest-rank tally.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BarrierStraggler {
    /// Sample key of the flagged *host* (both benchmarks): the tally is
    /// per arrival group, and a host's NCCL ranks (one per GPU) form one
    /// group, so the tally metrics are emitted once per host at node scope.
    pub key: String,
    /// Fraction of considered iterations in which this host arrived last.
    pub slowest_frac: f64,
    /// Iterations that cleared the noise margin (the tally denominator).
    pub considered_iters: f64,
}

/// One error counter that went up between the pre-load and post-load
/// snapshots on a node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CounterFinding {
    pub domain: CounterDomain,
    /// The hardware unit: PCI address, "gpu0", "mc0/dimm1", "mlx5_0/1", ...
    pub device: String,
    pub counter: String,
    pub before: u64,
    pub after: u64,
}

/// A field where a strict plurality of the *present* values agrees.
/// `majority_value` is always a present value; `dissenters` are the hosts
/// with any other value, missing values (rendered `"(absent)"`) included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsistencyFinding {
    pub majority_value: String,
    pub dissenters: BTreeMap<String, String>,
}

/// A field whose present values have no strict plurality: every host's
/// value (missing rendered `"(absent)"`), none singled out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsistencySplit {
    pub values: BTreeMap<String, String>,
}

/// Simulator-facing constants extracted from the run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Calibration {
    /// Per-host sustained capability numbers.
    pub rooflines: BTreeMap<String, NodeRoofline>,
    /// Alpha-beta fits keyed by link class (
    /// "nccl_allreduce_rank_per_gpu", "nccl_allreduce_intranode_8gpu",
    /// "tcp_pairwise", ...).
    pub links: BTreeMap<String, AlphaBetaFit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct NodeRoofline {
    /// "gflops_f32", "gflops_bf16", ... -> sustained GFLOPS (min across
    /// that host's GPUs — the straggler defines the node).
    pub gpu_gflops: BTreeMap<String, f64>,
    pub cpu_gflops_allcore: Option<f64>,
    pub dram_gib_per_sec: Option<f64>,
    pub gpu_hbm_gib_per_sec: Option<f64>,
    pub pcie_h2d_gib_per_sec: Option<f64>,
    pub disk_read_gib_per_sec: Option<f64>,
    pub disk_write_gib_per_sec: Option<f64>,
}

// ---------------------------------------------------------------------------
// Keys: the naming contract shared with the orchestrator
// ---------------------------------------------------------------------------

/// Which tests a metric belongs to, for grouping/table sections.
pub fn test_display_name(test: TestId) -> &'static str {
    match test {
        TestId::Inventory => "inventory",
        TestId::GpuIdle => "gpu_idle",
        TestId::GpuDriver => "gpu_driver",
        TestId::CpuCorrectness => "cpu_correctness",
        TestId::CpuGflops => "cpu_gflops",
        TestId::CpuSdcHot => "cpu_sdc_hot",
        TestId::MemBandwidth => "mem_bandwidth",
        TestId::DiskIo => "disk_io",
        TestId::GpuGemmCorrectness => "gpu_gemm_correctness",
        TestId::GpuGemmPerf => "gpu_gemm_perf",
        TestId::GpuGemmSdc => "gpu_gemm_sdc",
        TestId::GpuMemBandwidth => "gpu_mem_bandwidth",
        TestId::GpuP2p => "gpu_p2p",
        TestId::NetLatency => "net_latency",
        TestId::NetBandwidth => "net_bandwidth",
        TestId::NcclAllReduce => "nccl_all_reduce",
        TestId::NcclAllGather => "nccl_all_gather",
        TestId::NcclIntraAllReduce => "nccl_intra_all_reduce",
        TestId::NcclIntraAllGather => "nccl_intra_all_gather",
        TestId::NcclInterAllReduce => "nccl_inter_all_reduce",
        TestId::NcclInterAllGather => "nccl_inter_all_gather",
        TestId::NcclBarrier => "nccl_barrier",
        TestId::TcpBarrier => "tcp_barrier",
        TestId::OverlapGemm => "overlap_gemm",
        TestId::OverlapAllReduce => "overlap_all_reduce",
        TestId::OverlapFleetGemm => "overlap_fleet_gemm",
        TestId::OverlapFleetAllReduce => "overlap_fleet_all_reduce",
        TestId::OverlapRetention => "overlap_retention",
        TestId::NcclNics => "nccl_nics",
    }
}

/// Comparison-group key for a metric: "<test>.<metric name>". Unit is a
/// function of (test, name), so a group never mixes units.
pub fn metric_key(test: TestId, name: &str) -> String {
    format!("{}.{}", test_display_name(test), name)
}

/// Stable rendering of a scope for use inside sample keys. `Node` has no
/// label because the host name already identifies it.
pub fn scope_label(scope: &Scope) -> Option<String> {
    match scope {
        Scope::Node => None,
        Scope::Core { id } => Some(format!("core{id}")),
        Scope::Numa { node } => Some(format!("numa{node}")),
        Scope::Gpu { index } => Some(format!("gpu{index}")),
        Scope::GpuPair { a, b } => Some(format!("gpupair{a}-{b}")),
        Scope::Disk { path } => Some(format!("disk:{path}")),
        Scope::HostPair { peer } => Some(format!("pair:{peer}")),
    }
}

/// Sample key within a comparison group: "host" for node-wide metrics,
/// "host:<scope>" for anything finer-grained.
pub fn sample_key(host: &str, scope: &Scope) -> String {
    match scope_label(scope) {
        None => host.to_string(),
        Some(label) => format!("{host}:{label}"),
    }
}

// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------

/// Build the full results document from collected observations: run MAD
/// outlier detection per "<test>.<metric>" (grouped within comparable
/// scopes), apply absolute thresholds, compute consistency findings,
/// rooflines, and link fits.
pub fn build(
    config: &FleetConfig,
    mut observations: BTreeMap<String, HostObservations>,
    started_epoch_secs: u64,
    finished_epoch_secs: u64,
) -> RunResults {
    // Overlap retention ratios are derived here, before grouping, so they
    // ride the aggregate/outlier/threshold machinery like measured metrics.
    for obs in observations.values_mut() {
        let derived = derive_overlap_retention(obs);
        obs.metrics.extend(derived);
    }
    let aggregates = aggregate_metrics(&observations);
    let raw_groups = group_samples(&observations);

    // Fleet-relative straggler detection over per-subject medians, so
    // run-to-run noise inside one subject cannot masquerade as slowness.
    // Fleet-level groups (sweep headlines, barrier fleet span: one value
    // per run, on the lead host) have no fleet peers: they skip both MAD
    // passes (`fleet_nccl`).
    let mut outliers = BTreeMap::new();
    for (group, subjects) in mad_groups(&aggregates) {
        let samples: Vec<Sample> = subjects
            .iter()
            .map(|(key, aggregate)| Sample {
                key: key.clone(),
                value: aggregate.moments.median,
            })
            .collect();
        let flagged = stats::flag_outliers(&samples, config.thresholds.mad_k);
        if !flagged.is_empty() {
            outliers.insert(group.clone(), flagged);
        }
    }

    // Jitter: a subject whose spread is a high-side fleet outlier. Only
    // meaningful with repeats (n >= 2).
    let mut jitter_outliers = BTreeMap::new();
    for (group, subjects) in mad_groups(&aggregates) {
        let spreads: Vec<Sample> = subjects
            .iter()
            .filter(|(_, aggregate)| aggregate.moments.n >= 2)
            .map(|(key, aggregate)| Sample {
                key: key.clone(),
                value: aggregate.moments.mad,
            })
            .collect();
        let flagged: Vec<Outlier> = stats::flag_outliers(&spreads, config.thresholds.mad_k)
            .into_iter()
            .filter(|outlier| outlier.deviation_mads > 0.0)
            .collect();
        if !flagged.is_empty() {
            jitter_outliers.insert(group.clone(), flagged);
        }
    }

    // Absolute bounds check the per-subject median; sweep series (absent
    // from aggregates) stay a per-value opt-in as before.
    let mut threshold_violations = BTreeMap::new();
    for (group, bound) in &config.thresholds.absolute {
        let violators: Vec<String> = if let Some(subjects) = aggregates.get(group) {
            subjects
                .iter()
                .filter(|(_, aggregate)| violates(bound, aggregate.moments.median))
                .map(|(key, _)| key.clone())
                .collect()
        } else if let Some(samples) = raw_groups.get(group) {
            samples
                .iter()
                .filter(|sample| violates(bound, sample.value))
                .map(|sample| sample.key.clone())
                .collect()
        } else {
            continue;
        };
        if !violators.is_empty() {
            threshold_violations.insert(group.clone(), violators);
        }
    }

    // `None` only for a config whose `[nccl]` never validated, which
    // `FleetConfig::load` rules out; recorded as "not recorded" rather than
    // guessed.
    let nccl_level_env = config.nccl_levels().ok().map(NcclLevelEnvs::to_record);

    let failed_hosts: BTreeMap<String, Vec<String>> = observations
        .iter()
        .filter(|(_, obs)| !obs.errors.is_empty())
        .map(|(host, obs)| (host.clone(), obs.errors.clone()))
        .collect();

    let consistency = consistency::findings(&observations);
    let fleet = FleetAnalysis {
        outliers,
        threshold_violations,
        consistency: consistency.majorities,
        consistency_splits: consistency.splits,
        failed_hosts,
        jitter_outliers,
        sdc_failures: sdc_failures(&observations),
        counter_findings: counter_findings(&observations),
        barrier_stragglers: barrier_straggler_flags(&aggregates, &config.thresholds),
        socket_fallbacks: nccl_transport::socket_fallbacks(&observations, nccl_level_env.as_ref()),
        required_coverage: None,
    };
    let calibration = Calibration {
        rooflines: rooflines(&observations),
        links: link_fits(&observations),
    };
    let run_id = format!(
        "{started_epoch_secs}-{}",
        run_suffix(finished_epoch_secs, &observations)
    );

    RunResults {
        schema_version: SCHEMA_VERSION,
        all_reduce_efficiency: efficiency::compare(config, &observations),
        run_id,
        started_epoch_secs,
        finished_epoch_secs,
        debug_build: false,
        gauntlet_version: Some(BuildInfo::current()),
        hosts: observations,
        // `None` only for a config whose `[nccl]` never validated, which
        // `FleetConfig::load` rules out; recorded as "not recorded" rather
        // than guessed.
        nccl_env: config.nccl_env().ok().map(NcclEnv::to_string_map),
        // Known only to the orchestrator (`--launch` override, allocation
        // env); `gauntlet run` stamps it after building.
        launch: None,
        verdict: None,
        nccl_level_env,
        fleet,
        aggregates,
        calibration,
    }
}

impl RunResults {
    /// Mark the document as a finished run: record its verdict. Called
    /// once, on the final document only — a partial snapshot of a run in
    /// flight keeps `verdict: None`, because a verdict over incomplete
    /// data would read as final.
    pub fn finalize(&mut self) {
        self.verdict = Some(verdict(self));
    }
}

/// The aggregate groups that enter the fleet-relative MAD passes (outliers
/// and jitter): every group but the fleet-level ones (sweep headlines,
/// barrier fleet span), which have one subject per run and so no peers to
/// be compared against.
fn mad_groups(
    aggregates: &Aggregates,
) -> impl Iterator<Item = (&String, &BTreeMap<String, MetricAggregate>)> {
    aggregates
        .iter()
        .filter(|(group, _)| !fleet_nccl::is_fleet_level(group))
}

/// Reduce raw (possibly repeated) metric records into per-subject
/// `Moments`. A group where any (subject, repeat) pair occurs twice is a
/// per-host series (the sweeps) and is skipped wholesale.
pub fn aggregate_metrics(observations: &BTreeMap<String, HostObservations>) -> Aggregates {
    let mut raw: BTreeMap<String, Vec<(String, u32, f64, Unit)>> = BTreeMap::new();
    for (host, obs) in observations {
        for record in &obs.metrics {
            raw.entry(metric_key(record.test, &record.name))
                .or_default()
                .push((
                    sample_key(host, &record.scope),
                    record.repeat,
                    record.value,
                    record.unit,
                ));
        }
    }

    let mut aggregates = Aggregates::new();
    for (group, entries) in raw {
        let mut seen = BTreeSet::new();
        if !entries
            .iter()
            .all(|(subject, repeat, _, _)| seen.insert((subject.clone(), *repeat)))
        {
            continue;
        }
        let mut per_subject: BTreeMap<String, (Unit, Vec<f64>)> = BTreeMap::new();
        for (subject, _, value, unit) in entries {
            per_subject
                .entry(subject)
                .or_insert_with(|| (unit, Vec::new()))
                .1
                .push(value);
        }
        let subjects: BTreeMap<String, MetricAggregate> = per_subject
            .into_iter()
            .filter_map(|(subject, (unit, values))| {
                stats::moments(&values).map(|moments| (subject, MetricAggregate { unit, moments }))
            })
            .collect();
        if !subjects.is_empty() {
            aggregates.insert(group, subjects);
        }
    }
    aggregates
}

/// Apply the slowest-rank flagging rule to the barrier-skew metric groups:
/// a host is a straggler when its (median across repeats) `slowest_frac`
/// exceeds the configured threshold and enough iterations cleared the
/// noise margin for the tally to mean anything.
fn barrier_straggler_flags(
    aggregates: &Aggregates,
    thresholds: &Thresholds,
) -> BTreeMap<String, Vec<BarrierStraggler>> {
    let mut flags = BTreeMap::new();
    for group in BARRIER_GROUPS {
        let Some(fracs) = aggregates.get(&format!("{group}.slowest_frac")) else {
            continue;
        };
        let considered = aggregates.get(&format!("{group}.slowest_considered"));
        let flagged: Vec<BarrierStraggler> = fracs
            .iter()
            .filter_map(|(key, aggregate)| {
                let slowest_frac = aggregate.moments.median;
                let considered_iters = considered
                    .and_then(|subjects| subjects.get(key))
                    .map(|aggregate| aggregate.moments.median)
                    .unwrap_or(0.0);
                (considered_iters >= skew::MIN_TALLY_ITERS as f64
                    && slowest_frac > thresholds.barrier_slowest_frac)
                    .then(|| BarrierStraggler {
                        key: key.clone(),
                        slowest_frac,
                        considered_iters,
                    })
            })
            .collect();
        if !flagged.is_empty() {
            flags.insert(group.to_string(), flagged);
        }
    }
    flags
}

/// Derive the overlap phase's primary straggler metrics for one host:
/// retention = overlapped / isolated, as `overlap_retention.*` records.
///
/// - `gemm_<dtype>` per GPU: `overlap_gemm.gflops_<dtype>` divided by the
///   phase-2 `gpu_gemm_perf.gflops_<dtype>` baseline of the same GPU and
///   repeat iteration.
/// - `all_reduce` per node: `overlap_all_reduce.overlap_bus_gib_per_sec`
///   divided by its `isolated_bus_gib_per_sec` companion of the same
///   repeat (same communicator, measured seconds apart — the phase-3 NCCL
///   sweep is a different topology and only exists on rank 0, so it cannot
///   serve as the denominator).
/// - `fleet_gemm_<dtype>` and `fleet_all_reduce` per GPU: the same two
///   ratios for the fleet overlap step (one rank per GPU) — GEMM against
///   the same phase-2 baseline, all-reduce against *that GPU's* isolated
///   window (`overlap_fleet_all_reduce.isolated_bus_gib_per_sec`, same
///   rank, same fleet communicator).
///
/// Bus baselines are joined on (step, repeat, scope), so each subject
/// divides its own isolated window whatever the scope granularity.
///
/// A ratio is only formed from finite numbers over a positive baseline; a
/// missing or degenerate baseline yields no record rather than a lie.
/// Idempotent: a host that already carries retention records (a rebuilt
/// document) derives nothing new.
pub fn derive_overlap_retention(obs: &HostObservations) -> Vec<MetricRecord> {
    if obs
        .metrics
        .iter()
        .any(|record| record.test == TestId::OverlapRetention)
    {
        return Vec::new();
    }

    // GEMM baselines keyed by (repeat, scope label, metric name); bus
    // baselines keyed by (step, repeat, scope label) — the two overlap
    // steps run on different communicators, so keying by the emitting test
    // id keeps their baselines from ever crossing, and the scope keeps one
    // fleet rank (GPU) from dividing by a sibling's window.
    let mut gemm_baselines: BTreeMap<(u32, String, &str), f64> = BTreeMap::new();
    let mut bus_baselines: BTreeMap<(TestId, u32, String), f64> = BTreeMap::new();
    for record in &obs.metrics {
        if !(record.value.is_finite() && record.value > 0.0) {
            continue;
        }
        match record.test {
            TestId::GpuGemmPerf if record.name.starts_with("gflops_") => {
                gemm_baselines.insert(
                    (
                        record.repeat,
                        scope_label(&record.scope).unwrap_or_default(),
                        record.name.as_str(),
                    ),
                    record.value,
                );
            }
            TestId::OverlapAllReduce | TestId::OverlapFleetAllReduce
                if record.name == overlap_metric::ISOLATED_BUS =>
            {
                bus_baselines.insert(
                    (
                        record.test,
                        record.repeat,
                        scope_label(&record.scope).unwrap_or_default(),
                    ),
                    record.value,
                );
            }
            _ => {}
        }
    }

    let mut derived = Vec::new();
    for record in &obs.metrics {
        if !record.value.is_finite() {
            continue;
        }
        // Both overlap steps divide their GEMM leg by the same phase-2
        // baseline (there is only one isolated GEMM number per GPU); only
        // the derived name differs. The bus legs divide their own step's
        // isolated window.
        let derived_name = match record.test {
            TestId::OverlapGemm if record.name.starts_with("gflops_") => Some(format!(
                "gemm_{}",
                record.name.trim_start_matches("gflops_")
            )),
            TestId::OverlapFleetGemm if record.name.starts_with("gflops_") => Some(format!(
                "fleet_gemm_{}",
                record.name.trim_start_matches("gflops_")
            )),
            TestId::OverlapAllReduce if record.name == overlap_metric::OVERLAP_BUS => {
                Some("all_reduce".to_string())
            }
            TestId::OverlapFleetAllReduce if record.name == overlap_metric::OVERLAP_BUS => {
                Some("fleet_all_reduce".to_string())
            }
            _ => None,
        };
        let Some(name) = derived_name else {
            continue;
        };
        let baseline = match record.test {
            TestId::OverlapGemm | TestId::OverlapFleetGemm => gemm_baselines
                .get(&(
                    record.repeat,
                    scope_label(&record.scope).unwrap_or_default(),
                    record.name.as_str(),
                ))
                .copied(),
            _ => bus_baselines
                .get(&(
                    record.test,
                    record.repeat,
                    scope_label(&record.scope).unwrap_or_default(),
                ))
                .copied(),
        };
        if let Some(baseline) = baseline {
            derived.push(MetricRecord {
                test: TestId::OverlapRetention,
                scope: record.scope.clone(),
                name,
                value: record.value / baseline,
                unit: Unit::Ratio,
                repeat: record.repeat,
            });
        }
    }
    derived
}

/// Error counters that went up under load, per host. Zero deltas stay in
/// the raw `counter_deltas`; negative deltas are resets, not errors.
fn counter_findings(
    observations: &BTreeMap<String, HostObservations>,
) -> BTreeMap<String, Vec<CounterFinding>> {
    let mut findings = BTreeMap::new();
    for (host, obs) in observations {
        let Some(CounterDeltas { deltas }) = &obs.counter_deltas else {
            continue;
        };
        let increments: Vec<CounterFinding> = deltas
            .iter()
            .filter(|delta| delta.after > delta.before)
            .map(|delta| CounterFinding {
                domain: delta.domain,
                device: delta.device.clone(),
                counter: delta.counter.clone(),
                before: delta.before,
                after: delta.after,
            })
            .collect();
        if !increments.is_empty() {
            findings.insert(host.clone(), increments);
        }
    }
    findings
}

/// Every metric in the fleet, bucketed into comparison groups.
fn group_samples(
    observations: &BTreeMap<String, HostObservations>,
) -> BTreeMap<String, Vec<Sample>> {
    let mut groups: BTreeMap<String, Vec<Sample>> = BTreeMap::new();
    for (host, obs) in observations {
        for record in &obs.metrics {
            groups
                .entry(metric_key(record.test, &record.name))
                .or_default()
                .push(Sample {
                    key: sample_key(host, &record.scope),
                    value: record.value,
                });
        }
    }
    groups
}

/// Tests whose Failed outcomes mean data corruption rather than degraded
/// performance. They share a dedicated report section because they are the
/// findings that silently poison training runs.
fn is_sdc_test(test: TestId) -> bool {
    matches!(
        test,
        TestId::CpuCorrectness
            | TestId::CpuSdcHot
            | TestId::GpuGemmCorrectness
            | TestId::GpuGemmSdc
    )
}

/// Whether a recorded outcome is a silent-data-corruption finding: a
/// Failed correctness screen whose failure is a *finding* (a mismatch, a
/// non-finite result), never an infrastructure error that kept the screen
/// from running (a CUDA/driver error, a panicked worker — see
/// `proto::FailureKind`). Those stay hard Failed outcomes of their test,
/// but a missing driver is not data corruption.
pub fn is_sdc_finding(test: TestId, outcome: &TestOutcome) -> bool {
    is_sdc_test(test) && outcome.failure_kind() == Some(FailureKind::Finding)
}

/// SDC findings (`is_sdc_finding`), grouped by test display name.
/// Derived from `hosts[].outcomes` (never a second source of truth) so JSON
/// consumers get the hard findings without re-scanning every outcome.
fn sdc_failures(
    observations: &BTreeMap<String, HostObservations>,
) -> BTreeMap<String, Vec<String>> {
    let mut failures: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (host, obs) in observations {
        for (test, scope, outcome) in &obs.outcomes {
            if !is_sdc_finding(*test, outcome) {
                continue;
            }
            if let TestOutcome::Failed { reason } = outcome {
                failures
                    .entry(test_display_name(*test).to_string())
                    .or_default()
                    .push(format!("{}: {reason}", sample_key(host, scope)));
            }
        }
    }
    failures
}

fn violates(bound: &Bound, value: f64) -> bool {
    if !value.is_finite() {
        return false;
    }
    bound.min.is_some_and(|min| value < min) || bound.max.is_some_and(|max| value > max)
}

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------

fn rooflines(observations: &BTreeMap<String, HostObservations>) -> BTreeMap<String, NodeRoofline> {
    observations
        .iter()
        .map(|(host, obs)| (host.clone(), roofline_for(obs)))
        .collect()
}

fn roofline_for(obs: &HostObservations) -> NodeRoofline {
    // Median per (metric, GPU) across repeats, then the slowest GPU
    // defines what the node can sustain.
    let mut per_gpu: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
    for record in &obs.metrics {
        if record.test == TestId::GpuGemmPerf
            && record.name.starts_with("gflops_")
            && record.value.is_finite()
        {
            per_gpu
                .entry((
                    record.name.clone(),
                    scope_label(&record.scope).unwrap_or_default(),
                ))
                .or_default()
                .push(record.value);
        }
    }
    let mut gpu_gflops: BTreeMap<String, f64> = BTreeMap::new();
    for ((name, _scope), values) in per_gpu {
        if let Some(median) = stats::median(&values) {
            let slot = gpu_gflops.entry(name).or_insert(median);
            *slot = slot.min(median);
        }
    }

    NodeRoofline {
        gpu_gflops,
        cpu_gflops_allcore: reduce(obs, TestId::CpuGflops, "gflops_allcore", Reduce::Min),
        dram_gib_per_sec: reduce(obs, TestId::MemBandwidth, "triad_allnode", Reduce::Max)
            // Agents that only measured per-NUMA triad: the best node is the
            // closest stand-in for the all-node figure.
            .or_else(|| reduce(obs, TestId::MemBandwidth, "triad", Reduce::Max)),
        gpu_hbm_gib_per_sec: reduce(obs, TestId::GpuMemBandwidth, "d2d", Reduce::Min),
        pcie_h2d_gib_per_sec: reduce(obs, TestId::GpuMemBandwidth, "h2d_pinned", Reduce::Min),
        disk_read_gib_per_sec: reduce(obs, TestId::DiskIo, "seq_read", Reduce::Max),
        disk_write_gib_per_sec: reduce(obs, TestId::DiskIo, "seq_write", Reduce::Max),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reduce {
    /// Worst-case capability: the straggling GPU/core defines the node.
    Min,
    /// Best-case capability: distinct disks/NUMA nodes are not comparable,
    /// so the fastest one is the meaningful headline number.
    Max,
}

/// Reduce across subjects (cores, GPUs, disks, NUMA nodes) after taking
/// each subject's median across repeats.
fn reduce(obs: &HostObservations, test: TestId, name: &str, how: Reduce) -> Option<f64> {
    let mut per_subject: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for record in &obs.metrics {
        if record.test == test && record.name == name && record.value.is_finite() {
            per_subject
                .entry(scope_label(&record.scope).unwrap_or_default())
                .or_default()
                .push(record.value);
        }
    }
    per_subject
        .into_values()
        .filter_map(|values| stats::median(&values))
        .reduce(|a, b| match how {
            Reduce::Min => a.min(b),
            Reduce::Max => a.max(b),
        })
}

fn link_fits(observations: &BTreeMap<String, HostObservations>) -> BTreeMap<String, AlphaBetaFit> {
    // "rank_per_gpu": the fleet world became one rank per GPU in schema v8
    // — n is total GPUs and the ring mixes NVLink with the fabric — so
    // those fits are not the v7 per-node `*_fleet` fits and must not be
    // compared against them under the same name. "inter_node" (v14): the
    // NIC-forcing world shapes.
    let mut links = fleet_nccl::link_fits(observations);
    if let Some(fit) = tcp_pairwise_fit(observations) {
        links.insert("tcp_pairwise".to_string(), fit);
    }
    links.extend(intranode::link_fits(observations));
    links
}

/// Pair the `msg_bytes` and `elapsed_us` metrics of a collective sweep.
/// They are emitted as parallel metrics, one of each per message size, so
/// emission order within a host's metric list is the join key.
fn sweep_points(
    observations: &BTreeMap<String, HostObservations>,
    test: TestId,
) -> Vec<(u64, f64)> {
    let mut points = Vec::new();
    for obs in observations.values() {
        let mut sizes = Vec::new();
        let mut timings = Vec::new();
        for record in &obs.metrics {
            if record.test != test {
                continue;
            }
            match record.name.as_str() {
                nccl_metric::MSG_BYTES => sizes.push(record.value),
                nccl_metric::ELAPSED_US => timings.push(record.value),
                _ => {}
            }
        }
        for (bytes, elapsed_us) in sizes.into_iter().zip(timings) {
            if bytes.is_finite() && bytes >= 0.0 {
                points.push((bytes as u64, elapsed_us));
            }
        }
    }
    points
}

/// TCP pairwise is a two-point synthesis, not a regression: the peer tests
/// measure latency and streaming bandwidth separately (no size sweep), so
/// alpha comes from the median pairwise RTT and beta from the median
/// pairwise throughput. `r_squared` is 1.0 because the model is constructed
/// from exactly two measurements, not fitted — do not read it as evidence.
fn tcp_pairwise_fit(observations: &BTreeMap<String, HostObservations>) -> Option<AlphaBetaFit> {
    let rtts = collect_values(observations, TestId::NetLatency, "rtt_p50");
    let bandwidths = collect_values(observations, TestId::NetBandwidth, "gib_per_sec");
    let alpha_us = stats::median(&rtts)?;
    let gib_per_sec = stats::median(&bandwidths)?;
    if gib_per_sec <= 0.0 {
        return None;
    }
    Some(AlphaBetaFit {
        alpha_us,
        beta_us_per_byte: MICROS_PER_SEC / (gib_per_sec * BYTES_PER_GIB),
        r_squared: 1.0,
        // Both parameters are measured directly (a median RTT and a
        // positive bandwidth), never solved for, so no constraint applies.
        bound: None,
    })
}

fn collect_values(
    observations: &BTreeMap<String, HostObservations>,
    test: TestId,
    name: &str,
) -> Vec<f64> {
    observations
        .values()
        .flat_map(|obs| obs.metrics.iter())
        .filter(|record| record.test == test && record.name == name)
        .map(|record| record.value)
        .collect()
}

/// Six hex characters that distinguish two runs started in the same second.
/// FNV-1a over the finish time and host set: deterministic, dependency-free,
/// and not required to be unpredictable.
fn run_suffix(
    finished_epoch_secs: u64,
    observations: &BTreeMap<String, HostObservations>,
) -> String {
    id_suffix(finished_epoch_secs, observations.keys().map(String::as_str))
}

/// The run id a run will carry, known before any observation arrives: same
/// shape as `build`'s, seeded from the *start* time and the configured host
/// list rather than the finish time and the hosts heard from. In-flight
/// partial snapshots and the final document therefore share one id.
pub fn make_run_id(started_epoch_secs: u64, hosts: &[String]) -> String {
    format!(
        "{started_epoch_secs}-{}",
        id_suffix(started_epoch_secs, hosts.iter().map(String::as_str))
    )
}

/// FNV-1a over a timestamp then the host set (count first, so two host lists
/// cannot alias by concatenation), folded to six hex characters.
fn id_suffix<'a>(seed_epoch_secs: u64, hosts: impl ExactSizeIterator<Item = &'a str>) -> String {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn mix(hash: u64, bytes: &[u8]) -> u64 {
        bytes.iter().fold(hash, |acc, byte| {
            (acc ^ u64::from(*byte)).wrapping_mul(PRIME)
        })
    }

    let mut hash = mix(OFFSET, &seed_epoch_secs.to_le_bytes());
    hash = mix(hash, &(hosts.len() as u64).to_le_bytes());
    for host in hosts {
        hash = mix(hash, host.as_bytes());
    }
    format!("{:06x}", hash & 0xff_ffff)
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/// Render the human table (per-host summary, outliers section, consistency
/// section, calibration digest) to the given writer.
pub fn render_table(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    let run_verdict = verdict(results);
    writeln!(
        out,
        "gauntlet run {} ({} hosts, {}s wall, verdict: {} (exit {}))",
        results.run_id,
        results.hosts.len(),
        results
            .finished_epoch_secs
            .saturating_sub(results.started_epoch_secs),
        run_verdict,
        run_verdict.exit_code(),
    )?;
    if let Some(version) = &results.gauntlet_version {
        writeln!(out, "gauntlet {version}")?;
    }
    writeln!(
        out,
        "nccl env: {}",
        nccl_env::format_nccl_env(results.nccl_env.as_ref())
    )?;
    for (level, env) in
        nccl_env::format_level_overrides(results.nccl_env.as_ref(), results.nccl_level_env.as_ref())
    {
        writeln!(out, "nccl env [{level}]: {env}")?;
    }
    if let Some(launch) = &results.launch {
        writeln!(out, "launch: {launch}")?;
    }

    render_hosts(results, out)?;
    render_sdc(results, out)?;
    gpu_idle::render(results, out)?;
    nccl_nics::render(results, out)?;
    efficiency::render(&results.all_reduce_efficiency, out)?;
    render_outliers(results, out)?;
    render_jitter(results, out)?;
    render_barrier_stragglers(results, out)?;
    render_counter_findings(results, out)?;
    nccl_transport::render(results, out)?;
    render_violations(results, out)?;
    render_consistency(results, out)?;
    render_failures(results, out)?;
    if let Some(violations) = &results.fleet.required_coverage {
        writeln!(
            out,
            "required NCCL coverage ({} violations)",
            violations.len()
        )?;
        for violation in violations {
            writeln!(out, "  - {violation}")?;
        }
    }
    render_links(results, out)?;
    Ok(())
}

fn new_table(header: &[&str]) -> Table {
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(header.to_vec());
    table
}

fn section(out: &mut dyn Write, title: &str, table: &Table) -> Result<()> {
    writeln!(out, "\n{title}")?;
    writeln!(out, "{table}")?;
    Ok(())
}

fn render_hosts(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    let mut table = new_table(&[
        "host",
        "pass",
        "fail",
        "skip",
        "cpu gflops",
        "dram gib/s",
        "gpu hbm gib/s",
        "gpu gflops (min)",
        "overlap ret (min)",
    ]);
    for (host, obs) in &results.hosts {
        let (passed, failed, skipped) = outcome_counts(obs);
        let roofline = results.calibration.rooflines.get(host);
        table.add_row(vec![
            host.clone(),
            passed.to_string(),
            failed.to_string(),
            skipped.to_string(),
            optional(roofline.and_then(|r| r.cpu_gflops_allcore)),
            optional(roofline.and_then(|r| r.dram_gib_per_sec)),
            optional(roofline.and_then(|r| r.gpu_hbm_gib_per_sec)),
            roofline
                .map(|r| {
                    r.gpu_gflops
                        .iter()
                        .map(|(name, value)| format!("{name}={value:.0}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .filter(|text| !text.is_empty())
                .unwrap_or_else(|| "-".into()),
            min_overlap_retention(obs)
                .map_or_else(|| "-".into(), |retention| format!("{retention:.2}")),
        ]);
    }
    section(out, "hosts", &table)
}

/// The host's worst overlap retention ratio: min across every derived
/// `overlap_retention` subject of the per-subject median across repeats.
fn min_overlap_retention(obs: &HostObservations) -> Option<f64> {
    let mut per_subject: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
    for record in &obs.metrics {
        if record.test == TestId::OverlapRetention && record.value.is_finite() {
            per_subject
                .entry((
                    record.name.clone(),
                    scope_label(&record.scope).unwrap_or_default(),
                ))
                .or_default()
                .push(record.value);
        }
    }
    per_subject
        .into_values()
        .filter_map(|values| stats::median(&values))
        .reduce(f64::min)
}

fn outcome_counts(obs: &HostObservations) -> (usize, usize, usize) {
    let mut counts = (0, 0, 0);
    for (_, _, outcome) in &obs.outcomes {
        match outcome {
            TestOutcome::Passed => counts.0 += 1,
            TestOutcome::Failed { .. } => counts.1 += 1,
            TestOutcome::Skipped { .. } => counts.2 += 1,
        }
    }
    counts
}

/// Hard correctness findings get their own section, above the
/// fleet-relative noise: a node computing wrong answers is never "just an
/// outlier".
fn render_sdc(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    if results.fleet.sdc_failures.is_empty() {
        return Ok(());
    }
    let mut table = new_table(&["test", "subject", "reason"]);
    for (group, entries) in &results.fleet.sdc_failures {
        for entry in entries {
            let (subject, reason) = entry.split_once(": ").unwrap_or((entry.as_str(), ""));
            table.add_row(vec![group.clone(), subject.to_string(), reason.to_string()]);
        }
    }
    section(out, "silent data corruption (hard failures)", &table)
}

fn render_outliers(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    if results.fleet.outliers.is_empty() {
        writeln!(out, "\noutliers: none")?;
        return Ok(());
    }
    let mut table = new_table(&["subject", "metric", "value", "fleet median", "mads"]);
    for (group, flagged) in &results.fleet.outliers {
        for outlier in flagged {
            table.add_row(vec![
                outlier.key.clone(),
                group.clone(),
                format!("{:.3}", outlier.value),
                format!("{:.3}", outlier.fleet_median),
                format!("{:+.1}", outlier.deviation_mads),
            ]);
        }
    }
    section(out, "outliers (fleet-relative)", &table)
}

fn render_jitter(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    if results.fleet.jitter_outliers.is_empty() {
        return Ok(());
    }
    let mut table = new_table(&["subject", "metric", "spread (MAD)", "fleet spread", "mads"]);
    for (group, flagged) in &results.fleet.jitter_outliers {
        for outlier in flagged {
            table.add_row(vec![
                outlier.key.clone(),
                group.clone(),
                format!("{:.3}", outlier.value),
                format!("{:.3}", outlier.fleet_median),
                format!("{:+.1}", outlier.deviation_mads),
            ]);
        }
    }
    section(
        out,
        "jitter outliers (fleet-relative run-to-run spread)",
        &table,
    )
}

fn render_barrier_stragglers(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    if results.fleet.barrier_stragglers.is_empty() {
        return Ok(());
    }
    let mut table = new_table(&["host", "benchmark", "slowest %", "iterations"]);
    for (group, flagged) in &results.fleet.barrier_stragglers {
        for straggler in flagged {
            table.add_row(vec![
                straggler.key.clone(),
                group.clone(),
                format!("{:.1}", straggler.slowest_frac * 100.0),
                format!("{:.0}", straggler.considered_iters),
            ]);
        }
    }
    section(out, "barrier stragglers (slowest-rank tally)", &table)
}

/// Only counters that actually incremented appear; a run with no findings
/// omits the section entirely (the full delta list lives in the JSON).
fn render_counter_findings(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    if results.fleet.counter_findings.is_empty() {
        return Ok(());
    }
    let mut table = new_table(&[
        "host", "domain", "device", "counter", "before", "after", "+",
    ]);
    for (host, findings) in &results.fleet.counter_findings {
        for finding in findings {
            table.add_row(vec![
                host.clone(),
                finding.domain.label().to_string(),
                finding.device.clone(),
                finding.counter.clone(),
                finding.before.to_string(),
                finding.after.to_string(),
                format!("+{}", finding.after.saturating_sub(finding.before)),
            ]);
        }
    }
    section(out, "error-counter deltas (across load phases)", &table)
}

fn render_violations(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    if results.fleet.threshold_violations.is_empty() {
        return Ok(());
    }
    let mut table = new_table(&["metric", "subjects"]);
    for (group, violators) in &results.fleet.threshold_violations {
        table.add_row(vec![group.clone(), violators.join(", ")]);
    }
    section(out, "absolute threshold violations", &table)
}

/// Shown in the majority column of a field without one.
const NO_MAJORITY: &str = "(no majority)";

fn render_consistency(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    let fleet = &results.fleet;
    if fleet.consistency.is_empty() && fleet.consistency_splits.is_empty() {
        writeln!(out, "\nconsistency: fleet agrees on every inventory field")?;
        return Ok(());
    }
    let mut table = new_table(&["field", "majority", "dissenter", "value"]);
    let fields: BTreeSet<&String> = fleet
        .consistency
        .keys()
        .chain(fleet.consistency_splits.keys())
        .collect();
    for field in fields {
        // A field is a majority finding or a split, never both.
        if let Some(finding) = fleet.consistency.get(field) {
            for (host, value) in &finding.dissenters {
                table.add_row(vec![
                    field.clone(),
                    finding.majority_value.clone(),
                    host.clone(),
                    value.clone(),
                ]);
            }
        }
        if let Some(split) = fleet.consistency_splits.get(field) {
            for (host, value) in &split.values {
                table.add_row(vec![
                    field.clone(),
                    NO_MAJORITY.to_string(),
                    host.clone(),
                    value.clone(),
                ]);
            }
        }
    }
    section(out, "inventory consistency", &table)
}

fn render_failures(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    if results.fleet.failed_hosts.is_empty() {
        return Ok(());
    }
    let mut table = new_table(&["host", "errors"]);
    for (host, errors) in &results.fleet.failed_hosts {
        table.add_row(vec![host.clone(), errors.join("; ")]);
    }
    section(out, "failed hosts", &table)
}

fn render_links(results: &RunResults, out: &mut dyn Write) -> Result<()> {
    if results.calibration.links.is_empty() {
        return Ok(());
    }
    let mut table = new_table(&[
        "link class",
        "alpha (us)",
        "beta (us/B)",
        "gib/s",
        "r^2",
        "bound",
    ]);
    for (class, fit) in &results.calibration.links {
        table.add_row(vec![
            class.clone(),
            format!("{:.2}", fit.alpha_us),
            format!("{:.3e}", fit.beta_us_per_byte),
            format!("{:.2}", fit.bandwidth_gib_per_sec()),
            format!("{:.4}", fit.r_squared),
            fit.bound.map_or("-", FitBound::label).to_string(),
        ]);
    }
    section(out, "calibration: link alpha-beta", &table)
}

fn optional(value: Option<f64>) -> String {
    value.map_or_else(|| "-".into(), |value| format!("{value:.1}"))
}

/// `gauntlet report`: load a saved results JSON and re-render it.
pub fn render_saved(args: ReportArgs) -> Result<()> {
    let results = history::load(&args.input)?;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    if args.json {
        serde_json::to_writer_pretty(&mut out, &results).context("writing results JSON")?;
        writeln!(out)?;
        Ok(())
    } else {
        render_table(&results, &mut out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::{MetricRecord, Unit};

    fn metric(test: TestId, scope: Scope, name: &str, value: f64) -> MetricRecord {
        MetricRecord {
            test,
            scope,
            name: name.into(),
            value,
            unit: Unit::GibPerSec,
            repeat: 0,
        }
    }

    #[test]
    fn scope_labels_are_stable() {
        assert_eq!(scope_label(&Scope::Node), None);
        assert_eq!(
            scope_label(&Scope::Core { id: 3 }).as_deref(),
            Some("core3")
        );
        assert_eq!(
            scope_label(&Scope::Numa { node: 0 }).as_deref(),
            Some("numa0")
        );
        assert_eq!(
            scope_label(&Scope::Gpu { index: 1 }).as_deref(),
            Some("gpu1")
        );
        assert_eq!(
            scope_label(&Scope::GpuPair { a: 0, b: 2 }).as_deref(),
            Some("gpupair0-2")
        );
        assert_eq!(
            scope_label(&Scope::Disk {
                path: "/tmp".into()
            })
            .as_deref(),
            Some("disk:/tmp")
        );
        assert_eq!(
            scope_label(&Scope::HostPair { peer: "n7".into() }).as_deref(),
            Some("pair:n7")
        );
    }

    #[test]
    fn sample_keys_distinguish_scopes_within_a_host() {
        assert_eq!(sample_key("n1", &Scope::Node), "n1");
        assert_eq!(sample_key("n1", &Scope::Gpu { index: 2 }), "n1:gpu2");
        assert_eq!(
            sample_key("n1", &Scope::HostPair { peer: "n2".into() }),
            "n1:pair:n2"
        );
    }

    #[test]
    fn metric_keys_join_test_and_name() {
        assert_eq!(
            metric_key(TestId::MemBandwidth, "triad"),
            "mem_bandwidth.triad"
        );
        assert_eq!(
            metric_key(TestId::NcclAllReduce, "elapsed_us"),
            "nccl_all_reduce.elapsed_us"
        );
    }

    // Replaced `majority_breaks_ties_by_smallest_value`, which asserted that
    // a 1-vs-1 tie elected the lexicographically smallest value: that
    // arbitrary tie-break is what let "(absent)" (sorting before any
    // version number) win the nvidia_driver vote over two hosts that had a
    // driver. A tie now has no majority, whatever the host order.
    #[test]
    fn majority_has_no_winner_on_a_tie() {
        let values = BTreeMap::from([
            ("n1".to_string(), "b".to_string()),
            ("n2".to_string(), "a".to_string()),
        ]);
        assert_eq!(majority(&values), None);
        let reversed = BTreeMap::from([
            ("n1".to_string(), "a".to_string()),
            ("n2".to_string(), "b".to_string()),
        ]);
        assert_eq!(majority(&reversed), None);
        assert_eq!(majority(&BTreeMap::<String, String>::new()), None);
    }

    #[test]
    fn majority_prefers_count_over_value_order() {
        let values = BTreeMap::from([
            ("n1".to_string(), "z".to_string()),
            ("n2".to_string(), "z".to_string()),
            ("n3".to_string(), "a".to_string()),
        ]);
        assert_eq!(majority(&values).as_deref(), Some("z"));
    }

    #[test]
    fn bounds_only_flag_finite_out_of_range_values() {
        let bound = Bound {
            min: Some(10.0),
            max: Some(20.0),
        };
        assert!(violates(&bound, 9.9));
        assert!(violates(&bound, 20.1));
        assert!(!violates(&bound, 10.0));
        assert!(!violates(&bound, 20.0));
        assert!(!violates(&bound, f64::NAN));
    }

    #[test]
    fn run_suffix_is_six_lowercase_hex_and_deterministic() {
        let hosts = BTreeMap::from([("n1".to_string(), HostObservations::default())]);
        let first = run_suffix(1_700_000_600, &hosts);
        assert_eq!(first.len(), 6);
        assert!(
            first
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        assert_eq!(first, run_suffix(1_700_000_600, &hosts));
        assert_ne!(first, run_suffix(1_700_000_601, &hosts));
    }

    #[test]
    fn disk_and_gpu_rooflines_reduce_in_opposite_directions() {
        let mut obs = HostObservations::default();
        obs.metrics.push(metric(
            TestId::GpuMemBandwidth,
            Scope::Gpu { index: 0 },
            "d2d",
            3000.0,
        ));
        obs.metrics.push(metric(
            TestId::GpuMemBandwidth,
            Scope::Gpu { index: 1 },
            "d2d",
            2400.0,
        ));
        obs.metrics.push(metric(
            TestId::DiskIo,
            Scope::Disk {
                path: "/slow".into(),
            },
            "seq_read",
            0.5,
        ));
        obs.metrics.push(metric(
            TestId::DiskIo,
            Scope::Disk {
                path: "/fast".into(),
            },
            "seq_read",
            6.5,
        ));
        let roofline = roofline_for(&obs);
        assert_eq!(roofline.gpu_hbm_gib_per_sec, Some(2400.0));
        assert_eq!(roofline.disk_read_gib_per_sec, Some(6.5));
    }

    #[test]
    fn dram_falls_back_to_per_numa_triad() {
        let mut obs = HostObservations::default();
        obs.metrics.push(metric(
            TestId::MemBandwidth,
            Scope::Numa { node: 0 },
            "triad",
            190.0,
        ));
        obs.metrics.push(metric(
            TestId::MemBandwidth,
            Scope::Numa { node: 1 },
            "triad",
            210.0,
        ));
        assert_eq!(roofline_for(&obs).dram_gib_per_sec, Some(210.0));

        obs.metrics.push(metric(
            TestId::MemBandwidth,
            Scope::Node,
            "triad_allnode",
            380.0,
        ));
        assert_eq!(roofline_for(&obs).dram_gib_per_sec, Some(380.0));
    }

    #[test]
    fn sweep_points_pair_sizes_with_timings_in_emission_order() {
        let mut obs = HostObservations::default();
        for (bytes, us) in [(1024.0, 30.0), (4096.0, 45.0)] {
            obs.metrics.push(metric(
                TestId::NcclAllReduce,
                Scope::Node,
                "msg_bytes",
                bytes,
            ));
            obs.metrics
                .push(metric(TestId::NcclAllReduce, Scope::Node, "elapsed_us", us));
            obs.metrics.push(metric(
                TestId::NcclAllReduce,
                Scope::Node,
                "bus_gib_per_sec",
                12.0,
            ));
        }
        let observations = BTreeMap::from([("n1".to_string(), obs)]);
        assert_eq!(
            sweep_points(&observations, TestId::NcclAllReduce),
            vec![(1024, 30.0), (4096, 45.0)]
        );
        let links = link_fits(&observations);
        assert!(links.contains_key("nccl_allreduce_rank_per_gpu"));
        assert!(!links.contains_key("tcp_pairwise"));
    }

    #[test]
    fn nccl_sweeps_never_produce_outliers() {
        let config: FleetConfig =
            toml::from_str(r#"hosts = ["n1", "n2", "n3", "n4"]"#).expect("config");
        let mut observations = BTreeMap::new();
        for host in ["n1", "n2", "n3", "n4"] {
            let mut obs = HostObservations::default();
            for (bytes, us) in [(1024.0, 30.0), (65_536.0, 60.0), (1_048_576.0, 900.0)] {
                obs.metrics.push(metric(
                    TestId::NcclAllReduce,
                    Scope::Node,
                    "msg_bytes",
                    bytes,
                ));
                obs.metrics
                    .push(metric(TestId::NcclAllReduce, Scope::Node, "elapsed_us", us));
            }
            observations.insert(host.to_string(), obs);
        }
        let results = build(&config, observations, 1, 2);
        assert!(results.fleet.outliers.is_empty(), "{:?}", results.fleet);
        assert_eq!(verdict(&results), Verdict::Clean);
        assert!(
            results
                .calibration
                .links
                .contains_key("nccl_allreduce_rank_per_gpu")
        );
    }

    #[test]
    fn bound_link_fits_are_flagged_in_the_table() {
        // Host 10.1.0.67's nccl_all_reduce sweep from a real 3-node run,
        // which plain OLS fitted with alpha = -46.59 us.
        let sweep = [
            (1_024.0, 4335.8636),
            (4_096.0, 215.2416),
            (16_384.0, 318.9848),
            (65_536.0, 434.0656),
            (262_144.0, 635.3548),
            (1_048_576.0, 1364.9492),
            (4_194_304.0, 6854.3758),
            (16_777_216.0, 26436.7038),
            (67_108_864.0, 119_698.324),
            (268_435_456.0, 484_280.647_2),
        ];
        let mut obs = HostObservations::default();
        for (bytes, us) in sweep {
            obs.metrics.push(metric(
                TestId::NcclAllReduce,
                Scope::Node,
                "msg_bytes",
                bytes,
            ));
            obs.metrics
                .push(metric(TestId::NcclAllReduce, Scope::Node, "elapsed_us", us));
        }
        let config: FleetConfig = toml::from_str(r#"hosts = ["n1"]"#).expect("config");
        let observations = BTreeMap::from([("n1".to_string(), obs)]);
        let results = build(&config, observations, 1, 2);

        let fit = results.calibration.links["nccl_allreduce_rank_per_gpu"];
        assert_eq!(fit.alpha_us, 0.0, "{fit:?}");
        assert_eq!(fit.bound, Some(FitBound::AlphaZero));

        let mut out = Vec::new();
        render_table(&results, &mut out).expect("render");
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("bound"), "{text}");
        assert!(text.contains("alpha=0"), "{text}");
    }

    /// Fleet where `straggler` was the late arriver in `frac` of
    /// `considered` margin-passing barrier iterations.
    fn barrier_observations(
        straggler_frac: f64,
        considered: f64,
    ) -> BTreeMap<String, HostObservations> {
        let mut observations = BTreeMap::new();
        for host in ["n1", "n2", "n3", "n4"] {
            let mut obs = HostObservations::default();
            let frac = if host == "n2" { straggler_frac } else { 0.02 };
            obs.metrics.push(metric(
                TestId::TcpBarrier,
                Scope::Node,
                "slowest_frac",
                frac,
            ));
            obs.metrics.push(metric(
                TestId::TcpBarrier,
                Scope::Node,
                "slowest_considered",
                considered,
            ));
            observations.insert(host.to_string(), obs);
        }
        observations
    }

    fn fleet_config() -> FleetConfig {
        toml::from_str(r#"hosts = ["n1", "n2", "n3", "n4"]"#).expect("config")
    }

    #[test]
    fn a_dominant_slowest_rank_tally_flags_the_host_and_the_verdict() {
        let results = build(&fleet_config(), barrier_observations(0.92, 1800.0), 1, 2);
        let flagged = results
            .fleet
            .barrier_stragglers
            .get("tcp_barrier")
            .expect("tcp_barrier flags");
        assert_eq!(flagged.len(), 1);
        assert_eq!(flagged[0].key, "n2");
        assert!((flagged[0].slowest_frac - 0.92).abs() < 1e-12);
        assert_eq!(flagged[0].considered_iters, 1800.0);
        assert_eq!(verdict(&results), Verdict::Outliers);
    }

    #[test]
    fn a_tally_below_the_threshold_is_not_a_straggler() {
        // 0.4 < the default 0.5 threshold: suspicious but unflagged.
        let results = build(&fleet_config(), barrier_observations(0.4, 1800.0), 1, 2);
        assert!(results.fleet.barrier_stragglers.is_empty());
    }

    #[test]
    fn too_few_considered_iterations_never_flag() {
        // Only 12 iterations cleared the noise margin: a 92% share of a
        // dozen coin flips is not evidence.
        let results = build(&fleet_config(), barrier_observations(0.92, 12.0), 1, 2);
        assert!(results.fleet.barrier_stragglers.is_empty());
    }

    #[test]
    fn barrier_flags_survive_a_json_round_trip() {
        let results = build(&fleet_config(), barrier_observations(0.92, 1800.0), 1, 2);
        let json = serde_json::to_string(&results).expect("serialize");
        let back: RunResults = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(
            back.fleet.barrier_stragglers,
            results.fleet.barrier_stragglers
        );
        assert_eq!(back.schema_version, SCHEMA_VERSION);
    }

    #[test]
    fn pre_v3_documents_without_barrier_fields_still_load() {
        let results = build(&fleet_config(), BTreeMap::new(), 1, 2);
        let mut value = serde_json::to_value(&results).expect("to value");
        let fleet = value
            .get_mut("fleet")
            .and_then(serde_json::Value::as_object_mut)
            .expect("fleet object");
        fleet.remove("barrier_stragglers");
        let back: RunResults = serde_json::from_value(value).expect("deserialize v2 shape");
        assert!(back.fleet.barrier_stragglers.is_empty());
    }

    /// v7 added metric groups, not fields: a document written by a v6 build
    /// (no overlap_fleet_* groups, no fleet_* retention names, old
    /// schema_version stamp) must keep decoding unchanged.
    #[test]
    fn pre_v7_documents_decode() {
        let results = build(&fleet_config(), barrier_observations(0.92, 1800.0), 1, 2);
        let mut value = serde_json::to_value(&results).expect("to value");
        value["schema_version"] = serde_json::json!(6);
        let back: RunResults = serde_json::from_value(value).expect("deserialize v6 document");
        assert_eq!(back.schema_version, 6);
        assert_eq!(back.hosts.len(), results.hosts.len());
        assert!(
            back.hosts
                .values()
                .flat_map(|obs| obs.metrics.iter())
                .all(|record| record.test != TestId::OverlapRetention)
        );
    }

    #[test]
    fn tcp_synthesis_uses_median_latency_and_bandwidth() {
        let mut obs = HostObservations::default();
        obs.metrics.push(metric(
            TestId::NetLatency,
            Scope::HostPair { peer: "n2".into() },
            "rtt_p50",
            40.0,
        ));
        obs.metrics.push(metric(
            TestId::NetBandwidth,
            Scope::HostPair { peer: "n2".into() },
            "gib_per_sec",
            10.0,
        ));
        let observations = BTreeMap::from([("n1".to_string(), obs)]);
        let fit = tcp_pairwise_fit(&observations).expect("fit");
        assert_eq!(fit.alpha_us, 40.0);
        assert!((fit.bandwidth_gib_per_sec() - 10.0).abs() < 1e-6, "{fit:?}");
    }
}
