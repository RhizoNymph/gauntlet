//! Final acceptance checks. The wire reports omit rail and repeat, so
//! retain dispatch context in the collector while it is still available.
//! Historical documents and live snapshots are never retroactively graded.

use std::collections::{BTreeMap, BTreeSet};

use super::nccl::shape::{ShapedWorld, shaped_worlds};
use super::{NetworkPhasePlan, Observation, ObservationSink};
use crate::agent::sweep::{Collective, SweepLevel, SweepPlan};
use crate::config::{FleetConfig, RequiredCoverage, RequiredTransport, RunPlan};
use crate::nccl_level::NcclLevel;
use crate::nccl_transport::{
    CommSpan, IbLinkLayer, NcclTransportReport, NetTransport, TransportCapture,
};
use crate::net_steps::NetStep;
use crate::proto::{
    AgentEvent, InventorySnapshot, MetricRecord, RankAssignment, Scope, SweepSeries, TestId,
    TestOutcome, Unit, nccl_metric,
};
use crate::report::test_display_name;

/// Only errors from a selected sweep's own processes invalidate coverage.
/// Other events can share the same host and repeat (e.g. a separate barrier).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Dispatch {
    Other,
    Intranode,
    Fleet(SweepSeries),
}

impl Dispatch {
    pub(super) fn series(self) -> Option<SweepSeries> {
        match self {
            Self::Other | Self::Intranode => None,
            Self::Fleet(series) => Some(series),
        }
    }
}

pub(super) struct World {
    repeat: u32,
    series: SweepSeries,
    members: Vec<(String, RankAssignment)>,
}

impl ObservationSink {
    pub(super) fn for_intranode(&self) -> Self {
        Self {
            dispatch: Dispatch::Intranode,
            ..self.clone()
        }
    }

    pub(super) fn for_world(
        &self,
        series: SweepSeries,
        members: Vec<(String, RankAssignment)>,
    ) -> Self {
        let _ = self.tx.send(Observation::World(World {
            repeat: self.repeat,
            series,
            members,
        }));
        Self {
            dispatch: Dispatch::Fleet(series),
            ..self.clone()
        }
    }
}

#[derive(Default)]
pub(super) struct Evidence {
    // None is the node-local stream. Fleet jobs get their own dispatch key.
    jobs: BTreeMap<(u32, Option<SweepSeries>), Job>,
}

#[derive(Default)]
struct Job {
    layouts: Vec<Vec<(String, RankAssignment)>>,
    hosts: BTreeMap<String, Samples>,
}

#[derive(Default)]
struct Samples {
    errors: Vec<String>,
    metrics: Vec<MetricRecord>,
    transports: Vec<NcclTransportReport>,
    outcomes: Vec<(TestId, TestOutcome)>,
}

impl Evidence {
    pub(super) fn start(&mut self, world: World) {
        self.jobs
            .entry((world.repeat, Some(world.series)))
            .or_default()
            .layouts
            .push(world.members);
    }

    fn samples(&mut self, repeat: u32, series: Option<SweepSeries>, host: &str) -> &mut Samples {
        self.jobs
            .entry((repeat, series))
            .or_default()
            .hosts
            .entry(host.to_owned())
            .or_default()
    }

    pub(super) fn error(&mut self, repeat: u32, dispatch: Dispatch, host: &str, error: &str) {
        if dispatch != Dispatch::Other {
            let errors = &mut self.samples(repeat, dispatch.series(), host).errors;
            if !errors.iter().any(|reason| reason == error) {
                errors.push(error.to_owned());
            }
        }
    }

    pub(super) fn observe(
        &mut self,
        repeat: u32,
        series: Option<SweepSeries>,
        host: &str,
        event: &AgentEvent,
    ) {
        let sweep = |test| {
            NetStep::Nccl.tests().contains(test) || NetStep::Intranode.tests().contains(test)
        };
        match event {
            AgentEvent::Metric { record } if sweep(&record.test) => self
                .samples(repeat, series, host)
                .metrics
                .push(record.clone()),
            AgentEvent::NcclTransport { report } if series.is_some() => self
                .samples(repeat, series, host)
                .transports
                .push(*report.clone()),
            AgentEvent::Outcome { test, outcome, .. } if sweep(test) => self
                .samples(repeat, series, host)
                .outcomes
                .push((*test, outcome.clone())),
            _ => {}
        }
    }

    pub(super) fn check(
        &self,
        policy: RequiredCoverage,
        config: &FleetConfig,
        plan: &RunPlan,
        repeats: u32,
        inventories: &BTreeMap<String, InventorySnapshot>,
    ) -> Option<Vec<String>> {
        let selected = NetworkPhasePlan::new(plan.net_steps()?);
        if !selected.intranode && selected.nccl.is_none() {
            return None;
        }
        let mut problems = Vec::new();
        let gpus = policy.gpus_per_host.get();
        let hosts: Vec<_> = config.hosts().map(|h| (h.addr, gpus)).collect();
        if hosts.len() != policy.hosts.get() as usize {
            problems.push(format!(
                "expected {} hosts, resolved {}",
                policy.hosts,
                hosts.len()
            ));
        }
        let mut names = BTreeSet::new();
        for (host, _) in &hosts {
            let Some(inv) = inventories.get(host) else {
                problems.push(format!("{host} missing inventory"));
                continue;
            };
            if inv.hostname.trim().is_empty() || !names.insert(&inv.hostname) {
                problems.push(format!(
                    "{host} empty or duplicate inventory hostname {:?}",
                    inv.hostname
                ));
            }
            if inv.gpus.len() != gpus as usize || inv.cuda_visible_gpus != Some(gpus) {
                problems.push(format!(
                    "{host} expected {gpus} GPUs, inventory lists {}, CUDA visible {:?}",
                    inv.gpus.len(),
                    inv.cuda_visible_gpus
                ));
            }
            if inv.gpu_libs.get("nccl") != Some(&true) {
                problems.push(format!("{host} libnccl loadability missing or false"));
            }
        }
        // Do not materialize a potentially huge rail count from an
        // expectation that has no basis in the actual inventories.
        if !problems.is_empty() {
            return Some(problems);
        }
        let worlds = if selected.nccl.is_some() {
            match shaped_worlds(config.tests.nccl_world, &hosts) {
                Ok(worlds) => worlds,
                Err(e) => return Some(vec![format!("cannot lay out expected NCCL ranks: {e}")]),
            }
        } else {
            Vec::new()
        };
        let sizes = &config.tests.nccl_sizes;
        if sizes.is_empty() || sizes.contains(&0) {
            return Some(vec![
                "required NCCL sweep needs positive message sizes".into(),
            ]);
        }
        for repeat in 0..repeats {
            let local = self.jobs.get(&(repeat, None));
            if selected.intranode {
                for (host, _) in &hosts {
                    let samples = local.and_then(|j| j.hosts.get(host));
                    let context = format!("{host} repeat {repeat} intranode");
                    check_errors(&mut problems, &context, samples);
                    check_points(&mut problems, &context, None, gpus, sizes, samples);
                }
            }
            for world in &worlds {
                self.check_world(&mut problems, repeat, world, sizes, policy.transport);
            }
        }
        Some(problems)
    }

    fn check_world(
        &self,
        problems: &mut Vec<String>,
        repeat: u32,
        world: &ShapedWorld<String>,
        sizes: &[u64],
        transport: Option<RequiredTransport>,
    ) {
        let series = world.series;
        let ranks = world.layout.world_size();
        let label = format!("repeat {repeat} {series}");
        let Some(job) = self.jobs.get(&(repeat, Some(series))) else {
            problems.push(format!("{label} missing sweep (expected {ranks} ranks)"));
            return;
        };
        let members = world.layout.members();
        if !matches!(job.layouts.as_slice(), [actual] if actual == members) {
            let observed: Vec<_> = job
                .layouts
                .iter()
                .map(|layout| {
                    layout
                        .iter()
                        .map(|(host, a)| format!("{host}={}", a.block().count()))
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .collect();
            problems.push(format!(
                "{label} expected one full world of {ranks} ranks on {} hosts, observed ranks per host {observed:?}",
                members.len()
            ));
        }
        for (host, assignment) in members {
            let samples = job.hosts.get(host);
            let context = format!("{host} {label}");
            check_errors(problems, &context, samples);
            if assignment.block().holds_lead() {
                check_points(problems, &context, Some(series), ranks, sizes, samples);
            }
            // Per-rail outcomes are summarized once outside the scoped
            // dispatch. A follower skip also invalidates the world.
            let summary = self
                .jobs
                .get(&(repeat, None))
                .and_then(|j| j.hosts.get(host));
            for s in summary
                .into_iter()
                .chain(samples.filter(|_| !assignment.block().holds_lead()))
            {
                for (test, outcome) in &s.outcomes {
                    if series.tests().contains(test) && !matches!(outcome, TestOutcome::Passed) {
                        problems.push(format!(
                            "{context} {} {outcome:?}",
                            test_display_name(*test)
                        ));
                    }
                }
            }
            if let Some(expected) = transport {
                let reports = samples.map_or(&[][..], |s| s.transports.as_slice());
                if let Err(reason) = check_transport(reports, expected) {
                    problems.push(format!(
                        "{context} expected {expected:?} fleet transport, {reason}"
                    ));
                }
            }
        }
    }
}

fn check_errors(problems: &mut Vec<String>, context: &str, samples: Option<&Samples>) {
    if let Some(samples) = samples {
        for reason in &samples.errors {
            problems.push(format!("{context} participant failed: {reason}"));
        }
    }
}

fn check_transport(
    reports: &[NcclTransportReport],
    expected: RequiredTransport,
) -> Result<(), String> {
    let [report] = reports else {
        return Err(format!("got {} transport reports", reports.len()));
    };
    if report.level != NcclLevel::Fleet || report.span != CommSpan::MultiHost {
        return Err(format!("got {:?} {:?}", report.level, report.span));
    }
    let net = match &report.capture {
        TransportCapture::Unknown { reason } => return Err(reason.to_string()),
        TransportCapture::Captured { info } => info.net.as_ref().ok_or("network unknown")?,
    };
    let matches = match (expected, net) {
        (RequiredTransport::Ib, NetTransport::Ib { .. })
        | (RequiredTransport::Socket, NetTransport::Socket { .. }) => true,
        (RequiredTransport::Plugin, NetTransport::Plugin { name, .. }) => !name.trim().is_empty(),
        (RequiredTransport::Infiniband | RequiredTransport::Roce, NetTransport::Ib { ports }) => {
            let layer = if expected == RequiredTransport::Roce {
                IbLinkLayer::Roce
            } else {
                IbLinkLayer::Infiniband
            };
            !ports.is_empty() && ports.iter().all(|p| p.link_layer == layer)
        }
        _ => false,
    };
    if matches {
        Ok(())
    } else {
        Err(format!("observed {}", net.summary()))
    }
}

fn check_points(
    problems: &mut Vec<String>,
    label: &str,
    series: Option<SweepSeries>,
    ranks: u32,
    sizes: &[u64],
    samples: Option<&Samples>,
) {
    let Some(samples) = samples else {
        problems.push(format!("{label} missing measurements for {ranks} ranks"));
        return;
    };
    let level = series.map_or(SweepLevel::IntraNode, SweepLevel::fleet);
    let headline = series.map_or_else(|| nccl_metric::bus_peak(ranks), SweepSeries::headline);
    let plan = SweepPlan::new(sizes, ranks.try_into().expect("positive ranks"));
    'collectives: for collective in Collective::ALL {
        let test = level.test(collective);
        let steps = plan.steps().iter().filter(|s| s.collective == collective);
        if steps.clone().next().is_none() {
            continue; // No configured message can be sharded across these ranks.
        }
        let context = format!("{label} {}", test_display_name(test));
        for (_, outcome) in samples.outcomes.iter().filter(|(id, _)| *id == test) {
            if !matches!(outcome, TestOutcome::Passed) {
                problems.push(format!("{context} {outcome:?}"));
            }
        }
        let records: Vec<_> = samples
            .metrics
            .iter()
            .filter(|r| r.test == test && r.scope == Scope::Node)
            .collect();
        let valid = |r: &MetricRecord| r.value.is_finite() && r.value > 0.0;
        let counts: Vec<_> = records
            .iter()
            .filter(|r| r.name == nccl_metric::RANKS)
            .collect();
        if series != Some(SweepSeries::RankPerGpu)
            && !matches!(counts.as_slice(), [count] if count.unit == Unit::Count && count.value == f64::from(ranks))
        {
            problems.push(format!("{context} expected one ranks record of {ranks}"));
        }
        let peaks: Vec<_> = records.iter().filter(|r| r.name == headline).collect();
        if !matches!(peaks.as_slice(), [peak] if peak.unit == Unit::GibPerSec && valid(peak)) {
            problems.push(format!("{context} expected one finite positive {headline}"));
        }
        let mut points = records.into_iter().filter(|r| {
            matches!(
                r.name.as_str(),
                nccl_metric::ELAPSED_US | nccl_metric::MSG_BYTES | nccl_metric::BUS
            )
        });
        for step in steps {
            for (name, unit) in [
                (nccl_metric::ELAPSED_US, Unit::Micros),
                (nccl_metric::MSG_BYTES, Unit::Bytes),
                (nccl_metric::BUS, Unit::GibPerSec),
            ] {
                if !points.next().is_some_and(|r| {
                    r.name == name
                        && r.unit == unit
                        && valid(r)
                        && (name != nccl_metric::MSG_BYTES || r.value == step.message_bytes())
                }) {
                    problems.push(format!(
                        "{context} expected finite positive {name} for {} bytes ({ranks} ranks)",
                        step.message_bytes()
                    ));
                    continue 'collectives;
                }
            }
        }
        if points.next().is_some() {
            problems.push(format!("{context} unexpected extra measurement"));
        }
    }
}

#[cfg(test)]
mod tests;
