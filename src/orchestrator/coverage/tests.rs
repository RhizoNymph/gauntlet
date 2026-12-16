use super::*;
use crate::agent::intranode::{MultiGpuWorld, summary};
use crate::agent::nccl::headline::{fleet_headline, series_opener};
use crate::agent::sweep::{SweepPoint, point_records};
use crate::nccl_transport::{ChannelTransports, NcclTransportInfo, UnknownTransport};
use crate::report::{self, Verdict};
use std::path::Path;

const CONFIG: &str = r#"
hosts = ["a", "b"]
[tests]
phases = ["network"]
net_steps = ["intranode", "nccl"]
nccl_sizes = [4, 45]
nccl_world = "per_rail"

[required_coverage]
hosts = 2
gpus_per_host = 2
transport = "ib"
"#;

fn config(shape: &str) -> FleetConfig {
    FleetConfig::from_toml_str(&CONFIG.replace("per_rail", shape), Path::new("t.toml")).unwrap()
}

fn inventories() -> BTreeMap<String, InventorySnapshot> {
    ["a","b"].into_iter().map(|host| {
        let gpu = serde_json::json!({"index":0,"name":"test","uuid":"u","vbios":"v","mem_total_bytes":1});
        let inv = serde_json::from_value(serde_json::json!({
            "hostname":host,"kernel":"test","cpu_model":"x","logical_cores":1,"numa_nodes":1,
            "mem_total_bytes":1,"gpus":[gpu,gpu],"nics":[],"ib_ports":[],"xid_errors":[],
            "gpu_libs":{"nccl":true},"cuda_visible_gpus":2
        })).unwrap();
        (host.into(),inv)
    }).collect()
}

fn transport() -> NcclTransportReport {
    NcclTransportReport {
        level: NcclLevel::Fleet,
        span: CommSpan::MultiHost,
        capture: TransportCapture::Captured {
            info: NcclTransportInfo {
                nccl_version: None,
                net: Some(NetTransport::Ib { ports: vec![] }),
                net_plugin: None,
                channels: ChannelTransports::default(),
                ib_no_device: false,
            },
        },
    }
}

fn metrics(sizes: &[u64], series: Option<SweepSeries>, ranks: u32) -> Vec<MetricRecord> {
    let world = MultiGpuWorld::new(ranks).unwrap();
    let plan = SweepPlan::new(sizes, world.non_zero());
    let points: Vec<_> = plan
        .steps()
        .iter()
        .map(|step| SweepPoint {
            step: *step,
            per_iter_secs: 0.001,
        })
        .collect();
    let level = series.map_or(SweepLevel::IntraNode, SweepLevel::fleet);
    let mut records = series.map_or_else(Vec::new, |s| series_opener(s, ranks));
    for point in &points {
        records.extend(point_records(level, point, ranks));
    }
    records.extend(match series {
        Some(s) => fleet_headline(&points, s, ranks),
        None => summary(&points, world).0,
    });
    records
}

fn healthy(c: &FleetConfig) -> Evidence {
    let mut e = Evidence::default();
    let hosts = [("a".to_owned(), 2), ("b".to_owned(), 2)];
    for repeat in 0..2 {
        for (host, _) in &hosts {
            for record in metrics(&c.tests.nccl_sizes, None, 2) {
                e.observe(repeat, None, host, &AgentEvent::Metric { record });
            }
        }
        for w in shaped_worlds(c.tests.nccl_world, &hosts).unwrap() {
            e.start(World {
                repeat,
                series: w.series,
                members: w.layout.members().to_vec(),
            });
            for (host, _) in &hosts {
                e.observe(
                    repeat,
                    Some(w.series),
                    host,
                    &AgentEvent::NcclTransport {
                        report: Box::new(transport()),
                    },
                );
            }
            for record in metrics(&c.tests.nccl_sizes, Some(w.series), w.layout.world_size()) {
                e.observe(repeat, Some(w.series), "a", &AgentEvent::Metric { record });
            }
        }
    }
    e
}

fn check(c: &FleetConfig, e: &Evidence) -> Vec<String> {
    e.check(
        c.required_coverage.unwrap(),
        c,
        &c.run_plan(&[], &[]).unwrap(),
        2,
        &inventories(),
    )
    .unwrap()
}

#[test]
fn complete_sweeps_follow_actual_sharding_for_all_shapes() {
    for shape in ["rank_per_gpu", "rank_per_node", "per_rail"] {
        let mut c = config(shape);
        for sizes in [vec![4, 45], vec![4]] {
            c.tests.nccl_sizes = sizes;
            let e = healthy(&c);
            assert_eq!(check(&c, &e), Vec::<String>::new());
        }
    }
}

#[test]
fn resolved_steps_control_coverage_and_partial_and_old_runs_are_ungraded() {
    let c = config("rank_per_node");
    let mut e = healthy(&c);
    e.jobs.retain(|(_, series), _| series.is_none());
    let evaluate = |phases: &[String], steps: &[String]| {
        e.check(
            c.required_coverage.unwrap(),
            &c,
            &c.run_plan(phases, steps).unwrap(),
            2,
            &inventories(),
        )
    };
    assert_eq!(evaluate(&["cpu".into()], &[]), None);
    assert_eq!(evaluate(&[], &["pairwise".into()]), None);
    assert_eq!(evaluate(&[], &["intranode".into()]), Some(vec![]));
    let mut result = report::build(&c, BTreeMap::new(), 1, 2);
    assert!(result.verdict.is_none());
    let mut json = serde_json::to_value(&result).unwrap();
    assert!(json["fleet"].get("required_coverage").is_none());
    json["schema_version"] = 18.into();
    let old: report::RunResults = serde_json::from_value(json).unwrap();
    assert_eq!(report::verdict(&old), Verdict::Clean);
    result.fleet.required_coverage = evaluate(&[], &["nccl".into()]);
    result.finalize();
    assert_eq!(result.verdict, Some(Verdict::Failures));
    let json = serde_json::to_string(&result).unwrap();
    let saved: report::RunResults = serde_json::from_str(&json).unwrap();
    assert_eq!(report::verdict(&saved).exit_code(), 3);
    let mut table = Vec::new();
    report::render_table(&saved, &mut table).unwrap();
    assert!(
        String::from_utf8(table)
            .unwrap()
            .contains("repeat 1 rank-per-node missing sweep")
    );
}

#[test]
fn policy_is_opt_in_and_rejects_invalid_requirements() {
    let parse = |s: &str| FleetConfig::from_toml_str(s, Path::new("t.toml"));
    assert!(parse("hosts=['a']").unwrap().required_coverage.is_none());
    for s in [
        CONFIG.replace("hosts = 2", "hosts = 0"),
        CONFIG.replace("gpus_per_host = 2", "gpus_per_host = 0"),
        CONFIG.replace("ib", "unknown"),
    ] {
        assert!(parse(&s).is_err());
    }
}

#[test]
fn missing_inventory_hosts_gpus_or_nccl_fail_even_with_metrics() {
    let c = config("rank_per_gpu");
    let e = healthy(&c);
    let mut policy = c.required_coverage.unwrap();
    policy.hosts = 3.try_into().unwrap();
    let mut inv = inventories();
    inv.remove("b");
    let a = inv.get_mut("a").unwrap();
    a.cuda_visible_gpus = Some(1);
    a.gpu_libs.clear();
    let problems = e
        .check(policy, &c, &c.run_plan(&[], &[]).unwrap(), 2, &inv)
        .unwrap()
        .join("\n");
    for msg in [
        "expected 3 hosts",
        "b missing inventory",
        "a expected 2 GPUs",
        "a libnccl",
    ] {
        assert!(problems.contains(msg), "{problems}");
    }
    let mut inv = inventories();
    inv.get_mut("a").unwrap().gpus.pop();
    assert!(
        !e.check(
            c.required_coverage.unwrap(),
            &c,
            &c.run_plan(&[], &[]).unwrap(),
            2,
            &inv
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn reduced_rank_per_gpu_membership_and_missing_repeat_fail() {
    let c = config("rank_per_gpu");
    let mut e = healthy(&c);
    let series = Some(SweepSeries::RankPerGpu);
    e.jobs.get_mut(&(0, series)).unwrap().layouts[0].pop();
    e.jobs.remove(&(1, series));
    let reasons = check(&c, &e).join("\n");
    assert!(reasons.contains("expected one full world of 4 ranks"));
    assert!(reasons.contains("repeat 1 rank-per-gpu missing sweep"));
}

#[test]
fn missing_duplicate_or_bad_samples_and_skips_are_not_coverage() {
    let c = config("per_rail");
    for name in [
        nccl_metric::RANKS,
        nccl_metric::BUS,
        nccl_metric::MSG_BYTES,
        nccl_metric::ELAPSED_US,
        "bus_gib_per_sec_peak_rail1",
    ] {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut e = healthy(&c);
            let samples = e.samples(1, Some(SweepSeries::Rail { rail: 1 }), "a");
            samples
                .metrics
                .iter_mut()
                .find(|r| r.name == name)
                .unwrap()
                .value = bad;
            assert!(
                check(&c, &e).iter().any(|m| m.contains("repeat 1 rail 1")),
                "{name}"
            );
        }
    }
    let mut e = healthy(&c);
    let a = e.samples(1, None, "a");
    a.metrics.retain(|r| r.name != nccl_metric::ELAPSED_US);
    let b = e.samples(1, None, "b");
    b.metrics.extend(b.metrics.clone());
    e.samples(0, None, "b").outcomes.push((
        TestId::NcclIntraAllGather,
        TestOutcome::Skipped {
            reason: "no device".into(),
        },
    ));
    let reasons = check(&c, &e).join("\n");
    assert!(reasons.contains("a repeat 1 intranode"));
    assert!(reasons.contains("b repeat 1 intranode"));
    assert!(reasons.contains("no device"));
}

#[test]
fn transport_is_per_participant_repeat_and_rail() {
    let c = config("per_rail");
    let mut e = healthy(&c);
    let rail = |rail| Some(SweepSeries::Rail { rail });
    e.samples(0, rail(0), "b").transports.push(transport());
    e.samples(1, rail(1), "b").transports.clear();
    e.samples(0, rail(1), "a").transports[0].capture = TransportCapture::Unknown {
        reason: UnknownTransport::NoDebugFile,
    };
    e.samples(1, rail(0), "a").transports[0].level = NcclLevel::Barrier;
    let reasons = check(&c, &e).join("\n");
    for msg in [
        "b repeat 0 rail 0",
        "b repeat 1 rail 1",
        "a repeat 0 rail 1",
        "a repeat 1 rail 0",
    ] {
        assert!(reasons.contains(msg), "{reasons}");
    }
    for expected in [
        RequiredTransport::Infiniband,
        RequiredTransport::Roce,
        RequiredTransport::Socket,
        RequiredTransport::Plugin,
    ] {
        assert!(check_transport(&[transport()], expected).is_err());
    }
}

#[test]
fn sink_keeps_transport_attached_to_dispatch_without_changing_wire_reports() {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let sink = ObservationSink {
        tx,
        repeat: 0,
        dispatch: Dispatch::Other,
    };
    let rail = SweepSeries::Rail { rail: 1 };
    let scoped = sink.with_repeat(2).for_world(rail, vec![]);
    let event = AgentEvent::NcclTransport {
        report: Box::new(transport()),
    };
    scoped.event("a", event.clone());
    sink.event("a", event.clone());
    assert!(
        matches!(rx.try_recv(),Ok(Observation::World(World{repeat:2,series,..})) if series == rail)
    );
    assert!(
        matches!(rx.try_recv(),Ok(Observation::Event{repeat:2,series:Some(s),event:wire,..}) if s==rail && *wire==event)
    );
    assert!(matches!(
        rx.try_recv(),
        Ok(Observation::Event {
            repeat: 0,
            series: None,
            ..
        })
    ));
}

#[test]
fn late_participant_errors_fail_only_their_dispatch_after_complete_metrics() {
    use crate::orchestrator::collect::Collector;
    for (shape, series, label) in [
        (
            "rank_per_gpu",
            Some(SweepSeries::RankPerGpu),
            "rank-per-gpu",
        ),
        (
            "rank_per_node",
            Some(SweepSeries::RankPerNode),
            "rank-per-node",
        ),
        ("per_rail", Some(SweepSeries::Rail { rail: 1 }), "rail 1"),
        ("rank_per_gpu", None, "intranode"),
    ] {
        let c = config(shape);
        let mut e = healthy(&c);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let sink = ObservationSink {
            tx,
            repeat: 0,
            dispatch: Dispatch::Other,
        }
        .with_repeat(1);
        let mut collector = Collector::new();
        sink.error("b", "independent barrier failure");
        rx.try_recv().unwrap().collect(&mut collector, Some(&mut e));
        assert!(check(&c, &e).is_empty());

        let participant = if let Some(series) = series {
            // Reuse the healthy dispatch's layout, keeping its completed points.
            let layout = e
                .jobs
                .get_mut(&(1, Some(series)))
                .unwrap()
                .layouts
                .pop()
                .unwrap();
            let scoped = sink.for_world(series, layout);
            rx.try_recv().unwrap().collect(&mut collector, Some(&mut e));
            scoped
        } else {
            sink.for_intranode()
        };
        participant.error("b", "late exit");
        if shape == "per_rail" {
            // A successful first rail can leave a passing summary even
            // when the final rail failed after the lead sent its headline.
            for test in SweepSeries::inter_node_tests() {
                sink.event(
                    "b",
                    AgentEvent::Outcome {
                        test,
                        scope: Scope::Node,
                        outcome: TestOutcome::Passed,
                    },
                );
            }
        }
        while let Ok(message) = rx.try_recv() {
            message.collect(&mut collector, Some(&mut e));
        }
        let violations = check(&c, &e);
        assert_eq!(
            violations,
            vec![format!("b repeat 1 {label} participant failed: late exit")]
        );
        let mut result = report::build(&c, collector.into_observations(), 1, 2);
        assert_eq!(
            result.fleet.failed_hosts["b"],
            ["independent barrier failure", "late exit"]
        );
        assert_eq!(report::verdict(&result), Verdict::HostFailures);
        result.fleet.required_coverage = Some(violations);
        result.finalize();
        assert_eq!(result.verdict.unwrap().exit_code(), 3);
    }
}
