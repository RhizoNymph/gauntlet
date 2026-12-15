use std::collections::BTreeMap;
use std::path::Path;

use gauntlet::config::FleetConfig;
use gauntlet::nccl_level::NcclLevel;
use gauntlet::nccl_transport::{CommSpan, NcclTransportReport, TransportCapture, parse::parse_log};
use gauntlet::orchestrator::collect::HostObservations;
use gauntlet::proto::{MetricRecord, Scope, TestId::*, Unit, nccl_metric::*};
use gauntlet::report::{self, RunResults, efficiency::Reference};

fn config(extra: &str) -> FleetConfig {
    FleetConfig::from_toml_str(&format!("hosts=['a','b']\n{extra}"), Path::new("test.toml"))
        .unwrap()
}

fn peak(test: gauntlet::proto::TestId, name: &str, value: f64, repeat: u32) -> MetricRecord {
    MetricRecord {
        test,
        name: name.into(),
        value,
        scope: Scope::Node,
        unit: Unit::GibPerSec,
        repeat,
    }
}

fn run(extra: &str, metrics: Vec<MetricRecord>) -> RunResults {
    let obs = HostObservations {
        metrics,
        ..Default::default()
    };
    report::build(&config(extra), BTreeMap::from([("a".into(), obs)]), 1, 2)
}

#[test]
fn converts_each_repeat_without_clamping_or_grading() {
    let metrics = vec![
        peak(NcclIntraAllReduce, &bus_peak(8), 400., 0),
        peak(NcclIntraAllReduce, &bus_peak(8), 500., 1),
        peak(NcclIntraAllGather, &bus_peak(8), 200., 1),
        peak(NcclIntraAllReduce, BUS, 200., 1),
    ];
    let results = run("[efficiency]\nnvlink_gb_per_sec=450", metrics.clone());
    assert_eq!(results.hosts["a"].metrics, metrics);
    assert_eq!(report::verdict(&results), report::Verdict::Clean);
    let mut table = Vec::new();
    report::render_table(&results, &mut table).unwrap();
    let text = String::from_utf8(table).unwrap();
    for part in ["out-of-place", "429.5", "95.4%", "119.3%", "per direction"] {
        assert!(text.contains(part), "{text}");
    }
    let mut json = serde_json::to_value(&results).unwrap();
    let rows = json["all_reduce_efficiency"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["measured_gib_per_sec"], 400.);
    assert_eq!(rows[0]["out_of_place"], true);
    assert_eq!(rows[0]["peak_gb_per_sec_per_direction"], 450.);
    assert_eq!(rows[1]["repeat"], 1);
    assert!(rows[1]["efficiency_percent"].as_f64().unwrap() > 100.);
    assert_eq!(
        serde_json::from_value::<RunResults>(json.clone())
            .unwrap()
            .all_reduce_efficiency,
        results.all_reduce_efficiency
    );
    json.as_object_mut()
        .unwrap()
        .remove("all_reduce_efficiency");
    json["schema_version"] = 18.into();
    assert!(
        serde_json::from_value::<RunResults>(json)
            .unwrap()
            .all_reduce_efficiency
            .is_empty()
    );
}

#[test]
fn single_rank_reference_never_leaks_into_mixed_world() {
    let metrics = vec![
        peak(NcclInterAllReduce, BUS_PEAK, 30., 0),
        peak(NcclInterAllReduce, &bus_peak_rail(2), 25., 0),
        peak(NcclInterAllReduce, BUS_PEAK_MIN_RAIL, 20., 0),
        peak(NcclAllReduce, BUS_PEAK, 40., 0),
        peak(NcclInterAllReduce, BUS_PEAK, 0., 1),
    ];
    let rows = run("[efficiency]\nfabric_gb_per_sec=50", metrics.clone()).all_reduce_efficiency;
    assert_eq!(rows.len(), 5);
    for row in &rows[..3] {
        assert!(matches!(
            row.reference,
            Reference::Available {
                peak_gb_per_sec_per_direction: 50.,
                ..
            }
        ));
    }
    for row in &rows[3..] {
        assert!(matches!(row.reference, Reference::Unavailable { .. }));
    }
    let mixed = run("[efficiency]\nrank_per_gpu_gb_per_sec=100", metrics);
    assert!(matches!(
        mixed.all_reduce_efficiency[3].reference,
        Reference::Available {
            peak_gb_per_sec_per_direction: 100.,
            ..
        }
    ));
}

#[test]
fn rejects_unphysical_overrides() {
    for v in ["-1", "0", "nan", "inf"] {
        let cfg = format!("hosts=['a']\n[efficiency]\nfabric_gb_per_sec={v}");
        assert!(
            FleetConfig::from_toml_str(&cfg, Path::new("test.toml"))
                .unwrap_err()
                .to_string()
                .contains("efficiency.fabric_gb_per_sec")
        );
    }
}

fn host() -> HostObservations {
    let inventory=serde_json::from_value(serde_json::json!({
        "hostname":"n", "kernel":"6.8", "cpu_model":"x", "logical_cores":8,
        "numa_nodes":1, "mem_total_bytes":1, "nics":[], "xid_errors":[],
        "gpus":[{"index":0,"name":"NVIDIA H100 80GB HBM3","uuid":"a","vbios":"v","mem_total_bytes":1},
                {"index":1,"name":"NVIDIA H100 80GB HBM3","uuid":"b","vbios":"v","mem_total_bytes":1}],
        "cuda_visible_gpus":2,
        "ib_ports":[{"device":"mlx5_0","port":1,"state":"ACTIVE","rate_gbps":200.0,
                     "link_layer":{"kind":"infiniband"}}]
    })).unwrap();
    let log =
        include_str!("../src/nccl_transport/fixtures/ib_2_18.log").replace(" [1]mlx5_1:1/IB", "");
    let transport = NcclTransportReport {
        level: NcclLevel::Fleet,
        span: CommSpan::MultiHost,
        capture: TransportCapture::Captured {
            info: parse_log(&log).unwrap(),
        },
    };
    HostObservations {
        inventory: Some(inventory),
        nccl_transports: vec![transport],
        ..Default::default()
    }
}

#[test]
fn gpu_sku_must_match_the_whole_communicator() {
    let mut a = host();
    a.metrics
        .push(peak(NcclIntraAllReduce, &bus_peak(2), 400., 0));
    let build = |a| report::build(&config(""), BTreeMap::from([("a".into(), a)]), 1, 2);
    assert!(matches!(
        build(a.clone()).all_reduce_efficiency[0].reference,
        Reference::Available {
            peak_gb_per_sec_per_direction: 450.,
            ..
        }
    ));
    a.inventory.as_mut().unwrap().gpus[1].name = "NVIDIA H100 NVL".into();
    assert!(matches!(
        build(a).all_reduce_efficiency[0].reference,
        Reference::Unavailable { .. }
    ));
}

#[test]
fn fabric_requires_unambiguous_observed_ports_across_the_world() {
    let mut a = host();
    let b = host();
    a.metrics = vec![
        MetricRecord {
            unit: Unit::Count,
            ..peak(NcclInterAllReduce, RANKS, 2., 0)
        },
        peak(NcclInterAllReduce, BUS_PEAK, 23., 0),
    ];
    let build = |a, b| {
        report::build(
            &config("[tests]\nnccl_world='rank_per_node'"),
            BTreeMap::from([("a".into(), a), ("b".into(), b)]),
            1,
            2,
        )
    };
    assert!(matches!(
        build(a.clone(), b.clone()).all_reduce_efficiency[0].reference,
        Reference::Available {
            peak_gb_per_sec_per_direction: 25.,
            ..
        }
    ));
    let mut ambiguous = b.clone();
    ambiguous.nccl_transports[0].capture = TransportCapture::Captured {
        info: parse_log(include_str!("../src/nccl_transport/fixtures/ib_2_18.log")).unwrap(),
    };
    assert!(matches!(
        build(a.clone(), ambiguous).all_reduce_efficiency[0].reference,
        Reference::Unavailable { .. }
    ));
    let mut missing = b.clone();
    missing.nccl_transports.clear();
    assert!(matches!(
        build(a.clone(), missing).all_reduce_efficiency[0].reference,
        Reference::Unavailable { .. }
    ));
    a.metrics.push(peak(NcclInterAllReduce, BUS_PEAK, 24., 1));
    a.metrics.push(MetricRecord {
        unit: Unit::Count,
        ..peak(NcclInterAllReduce, RANKS, 2., 1)
    });
    assert!(
        build(a, b)
            .all_reduce_efficiency
            .iter()
            .all(|row| matches!(row.reference, Reference::Unavailable { .. }))
    );
}
