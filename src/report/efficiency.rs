//! Compare sweep headlines to one rank's one-way reference bandwidth.
//! No derived metric enters the threshold, MAD or verdict paths.

use std::collections::BTreeMap;
use std::io::Write;

use serde::{Deserialize, Serialize};

use super::{BYTES_PER_GIB, metric_key, new_table, section};
use crate::config::{FleetConfig, NcclWorldShape};
use crate::nccl_level::NcclLevel;
use crate::nccl_transport::{CommSpan, IbLinkLayer, NetTransport, TransportCapture};
use crate::orchestrator::collect::HostObservations;
use crate::proto::{LinkLayer, MetricRecord, Scope, TestId, Unit, nccl_metric as metric};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    /// For fleet results this is the reporting lead.
    pub host: String,
    pub metric: String,
    pub repeat: u32,
    pub out_of_place: bool,
    pub measured_gib_per_sec: Option<f64>,
    pub measured_gb_per_sec: Option<f64>,
    #[serde(flatten)]
    pub reference: Reference,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Reference {
    Available {
        source: String,
        peak_gb_per_sec_per_direction: f64,
        efficiency_percent: f64,
    },
    Unavailable {
        reason: String,
    },
}

type Hosts = BTreeMap<String, HostObservations>;
type Peak = Result<(f64, &'static str), &'static str>;

fn nvlink(obs: &HostObservations, gpus: u32) -> Peak {
    let inv = obs.inventory.as_ref().ok_or("missing GPU inventory")?;
    if inv.cuda_visible_gpus != Some(gpus) || inv.gpus.len() != gpus as usize {
        return Err("GPU inventory does not match the communicator");
    }
    // See docs/features/nccl-efficiency.md. No substring or family match:
    // H100 PCIe and H100 NVL do not have the SXM reference bandwidth.
    if inv.gpus.iter().all(|gpu| {
        matches!(
            gpu.name.as_str(),
            "NVIDIA H100 SXM" | "NVIDIA H100 80GB HBM3"
        )
    }) {
        Ok((450.0, "H100 SXM NVLink per GPU (900 GB/s bidirectional)"))
    } else {
        Err("unknown or mixed NVLink SKU, set nvlink_gb_per_sec")
    }
}

fn observed_port(obs: &HostObservations) -> Result<f64, &'static str> {
    let mut reports = obs
        .nccl_transports
        .iter()
        .filter(|r| r.level == NcclLevel::Fleet);
    let report = reports.next().ok_or("missing fleet transport")?;
    if reports.next().is_some() || report.span != CommSpan::MultiHost {
        return Err("ambiguous fleet transport across worlds or repeats");
    }
    let TransportCapture::Captured { info } = &report.capture else {
        return Err("unknown fleet transport");
    };
    let Some(NetTransport::Ib { ports }) = &info.net else {
        return Err("fleet transport is not built-in IB/RoCE");
    };
    let [port] = ports.as_slice() else {
        return Err("NCCL did not identify exactly one IB/RoCE port per host");
    };
    let inv = obs.inventory.as_ref().ok_or("missing IB/RoCE inventory")?;
    let mut matches = inv
        .ib_ports
        .iter()
        .filter(|p| p.device == port.device && p.port == port.port);
    let p = matches
        .next()
        .ok_or("observed port missing from inventory")?;
    if matches.next().is_some()
        || !p.nccl_usable()
        || !matches!(
            (&p.link_layer, port.link_layer),
            (LinkLayer::Infiniband, IbLinkLayer::Infiniband)
                | (LinkLayer::Ethernet { .. }, IbLinkLayer::Roce)
        )
    {
        return Err("ambiguous or inactive IB/RoCE port");
    }
    p.payload_gbps()
        .map(|rate| rate / 8.0)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("unknown IB/RoCE payload rate")
}

// Transport captures in historical observations have no repeat or rail
// identity. Only use them for a single full-host rank-per-node world.
fn fabric(config: &FleetConfig, hosts: &Hosts, lead: &HostObservations) -> Peak {
    let records = |m: &&MetricRecord| {
        m.test == TestId::NcclInterAllReduce
            && (m.name == metric::RANKS || m.name.starts_with(metric::BUS_PEAK_PREFIX))
    };
    let mut series = lead.metrics.iter().filter(records);
    if config.tests.nccl_world != NcclWorldShape::RankPerNode
        || hosts.len() < 2
        || config.hosts().count() != hosts.len()
        || !config.hosts().all(|h| hosts.contains_key(&h.addr))
        || !series.next().is_some_and(|r| {
            r.name == metric::RANKS
                && r.scope == Scope::Node
                && r.unit == Unit::Count
                && r.repeat == 0
                && r.value == hosts.len() as f64
        })
        || !series.next().is_some_and(|m| m.name == metric::BUS_PEAK)
        || hosts
            .values()
            .flat_map(|obs| &obs.metrics)
            .filter(records)
            .count()
            != 2
    {
        return Err("need one full rank-per-node world or fabric_gb_per_sec");
    }
    let mut rates = hosts.values().map(observed_port);
    let rate = rates.next().ok_or("no hosts")??;
    for other in rates {
        if rate != other? {
            return Err("different observed IB/RoCE port rates");
        }
    }
    Ok((rate, "one observed IB/RoCE port per host, payload Gb/s / 8"))
}

fn reference(
    config: &FleetConfig,
    hosts: &Hosts,
    obs: &HostObservations,
    m: &MetricRecord,
) -> Option<Peak> {
    let cfg = &config.efficiency;
    let suffix = m.name.strip_prefix(metric::BUS_PEAK)?;
    match m.test {
        TestId::NcclIntraAllReduce => {
            let gpus = suffix
                .strip_prefix('_')?
                .strip_suffix("gpu")?
                .parse::<u32>()
                .ok()?;
            if gpus < 2 || m.name != metric::bus_peak(gpus) {
                return None;
            }
            Some(match cfg.nvlink_gb_per_sec {
                Some(p) => Ok((p, "configured NVLink per GPU")),
                None => nvlink(obs, gpus),
            })
        }
        TestId::NcclInterAllReduce => {
            if !suffix.is_empty() && m.name != metric::BUS_PEAK_MIN_RAIL {
                let rail = suffix.strip_prefix("_rail")?.parse::<u32>().ok()?;
                if m.name != metric::bus_peak_rail(rail) {
                    return None;
                }
            }
            Some(match cfg.fabric_gb_per_sec {
                Some(p) => Ok((p, "configured fabric per rank (one GPU per host)")),
                None if suffix.is_empty() && m.repeat == 0 => fabric(config, hosts, obs),
                None => Err("no unique repeat/rail port mapping, set fabric_gb_per_sec"),
            })
        }
        TestId::NcclAllReduce if suffix.is_empty() => Some(match cfg.rank_per_gpu_gb_per_sec {
            Some(p) => Ok((p, "configured rank-per-GPU world per rank")),
            None => Err("mixed paths, set rank_per_gpu_gb_per_sec"),
        }),
        _ => None,
    }
}

pub(super) fn compare(config: &FleetConfig, hosts: &Hosts) -> Vec<Comparison> {
    let mut rows = Vec::new();
    for (host, obs) in hosts {
        for m in &obs.metrics {
            let Some(peak) = reference(config, hosts, obs, m) else {
                continue;
            };
            let gib = (m.unit == Unit::GibPerSec && m.scope == Scope::Node && m.value.is_finite())
                .then_some(m.value);
            let gb = gib
                .map(|v| v * (BYTES_PER_GIB / 1e9))
                .filter(|v| v.is_finite());
            let reference = match (gb.filter(|v| *v > 0.0), peak) {
                (None, _) => Reference::Unavailable {
                    reason: "invalid all-reduce measurement".into(),
                },
                (_, Err(reason)) => Reference::Unavailable {
                    reason: reason.into(),
                },
                (Some(v), Ok((p, source)))
                    if p.is_finite() && p > 0.0 && (v / p * 100.0).is_finite() =>
                {
                    Reference::Available {
                        source: source.into(),
                        peak_gb_per_sec_per_direction: p,
                        efficiency_percent: v / p * 100.0,
                    }
                }
                _ => Reference::Unavailable {
                    reason: "invalid reference or ratio overflow".into(),
                },
            };
            rows.push(Comparison {
                host: host.clone(),
                metric: metric_key(m.test, &m.name),
                repeat: m.repeat,
                out_of_place: true,
                measured_gib_per_sec: gib,
                measured_gb_per_sec: gb,
                reference,
            });
        }
    }
    rows
}

pub(super) fn render(rows: &[Comparison], out: &mut dyn Write) -> anyhow::Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let mut table = new_table(&[
        "Host/lead",
        "Metric",
        "Repeat",
        "GiB/s",
        "GB/s",
        "Peak GB/s",
        "Efficiency",
        "Reference or reason",
    ]);
    let show = |v: Option<f64>| v.map_or_else(|| "-".into(), |v| format!("{v:.1}"));
    for row in rows {
        let (peak, percent, detail) = match &row.reference {
            Reference::Available {
                source,
                peak_gb_per_sec_per_direction,
                efficiency_percent,
            } => (
                peak_gb_per_sec_per_direction.to_string(),
                format!("{efficiency_percent:.1}%"),
                source,
            ),
            Reference::Unavailable { reason } => ("-".into(), "unavailable".into(), reason),
        };
        table.add_row(vec![
            row.host.clone(),
            row.metric.clone(),
            row.repeat.to_string(),
            show(row.measured_gib_per_sec),
            show(row.measured_gb_per_sec),
            peak,
            percent,
            detail.clone(),
        ]);
    }
    section(
        out,
        "NCCL all-reduce peak bus bandwidth (out-of-place, decimal GB/s per direction)",
        &table,
    )
}
