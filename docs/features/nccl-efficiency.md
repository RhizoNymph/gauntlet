# NCCL all-reduce efficiency

For each recorded out-of-place all-reduce sweep peak, `gauntlet run`
and `gauntlet report RUN.json` show the original GiB/s, decimal GB/s,
one-way peak GB/s per rank, and the percentage of that peak. For fleet
results the host column names the lead that reported the world result.
Each repeat has a separate row, numbered from zero.

The numerator is NCCL **bus bandwidth**, already normalized for
all-reduce traffic. For example, a measured 400 GiB/s is
`400 × 2^30 / 10^9 = 429.4967296 GB/s`. Against a 450 GB/s one-way
reference this gives `100 × 429.4967296 / 450 ≈ 95.4%`. Values above
100% remain visible. Check the configured scope, hardware and measurement
when a result exceeds its reference. These comparisons have no effect on
verdicts, thresholds or outlier detection.

## Pick a reference

Choose one example for a homogeneous site and adapt it to the
installed hardware. Add the block to the site’s run TOML, merging
`nccl_world` into any existing `[tests]` table. Both examples assume
one network path per participating GPU. Check the actual GPU and
fabric independently before choosing either reference.

### Site A with H200 SXM and a 400 Gb/s path

The [H200 SXM specification](https://www.nvidia.com/en-us/data-center/h200/)
lists 900 GB/s of NVLink bandwidth per GPU. Use 450 GB/s in one
direction and 400 / 8 = 50 GB/s for the network rank on GPU 0.

```toml
[tests]
nccl_world = "rank_per_node"

[efficiency]
nvlink_gb_per_sec = 450.0
fabric_gb_per_sec = 50.0
```

### Site B with B200 SXM and an 800 Gb/s path per rail

The [HGX B200 specification](https://www.nvidia.com/en-eu/data-center/hgx/)
lists 1.8 TB/s of NVLink bandwidth per GPU. Use 1,800 / 2 = 900 GB/s
in one direction. Each sequential rail has an 800 / 8 = 100 GB/s
reference in this example.

```toml
[tests]
nccl_world = "per_rail"

[efficiency]
nvlink_gb_per_sec = 900.0
fabric_gb_per_sec = 100.0
```

### Repeats and multi-NIC hosts

Run `gauntlet run --config site.toml --repeat 3` to compare three
independent sweep peaks for each headline. Look at repeat indices 0, 1
and 2 for the same metric and host or lead. A transport change between
repeats can make a single reference misleading.

For a host with eight eligible 400 Gb/s NICs, use 50 GB/s if each
tested rank uses one such NIC. The 400 GB/s host total would only
apply to a rank proven to stripe traffic across all eight at once.
Verify path selection from the site topology and NCCL logs. If the
mapping or usable rate remains unclear, omit the fabric key and retain
the raw measurements. For the mixed `rank_per_gpu` shape, supply
`rank_per_gpu_gb_per_sec` only when you have a defensible per-rank
reference for that specific world.

### Reference selection

All values must be finite, positive decimal **GB/s per direction**.
Divide a bidirectional specification by two and a Gb/s rate by eight.
Overrides take priority over inventory and apply uniformly across hosts,
rails and repeats for the corresponding shape. Leave an override unset
when a single reference would misrepresent different devices.

- **Intra-node** (`nccl_intra_all_reduce`). For a matching inventory
  and CUDA-visible count, exact names `NVIDIA H100 SXM` and
  `NVIDIA H100 80GB HBM3` on every GPU select the H100 SXM nominal
  450 GB/s per GPU. See the [HGX specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)
  and [Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
  for the SKU and 900 GB/s bidirectional reference. The comparison says
  nothing about how many links were active. Generic H100, NVL, PCIe and
  unknown names need an override.
- **Inter-node** (`nccl_inter_all_reduce`). The fabric key applies to
  rank-per-node (GPU 0), each sequential rail (GPU r), and the minimum
  across rail peaks. Without it, automatic comparison requires a single
  full rank-per-node world and exactly one multi-host fleet capture per
  host identifying one built-in IB/RoCE port. Every port must match an
  active inventory entry with the same encoding-corrected payload rate
  across hosts. Gauntlet uses that single-port rate divided by eight.
  Eligible NIC totals do not identify a rank's path. Multiple worlds or
  repeats cannot be uniquely matched to transport captures here, so
  configure the reference for those runs.
- **Rank per GPU** (`nccl_all_reduce`). This world can mix local and
  network links. Only the separate rank-per-GPU key supplies a reference.

## JSON

Schema v19 adds `all_reduce_efficiency` to the run document. Each row
identifies the host, fully qualified metric, repeat and `out_of_place`
mode. It stores `measured_gib_per_sec` and `measured_gb_per_sec`.
An `available` status includes `source`, `peak_gb_per_sec_per_direction`
and `efficiency_percent`. An `unavailable` status includes a `reason`
instead. Missing headlines produce no comparison. Runs with no rows and
older documents omit the field and retain their original raw observations.
Use `gauntlet report RUN.json --json` to read the recorded comparison.
