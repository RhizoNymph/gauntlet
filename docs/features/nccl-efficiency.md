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

Add any applicable keys to the run TOML before benchmarking. The numbers
below illustrate separate references. Replace them with values for your
hardware and remove keys you cannot justify.

```toml
[efficiency]
nvlink_gb_per_sec = 450.0  # one GPU in the intra-node sweep
fabric_gb_per_sec = 50.0   # one rank per host, e.g. one 400 Gb/s path
# rank_per_gpu_gb_per_sec = 45.0  # only with a known mixed-world reference
```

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
