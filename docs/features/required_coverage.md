# Require NCCL coverage for cluster acceptance

For acceptance runs on a homogeneous fleet, add `[required_coverage]` to
`gauntlet.toml`. This example expects two eight-GPU hosts. It exercises each
local GPU index as a separate fleet rail and checks the network that NCCL
reported on both hosts.

```toml
hosts = ["gpu01", "gpu02"]

[tests]
phases = ["inventory", "network"]
net_steps = ["intranode", "nccl"]
nccl_world = "per_rail"
nccl_sizes = [4096, 1048576, 67108864]

[required_coverage]
hosts = 2
gpus_per_host = 8
transport = "infiniband"
```

```sh
gauntlet run --repeat 3 --out acceptance.json
```

Both counts are required positive integers. The host count applies to the
resolved targets, including nodes selected from a Slurm allocation. Each
target needs an inventory with a distinct hostname, the expected GPU count
in both the driver listing and CUDA visibility probe, and a successful
libnccl load probe. Network-only runs use the same probes as sweep dispatch.
Resolve any inventory violations first. The remaining checks run once the
expected layout is supported by inventory.

On Slurm, `gpus_per_host` must match **both** the number listed by
`nvidia-smi` and the CUDA-visible count in the inventory probe. A partial allocation
with two visible GPUs but eight listed fails for either setting. For a
full-node acceptance run, request all eight and check the step's device
visibility first. Leave out `[required_coverage]` for exploratory runs with
intentionally different counts.

## Which evidence counts

The policy follows the effective phase and step selection after CLI overrides
and `nccl_intranode = false`. If neither sweep is selected, coverage is
unchecked, even if the policy sets a transport. When only the intra-node
sweep runs, no fleet transport is required. Omitting `transport` keeps the
inventory, rank and measurement requirements in force. Use
`--net-steps nccl` for a fleet-only check on one-GPU nodes.
A selected sweep that gets skipped counts as missing coverage, including a
fleet sweep gated because the only host already ran the intra-node sweep.
Separate barriers, barrier timing diagnostics and overlap jobs contribute no
sweep evidence. Each sweep participant must finish successfully, even after
the lead emits the last measurement. A barrier sharing the sweep process
also shares its exit status. A failed shared process invalidates coverage
because the status alone cannot distinguish sweep, barrier and teardown
failures. Omit the barrier step to isolate sweep completion.

* Every repeat needs intra-node measurements on every host if selected.
* For fleet sweeps the actual dispatch must match the full expected rank
  assignment. `rank_per_gpu` uses every GPU, `rank_per_node` uses GPU 0
  on each host, and `per_rail` requires every rail on every host. Only
  the lead emits fleet measurements.
* For each runnable collective, the validator checks its rank record where
  emitted, its peak, and the ordered triples of elapsed time, message bytes
  and bus bandwidth for every configured size. Measurements must be finite
  and positive. The validator shares the agent's f32 sweep plan, so gathered
  sizes round down to whole shards and a size too small for one element
  per rank has no all-gather requirement. There is no bandwidth floor.
* Optional `transport` applies to every participant in every selected fleet
  world on every repeat. It requires exactly one captured multi-host fleet
  report per participant. Missing, unknown or mismatched networks fail.
  `ib` accepts NCCL's internal verbs transport. `infiniband` and `roce`
  additionally require identified ports all using the named link layer.
  `socket` selects TCP and `plugin` accepts any named external network
  plugin. Existing socket fallback findings still apply. See
  [transport capture](nccl_transport.md) for INFO log requirements.

## Reading the result

The final CLI report lists coverage violations. Any violation gives a
`failures` verdict and exit code 3. Other findings still affect the verdict.
In schema v19, `fleet.required_coverage` is an array of reasons, empty if
the policy passed. Absence means unchecked, including partial snapshots,
older results, and runs without the policy. For automated acceptance require
both exit code 0 and an empty array. Reopening a saved run shows its recorded
findings without applying today's policy to historical data.
