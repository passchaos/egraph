# G34: True Multi-Objective Single-DAG and E-Graph Pareto Scheduling

G34 closes G33's secondary-schedule gap: a DAG's minimum-makespan schedule is not necessarily its lowest-workspace or lowest-register schedule. The new opt-in APIs retain slower, lower-resource schedules instead of reducing every DAG to one minimum-makespan witness.

The implementation is pure Zig 0.16.0, CPU-only, with zero external core dependencies or C ABI. G31's solver remains an optional consumer, all G31/G32/G33 default APIs retain their previous semantics, and the 248-line proof verifier is byte-identical.

## 1. Objectives, resource semantics and public APIs

Exports in `src/root.zig`:

- `ParetoObjectives`, `ParetoScheduleConfig`, `ParetoSchedulePoint`, `ParetoScheduleResult`;
- `solveFixedDagParetoSchedule`, `refineDagHardwareParetoSchedule`;
- `paretoWeaklyDominates`, `paretoStrictlyDominates`;
- `HybridHwParetoMode` and `refineHybridHwTruePareto`.

`ParetoObjectives.makespan_scratch` selects `(makespan, peak_bytes)` dominance; `.makespan_scratch_regs` selects `(makespan, peak_bytes, peak_regs)`. **“Scratch” means the existing hardware model's peak workspace, not scratch-only or cumulative allocation:** outputs are allocated at launch and held until their last consumer finishes, root outputs remain pinned, and operation scratch is live only while that operation runs. Consequently `peak_bytes` is live output bytes plus active scratch bytes; `peak_regs` is live output registers plus active scratch registers. Duplicate operands count as one dependency. Register units are those supplied by the cost model, not measured GPU occupancy.

Dominance uses exact comparisons: no absolute epsilon can erase a tiny positive makespan improvement. One point per identical primary objective tuple is kept using `(cost, peak_regs, peak_live_values)` as secondary tie-breakers. The deterministic ascending order is `(makespan, cost, peak_bytes, peak_regs, peak_live_values)`; additive `cost` is not an extra Pareto objective. In 2D, registers can break an exact primary tie, but a higher-register point can dominate a lower-register point if its selected objectives are better. Use 3D when registers must be independently optimized.

Every single-DAG point owns its `order`, `lanes`, `start_times`, and `end_times`, carries strict replay `metrics` and `semantic_digest`, and has `witness_validated = true`. Free results with `result.deinit(allocator)`. The DAG and cost model remain caller-owned.

### Single-DAG configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `num_streams` | `2` | Non-preemptive lanes, supported values `1` or `2`. |
| `objectives` | `.makespan_scratch` | 2D or 3D dominance. |
| `memory_budget` / `register_budget` / `max_live_values` | Integer maximum | Hard peak ceilings. |
| `makespan_budget` | `+Inf` | Optional makespan ceiling; uses G33's vertex-scaled floating-point rounding allowance. |
| `max_states` | `4096` | Bounded search; `0` requests unbounded exact search. |
| `max_frontier_points` | `32` | Retained frontier cap; `0` is unbounded. |
| `max_vertices` | `4096` | Maximum accepted vertex count. |
| `enable_dominance_pruning` | `true` | Incumbent-frontier branch-and-bound. |

`solveFixedDagParetoSchedule` needs no existing schedule. A proven-infeasible unbounded search returns an empty frontier with `is_exact = search_complete = true`; a bounded empty result is not an infeasibility certificate. `refineDagHardwareParetoSchedule` first strictly verifies and seeds the caller's baseline. Invalid or over-budget baselines fail closed instead of being silently repaired. The explicit same-timestamp baseline order variant is available as `extract_schedule.refineDagHardwareParetoScheduleWithBaseOrder`.

A minimal exact fixed-DAG invocation is:

```zig
var result = try eg.solveFixedDagParetoSchedule(L, CF, allocator, &dag, &cf, .{
    .objectives = .makespan_scratch_regs,
    .memory_budget = 228 * 1024,
    .register_budget = register_limit,
    .max_states = 0,
    .max_frontier_points = 0,
});
defer result.deinit(allocator);
```

## 2. Complete-frontier branch-and-bound

The new event-driven engine reuses G33's strict node hardware model, ordered verifier, and the same shared Knuth `TwoSum` arithmetic helpers. Unlike the minimum-makespan engine, it maintains an incumbent **frontier**, not one makespan ceiling. It explores ready-operation launches and intentional idling to the next completion; both affinity masks and resource limits are respected. Dynamic LIFO undo and trace stacks avoid a vertex-sized recursion-frame allocation, and equivalent event states retain non-dominated labels over time and all tracked peaks.

### Admissible bounds

The makespan bound combines ready critical tails, running-operation finishes plus their remaining critical tails, and remaining work pinned to each exclusive stream. Addition and non-negative subtraction use downward-safe `f64AddDown` / `f64SubDownNonNeg`. The rounding allowance is

`scaledMkTol(n, scale) = (max(64, 4*n) * floatEps(f64)) * scale`.

This is scale-relative, including subnormal inputs, and avoids the fixed-64-ULP large-DAG regression repaired in G33 v2.

For bytes and registers, each node's unavoidable launch requirement is its output plus scratch plus its **distinct** input outputs. Resource lower bounds take the maximum of:

1. the peak already reached;
2. all final pinned root outputs;
3. the largest unavoidable launch requirement among unscheduled nodes;
4. already-live pinned outputs plus the largest remaining requirement excluding pinned input outputs, avoiding double counting.

Bytes use `u128` and registers `u64` for bound accumulation, so overflow cannot wrap a large requirement into a feasible one. Static requirement-sorted vertex tables make the common query inexpensive.

A branch is budget-pruned if an admissible bound exceeds a hard ceiling. It is incumbent-pruned **only** when an already strictly verified point strictly dominates `(lb_makespan - lb_tol, lb_bytes [, lb_regs])` on the selected objectives: no worse on all axes and better on at least one. Equality alone does not justify branch pruning. There is no “slower than the fastest schedule” pruning rule.

`pruned_dominated` counts incumbent B&B cuts; `pruned_budget` counts hard-budget cuts. Disabling `enable_dominance_pruning` removes only incumbent B&B, **not** equivalent-state memoization or hard-budget checking. Benchmark “unpruned” results below mean this exact same engine with incumbent B&B disabled, not a factorial no-memo brute-force oracle.

### Verification and instantaneous operations

Every admitted witness passes `verifyDagScheduleStrictOrdered`. It checks acyclicity, duration representability, precedence, affinity, non-overlap, resource peaks, and the structural/dataflow root digest. A positive-duration operation cannot collapse to a zero-length interval. At one timestamp replay performs positive finishes, instantaneous operations, then positive starts. Trace order is canonicalized by start time and zero-before-positive phase, preserving causal trace order within each phase. This avoids falsely marking a complete zero-duration oracle case as a precision fallback.

### G34 v2: decimal IEEE-754 memo and cost exactness repairs

The independent G34 v1 audit passed its integer/fractional random oracles and 243-test qualification, but found two targeted decimal counterexamples. G34 v2 repairs **both** the Pareto engine and the legacy G33 engine:

1. **Exact running-finish dominance.** At `now = 1.3`, distinct finishes `3.8` and `3.8 + 1 ULP` can both subtract to the same rounded remainder `2.5`. A memo key containing only that remainder is not sufficient. Labels now carry actual finish timestamps aligned to the same canonical node-ID/lane slots as the key. Dominance requires no-later `time` **and every exact finish**, with unequal running lengths rejected. Lane assignments remain part of the key; unused finish slots are zeroed. G34 uses two slots; the legacy engine preserves its existing eight-stream capacity.
2. **Canonical total cost.** Fixed-DAG cost is summed once in node-index order, matching strict verification, and used by every DFS witness and warm start. Launch-order accumulation and memo-label cost are removed. This prevents a one-ULP artificial cost difference from suppressing a lower-register or lower-live-value schedule before verification. Variable-choice legacy jobs compute final chosen cost in canonical node order and keep distinct chosen histories separate in memo keys, so removing cost labels cannot merge different-cost choices.

Dedicated regressions cover the seven-node `{0.7, 0.1, 0.4, 2.6, 1.3, 2.5, 0.5}` race (one exact point at makespan `4.3`, `1000 B`, `100 regs`, instead of phantom doubled peaks) and the five-node `{2.2, 0.1, 0.3, 0.0, 10.0}` cost tie (`60` rather than `110` registers; `4` rather than `5` live values). They exercise 2D/3D, B&B on/off, refinement, multi-choice co-selection and legacy `solveFixedDagSchedule`, including reversed node numbering, swapped lanes and a tight memory ceiling.

## 3. Exactness is fail-closed

For a fixed DAG, `is_exact` and `search_complete` are true only for an unbounded state search (`max_states == 0`) with no state limit, no precision fallback, no frontier eviction, and only verified returned points. A positive state cap deliberately keeps both flags false **even if the cap was not reached**, preserving the existing bounded-search convention.

- `hit_limit`: state exhaustion or frontier-cap eviction.
- `precision_fallback`: a launch cannot represent its duration faithfully in `f64`, or a proposed witness fails strict floating-point replay. Verified surviving/baseline points remain usable, but completeness is not claimed.
- `frontier_truncated`: at least one non-dominated point was evicted. It is sticky even if later dominance shrinks the retained frontier.
- Resource budget pruning is sound exploration of the requested feasible space, **not** itself a completeness disqualifier. Exact empty frontiers are possible. Negative/NaN ceilings, invalid models, cycles, and invalid witnesses fail closed.

A positive frontier cap does not disqualify a run unless it actually evicts a point. A vertex cap rejects an oversized fixed DAG; co-selection can skip oversized alternatives, which disqualifies global exactness.

## 4. True Pareto E-Graph co-selection

`HybridHwCoSelectConfig.pareto_mode` defaults to `.per_dag_min_makespan`, retaining G33's one-optimal-makespan-schedule-per-DAG frontier and its existing exactness scope. `.full_multi_objective` schedules **every** candidate DAG's complete feasible frontier, including the baseline DAG, and merges those frontiers using the selected objectives. `refineHybridHwTruePareto` simply forces full mode; all other configuration is unchanged.

New controls:

| Field | Default | Meaning in full mode |
| --- | --- | --- |
| `pareto_objectives` | `.makespan_scratch` | Selected global and per-DAG axes. |
| `per_dag_max_frontier_points` | `32` | Each candidate's frontier cap; `0` unbounded. |
| `per_dag_max_states` | `null` | Inherit `max_states_per_candidate` (`512`); `0` overrides with exact unbounded search. |
| `enable_dominance_pruning` | `true` | Per-DAG incumbent B&B. |

Existing caps remain `max_choice_classes = 6`, `max_candidates = 32`, `max_frontier_points = 32`, and `max_vertices = 4096`; zero means unbounded on the first three axes. Exact full-mode exploration should set choice, candidate, per-DAG-state, per-DAG-frontier, and global-frontier caps to zero. A finite choice/candidate cap is allowed to certify completeness if no exploration was omitted; a positive effective state cap never is.

Every emitted point passes `verifyDagEGraphEquivalence` and `verifyDagScheduleStrictOrdered`. Equivalence validates every node's hashcons membership, DAG acyclicity and root e-class parity; egraph-valid unreachable baseline nodes are accepted and dropped by demand-driven canonicalization. Foreign nodes are rejected. G33's reachable-class discovery, cycle-free shared-DAG enumeration, signature deduplication and per-candidate arenas are preserved.

Global exactness requires the entire reachable acyclic choice space and **every candidate's** full schedule frontier to be exact, with no per-DAG/global frontier truncation, choice/candidate/vertex omissions, reachable alias skipping, precision fallback, or incumbent peak capping below the explicit budgets. `points[0]` equals `best_metrics` and is never lexicographically worse than the verified G32 baseline. Baseline points may disappear only by dominance/tie replacement or an explicitly flagged frontier cap. Existing `kept_incumbent`/`improved_over_g32` flags describe the best point; discovering a new slower secondary point does not necessarily change them.

This is exactness for shared acyclic out-of-place DAGs with one or two non-preemptive streams and the supplied hardware cost model. Destructive in-place aliasing, preemption, more than two streams, measured occupancy, and physical GPU timing are outside this certificate.

## 5. Verification coverage (`src/tests_g34.zig`)

- **60 single DAGs × 2D/3D**: independent integer-time exhaustive all-valid-schedules oracle, including every permitted lane, intentional idling, zero/positive durations, duplicate inputs, heterogeneous masks and tight budgets. Verified frontiers equal the oracle bit-for-bit on makespan, cost and all resource metrics.
- **64 multi-choice e-graphs × 2D/3D**: independent all-DAGs × all-schedules oracle. Complete frontiers match bit-for-bit, every point is mutually non-dominated and strictly verified, and both objective modes discover secondary schedules absent from G33's per-DAG minimum-makespan frontier.
- Pruned/unpruned exact-frontier equality, 2D/3D trade-offs, and the near-critical `(100, 240 KiB, 96 regs)` versus `(102, 160 KiB, 64 regs)` example: **+2% makespan, -33.3% workspace/register peaks**, with the latter surviving simultaneous hard budgets of 228 KiB and 64 registers.
- Exactness matrix: positive non-hit state cap, actual state exhaustion, per-DAG/global frontier eviction, candidate cap, choice-class cap, precision fallback, exact/bounded infeasibility, invalid streams/ceilings, and cyclic DAGs.
- `floatTrueMin(f64)`, `1e-300`, tiny positive durations, extreme dynamic ranges, and a **4096-node decimal chain** with bit-exact strict replay under its makespan ceiling.
- Exhaustive `std.testing.checkAllAllocationFailures` over both APIs, including heap-owned language payloads, baseline ownership transfer, multi-point merging and frontier eviction: zero allocator leaks.

**G34 v2 qualification passed 246/246 tests in both Debug and ReleaseSafe**, each with separate fresh local/global caches. Debug took 162.891 s total (Zig-reported compile/test MaxRSS `5G`/`279M`); ReleaseSafe took 607.065 s (`10G`/`215M`). Both immutable `e5e7` audit sources were replayed using separate external caches: the minimal reproducers match every golden result in Debug/ReleaseSafe, and the independent audit passes **6/6 tests in both modes**, including **80/80 integer + 80/80 fractional DAGs**, complete E-Graph frontier equality and exhaustive OOM with zero leaks. Audit inputs were hash-verified unchanged.

The fresh static ReleaseSafe CLI passed **20/20 DSL scripts and 4/4 JSON success/error controls**, with `ldd` confirming no dynamic linkage. Formatting, diff whitespace, dependency/C ABI/proof-verifier invariants, G31's **22 negative gates + one positive sentinel**, and the immutable G31 consumer's **2/2 Debug + 2/2 ReleaseSafe** tests also passed. The unchanged final `src/root.zig` SHA-256 remains synced in `bench/g31_manifest.json`. Both prior read-only snapshots were verified untouched: **G33 v2 162/162 files and G34 v1 166/166 files**, with no writable paths.

## 6. Paired CPU-pinned ReleaseFast benchmarks

The following timing tables retain the **G34 v1** paired measurements; they are not new v2 runtime claims. `bench/run_g34.sh` uses Zig 0.16.0 `-OReleaseFast`, fresh `wait4` processes, CPU 6, and **five alternating trials** per workload/mode. These are synthetic compiler-style cost tables, not executed Blackwell kernels; times below are CPU scheduling time, while makespan is modeled latency. Bytes use actual byte counts (228 KiB = 233472 B). The shared host also ran qualification builds, so scheduling noise and process-wall tails are included, not filtered out.

A v2 CPU-6 one-trial spot-check of all seven workloads matched all **18 mode/case quality results** (frontier sizes, makespans, byte/register peaks, feasible-point counts and exactness flags). That is a quality regression check, not a replacement runtime benchmark.

### Quality and runtime versus G33

| Workload | G33 → G34 frontier | Quality gain from secondary schedules | G33 → G34 time, median µs (min–max) | Ratio | Exact |
| --- | --- | --- | --- | --- | --- |
| `near-critical-smem-regs` (2 nodes, 3D) | `1 → 2` | Retains `(100, 240 KiB, 96)` and discovers `(102, 160 KiB, 64)`; one point fits 228 KiB instead of zero. | `80.6 (78.9–88.4) → 84.6 (79.8–89.1)` | `1.05×` | Both true |
| `blackwell-smem-single` (10 nodes, 2D) | `1 → 7` | Same best mk `11.5`; minimum workspace `400 → 208 KiB` (-48%); two feasible 228 KiB points. Slowest frontier mk `19.5`, a substantial, not 1–3%, trade-off. | `417.7 (400.2–443.7) → 1040.1 (1033.5–1076.1)` | `2.49×` | Both true |
| `blackwell-3d-smem-regs` (10 nodes, 3D) | `1 → 12` | Same best mk `11.5`; three 228 KiB points; independent frontier extrema `208 KiB` and `104 regs` versus G33 `400 KiB / 184 regs`. | `408.4 (396.3–427.3) → 1323.1 (1295.4–1712.8)` | `3.24×` | Both true |
| `pruning-stress-12n` (12 nodes, 2D) | `1 → 7` | Same best mk `14`; minimum workspace `384 → 208 KiB`; two 228 KiB points, slowest mk `24.5`. | `657.1 (641.8–735.9) → 2598.8 (2247.3–3035.7)` | `3.95×` | Both true |
| `coselect-smem-egraph` (3 candidate DAGs, 2D) | `2 → 4` | Global best mk stays `7`; best retained point below 228 KiB improves **`18 → 14` (-22.2%)**. | `136.3 (125.7–141.5) → 214.4 (192.1–552.9)` | `1.57×` | Both true |
| `coselect-3d-pipeline` (9 candidate DAGs, 3D) | `5 → 8` | Global best mk stays `12`; best retained point below 228 KiB improves **`36 → 24` (-33.3%)**. | `167.7 (158.2–183.2) → 283.4 (275.8–303.0)` | `1.69×` | Both false: configured positive state cap |
| `serial-tie-64` (65 nodes, no choices) | `1 → 1` | **Zero quality gain**: mk `194`, workspace `5120 B`, regs `10` unchanged. | `257.8 (246.0–265.9) → 359.7 (320.6–684.4)` | `1.40×` | Both false: configured positive state cap |

The co-selection rows enumerate unconstrained frontiers and then filter retained points at 228 KiB. They do **not** claim that a fresh G33 minimum-makespan solve given that hard budget cannot find the same constrained schedule. G34's benefit is discovering those points in one complete frontier for subsequent budget/occupancy choices. Minimum bytes and minimum registers in a table row are independent extrema unless a specific tuple is given.

### Dominance pruning versus the same exact engine with incumbent B&B disabled

| Workload | Pruned → B&B-disabled states | Dominance cuts | Pruned → B&B-disabled median µs | Speedup | Frontier equality |
| --- | --- | --- | --- | --- | --- |
| Near-critical 2-node 3D | `9 → 9` | `0` | `84.6 → 83.9` | `0.99×` (no pruning benefit) | `2 = 2` |
| 10-node 2D | `1834 → 3931` | `766` | `1040.1 → 2091.5` | `2.01×` | `7 = 7` |
| 10-node 3D | `2306 → 3931` | `793` | `1323.1 → 1921.8` | `1.45×` | `12 = 12` |
| 12-node stress 2D | `4627 → 9505` | `1800` | `2598.8 → 4649.6` | `1.79×` | `7 = 7` |

Pruned/B&B-disabled median process wall is `1.590/2.834 ms`, `2.207/2.770 ms`, and `3.432/5.614 ms` for the three larger single-DAG rows; median Peak RSS is `1664/1920 KiB`, `1792/1920 KiB`, and `2048/2816 KiB`. The serial tie costs an additional `101.9 µs` at equal `1408 KiB` RSS. Full Pareto exploration therefore remains **strictly opt-in**: more frontier points are useful, not free, and serial or already constrained cases can pay overhead for no improvement.

## 7. Reproduction

```bash
set -euo pipefail
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
N=/nav_env/Temp/egraph-g34-reproduce
mkdir -p "$N/debug/local" "$N/debug/global" "$N/safe/local" "$N/safe/global"
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
"$ZIG" build test --cache-dir "$N/debug/local" --global-cache-dir "$N/debug/global" --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --cache-dir "$N/safe/local" --global-cache-dir "$N/safe/global" --summary all
python3 bench/check_g31_manifest.py
sh bench/run_g31.sh
# Pipe Zig 0.16 output: direct seekable-file stdout can overwrite earlier lines.
G34_CPU=6 G34_TRIALS=5 G34_BENCH_DIR="$N/bench" sh bench/run_g34.sh 2>&1 | tee "$N/g34-paired.log"
```

The read-only handoff contains `repo/`, `SOURCE_MANIFEST.sha256`, and `G34_CHANGED_FILES.sha256`. No commit or push is performed by this milestone.
