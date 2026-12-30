# G33: Opt-In Bounded Multi-Choice E-Graph + Async Hardware-Schedule Co-Selection & `f64` Boundary Hardening

G33 builds directly on G32's native asynchronous fixed-DAG refinement (`ec91f7c0`) with two tightly scoped pure-Zig additions:

1. **Three IEEE-754 `f64` boundary hardenings in `src/extract_schedule.zig`** closing all three non-blocking audit notes from the independent G32 v2 verification.
2. **Opt-in bounded multi-choice E-Graph + async hardware-schedule co-selection** (`refineHybridHwCoSelect`, `HybridHwCoSelectConfig`, `HybridHwCoSelectPoint`, `HybridHwCoSelectResult`, `verifyDagEGraphEquivalence` in `src/extract_hybrid.zig`, exported through `src/root.zig`) that can switch e-class choices — e.g., replacing a slow single-stream fused kernel with a parallelizable 2-stream split or a lower-scratch tiled alternative — while strictly preserving G32's single-DAG APIs unchanged by default.

All hard repository invariants remain unchanged: pure Zig `0.16.0`, zero external dependencies in `build.zig.zon`, zero C/C++/C ABI, untouched 248-line `src/proof_verifier.zig`, CPU-only execution, and `G31` (`schedule_milp`) strictly optional.

## 1. Three `f64` Boundary Fixes (`src/extract_schedule.zig`)

- **Extreme dynamic-range reordering fallback (`solveFixedDagSchedule`, `refineDagHardwareScheduleWithBaseOrder`, `Engine.dfs`, `runGreedyFixedPass`)**:
  - When a DAG mixes extreme durations (`big / small >= 3.3e13`, e.g. `1.007` and `1e14`), launching `big` before `small` on the same lane causes `st + small` to lose IEEE-754 `f64` duration representability (`|elapsed - d| > 1e-3 * d`).
  - `Engine` now guards each launch with `isDurationRepresentable(st, d)`, flags `JobResult.precision_limited = true`, and if a proposed reordered schedule still fails `verifyDagScheduleStrictOrdered` with `error.InvalidSchedule` due to `f64` cancellation, `solveFixedDagSchedule` and `refineDagHardwareScheduleWithBaseOrder` fall back cleanly to the already-verified baseline schedule (`kept_incumbent = true`, `improved = false`, `is_exact = false`, `search_complete = false`, `witness_validated = true`) instead of aborting valid inputs.
- **Sub-`1e-12` duration tie precision & large-DAG lower-bound admissibility (`betterMetrics`, `labelDominates`, `f64AddDown`, `f64SubDownNonNeg`, `scaledMkTol`)**:
  - Removed hardcoded absolute `1e-12` epsilons in `betterMetrics` and `labelDominates` in favor of exact tie comparisons.
  - Lower bounds (`min_tail`, `rem_excl_work`, and `computeLowerBound`) accumulate using Knuth error-free `TwoSum` downward rounding (`f64AddDown` / `f64SubDownNonNeg`) so reverse-topological or vertex-index-order sums can never drift upward above the true mathematical sum, paired with vertex-count-scaled tolerances (`scaledMkTol(active_count, scale) = (max(64, 4 * active_count) * floatEps(f64)) * scale`) across lower-bound pruning, witness/budget ceilings, and `cost_tol` checks. Tiny positive durations (`1e-12` down to `floatTrueMin(f64)`) and large `260..2000`-node chains both preserve exact optimality with zero false pruning.
- **Legacy `verifyHardwareSchedule` hardening**:
  - Aligned with `verifyDagScheduleStrict` by requiring `std.math.isFinite(total_cost)` (`error.InvalidCost` on `+Inf`) and `d > 0.0 => @abs((finishes[u] - starts[u]) - d) <= 1e-3 * d` (`error.InvalidSchedule` on `-28.6%` rounding distortion at `st = 2^52` or `-0.7%` at `st = 1e14`).

## 2. Bounded Multi-Choice Co-Selection (`refineHybridHwCoSelect`)

In G32, `refineHybridHwSchedule` only re-schedules the single DAG already selected by `extractHybridHwPareto`. If an e-class contains both a slow single-stream fused kernel (`dur=9, scratch=3 KiB`) and a 2-stream parallelizable pair (`dur=4+4` across `S0`/`S1`, `peak=6 KiB`), fixed-DAG refinement cannot switch the e-class choice to unlock cross-stream overlap.

`refineHybridHwCoSelect` solves this cleanly as an **opt-in** pass:

- **Fail-closed baseline & e-graph verification**:
  - Rejects dirty e-graphs (`error.EGraphNotClean`), invalid stream counts (`num_streams` outside `1..2`), out-of-range or empty roots (`error.InvalidGraph` — safely supporting both lazy zero-union `!egraph.has_unions` and materialized union-find graphs), non-finite/negative makespan budgets, cyclic DAGs (`error.CycleDetected`), foreign or mismatched e-nodes (`error.SemanticEquivalenceMismatch`), and invalid or over-budget baseline schedules.
  - Note on `verifyDagEGraphEquivalence`: validates acyclicity (`error.CycleDetected`), hashcons presence in `egraph` for every DAG node (`error.SemanticEquivalenceMismatch` on any foreign node), and exact root e-class parity; unreachable nodes that exist in `egraph` are accepted by `verifyDagEGraphEquivalence` and cleanly dropped by demand-driven canonicalization when passed as a `baseline` to `refineHybridHwCoSelect`.
  - Runs `refineHybridHwSchedule` on the caller's baseline under the exact same hard budgets to establish the verified G32 single-DAG incumbent (`g32_baseline_metrics`), seeding the Pareto frontier so G33 **never** returns a schedule worse than G32.
- **Reachable choice discovery & bounded exploration**:
  - Performs multi-root BFS over reachable canonical e-classes, filters out self-loops, `requiresAlias` e-nodes (recording `skipped_alias_enode = true`), and `StreamMaskViolation` e-nodes, and computes exact bottom-up acyclic feasibility (Horn-SAT fixpoint) so cyclic rewrite back-edges never trap enumeration.
  - Ranks decision e-classes (`>= 2` acyclic feasible options) deterministically by baseline membership, stream-mask/arity diversity, and critical-path + footprint impact, enforcing `max_choice_classes` (default `6`), `max_candidates` (default `32`), `max_states_per_candidate` (default `512`), and `max_frontier_points` (default `32`); setting any limit to `0` requests unbounded exploration on that axis.
  - In bounded mode, runs **Wave 1** (priority-ordered single-class perturbations around the incumbent) before **Wave 2** (demand-driven cycle-free DFS with canonical choice-signature deduplication), using per-candidate arenas so scratch memory stays `O(V)` regardless of candidate count.
- **Zero-trust verification & Pareto frontier scope**:
  - Every candidate DAG is verified via `verifyDagEGraphEquivalence` (exact topological hashcons lookup against `egraph` and root e-class parity), scheduled via `solveFixedDagSchedule` under the effective hard `(memory_budget, register_budget, max_live_values, makespan_budget)` ceilings, and re-verified fail-closed via `verifyDagScheduleStrictOrdered` before entering the Pareto-non-dominated frontier.
  - `result.points` is the non-dominated Pareto frontier over each candidate DAG's optimal-makespan schedule `{ (D, opt_schedule(D)) }`, sorted ascending by `(makespan, cost, peak_bytes, peak_regs, peak_live_values)`, with `points[0]` strictly matching `best_metrics` and never worse than `g32_baseline_metrics`. When `is_exact = true`, global optimality is certified for `points[0]` (`best_metrics`) across all reachable shared acyclic DAG × `1..2`-stream schedules (it does not sweep slower secondary peak-memory schedules on the same fixed DAG).

## 3. Strictly Honest Exactness & Completeness Contract

`refineHybridHwCoSelect` sets `is_exact = true` and `search_complete = true` **if and only if ALL of the following hold**:

1. `config.max_states_per_candidate == 0` (unbounded fixed-DAG search per candidate),
2. `!hit_limit` (no `max_choice_classes`, `max_candidates`, `max_vertices`, `max_frontier_points`, or per-candidate state truncation),
3. `!skipped_alias_enode` (no reachable `requiresAlias` e-node was excluded from the search space),
4. `!peaks_capped_below_budget` (`cap_to_incumbent_peaks` did not silently tighten effective ceilings below the caller's explicit resource budgets), and
5. `all_candidates_exact` (both the G32 baseline refinement and every enumerated candidate completed exact fixed-DAG scheduling without `f64` precision fallback).

Otherwise both `is_exact` and `search_complete` are unconditionally `false`.

## 4. Verification Summary

- **Independent Brute-Force E-Graph × Schedule Co-Extraction Oracle (`src/tests_g33.zig`)**:
  - **72 diverse multi-choice e-graphs** (1 and 2 streams, 1 and 2 roots including duplicate/unioned roots, cyclic union back-edges, zero-duration and positive-duration e-nodes, duplicate operands, nested branch-only choice classes, asymmetric stream masks, and tight vs relaxed memory/register/live-value budgets).
  - Unbounded runs matched the completely independent brute-force oracle's global optimal `(makespan, cost, peak_bytes, peak_regs, peak_live_values)` **72/72 bit-for-bit**, with `0` invalid schedules, `0` suboptimal `is_exact = true` claims, and `0` regressions vs G32.
  - Bounded configurations (`max_choice_classes = 1`, `max_candidates = 2`, `max_states_per_candidate = 16`) verified `0` invalid schedules, `0` regressions vs G32, and `is_exact = false` / `search_complete = false` on every truncated run.
- **Exhaustive OOM safety (`std.testing.checkAllAllocationFailures`)**:
  - Tested with heap-owned `Language` payloads (`label: []u8`, custom `clone`/`deinit`/`matches`) across multi-point Pareto construction and frontier eviction (`max_frontier_points = 2` on 3 Pareto points) with **0 leaks**.

## 5. Paired Same-CPU ReleaseFast Benchmarks (`CPU 6`, `5` Alternating Trials)

Measured via `bench/run_g33.sh` using fresh processes (`bench/wait4.zig`), alternating `g32`/`g33` trial order, `taskset -c 6`, Zig `0.16.0` `-OReleaseFast`. Workloads are synthetic compiler-style e-graphs in modeled latency/byte units (CPU-only, not measured GPU kernel timings).

| Workload | Nodes (G32 → G33) | G32 Single-DAG mk / peak | G33 Co-Select mk / peak | G33 choices / cands / frontier | G32 time_us med (min–max) | G33 time_us med (min–max) [ratio] | Wait4 wall med: G32 vs G33 | Peak RSS med: G32 vs G33 | Regime / Outcome |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| `fused-vs-split-exact` | `2 → 4` | `9.0` / `3072 B` (`exact=false`) | **`4.0`** / `6144 B` (**`-55.6%` mk**, **`exact=true`**) | `1/1` / `2` / `2` | `27.4` (`25.1–38.5`) | `63.5` (`57.4–70.9`) [`2.32×`] | `0.553` vs `0.583 ms` | `896` vs `1024 KiB` | **Exact win + Pareto frontier**: unlocks `9.0 -> 4.0` overlap while retaining `(9.0, 3072 B)`. |
| `pipeline-4stage-split` | `5 → 13` | `36.0` / `3072 B` | **`16.0`** / `6144 B` (**`-55.6%` mk**) | `4/4` / `16` / `2` | `31.7` (`29.7–32.7`) | `284.0` (`270.3–936.7`) [`8.96×`] | `0.540` vs `0.786 ms` | `896` vs `1024 KiB` | **Strong makespan win**: switches all 4 stages to 2-stream parallel splits (`exact=false`, bounded). |
| `scratch-swap-4stage` | `5 → 13` | `20.0` / `16384 B` | **`18.0`** / **`8192 B`** (**`-10.0%` mk, `-50.0%` peak**) | `4/4` / `16` / `5` | `30.6` (`30.3–30.7`) | `270.8` (`267.2–272.8`) [`8.85×`] | `0.530` vs `0.794 ms` | `896` vs `1024 KiB` | **Simultaneous makespan + peak-scratch win** with 5-point Pareto frontier. |
| `med-3highway-co` (cyclic, 3 roots) | `24 → 30` | `50.0` / `9216 B` (from `84.0`) | **`40.5`** / `9216 B` (**`-19.0%` mk vs G32**) | `6/6` / `24` / `2` | `209.1` (`200.4–224.4`) | `4461.7` (`4058.3–5327.8`) [`21.34×`] | `0.917` vs `5.066 ms` | `1152` vs `1280 KiB` | **Cyclic multi-root win at higher compile cost**: `hit_limit=true, exact=false` (`24 × 256 = 6144` states). |
| `tight-budget-tie` (`4096 B` cap) | `5 → 5` | `36.0` / `3072 B` | `36.0` / `3072 B` (**`0%` gain**, `kept=true`) | `4/4` / `16` / `1` | `32.4` (`30.0–33.9`) | `182.2` (`172.1–199.8`) [`5.62×`] | `0.561` vs `0.684 ms` | `896` vs `1024 KiB` | **Honest overhead / tie**: tight memory ceiling rejects all split alternatives cleanly. |
| `serial-nochoice-64` (`0` choices) | `65 → 65` | `194.0` / `5120 B` | `194.0` / `5120 B` (**`0%` gain**, `kept=true`) | `0/0` / `1` / `1` | `192.5` (`180.5–216.2`) | `225.2` (`220.2–229.9`) [`1.17×`] | `0.756` vs `0.759 ms` | `1280` vs `1280 KiB` | **Honest overhead / tie**: `+32.7 µs` equivalence-verification + reachability cost, `+0 KiB` RSS. |

## 6. Explicitly Unsupported Scope & Trade-offs

- Restricted to `num_streams` in `{1, 2}` non-preemptive lanes; in-place destructive aliasing (`requiresAlias == true`) is skipped safely (disabling `is_exact` if reachable) rather than unsoundly ignored.
- On zero-choice or tightly memory-constrained e-graphs, G33 adds compile-time overhead (`1.17×–5.62×`) for zero schedule gain, and on medium cyclic multi-root e-graphs bounded exploration costs `~21×` single-DAG refinement; therefore G33 remains strictly opt-in alongside G32.

## 7. Reproduction

```sh
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
N=/nav_env/Temp/egraph-g33-reproduce
mkdir -p "$N/cache" "$N/global-cache" "$N/tmp"
export TMPDIR="$N/tmp"
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
wc -l src/proof_verifier.zig
"$ZIG" build test --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" --summary all
"$ZIG" build -Doptimize=ReleaseSafe --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" --summary all
python3 bench/check_g31_manifest.py
sh bench/run_g31.sh
G33_CPU=6 G33_TRIALS=5 G33_GLOBAL_CACHE_DIR="$N/global-cache" sh bench/run_g33.sh 2>&1 | tee "$N/g33-paired.log"
```
