# G32: Bounded Native Asynchronous Cross-Separator Refinement

G32 adds an opt-in, pure-Zig, zero-dependency refinement pass over an **already-selected fixed DAG** (`refineDagHardwareSchedule` in `src/extract_schedule.zig` and `refineHybridHwSchedule` in `src/extract_hybrid.zig`). It reuses `HardwareScheduleExtractor`'s native event-driven Birkhoff frontier search (`runJobShared`) to eliminate artificial fork/join barriers introduced by Hybrid `k <= 3` separator staging while enforcing hard memory, register, and live-value ceilings.

The default `egraph` library and static CLI retain zero external dependencies, pure Zig (`0.16.0`), no C ABI/headers, and the untouched 248-line `src/proof_verifier.zig`. Native execution remains the default; `G31` (`egraph.schedule_milp`) remains strictly optional.

## Design & Reuse Boundary

- **Shared engine reuse (`src/extract_schedule.zig`)**:
  - `HardwareScheduleExtractor.runJobShared` runs a single fixed-DAG topology job (one candidate per selected DAG node, zero e-node structural branching), avoiding duplicate scheduler implementations and never re-inserting DAG nodes into an `EGraph` (preserving distinct task identities).
  - Replaced the fixed `[16]`/`[32]` arrays in `Engine.FinishedUndo` with arena-backed LIFO undo stacks (`undo_freed_stack`, `undo_unblocked_stack`) so graphs with `> 16` fan-in or `> 32` fan-out backtrack losslessly without truncation.
  - Added fixed-DAG critical-path & memory-relief warm-start passes (`runGreedyFixedPass`) before bounded DFS frontier search, pruned against `base_ver.metrics.makespan`.
  - Fixed zero-duration same-timestamp handling in `verifyHardwareSchedule` so zero-duration ops at timestamp `t` always start and complete before positive-duration starts at `t`, and non-topological zero-duration chains validate cleanly.
- **Fail-closed strict verifier (`verifyDagScheduleStrict` & `verifyDagScheduleStrictOrdered`)**:
  - Runs Kahn's topological sort (rejecting all cycles including zero-duration cycles), checks node/root bounds, stream affinity masks, strict duration consistency (`finish == start` iff `duration == 0.0`; for `duration > 0.0`, strictly requires `finish > start` and `start + duration > start`, bounding slack strictly relative to `duration` and bounded IEEE-754 `f64` ULP rounding without scaling slack with absolute time-origin offsets, and failing closed when extreme time-origin offsets lose `f64` representability), pairwise precedence, per-stream non-overlap, and `O(N log N)` sorted-event causal resource replay (three strict phases per timestamp: `positive finishes -> zero-duration ops -> positive starts`; live output bytes/registers/values plus active scratch bytes/registers; outputs are released only when all distinct consumers complete, while roots stay pinned).
  - `HwDagRefineResult.order` and `HybridHwParetoPoint.schedule` carry the explicit canonical causal execution order (`verifyDagScheduleStrictOrdered`) so multi-op instantaneous resource trade-offs replay identically to the search witness; direct unordered `verifyDagScheduleStrict` calls additionally order small same-timestamp zero-duration clusters causally by net resource relief.
  - Computes a deterministic unscheduled topological **structural/dataflow Wyhash digest** (`semantic_digest`) and replays live-slot digest propagation through the schedule; any mismatch in node identity, operand wiring, or root residency returns `error.SemanticEquivalenceMismatch` (this checks structural/dataflow equivalence, not execution of arbitrary user-language numerical semantics or a cryptographic proof).
- **Hybrid integration (`refineHybridHwSchedule` in `src/extract_hybrid.zig`)**:
  - Accepts a single caller-selected `HybridHwParetoPoint(Language)`, strictly verifies the baseline schedule fail-closed (never trusting `extractHybridHwPareto`'s non-OOM metric fallback), refines across separator cuts, clones the selected `DagExpr(Language)` preserving exact node/root ordering, emits `point.schedule` in the verified canonical causal launch order, and verifies the accepted output fail-closed via `verifyDagScheduleStrictOrdered`.
  - By default (`cap_to_incumbent_peaks = true`), effective resource budgets tighten to `min(config_budget, baseline_peak)` across bytes, registers, and live values so refinement never trades increased resource peaks for lower makespan unless explicitly opted out.
  - Guarantees non-worsening: `refined_metrics.makespan <= baseline_metrics.makespan` with explicit `improved` and `kept_incumbent` indicators and zero silent fallback on invalid/over-budget inputs.

## Truthful Completeness & Optimality Flags

- Default bounded configuration (`max_states = 512`) is explicitly a **bounded heuristic**: `is_exact = false` and `search_complete = false` even if search happens to stop before `max_states`.
- Only `max_states == 0` with `!hit_limit` sets `fixed_dag_exact = true` (and `is_exact = true` / `search_complete = true` on `refineDagHardwareSchedule`, whose scope is strictly the given fixed DAG).
- On `refineHybridHwSchedule`, `is_exact` and `search_complete` are **always `false`** (even if the caller's source `HybridHwParetoResult` had `is_exact = true`, because refining a single already-selected point cannot certify global e-graph optimality across unvisited equivalent e-graph choices or relaxed budgets). `fixed_dag_exact` separately reports exhaustive search completion over that fixed selected DAG; `HybridHwRefineConfig.source_is_exact` is retained solely as an ignored source-compatibility field.
- Every returned result reports `witness_validated = true`; invalid, cyclic, tampered, duration-collapsed, unsupported-alias, or over-budget inputs fail closed with typed errors.

## Explicitly Unsupported Scope

- No joint e-node re-selection or global 3D Pareto completeness over the full e-graph.
- No exact cross-separator asynchronous boundary-state DP.
- `num_streams` is restricted to `1` or `2` non-preemptive lanes in the refinement API.
- In-place destructive aliasing (`requiresAlias == true`) is rejected fail-closed (`error.UnsupportedAlias`); no spilling, recomputation, preemption, release times, transfer delays, or implicit shared-engine contention.
- Not a replacement for `extractHardwareScheduleOptimal` (full e-graph choice + aliasing + up to 8 streams) or optional `G31` MILP (`schedule_milp`).

## Paired Same-CPU ReleaseFast Measurements (`CPU 6`, `5` Alternating Trials, `max_states = 512`)

Measured via `bench/run_g32.sh` (`wait4` fresh-process wall-clock + Peak RSS, alternating order across 5 trials on CPU 6, Zig 0.16.0 `-OReleaseFast`). The baseline binary compiles immutable `git archive a8cb7bb97e3a3e5fdf0abfda57ecacbdefdc6eee`; the optional MILP binary compiles immutable pinned `extremum v0.1.1` (`1e1b9931399d812130e1a7466856f3133f9fed8c`, archive SHA-256 `ad833614f92c36bf9fdc665ecb659ceae9ed795c737f703c6587ed0c6ef62caf`).

Note: these benchmarks are synthetic compiler-style DAGs in modeled latency/byte units, **not** GPU hardware execution timings and **not** frozen external downstream compiler exports.

| Workload | Nodes | Baseline `a8cb7bb9` mk / peak | G32 Refine mk / peak | Baseline total_us med (min–max) | G32 total_us med (min–max) [refine_us med] | Wait4 wall med: base vs G32 | Peak RSS med (min–max): base vs G32 | Regime / Trade-off |
| --- | ---: | --- | --- | ---: | ---: | --- | --- | --- |
| `small-4` (single-region exact Hybrid) | 4 | `10.0` / `0 B` | `10.0` / `0 B` (`kept=true`) | `70.2` (`59.3–78.8`) | `128.8` (`105.3–139.6`) [`38.0`] | `0.544` vs `0.596 ms` | `896` (`896–896`) vs `1152` (`1152–1152`) KiB | **Slower / neutral**: single-region input is already optimal; refinement adds `+38.0 µs` (`1.83×` timed work) for zero gain. |
| `small-crosscut-4` (fixed barrier input `[A,B]\|[C,D]`) | 4 | `12.0` / `0 B` | **`10.0`** / `0 B` (`-16.7%`) | `8.9` (`8.6–9.1`) (verify only) | `66.7` (`63.6–78.4`) [`66.7`] | `0.415` vs `0.485 ms` | `640` (`640–640`) vs `896` (`896–896`) KiB | **Quality win** (`12 -> 10`); fixed-DAG refine takes `66.7 µs` vs baseline verify `8.9 µs`. |
| `serial-64` (0-slack serial chain) | 65 | `194.0` / `5120 B` | `194.0` / `5120 B` (`kept=true`) | `198.5` (`195.1–227.1`) | `342.1` (`337.8–387.5`) [`131.3`] | `0.673` vs `0.824 ms` | `1152` (`1152–1152`) vs `1408` (`1408–1536`) KiB | **Slower / neutral**: zero slack; refinement keeps incumbent cleanly at `+131.3 µs` (`1.72×` timed work, `+256 KiB` RSS). |
| `med-k3` (`k = 3` cyclic pocket, 3 roots) | 30 | `71.0` / `32768 B` | **`70.0`** / `32768 B` (`-1.4%`) | `163.0` (`151.2–187.6`) | `539.1` (`509.6–850.1`) [`349.4`] | `0.623` vs `1.002 ms` | `1024` (`1024–1024`) vs `1408` (`1408–1408`) KiB | **Modest gain at higher relative compile cost**: `hit_limit=true` at 512 states (`3.31×` timed work, `+384 KiB` RSS). |
| `med-64L` (64L + 1×6×4 cyclic, 3 roots) | 224 | `660.0` / `47104 B` | **`658.5`** / **`45056 B`** (`-0.23%` mk, `-4.3%` peak) | `1161.9` (`1132.0–1198.1`) | `1773.0` (`1745.9–1829.8`) [`623.9`] | `1.759` vs `2.358 ms` | `1780` (`1660–1780`) vs `2048` (`2048–2052`) KiB | **Small quality + peak improvement** at `+623.9 µs` (`1.53×` timed work, `+268 KiB` RSS); `hit_limit=true`. |
| `large-256L` (256L + 4×6×4 cyclic, 3 roots) | 866 | `2643.0` / `47104 B` | **`2605.5`** / **`45056 B`** (`-1.42%` mk, `-4.3%` peak) | `9957.1` (`9875.8–10118.0`) | `11383.0` (`11289.6–11765.4`) [`1464.6`] | `11.588` vs `12.181 ms` | `3072` (`3072–3072`) vs `3204` (`3200–3216`) KiB | **Cross-cut overlap + peak reduction** at `+1.46 ms` (`+14.3%` timed work, `+5.1%` wall, `+132 KiB` RSS); `hit_limit=true`. |

### Optional G31 MILP Comparison (Eligible 4-Task Zero-Footprint DAGs Only)

`G31` (`schedule_milp`) rejects nonzero memory/register footprints and tasks `> 16`, so `serial-64`, `med-k3`, `med-64L`, and `large-256L` are outside its supported contract. On `small-4` and `small-crosscut-4` (`4` tasks, `41` vars, `36` rows, `3` B&B nodes, `28` cuts):

| Workload | G31 MILP (`extremum v0.1.1`) mk | G31 total_us med (min–max) | G31 wait4 wall med | G31 Peak RSS med (min–max) | G31 vs G32 refine timed work |
| --- | ---: | ---: | ---: | ---: | ---: |
| `small-4` | `10` (`exact=false`) | `22162.3` (`22049.7–22302.6`) | `22.676 ms` | `1520` (`1520–1520`) KiB | **`172×` slower** than G32 extract+refine (`583×` vs refine alone) |
| `small-crosscut-4` | `10` (`exact=false`) | `21963.8` (`21838.3–22165.6`) | `22.409 ms` | `1520` (`1516–1520`) KiB | **`329×` slower** than G32 fixed-DAG refine (`66.7 µs`) |

All G32 bounded runs (`max_states = 512`) and all G31 MILP runs reported `is_exact = false` and `search_complete = false`. On single-region exact or zero-slack serial DAGs, opt-in refinement adds compile time without improving makespan, confirming it should remain opt-in rather than replacing the default Hybrid output automatically.

## Reproduction

```sh
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
N=/nav_env/Temp/egraph-g32-reproduce
mkdir -p "$N/cache" "$N/global-cache" "$N/tmp"
export TMPDIR="$N/tmp"
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
wc -l src/proof_verifier.zig
"$ZIG" build test --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" --summary all
"$ZIG" build -Doptimize=ReleaseSafe --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" --summary all
G32_CPU=6 G32_TRIALS=5 G32_MAX_STATES=512 G32_GLOBAL_CACHE_DIR="$N/global-cache" \
  sh bench/run_g32.sh 2>&1 | tee "$N/paired.log"
```
