# G31: optional solver-backed scheduling of a fixed DAG

## Qualification and provenance

The default egraph module and static CLI remain **pure Zig, zero external dependencies**. `build.zig` and the empty package dependency list are unchanged; the package now also includes `docs/` and `LICENSE` so the optional consumer's mandatory provenance inputs survive packaging. The new core module is solver-neutral: `egraph.schedule_milp` never imports extremum. The CLI/package version remains v2.4.0; this is a focused experimental opt-in integration, not an automatic dependency.

The actual consumer was independently validated against **published extremum v0.1.1**, immutable commit **`1e1b9931399d812130e1a7466856f3133f9fed8c`**, supplied after the parent's corrective-release audit. Only `git archive` copies of that commit are compiled, never the concurrently edited live solver sources. Qualification is bounded by the model and tests below; it is not a general MILP soundness or optimality certificate. See [the parent verification record](../bench/PARENT_VERIFICATION_G31.md).

| Frozen solver artifact | SHA-256 |
| --- | --- |
| Full Git archive | `ad833614f92c36bf9fdc665ecb659ceae9ed795c737f703c6587ed0c6ef62caf` |
| `src/root.zig` | `723a31812e8109404f6123ca40251a8a8510dd98f148eacc1efeb12d578f3906` |
| `src/model.zig` | `d4922985e47d6bf035e28e57844785eb4755020d1b9292c0e43f1f668c388237` |
| `src/milp.zig` | `ba6f46b95ca6a237290c5156edc32cb2719928b9c16ae83778a52959d67e53aa` |

Published v0.1.0 commit `6fa047f7bb2f32d6e5ee071d77255ca11f1a1b48` is explicitly rejected because of its independently confirmed invalid MILP cover-cut regression. No actual consumer execution or solver result from that commit is used. Its old API-inspection archive and the old blocked-gate log are not qualification evidence.

## Supported model and exact integer formulation

Input is a **fixed, already selected DAG** of 1–16 tasks, not eclass/enode choice optimization. Tasks have positive integer durations and lane masks exactly 1, 2, or 3. Both lanes are available at time zero; tasks are non-preemptive. Dependency completion-to-start delay is zero. Starts are integer times. There are no release times, transfer costs, calendars, or shared-resource contention beyond one task per lane.

The horizon is at most 64. By default it is the sum of durations: every valid DAG with nonempty lane masks admits a serial topological schedule within that horizon, so this default does not remove a better schedule. An explicit smaller horizon represents a deadline and may yield an infeasible bounded model. An empty task start domain is encoded as an empty exactly-one row, not silently dropped. Cycles, duplicate/invalid edges, invalid masks/durations, unsupported lane counts, and size/horizon overflow are rejected.

All output/scratch bytes and registers must be zero. Any requested memory/register/live-value budget, output-liveness requirement, in-place aliasing, shared lane resource, or preemption is **rejected**, not ignored. This is not the memory-aware G30 extractor and must not be advertised as unrestricted hardware Pareto extraction.

For each legal task/lane/start choice, binary `x[i,l,t]` selects its entire execution interval `[t,t+d[i])`. Integer `C` is the makespan, with objective `min C`:

1. Every task starts exactly once: `sum(l,t) x[i,l,t] = 1`.
2. For each dependency `i -> j`, `sum(l,t) t*x[j,l,t] - sum(l,t) t*x[i,l,t] >= d[i]`.
3. For every lane and integer tick, `sum(i,t: t <= tick < t+d[i]) x[i,l,t] <= 1`.
4. For every task, `C - sum(l,t) (t+d[i])*x[i,l,t] >= 0`.
5. All variables have explicit finite bounds; there are at most 2049 variables. No big-M constraint is used.

Integer starts/durations make tick occupancy equivalent to legal continuous half-open interval non-overlap. Coefficients and bounds are stored as integers. The optional adapter converts these small integers exactly to f64.

## Core contracts and ownership

- `schedule_milp.encode(allocator, Problem, Config)` returns an owned `Export`, including copied source tasks/dependencies, choices, and row terms. Call `deinit()`.
- `Export.exportTo(sink)` is generic. The sink implements `addVariable(Variable)!usize` and `addRow([]const Term, lower, upper)!void`. IDs must match the export order; the sink must be empty. On failure discard the partially built sink.
- `Export.solveWith(allocator, callback)` accepts a generic `solve(allocator, *const Export)!Reply` callback. `Reply` transfers ownership of its value vector; `solveWith` releases it on all paths.
- `Export.accept` accepts only `numerical_optimal`. It checks finite/bounded values within `1e-7` of an integer, rounds those values, then exactly replays the integer rows and independently validates the decoded physical schedule and makespan. This is exact validation of the decoded schedule, not strict exact integrality of every raw numerical reply.
- `validateWitness` does not use MILP rows or solver feasibility. It checks exactly one operation per task, affinity, horizon, every dependency, all same-lane interval pairs, and exact recomputed makespan.
- Infeasible, unbounded, node/time limit, unknown, values outside the near-integer tolerance, nonfinite, malformed, overlapping, dependency-violating, and objective-inconsistent replies fail closed. Numerical infeasible status is not a mathematical infeasibility certificate.
- Every accepted schedule retains `is_exact=false` and `search_complete=false`. A numerical MILP optimum plus a valid primal schedule is **not** a complete MILP optimality proof. `numerical_optimal` echoes an accepted solver status only.

## Actual consumer validation

`src/tests_g31.zig` contains six native contracts/OOM tests: owned snapshots, generic sink/callback contracts, allocation-failure cleanup, honest flags, unsupported resources, cyclic/invalid graphs, independent witness tampering, bad numerical/status replies, and exhaustive two-task duration/affinity/dependency/horizon domains against independent scheduling inequalities. Native synthetic replies test contracts only; they are not used as solver benchmark output.

`bench/g31_extremum.zig` uses actual `extremum.Model`, exports the original integer model, calls `solveMilp`, and independently validates the returned values and schedule. **2/2 optional tests pass in Debug and ReleaseSafe**, covering all three returned-makespan/oracle/current-candidate comparisons plus actual infeasible/node-limited solves. Tampering of a real returned vector with NaN, fractional selections, overlapping starts, dependency violations, and wrong objective is rejected. Independently tampered decoded operations are also rejected. The deadline-2 infeasible case agrees with the exhaustive oracle; the `max_nodes=1` test actually returns `node_limit` with one evaluated node and is rejected rather than accepted as an incumbent.

The current-candidate comparator constructs the fixed DAG and adds a zero-duration completion root over all tasks, equivalent to the MILP makespan bound. It invokes current `extractHybridHwPareto` and independently verifies all returned candidate witnesses. This benchmarking adapter is limited to at most four tasks with topological task IDs; the core export accepts arbitrary acyclic dependency index order within its 16-task cap.

`bench/g31_oracle.zig` independently enumerates tiny integer starts/lane choices, with only an admissible partial-finish lower-bound prune. The FIFO trap has A=(lane0,2), B=(lane0,1), C=(lane1,3), with B -> C: FIFO makespan is **6**, exhaustive optimum is **4**. The three-flexible case has three independent duration-2 tasks allowed on either lane. The fork has A=(lane0,1), B=(either,2), C=(lane1,1), with A -> B and A -> C.

## Three actual ReleaseFast paired trials

All nine solver calls below use the same published v0.1.1 archive. Pair order alternates: actual solver first in trials 1/3, current candidate first in trial 2. Model settings are `threads=1`, `max_nodes=10000`, `cuts=true`, `strong_candidates=0`, `pump_iterations=0`, with other published defaults. Every actual returned makespan equals its independent exhaustive oracle and current candidate. All nine results have `witness_validated=true`, `is_exact=false`, `search_complete=false`.

| Fixed task DAG | Actual / oracle / current / FIFO makespan | Variables / rows | Relaxations / cuts | Export encoding | Actual model-build + solve + audit | Current graph-build + extraction + audit |
| --- | --- | --- | --- | --- | --- | --- |
| FIFO trap, horizon 6 | **4 / 4 / 4 / 6** | 16 / 19 | 1 / 13 | 2.5–46.3 µs | **1.764–1.959 ms** | **13.1–55.3 µs** |
| Three flexible, horizon 6 | **4 / 4 / 4 / 4** | 31 / 18 | 61 / 15 | 2.8–4.5 µs | **82.046–83.390 ms** | **17.9–39.1 µs** |
| Fork affinity, horizon 4 | **3 / 3 / 3 / 3** | 15 / 16 | 1 / 15 | 4.4–6.0 µs | **1.314–1.333 ms** | **13.6–40.0 µs** |

The first export timing includes cold allocator startup and is retained. Oracle checking takes 0.5–2.3 µs on these small fixtures. Timings are measured host wall-clock intervals, not GPU timings or process Peak RSS. The MILP consumer is **much slower than the existing candidate extractor on these tiny cases**, and does not improve its answer; the demonstrated improvement over FIFO is schedule quality, not a speedup claim against egraph. This is the first real optional solver integration, not a production-scale performance result.

Evidence: `/nav_env/Temp/egraph-g31-final/actual-paired.log`; independently verified archived source/provenance and executable: `/nav_env/Temp/egraph-g31.Hcd3y2/`. Earlier approved-pin trials in `/tmp/egraph-g31-actual-initial.log` predate the final alternating timing harness; they are not mixed into this table.

## Default validation and limitations

After cache cleanup, the full default suites were rebuilt with cache/temp directories under `/nav_env`: **219/219 Debug and ReleaseSafe pass**, preserving all 213 baseline tests plus six G31 tests. Debug run: 33s / 152 MiB; ReleaseSafe run: 5s / 144 MiB. Clean ReleaseSafe LLVM compilation still takes about 8 minutes / 9 GiB. Static zero-libc CLI build, 20/20 existing DSL scripts, positive/negative error JSON, and default ReleaseFast microbenchmarks pass. The verifier stays unchanged at 248 lines; existing consumer signatures and the default dependency boundary are unchanged.

Strict primal/scaling and other unsupported numerical solver cases propagate as errors, not fabricated optima. There is no complete exact MILP proof trace, memory/register/liveness scheduling, enode-choice optimization, arbitrary-duration support, industrial-scale solver guarantee, or evidence beyond the bounded reviewed fixtures.

Independent review also tested **44 separately enumerated DAGs**, including 22 backward-index edges: 5,800 complete legal-choice assignments, 535 physical schedules and 33,075 makespan-variable assignments. All exported integer rows matched the independent physical model. **Five independent tests pass in Debug, ReleaseSafe and ReleaseFast**, making **90 actual pinned solver calls per mode** (88 feasible/infeasible cases plus actual node-limit/tampering controls). The parent separately recomputed all 44 optima and enumeration counts. These checks do not promote `is_exact` or `search_complete`.

## Reproduction with cache/temp storage outside the root filesystem

```sh
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
N=/nav_env/Temp/egraph-g31-reproduce
mkdir -p "$N/cache" "$N/global-cache" "$N/tmp"
export TMPDIR="$N/tmp"
"$ZIG" test --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" src/tests_g31.zig
"$ZIG" test --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" \
  --test-filter 'G31 oracle' --dep egraph -Mroot=bench/g31_oracle.zig -Megraph=src/root.zig
"$ZIG" build test --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" --summary all
"$ZIG" build -Doptimize=ReleaseSafe --cache-dir "$N/cache" --global-cache-dir "$N/global-cache" --summary all
G31_TEMP_ROOT=/nav_env/Temp G31_GLOBAL_CACHE_DIR="$N/global-cache" \
  sh bench/run_g31.sh 2>&1 | tee "$N/actual-paired.log"
```

The script validates the exact approved commit/version, full archive plus root/model/MILP hashes, **mandatory frozen consumer source hashes**, and Zig 0.16.0. `source_sha256` must be a JSON object with exactly these seven keys: `src/schedule_milp.zig`, `src/tests_g31.zig`, `src/root.zig`, `bench/g31_oracle.zig`, `bench/g31_extremum.zig`, `bench/run_g31.sh`, and `docs/g31-scheduling-milp.md`. Each value must be a lowercase 64-digit hexadecimal SHA-256 matching the file. Missing/empty maps, missing keys (including the actual consumer), extra keys, absolute/traversal paths, malformed hashes, unavailable files, and content mismatches fail before any Zig/solver execution. The script creates a fresh read-only git-archived solver copy and generated provenance module. Local/global caches and compiler temporary files are redirected off the root filesystem when `/nav_env/Temp` is available. No C ABI, unconditional solver import, package dependency, sibling edit, GPU command, or worker commit/push is introduced.

Release-gate hardening is checked with real shell invocations on isolated manifest copies and a compiler sentinel: every negative case must exit nonzero without reaching the compiler. A normal pinned-consumer replay verifies the complete seven-source map and actual tests/solver calls. Its replay log is separate from the original paired quality/timing evidence above; this hardening does not change the solver pin, formulation, default dependency boundary, or benchmark results.
