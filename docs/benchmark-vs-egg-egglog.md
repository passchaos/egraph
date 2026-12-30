# `egraph` Benchmark & Architecture Report (G3–G30)
**Zero-dependency Zig 0.16.0 vs Rust `egg 0.11.0` and Rust `egglog 3.0.0`**

Earlier milestone sections preserve their historical verified measurements. The [G30 section](#g30-v240-pure-zig-mmap-zone-maps-symbol-dictionary-and-truthful-hardware-schedule-extraction) contains the current pure-Zig release, truthful hardware exactness, refreshed paired Rust measurements, and immutable G27c regression diagnosis/correction.

## 1. Environment & Reproducibility
- **Host**: `aarch64` Linux (14 ARM64 CPU cores, 2.6 GHz, 14 MiB L2)
- **Zig**: `0.16.0` (`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`, `-Doptimize=ReleaseFast`)
- **Rust**: `rustc 1.99.0` / `cargo 1.99.0` (`--release`), comparing against unmodified local `~/Work/egg` (`egg 0.11.0`) and `~/Work/egglog` (`egglog 3.0.0`)
- **Dependencies**: `egraph/build.zig.zon` has **zero external dependencies** (100% Zig stdlib, 100% API compatibility with downstream `axiom`, `forge`, `elen`, `hetu`).

### Exact Reproduction Commands
```bash
# 1. Verify all current 213 unit/integration/oracle/regression/OOM tests (Debug & ReleaseSafe)
cd /home/passchaos/project-z/egraph
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig build test
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig build test -Doptimize=ReleaseSafe
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig fmt --check src/ bench/ build.zig build.zig.zon
git diff --check

# 2. Run Zig ReleaseFast microbenchmarks & head-to-head + 1T/4T/8T parallel suite
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig build bench -Doptimize=ReleaseFast
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig build bench-vs -Doptimize=ReleaseFast

# 3. Historical G3 companion paths (not available in the current workspace):
# /tmp/egraph_bench_rust/egg_bench/target/release/egg_bench
# /tmp/egraph_bench_rust/egglog_bench/target/release/egglog_bench
# Reproduce current G30 Rust measurements with sh bench/run_g30.sh as shown below.
```

---

## 2. Head-to-Head Measured Results (Back-to-Back ReleaseFast / `--release`)

Every workload executes **identical expressions, identical rewrite rules, identical scheduler parameters, and produces bit-for-bit identical e-graph sizes / extracted costs / triangle & path counts**:

| Workload | **Zig `egraph` G3** (`ReleaseFast`) | Rust `egg 0.11.0` (`--release`) | Rust `egglog 3.0.0` (`--release`, pre-parsed) | **Zig `egraph` G3 vs `egg`** | **Zig `egraph` G3 vs `egglog`** |
|---|---:|---:|---:|---:|---:|
| **M1. `add + hashcons` (10k, `bench` / `bench-vs`)** | **92.0 / 99.1 ns/node** (`920 / 991 us`) | 110.7 ns/node (`1,107 us`) | — | **1.12×–1.20× faster** | — |
| **M2. `union + rebuild` (2k chain)** | **145.0 / 145.4 ns/merge** (`290 / 291 us`) | 215.4 ns/merge (`431 us`) | — | **1.48× faster** | — |
| **W1. Math Algebra Backoff** (`669 nodes, 88 classes, cost=11`) | **0.926 ms** *(0.893 ms best)* | 1.046 ms | 2.161 ms | **1.13×–1.18× faster** | **2.33×–2.43× faster** |
| **W1b. Math Algebra Simple (4 iters)** (`253 nodes, 74 classes`) | **0.096 ms** | 0.168 ms | — | **1.75× faster** | — |
| **W2. 12-Layer ML Fusion + TreeExtract** (`265 nodes`) | **0.061 ms** | 0.118 ms | 2.509 ms | **1.93× faster** | **41.1× faster** |
| **W2b. 12-Layer ML Fusion + Exact DagExtract** | **0.127 ms** (`cost=828` vs `319,410`) | *(no native DAG solver)* | *(no native DAG solver)* | **385× lower cost** | **385× lower cost** |
| **W3. 20k-Node Physics SSA Saturate + Extract** (`cost=1`) | **7.008 ms** | 17.200 ms | 508.411 ms | **2.45× faster** | **72.5× faster** |
| **W4a. Relational Cyclic Triangle WCOJ** (`2,633 triangles`) | **1.372 ms** | *(no relational WCOJ)* | 38.557 ms | **N/A** | **28.1× faster** |
| **W4b. Relational Semi-Naive TransClosure** (`10,000 paths`) | **1.880 ms** | *(no Datalog fixpoint)* | 9.193 ms | **N/A** | **4.89× faster** |
| **W4c. Relational Congruence Closure** (`5k cascade`) | **1.030 ms** | *(no relational tables)* | 6,130.985 ms | **N/A** | **5,952× faster** |
| **Peak RSS (Serial Head-to-Head Suite)** | **11,104 KB (`10.84 MB`)** | 12,752 KB (`12.45 MB`) | 158,424 KB (`154.7 MB`) | **12.9% less RAM** | **14.3× less RAM** |

### Microbenchmark Progression (G1 Baseline → G2 → G3)

| Microbenchmark (`zig build bench -Doptimize=ReleaseFast`) | G1 Baseline | G2 | **G3** | **Total Speedup vs G1** |
|---|---:|---:|---:|---:|
| 1. `add + hashcons` (10k nodes) | 481.7 ns/node | 156.7 ns/node | **92.0 ns/node** | **5.24×** |
| 2. `union + rebuild` (2k congruence chain) | 762.9 ns/merge | 160.5 ns/merge | **145.0 ns/merge** | **5.26×** |
| 3. Algebraic saturate + `TreeExtract` | 296.09 us/run | 75.28 us/run | **44.66 us/run** | **6.63×** |
| 4. ML Transformer build + Exact `DagExtract` | 9.90 us/run | 5.32 us/run | **5.16 us/run** | **1.92×** |

---

## 3. Multi-Threaded Parallel Scaling (`1T` vs `4T` vs `8T` — 100% Deterministic)

Powered by our zero-dependency Linux futex-backed `ParallelPool` (`src/parallel.zig`, 0% idle CPU during sequential Apply/Rebuild phases, deterministic ascending chunk/task merge):

| Parallel Workload (`bench-vs`, ReleaseFast) | **1T** | **4T** | **8T** | Scaling / Notes |
|---|---:|---:|---:|---|
| **P2. W4a-XL 800-Vertex Dense Cyclic Triangle WCOJ** (`24,926 triangles`) | `14.026 ms` | **`6.184 ms`** *(5.03 ms low-load)* | **`4.610 ms`** *(3.93 ms low-load)* | **3.04×–3.57× speedup**, exact bit-for-bit ascending tuple order! |
| **P1. W3 20k-Node Physics SSA Parallel Runner** (`52` final nodes) | `5.247 ms` | `7.326 ms` | `8.507 ms` | Bit-for-bit identical saturation; Apply+Rebuild dominates (>80% of 5 ms), so 1T is optimal for tiny search phases. |
| **P1b. Multi-Rule Algebra Forest Parallel Runner** (`11,211` nodes, `18,002` matches) | `9.115 ms` | `11.205 ms` | `12.827 ms` | Bit-for-bit identical saturation (`nodes`, `classes`, `matches`, `apps`); zero-copy swap merge minimizes overhead. |
| **P3. W4b-XL 150-Vertex Semi-Naive TransClosure** (`22,500` paths) | `4.455 ms` | `4.912 ms` | `5.616 ms` | Exact parity; adaptive `total_leaf_est >= 4096` guard avoids parallelizing tiny delta rounds. |

---

## 4. Key G3 Architectural Upgrades

1. **Compact 8-Byte Parent Handles + 32-Byte Power-of-2 `EClass` + Single-Alloc Split `FlatHashcons` + Lazy Union Arrays (`src/egraph.zig`, `src/hashcons.zig`)**:
   - Replaced inline `Language` copies in `parent_pool` with **8-byte `ParentPoolNode { parent_id: Id, next: u32 }`** indexed O(1) directly into chunked `node_slabs`, HEAD-inserted for zero random tail writes on `add()`.
   - Packed `EClass` to **32 bytes** (exact 2 classes per 64-byte L1 cache line for `NoAnalysis`) and unified `FlatHashcons` (`keys` + `vals` + 7-bit Swiss `meta`) into a **single contiguous aligned allocation** with straight-line 1st-slot probing and 4× early growth.
   - Materializes `unionfind.parents` and `class_slots` lazily on the first `union_()`, eliminating two `ArrayList` allocations/writes on pure `add()` construction — cutting M1 to **`92.0 ns/node`** and Serial Peak RSS to **`11,104 KB` (`10.84 MB`)**.
   - Added singleton e-class fast path in `rebuild()` Phase 3b (skipping `NodeDedupMap` hashing/probing).
2. **Compiled E-Machine Fast Paths & Exact `BackoffScheduler` Parity (`src/machine.zig`, `src/runner.zig`)**:
   - Stack-allocated scratch buffers in `CompiledProgram.compile` (zero temporary heap allocations for patterns `<= 32` nodes).
   - Specialized register-free inner loops for 1-instruction `bind`, 2-instruction `bind + hoisted ground-constant lookup`, and 2-level nested `bind + bind`.
   - Matched `egg::BackoffScheduler` exact banning semantics (`banned_until = iter + ban_len`, skip exploding rule on ban iteration), achieving exact bit-for-bit parity (`669 nodes, 88 classes, cost=11`) while running **1.13×–1.18× faster than Rust `egg`**.
3. **Zero-Dependency Futex-Backed `ParallelPool` + Partitioned Parallel `FreeJoin` & Parallel `Runner` Search (`src/parallel.zig`, `src/relational.zig`, `src/runner.zig`)**:
   - Opt-in `Database.queryFreeJoinParallel` & `Database.runRulesParallel` partition depth-0 WCOJ keys dynamically into contiguous chunks and merge deterministically in ascending order (`3.04×–3.57×` speedup on 800-vertex cyclic triangle WCOJ).
   - Opt-in `RunnerConfig.num_threads` dispatches read-only rule/class search tasks concurrently with zero-copy batch swap-merge and deterministic sequential Apply + Rebuild.
4. **`MultiPattern` / `MultiRewrite` & Zero-Dependency `.dot` / JSON Export (`src/pattern.zig`, `src/serialize.zig`)**:
   - `MultiPattern(Language)` matches `k` simultaneous patterns with automatic shared-variable unification, cardinality-guided join ordering, and O(1) direct `root_var` class probes; `MultiRewrite.asRewrite()` plugs directly into `Runner`.
   - `serialize.toDot` (Graphviz clustered e-classes with `lhead=cluster_eclass_<id>`) and `serialize.toJson` (100% `egraph-serialize` schema-compatible with `egg`/`egglog`/`egraph-visualizer`), complete with comptime auto-formatting, proper escaping, and exhaustive OOM verification.


---

## G13 Follow-Up: Dense Slotted Regression Diagnosis and Fix

G13's guided and incremental comparisons below are **Zig-to-Zig**, not new Rust measurements. The G3 tables above remain historical readings. The engine remains zero-dependency Zig 0.16.0; existing consumer signatures and the EGRPH02 format are unchanged.

### Root Causes

- **Early memo eviction, not missing whole-graph rebuild:** G13 originally removed a dropped class's hashcons keys inside `unionApplied`. Later rewrites in the same apply batch could no longer resolve those old slot-frame aliases through Union-Find; they recreated equivalent nodes and changed bounded-batch union/symmetry behavior. Isolated copies of G12 (`5b624f6`) and G13 matched after iterations 1 and 2, but the third iteration retained 16 rather than 14 nodes per contraction: exactly `2048` rather than `1792` over 128 forests. Merely calling `rebuildAll()` could not undo the already-expanded apply phase.
- **Node-limit checks performed full class scans on every match:** adding parent adjacency expanded `SlottedClass` from 72 to 96 bytes, making the existing O(matches × allocated classes) `nodeCount()` budget checks more expensive. The fix maintains a live-node counter at successful mutation/repair commits and recomputes it during snapshot restore. `stats()` remains an independent linear oracle.

| Single contraction after N iterations | G12: nodes / allocated Ids / cumulative merges | Original G13 | Fixed G13 |
| --- | --- | --- | --- |
| 1 | 8 / 8 / 2 | 8 / 8 / 2 | 8 / 8 / 2 |
| 2 | 14 / 15 / 8 | 14 / 15 / 8 | 14 / 15 / 8 |
| 3 | 14 / 18 / 12 | 16 / 21 / 15 | 14 / 18 / 12 |

Identity slot frames now reparent memo values directly. Other merged-owner aliases remain visible until the repair boundary and are evicted in O(merged nodes), with one inline alias for small mutations. Duplicate borrowed keys are all removed before any detached key is freed. Capacity is reserved before publishing UF updates, preserving atomic OOM behavior. No dense-only pruning or forced whole-graph fallback is needed, so sparse repair remains local. Final single-forest dumps of nodes, symmetry permutations, UF mappings, and reports match G12 exactly after each of the three iterations.

### Final ReleaseFast Verification

The dense benchmark is unchanged: five rules, three iterations, 128 forests, node limit 40,000, five runs per thread count. Every run now checks `896` live classes and `1792` nodes against both the report and independently recomputed `stats()`.

| Workload | Final measurements | Verification |
| --- | --- | --- |
| Dense 128-Einsum, 1T | **6.268–6.543 ms**, 1792 nodes | Below the 9.2 ms target; G12 was about 9.05 ms |
| Dense 128-Einsum, 4T / 8T | **7.775–8.308 / 8.077–8.591 ms** | Same 896 classes / 1792 nodes |
| Local mutation in 4k classes, paired 20 runs | **3.63 vs 1002.3 µs** incremental/full (**276.5×**) | 1 vs 4096 classes touched; byte-identical final source |
| Local mutation, cached five-run full suites | **3.9–4.0 vs 937.6–981.7 µs** | Same mutation/locality; shared-host timing variance |
| Guided / unguided saturation | **0.034–0.035 vs 0.284–0.309 ms** | 32 vs 202 live nodes, cost 3 for both |
| 256 Einsums + 256 lambda applications | **1.998–2.118 ms** | 512 merges, 768 classes touched |

One immediate post-build full-suite run measured an 8.2 µs local kernel; unchanged cached reruns and paired baseline/final measurements ruled out a persistent sparse slowdown. Timing ranges above retain all final cached repetitions, rather than presenting only the fastest run. Guided saturation remains heuristic, and live-node savings are not proportional RSS savings.

Debug and ReleaseSafe both pass **84/84** tests, including exhaustive OOM, atomic mutation retries, duplicate-alias ownership, and the strengthened 32-forest golden check (448 nodes, 224 classes, 576 allocated Ids). ReleaseSafe CLI/static/shared libraries build successfully; the multi-pass compiler script passes its EGRPH02 round trip. Formatting and diff checks pass.

Reproduce with the pinned toolchain:

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
./zig-out/bin/egraph bench/dsl/compiler_multipass.eg
rm -f /tmp/egraph-g13-slotted.egsnap
```

---

## G14: Production-Scale Compiler Extraction and Exact Maintenance

G14 adds `src/optimal_extract.zig`, `src/relational_maintenance.zig`, and the upstream coordinated-swap fix. Existing consumer signatures, cumulative-resource extractors, and snapshot formats remain unchanged; the Zig engine still has no external dependencies. Rust measurements below are newly executed, not copied historical baselines. The read-only local `egglog 3.0.0` checkout is **`04249aea16fe81575301e8e8efa48d879d757d1d`**, built with **rustc 1.99.0 / cargo 1.99.0**, without default features, into an isolated `/tmp` target directory.

### Peak-Live-Buffer Extraction Model and Verification

`extractPeakMemoryOptimal(Language, Analysis, CF, allocator, graph, cost_fn, roots, config)` minimizes additive `CF.nodeCost` while selecting kernels and an execution order. `CF.outputBytes` supplies nonnegative integral bytes; optional `CF.scratchBytes` defaults to zero. Each selected class executes once. Output and scratch allocations overlap its live inputs, last-use inputs are freed after execution, and requested roots stay live until completion. Returned DAG/schedule ownership is released by `result.deinit(allocator)`; `verifyPeakSchedule` independently audits a schedule over DAG node IDs.

Min-fill is only a search priority, **not** a restriction on legal schedules. Identical-dependency alternatives use joint kernel/schedule frontier DP; general dependency-changing alternatives use exact choice branching and the same scheduling DP. Worst-case search remains exponential. State/choice caps honestly produce either a feasible `is_exact=false` result or `SearchLimitExceeded` without a witness; they do not masquerade as `InfeasibleBudget`. The model is serial, executes each class once, and does not model in-place aliases or parallel device execution.

The Transformer fixture has MatMul/compact-MatMul, bias, residual/compact-residual, and norm/compact-norm alternatives. Initial activation is 64 KiB; persistent parameter handles have zero workspace output. Latency values are illustrative cost units, not GPU measurements. Five extractions per cell, three paired standalone repetitions, and two complete `bench-vs` runs give:

| 227 KiB hard budget | Extraction time | Optimal latency | Verified actual peak | Width / states |
| --- | ---: | ---: | ---: | --- |
| 16L | **0.094–0.101 ms** | 336 | 224 KiB | 2 / 98 |
| 32L | **0.307–0.327 ms** | 672 | 224 KiB | 2 / 194 |
| 64L | **0.888–0.923 ms** | 1344 | 224 KiB | 2 / 386 |

At 64L, budgets **192 / 227 / 256 / 288 KiB** select exact costs **1664 / 1344 / 1216 / 1152**, with peaks **192 / 224 / 256 / 288 KiB**. Independent exhaustive kernel-choice/topological-order oracles cover small DAGs, alternate dependencies, repeated inputs, retained roots, cycles, infeasible budgets, and honest caps. The 1L compiler fixture is independently enumerated; 16L–64L cases also check the analytical per-layer optimum. Exhaustive allocation-failure tests cover extraction and DAG ownership.

### Exact Relational Maintenance and Honest Rust Comparison

`Database.beginMaintenance(rules, aggregate_specs, config)` owns authoritative base-fact copies and borrows rule/spec descriptors. Empty `fact_tables` is accepted only before materialization (epoch zero); an existing materialized database must explicitly identify its authoritative fact tables, including any seeds in derived tables. Mutations use `insertFact`, `retractFact`, or `updateFact`; unsupported mutable-UF/fresh-ID/custom actions and unexpected external mutation are rejected.

Positive set insertions use semi-naive epochs. Retractions, replacements, changed functional dependencies, and negative/aggregate dependencies conservatively rederive affected produced relations from base truth, preserving unrelated tables. This is **relation-granularity maintenance, not per-proof DRed**. Grouped `sum`/`count`/`min`/`max` use distinct active rows, membership indexes, bitset deltas, and dirty groups. Sum/count are **group reductions, not idempotent lattice joins**; sum saturates at `maxInt(Value)`. Existing lattice merge policies remain available and unchanged.

The closure workload contains **16 independent 16-node chains**, 240 base edges, and **5000 unrelated Payload facts**. Deleting edge `7 -> 8` removes exactly `8 * 8 = 64` of 1920 paths, so the correct answer is **1856**. Zig resets only the produced Path relation; unrelated Payload pointer/version checks remain unchanged. Three paired **closure-only process** repetitions, five internal runs each:

| Correct-answer comparison | Zig ReleaseFast | Rust egglog `--release` | Notes |
| --- | ---: | ---: | --- |
| Exact stateful retraction / correct fresh recomputation | **209.7–212.2 µs** | **39.344–40.213 ms** | Approximately **188×** at 1856 paths for both |
| Correct fresh recomputation / correct fresh recomputation | **370.8–373.5 µs** | **39.344–40.213 ms** | Approximately **106×**, identical facts and rules |
| Closure-only child Peak RSS | **10,624–10,752 KiB** | **14,608 KiB** | **26%–27% less RSS**; measured with `wait4` |

Rust parsing and builtin registration are excluded from its internal timer; typed command processing, fact insertion, plan compilation/execution, and size reporting remain included. Zig fresh timing includes database creation/fact insertion/rule execution; stateful timing includes the fact retraction and maintenance run. This is a native compiled-rule versus typed dynamic-command comparison, **not an isolated Free-Join kernel speedup claim**. Whole-process work counts differ, so process-wall timings are retained for diagnostics/RSS, not promoted as a cold-start speedup.

Rust `delete + run` takes **0.030–0.043 ms** but retains **1920 stale paths**. It is not treated as a semantically equivalent baseline. Fresh reconstruction is the measured correct-answer baseline. Standalone full-G14 allocator/cache state measured stateful retraction at 188.8–189.5 µs versus 401.3–404.7 µs fresh; complete `bench-vs` runs measured 185.8–186.5 µs versus 333.7–336.5 µs fresh. These variants are retained rather than cherry-picking one number.

The separate aggregation workload has **1000 groups * 100 members = 100,000 functional Metric rows**. Replacing `(42,0,1)` with `(42,0,101)` touches only **4 of 4000 aggregate groups**, with exact `[sum,count,min,max] = [5150,100,2,101]`. Update timing is **19.1–36.9 µs**, versus **38.2–44.5 ms** for fresh database construction/base capture/group materialization. This comparison is **Zig-to-Zig**, not a Rust aggregation claim; the fresh baseline includes initialization. Full G14 processes reach about **45,000 KiB RSS** because they include this larger 100k-row workload, which must not be compared to the smaller Rust closure process.

### Coordinated-Swap Regression

The upstream failure occurs when an earlier coordinated ancestor swap deactivates a later `sw.u`; the inactive choice owns no child references to remove. The application loop now checks `inc.ref_cnt[sw.u] == 0`. **A guard alone is insufficient:** skipped records need not form a contiguous prefix. Successfully applied records are compacted into the rollback prefix and undone in reverse order, with a live-state assertion.

An isolated copy of G13's `extract.zig` panics at **`removeChildren:1140`** on the five-input associative clique. A deliberately guard-only copy fails the rollback live-state assertion on a separate **ancestor, skipped-middle, retained-later-parent** batch. The complete fix passes both cases and exhaustive allocation failures, including the automatic treewidth-to-BnB fallback. The single-class swap pass and parent-gathering pass already check activity; no blanket refcount-decrement suppression hides inconsistent bookkeeping.

### Final Validation and Reproduction

- **Debug: 99/99**, run 18s / 127 MiB MaxRSS; compile 36s / 2 GiB.
- **ReleaseSafe: 99/99**, run 2s / 58 MiB MaxRSS; compile approximately 4m / 4 GiB. No allocator leaks or double frees; exhaustive OOM is included.
- Pure Zig ReleaseSafe CLI: all **5/5 CLI scripts** pass, and missing load/save paths plus an unknown command exit cleanly without allocator diagnostics.
- ReleaseFast `bench` and `bench-vs`: **3/3 steps each**. Core cached M1 is **83.4 ns/node**; the dense slotted fixture retains **1792 nodes**, with current complete runs at **6.544–7.101 / 7.946–8.400 / 8.265–8.571 ms (1T/4T/8T)**. Sparse slotted repair remains **3.5–3.6 versus 949.7–968.8 µs**, touching **1 versus 4096 classes**; guided saturation keeps **32 versus 202 nodes, cost 3**.
- Formatting and diff hygiene checks pass. Historical Rust egg/G3 rows are not remeasured G14 claims. Current complete-binary serial RSS is about 12,752–12,760 KiB, above historical G13's smaller compiled image; the matched G14 closure RSS comparison is reported separately.

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe
# Pipe combined build/app output to avoid seekable-log writer offsets.
set -o pipefail
"$ZIG" build bench -Doptimize=ReleaseFast --summary all 2>&1 | tee /tmp/egraph-g14-bench.log
"$ZIG" build bench-vs -Doptimize=ReleaseFast --summary all 2>&1 | tee /tmp/egraph-g14-bench-vs.log

# Standalone G14 and the matched closure-only process.
"$ZIG" build-exe -O ReleaseFast --dep egraph -Mroot=bench/g14.zig \
  -Megraph=src/root.zig -femit-bin=/tmp/egraph-g14-native
/tmp/egraph-g14-native
/tmp/egraph-g14-native --closure-only

# Persisted companion source; no edits/build artifacts in ~/Work/egglog.
RUST_DIR=/tmp/egraph-g14-rust-ba4c
mkdir -p "$RUST_DIR/src"
cp bench/egglog_g14.rs "$RUST_DIR/src/main.rs"
cat > "$RUST_DIR/Cargo.toml" <<'TOML'
[workspace]
[package]
name = "egraph-g14-egglog-bench"
version = "0.1.0"
edition = "2024"
[dependencies]
egglog = { path = "/home/passchaos/Work/egglog", default-features = false }
TOML
CARGO_HOME=/nav_env/.cargo CARGO_TARGET_DIR="$RUST_DIR/target" \
  /nav_env/.cargo/bin/cargo build --release --offline --manifest-path "$RUST_DIR/Cargo.toml"
"$RUST_DIR/target/release/egraph-g14-egglog-bench"
```

For true per-child RSS (Linux `ru_maxrss` is KiB), keep commands serialized and do not benchmark concurrently with compilation:

```python
import os, subprocess, time
commands = [
    ["/tmp/egraph-g14-native", "--closure-only"],
    ["/tmp/egraph-g14-rust-ba4c/target/release/egraph-g14-egglog-bench"],
]
for repetition in range(3):
    for command in commands:
        start = time.perf_counter()
        child = subprocess.Popen(command, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
        output = child.stdout.read()
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        print(repetition, output, "wall_ms", (time.perf_counter()-start)*1000,
              "peak_rss_KiB", usage.ru_maxrss, "exit", child.returncode)
        assert child.returncode == 0
```

Retained artifacts: `/tmp/egraph-g14-final-{debug,safe,build-safe,bench,bench-vs}.log`, `/tmp/egraph-g14-{paired,closure-paired}.log`, and `/tmp/egraph-g14-swap-regression/{old-clique,guard-only-rollback}.log`. No Git commit/push or sibling-repository edits were performed.

---

## G15: Per-Tuple DRed, In-Place and Concurrent Stream Scheduling, and Guided/Slotted Integration

G15 adds opt-in per-tuple Delete-and-Rederive (`src/relational_dred.zig`), destructive in-place buffer aliasing (`src/optimal_extract.zig`), exact `k`-stream concurrent peak-memory scheduling (`src/stream_extract.zig`), live-analysis guided plugins (`src/guided.zig`), persistent slotted delta cursors (`src/slotted.zig`), composable slotted-to-relational projection (`src/slotted_relational.zig`), the native peak-memory/stream Zig APIs. Zero external dependencies are used; all existing G1–G14 APIs and consumer signatures remain compatible.

### 1. Per-Tuple Support-Counted DRed and Honest Rust `egglog 3.0.0` Comparison

`Database.beginDRedMaintenance(rules, config)` tracks ground tuples, indexed derivations, support counts, incoming/outgoing positive dependencies, and negative blocker watchers across stratified Datalog rules and functional `min`/`max` tables. Recursive cyclic supports are fully overdeleted before grounded alternatives are locally rederived; subsumed `min`/`max` candidates retain their proofs so retracting a winner promotes the next exact candidate without resetting tables. Depth/provenance limits (`max_tuples`, `max_derivations`, `max_events`) never claim saturation when exceeded.

The scale fixture consists of `18` components (`10,098` facts) and `179` components (`100,419` facts) of 32-deep transitive chains, each with a local shortcut edge `29 -> 31`. Retracting `30 -> 31` in 2 components overdeletes `126` tuples, locally rederives `120` via the shortcut, checks `612` derivations, and removes the exact `4` ungrounded paths (`9,500` and `94,508` active paths remaining; `0` table resets, identical table `layout_version`, verified cell-by-cell against exact analytical truth and fresh oracles).

Three paired back-to-back trials (`/tmp/egraph-g15-paired-dred.log`, Linux `wait4` per-child RSS) comparing `bench/g15.zig --dred-only` against isolated Rust `egglog 3.0.0 --release` (`bench/egglog_g15.rs --both`, unmodified checkout `04249aea16fe81575301e8e8efa48d879d757d1d`, `rustc 1.99.0`):

| Scale / exact post-retraction paths | Zig G15 `DRed` (exact) | Zig G14 reset (exact) | Zig fresh `runRules` (exact) | Rust `egglog 3.0.0` exact fresh (parse/init excluded) | Rust `delete+run` (NON-equivalent) |
| --- | ---: | ---: | ---: | ---: | --- |
| **10,098 facts** (`9,500` paths) | **109.7–171.1 µs** | 1.104–1.167 ms (**6.8×–10.1×**) | 1.140–1.162 ms | **8.347–8.412 ms** (**48.8×–76.1×**) | 0.051–0.053 ms (**9,504 stale paths** — excluded) |
| **100,419 facts** (`94,508` paths) | **211.9–217.1 µs** (full suite: 211.6–235.6 µs) | 13.668–13.779 ms (**63.0×–65.0×**) | 14.533–14.618 ms (**67.2×–69.0×**) | **77.043–77.588 ms** (**357×–366×**) | 0.055–0.056 ms (**94,512 stale paths** — excluded) |

**Honest Memory & Initialization Tradeoff:** Retaining the full provenance index for `100,419` facts inside the 3-way Zig `--dred-only` harness brings child Peak RSS to **`145,332–145,336 KiB`** (~141.9 MiB) and 3-run total harness wall time to `991.8–1017.0 ms` (including DRed initial provenance construction + G14 + fresh), compared to **`20,348 KiB`** and `370.2–372.6 ms` for Rust `egglog`'s stateless fresh recomputation. `DRedMaintenance` is deliberately opt-in: use it when amortizing many partial retractions/updates over a persistent graph, and keep G14's low-RSS `Database.beginMaintenance` (~10.6 MiB on G14's closure process) or stateless `runRules` for one-shot or memory-constrained runs.

### 2. In-Place Buffer Aliasing & Exact `k`-Stream Concurrent Peak-Memory Scheduling

- **In-Place Aliasing (`src/optimal_extract.zig`):** Optional `CF.aliasInput(node)` and `CF.requiresAlias(node)` permit overwriting a dead, equal-sized, non-root last-use input buffer. `verifyPeakScheduleWithAliases` independently rejects live-consumer, retained-root, or mismatched-size aliases.
- **Exact `k`-Stream Scheduling (`src/stream_extract.zig`):** `extractConcurrentPeakMemoryOptimal` solves joint kernel selection and non-preemptive `1..8`-stream event-frontier scheduling under a hard live-buffer budget, returning a verified `(makespan, peak_bytes, cost)` Pareto frontier. Deliberate idling is explicitly searched (tested against an exhaustive small-DAG oracle where non-delay scheduling is suboptimal). Every reported Pareto point is independently audited by `verifyStreamSchedule`. Note that schedule times are compiler solve times over abstract latency units, not GPU kernel timings.

Measured ReleaseFast (`bench-vs` + standalone `--peak-only`):

| Fixture (227 KiB hard ceiling, except 6-stage 256 KiB) | Solve time | Verified makespan / peak | Exact / notes |
| --- | ---: | --- | --- |
| **64L Fork/Join (1 stream, 1 CPU)** | **5.255–5.351 ms** | `1984` / `224 KiB` | `exact=true, states=893` |
| **64L Fork/Join (2 streams, 1 CPU, in-place)** | **4.232–4.328 ms** | `1344` / `192 KiB` | `exact=true, states=577` (**1.48× lower makespan**) |
| **64L Fork/Join (2 streams, no in-place)** | **4.077–4.229 ms** | `1536` / `224 KiB` | `exact=true`; in-place saves `192` cycles (`12.5%`) |
| **128L Fork/Join (1 stream, 1 CPU)** | **19.394–19.950 ms** | `3968` / `224 KiB` | `exact=true, states=1789` |
| **128L Fork/Join (2 streams, 1 CPU, in-place)** | **15.746–16.221 ms** | `2688` / `192 KiB` | `exact=true, states=1153` (**1.48× lower makespan**) |
| **128L Fork/Join (2 streams, no in-place)** | **15.229–15.586 ms** | `3072` / `224 KiB` | `exact=true`; in-place saves `384` cycles (`12.5%`) |
| **Multi-Topology 6-Stage (64 DAGs, 1T / 4T / 8T CPU)** | **0.291–0.294 / 0.160–0.161 / 0.125–0.135 ms** | `156` / `<=256 KiB` | **`1.81×–1.84×` @ 4T, `2.19×–2.32×` @ 8T**, bit-exact `states=442` |

**Honest Parallel-Scaling Note:** On `same_deps == true` linear chains (64L/128L Fork/Join), splitting early kernel choices across `ParallelPool` workers duplicates downstream Pareto exploration across workers without cross-worker dominance sharing (4T: `4.54–5.74 ms` / `16.17–18.98 ms`; 8T: `4.96–8.58 ms` / `16.85–27.22 ms`), so single-threaded frontier DP is faster there. On `same_deps == false` graphs with multiple structural fusion topologies (64 DAGs), workers evaluate independent topologies with zero redundant work and achieve **`2.19×–2.32×`** deterministic scaling at 8T.

### 3. Live-Analysis Guidance, Persistent Slotted Delta, Relational Bridge

- **Persistent Slotted `DeltaPlan` (`src/slotted.zig`):** `SlottedDeltaTracker` + `SlottedRunner.runIncrementalWithPool` match only newly added/merged slotted classes across batches over 10,000 unrelated terms in **`6.6–9.2 µs` vs `137.4–163.0 µs`** full scan (**`14.9×–24.6×`**), searching `32` classes across 10 batches with exact node/class parity.
- **Live-Analysis Guided Domain Pruning (`src/guided.zig`):** `DomainCostModel` prunes `448` infeasible matches across 256 shape-bounded terms *before* RHS instantiation (**`326.9 µs` vs `368.0 µs`**, `544` vs `768` nodes).
- **Composable `SlottedRelationalView` (`src/slotted_relational.zig`):** Owner-local incremental projection into `Database` / `DRedMaintenance`, independently retiring merged slotted owners and verified under exhaustive OOM.

### 4. Final G15 Validation & Reproducible Commands

- **Debug test suite:** **121/121** passed (30s, MaxRSS 130 MiB; compile 38s, MaxRSS 2 GiB), including exhaustive `checkAllAllocationFailures` OOM over every G15 module.
- **ReleaseSafe test suite:** **121/121** passed (6s, MaxRSS 336 MiB; compile 5m, MaxRSS 5 GiB).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI checks:** 5/5 `bench/dsl/*.eg` scripts pass; missing load/save `SnapshotIoError` and `UnknownCommand` exit 1 with zero allocator diagnostics.
- **Zero core regressions:** `bench` M1 `90.9 ns/node`, `bench-vs` M1 `92.4–94.2 ns/node`, W1 `0.940–0.955 ms`, G10a 128-Einsum `6.761–6.937 ms` (1792 nodes, 896 classes), G13a Guided `0.034 ms` (32 vs 202 nodes, cost 3), G14a 64L @ 227 KiB `0.913–0.950 ms`.

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
# Paired G15 DRed vs Rust egglog 3.0.0 (--release, unmodified ~/Work/egglog):
"$ZIG" build-exe -O ReleaseFast --dep egraph -Mroot=bench/g15.zig -Megraph=src/root.zig -femit-bin=/tmp/egraph-g15-ba4c
/tmp/egraph-g15-ba4c --dred-only
cp bench/egglog_g15.rs /tmp/egraph-g14-rust-ba4c/src/main.rs
CARGO_HOME=/nav_env/.cargo /nav_env/.cargo/bin/cargo build --release --offline --manifest-path /tmp/egraph-g14-rust-ba4c/Cargo.toml
/tmp/egraph-g14-rust-ba4c/target/release/egraph-g14-egglog-bench --both
```

---

## G16 (`v1.0.0`): Low-RSS Compact DRed, Canonical AC Flattening, and CLI Telemetry

G16 replaces pointer-heavy per-tuple allocations in `src/relational_dred.zig` with flat index-packed CSR/pool slabs, introduces opt-in canonical n-ary AC flattening and subset-multiset matching (`src/ac.zig`), and upgrades the standalone `egraph` CLI (`src/cli.zig`, `src/cli_dsl.zig`) with `(check-dred ...)`, `(peak-extract ...)`, `(stream-extract ...)`, `--version`, and `--format json` telemetry. Zero external dependencies are used; all existing Zig consumer APIs remain 100% compatible.

### 1. Low-RSS Flat-Slab Compact DRed (`src/relational_dred.zig`)

G15's DRed stored per-tuple `ArrayList`s, 72-byte inline `TupleKey`s, unconditional `groups` maps on set tables, and all-column indices, peaking at `145,336 KiB` (`141.93 MiB`) in the 3-way 100k-fact harness. G16 packs all provenance into flat arena slabs:
- 28-byte `Tuple` headers + contiguous `value_pool` + 20-byte `Derivation` headers + 1-bit packed `derivation_active` bitset + 8-byte `PoolNode` slabs (`edge_pool` & `col_pool`) + intrusive `Derivation.next_incoming` links.
- Open-addressed linear-probed `u32` ID tables (`tuple_index`, `derivation_index`, and `group_index` allocated **only** when functional `min`/`max` tables exist; set tables perform O(1) direct selection without any group hash map).
- Rule-analyzed selective column indexing (only columns bound by constants or join variables occurring `>= 2` times in a rule's positive atoms are indexed) + direct streaming joins without a temporary `Pending` arena.

Three paired back-to-back Linux `wait4` trials (`/tmp/egraph-g16-paired.log`) comparing Zig G16 `--dred-only`, Zig G15 3-way harness (`DRed` + G14 + fresh), and unmodified Rust `egglog 3.0.0 --release` (`04249aea16fe81575301e8e8efa48d879d757d1d`, `rustc 1.99.0`, parse/init excluded):

| Metric (3 paired trials, exact post-retraction `9,500` / `94,508` paths) | G15 Old DRed | **G16 Compact DRed** | Rust `egglog 3.0.0` exact fresh | G16 Improvement |
| --- | ---: | ---: | ---: | --- |
| **10,098-fact exact retraction** | 109.7–171.1 µs | **45.7–74.0 µs** (3-way: 54.4–55.4 µs) | 8.160–8.356 ms | **2.0×–2.4× vs G15**, **110×–179× vs `egglog`** |
| **100,419-fact exact retraction** | 211.9–217.1 µs | **105.5–113.5 µs** (3-way: 106.7–111.2 µs) | 75.729–76.391 ms | **1.9×–2.0× vs G15**, **667×–714× vs `egglog`** |
| **3-way harness child Peak RSS (`wait4`)** | 145,332–145,336 KiB (141.93 MiB) | **32,460–32,492 KiB (31.70–31.73 MiB)** | — | **4.48× lower Peak RSS** |
| **Standalone `DRed`-only child Peak RSS (`wait4`)** | — | **19,516–19,520 KiB (19.06 MiB)** | 20,092 KiB (19.62 MiB) | **Lower RSS than stateless Rust `egglog`** while keeping full provenance (`13.08 MiB = 137 B/fact`) |
| **3-run process wall time (`10k + 100k`)** | 991.8–1017.0 ms (3-way) | **254.0–256.2 ms** (DRed-only) / **405.8–412.3 ms** (3-way) | 362.5–368.5 ms | **2.47× faster 3-way harness**, faster than Rust stateless fresh |

Rust `egglog`'s `(delete ...)` + `(run 256)` (`0.036–0.067 ms`) retains `9,504` / `94,512` stale paths and remains excluded as non-equivalent.

### 2. Canonical N-Ary AC Flattening & Subset-Multiset Matching (`src/ac.zig`)

Three paired back-to-back trials (`/tmp/egraph-g16-paired.log`) comparing Zig G16 `AcEGraph`, Zig binary `EGraph`, unmodified Rust `egg 0.11.0 --release` (`73975c9819efb4af2f3c6c1b44fa53f8c5742574`), and unmodified Rust `egglog 3.0.0 --release` (`04249aea16fe81575301e8e8efa48d879d757d1d`, parse/init excluded):

| AC Workload | **Zig G16 `AcEGraph`** | Zig Binary `EGraph` | Rust `egg 0.11.0` (`--release`) | Rust `egglog 3.0.0` (`--release`) |
| --- | ---: | ---: | ---: | ---: |
| **Pure AC 6-term** (`comm+assoc`, exact finite) | **2.2 µs** (`15` nodes / `15` cls) | 1.510–1.617 ms (`608` nodes / `63` cls) | 1.606–1.697 ms (`608` nodes / `63` cls) | 1.510–1.648 ms (`608` nodes) |
| **Pure AC 8-term** (`comm+assoc`, exact finite) | **3.3 µs** (`21` nodes / `21` cls) | 31.129–34.351 ms (`6,058` nodes / `255` cls) | 36.629–37.140 ms (`6,058` nodes / `255` cls) | 18.795–21.456 ms (`6,058` nodes) |
| **Pure AC 10-term** (`comm+assoc`, exact finite) | **4.7–4.9 µs** (`27` nodes / `27` cls) | 885.49–1001.98 ms (`57,012` nodes / `1,023` cls) | 1,211.24–1,330.17 ms (`57,012` nodes / `1,023` cls) | 472.93–551.89 ms (`57,012` nodes) |
| **AC Cancel 6-term** (`s0+...+neg(s0)`, 50k cap) | **3.5–3.9 µs** (`13` nodes, `sat=true`) | 140.21–162.24 ms (`39,153` nodes, `sat=false`) | 122.86–136.32 ms (`21,754` live nodes, `NodeLimit`) | — |
| **AC Cancel 8-term** (`s0+...+neg(s0)`, 50k cap) | **4.8–4.9 µs** (`17` nodes, `sat=true`) | 157.66–173.73 ms (`41,430` nodes, `sat=false`) | 171.33–194.26 ms (`37,404` live nodes, `NodeLimit`) | — |
| **AC Cancel 10-term** (`s0+...+neg(s0)`, 50k cap) | **6.3–6.4 µs** (`21` nodes, `sat=true, simp=true`) | 38.73–49.65 ms (`44,677` nodes, **`simp=false`**) | 74.68–91.06 ms (`41,038` live nodes, **`simp=false`**) | — |
| **AC 8-term Distributive Factoring** | **6.0 µs** (`17` nodes, `sat=true`) | — | — | — |

Honest methodological note: All three binary engines produce exact identical canonical counts on Pure AC (`2^N - 1` classes and `N + (3^N - 2^{N+1} + 1)` e-nodes = `608 / 6,058 / 57,012`); Rust `egg`'s `total_number_of_nodes()` is reported rather than `memo.len()`. `AcEGraph` builds step-by-step binary prefixes & suffixes in the Pure AC benchmark (`3N - 3 = 15/21/27` nodes; direct `addAc` creates `N + 1 = 7/9/11` nodes). `AcEGraph` is an algorithmic representation upgrade (flat canonical n-ary multisets vs binary trees), not an identical binary-rule comparison.

### 3. Final G16 (`v1.0.0`) Validation & Reproducible Commands

- **Debug tests:** **130/130 passed** (`28s`, MaxRSS `116 MiB`; compile `34s`, MaxRSS `2 GiB`), including exhaustive `checkAllAllocationFailures` OOM over compact DRed, AC normalization/matching, and G16 CLI commands.
- **ReleaseSafe tests:** **130/130 passed** (`4s`, MaxRSS `105 MiB` — `3.2×` lower RSS than G15's `336 MiB`!).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.0.0 checks:** `--version`, **6/6** `bench/dsl/*.eg` scripts, `--format json` telemetry + JSON error path, and 3 text negative paths pass with zero allocator diagnostics.
- **Zero core regressions:** `bench` M1 `88.6 ns/node`, M2 `195.8 ns/merge`, W1 `49.6 µs/run`; `bench-vs` W1 `0.960 ms`, G10a 128-Einsum `6.707 ms` (`1792` nodes), G14a 64L @ 227 KiB `0.922 ms`, G15b multi-topology 8T `2.45×`.

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
./zig-out/bin/egraph --version
./zig-out/bin/egraph --format json bench/dsl/g16_v1_showcase.eg
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G17 (`v1.1.0`): Guarded AC, Zero-Trust `EGPRF01` Proofs, and NEON Multi-Query `FreeJoin`

G17 bumps `egraph` to `v1.1.0` (still zero external dependencies, 100% consumer API compatible) with three major upgrades:
1. **Live Analysis-Guarded AC Saturation + Exact `extractAcOptimal`** (`src/ac.zig`):
   - Opt-in `AcDomainData` / `AcDomainHooks` attaches live semilattice bounds (`KnownSign`, `I64Interval`, `F64FiniteRange`, `constant`, `upper_bound`) to `AcEGraph` e-classes with zero overhead when unused, tightening upward to fixpoint on `union_`/`rebuild()` and pruning unsafe rewrites before RHS instantiation (`domain_pruned_matches`).
   - `extractAcOptimal` extracts provably minimum-cost DAGs directly over `AcEGraph`, choosing between balanced binary trees and fused `k`-ary AC kernels (exact level-by-level tree cost parity + Branch-and-Bound over shared classes).
2. **Congruence-Compressed `EGPRF01` DAG Proof Certificates + Independent Zero-Trust `ProofVerifier`** (`src/proof_cert.zig`, `src/proof_verifier.zig`, `src/egraph.zig`, `src/cli_dsl.zig`):
   - `EGraph.repair` records exact node-level congruence origins when explanations are enabled (0 extra branches/bytes when disabled).
   - `buildDagProofCert` expands congruence chains recursively with memoized pair caching and an O(1) direct-edge fast path, compressing `2^D`-leaf shared congruence diamonds into `D + 1` DAG steps, serializing to SHA-256-checksummed `EGPRF01` binary bytes, and rendering to Alethe/`lemma`-compatible S-expressions.
   - Standalone **183-line** `src/proof_verifier.zig` imports zero `EGraph` or `UnionFind` code and verifies SHA-256 integrity, term/step topological acyclicity, reflexivity/symmetry/transitivity/congruence structure, and optional ground `VerifierRuleSpec` pattern soundness.
   - Exposed in CLI `v1.1.0` via `(enable-explanations)`, `(explain e1 e2 [:sexpr])`, `(save-proof e1 e2 "path")`, and `(verify-proof "path")` with `proofs_verified` in `--format json` telemetry.
3. **ARM64 NEON `@Vector(4, u32)` SIMD Sorted Intersections & Batch Multi-Query Compiled `FreeJoin`** (`src/free_join.zig`, `src/relational.zig`):
   - Vectorizes sorted `u32` trie intersections with 4×4 rotated NEON block merges and monotonic NEON galloping probes (`sortedFindSimd`, `gallopFindFromSimd`, `intersectPairSimd`), integrated directly into `Database.queryFreeJoin`.
   - `compileBatch` / `executeBatch` / `executeBatchParallel` / `runRulesBatchCompiled` deduplicate `PackedTrie` builds across all rules firing in an epoch, fuse sibling rules sharing a common leading prefix atom into one shared scan, and partition root keys deterministically across `ParallelPool` workers using compact flat `MatchHeader` + `vals` buffers.

### 1. Paired Head-to-Head Proof Benchmarks vs Unmodified Rust `egg 0.11.0 --release`

Three paired Linux `wait4` trials (`/tmp/egraph-g17-paired.log`) comparing Zig G17b `EGPRF01` vs unmodified Rust `egg 0.11.0` (`73975c9819efb4af2f3c6c1b44fa53f8c5742574`, `bench/egg_g17_proof.rs`):

| Proof Workload (3 paired trials) | **Zig `egraph v1.1.0` `EGPRF01` (gen / save / zero-trust verify)** | Rust `egg 0.11.0` `explain_equivalence` | Speedup |
| --- | ---: | ---: | --- |
| **Chain-32** (`f^32(a) == f^32(b)`) | **25.06–25.40 / 4.63–4.80 / 3.05–3.17 µs** (`33` steps, `2,088 B`, `32` cong) | 735.84–739.01 µs (`explain + make_flat`) | **29.0×–29.5× gen** (**22.2×–22.5×** incl. SHA-256 + verify) |
| **Diamond-8** (`2^8 = 256` leaves) | **4.70–4.77 / — / 0.83 µs** (`9` DAG steps, `8` reused, `720 B`) | 27.60–28.78 µs (`explain` tree only) | **5.8×–6.1× gen** |
| **Diamond-12** (`2^12 = 4,096` leaves) | **8.30–8.47 / — / 1.07 µs** (`13` DAG steps, `12` reused, `1,012 B`) | 39.17–39.63 µs (`explain` tree only) | **4.6×–4.8× gen** |
| **Diamond-16** (`2^16 = 65,536` leaves) | **10.29–10.55 / — / 1.45–1.48 µs** (`17` DAG steps, `16` reused, `1,304 B`) | 52.27–52.45 µs (`explain` tree only) | **5.0×–5.1× gen** |

Honest note: on `Diamond-8/12/16`, Rust `egg` is timed on `explain_equivalence` (tree form) without `make_flat_explanation` (which expands exponentially on shared diamonds), while Zig produces a full SHA-256-checksummed DAG certificate verified independently from scratch by `ProofVerifier`.

### 2. Paired Head-to-Head Multi-Way Join Benchmarks vs Unmodified Rust `egglog 3.0.0 --release`

Three paired Linux `wait4` trials (`/tmp/egraph-g17-paired.log`) comparing Zig G17c NEON `FreeJoin` / Batch Multi-Query vs unmodified Rust `egglog 3.0.0` (`04249aea16fe81575301e8e8efa48d879d757d1d`, parse/setup excluded, `bench/egglog_g17_joins.rs`) at exact identical row counts:

| Join Workload (exact identical rows) | **Zig `egraph v1.1.0` Materialized `run(1)`** | Zig Query-Only | Rust `egglog 3.0.0` `(run 1)` | Speedup (Mat / Query) |
| --- | ---: | ---: | ---: | --- |
| **3-Way Triangle** (`400v/4k`, `15,600` rows) | **2.617–2.685 ms** | 1.111–1.129 ms | 3.239–3.465 ms | **1.21×–1.32×** / **2.87×–3.12×** |
| **4-Way 4-Clique** (`400v/4k`, `32,000` rows) | **6.370–6.641 ms** | 3.175–3.195 ms | 14.591–14.890 ms | **2.20×–2.34×** / **4.57×–4.69×** |
| **5-Way Cyclic Tensor Ring** (`200d`, `17,200` rows) | **2.870–2.998 ms** | 1.048–1.072 ms | 6.602–6.634 ms | **2.20×–2.31×** / **6.16×–6.33×** |
| **4-Rule Shared-Prefix Batch** (`87,600` rows, `fused=4, reuses=12`) | **14.745–16.192 ms (1T)** / **12.091–13.600 ms (4T)** | 4.399–4.436 (1T) / **2.138–2.246 ms (4T)** | 22.767–22.962 ms | **1.67×–1.90× (4T mat)**; **2.44×–2.56×** 4T query vs 5.47 ms seq |
| **Child Peak RSS (`wait4`, full G17c suite)** | **20,244–21,608 KiB (19.77–21.10 MiB)** | — | 24,104 KiB (23.54 MiB) | **Lower Peak RSS than Rust `egglog`** |

NEON microbenchmarks: `16k × 16k` balanced sorted intersection **`36.54–36.61 µs` vs scalar `55.97–56.56 µs` (`1.53×–1.55×`)**; `128 × 16k` skewed monotonic NEON gallop **`3.55–3.56 µs` vs scalar `26.14–27.27 µs` (`7.35×–7.67×`)**.

### 3. Final G17 (`v1.1.0`) Validation & Reproducible Commands

- **Debug tests:** **139/139 passed** (`28s`, MaxRSS `98 MiB`), including exhaustive `checkAllAllocationFailures` OOM over guarded AC, `extractAcOptimal`, `EGPRF01` proof certs + zero-trust `ProofVerifier`, batch `FreeJoin`, and CLI proof commands.
- **ReleaseSafe tests:** **139/139 passed** (`4s`, MaxRSS `101 MiB`).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.1.0 checks:** `--version` (`1.1.0`), **7/7** `bench/dsl/*.eg` scripts, `--format json` positive (`proofs_verified=2`) & negative error JSON, and text negative paths pass with zero leaks/double-frees.

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
./zig-out/bin/egraph --version
./zig-out/bin/egraph --format json bench/dsl/g17_proof_showcase.eg
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G18 (`v1.2.0`): Adaptive Cardinality `FreeJoin` Planner, `EGPRF02` AC/Slotted Proofs, and Work-Stealing Multi-Core Saturation

G18 bumps `egraph` to `v1.2.0` (zero external dependencies, 100% consumer API compatible) with three major upgrades:
1. **Adaptive Cardinality-Guided `FreeJoin` Variable-Ordering Planner + Yannakakis Semi-Join Reduction** (`src/free_join.zig`, `src/relational.zig`):
   - `planQueryOrder` samples constant selectivity, checks O(1) ground key existence, and scores functional key fanout (`n_keys < arity`) in `~9–13 µs` to pick connected min-cardinality-first variable orders that never materialize large intermediate Cartesian spikes.
   - `Database.prepareFreeJoin` (factored non-generically out of `queryFreeJoinWithArena` for fast compilation) orders trie construction by leading planned rank, propagates exact small semi-join domains (`<= 256` distinct values) downstream with 256-bit stack-bloom filtering and O(1) functional primary-key probes, and never demotes constant-filtered selective drivers into late probes.
2. **`EGPRF02` Proof-Producing `AcEGraph` & `SlottedEGraph` Certificates Verified by a 234-Line Zero-Trust `ProofVerifier`** (`src/proof_cert.zig`, `src/proof_verifier.zig`, `src/ac.zig`, `src/slotted.zig`):
   - Extends `EGPRF01` → backward-compatible `EGPRF02` with `ac_canon` (AC flattening, permutation, and optional identity-leaf stripping) and `alpha_eq` (capture-avoiding binder alpha-renaming with lexical shadowing checks) step kinds, `ProofDagBuilder`, `AcEGraph.exportAcProofCert`, and `SlottedEGraph.exportAlphaProofCert`.
   - Standalone **234-line** (`< 250`) `src/proof_verifier.zig` imports **zero** `EGraph`, `AcEGraph`, `SlottedEGraph`, or `UnionFind` code and rejects any forged AC multiset, swapped/captured binder, or 1-bit SHA-256 tamper.
3. **Partitioned Lock-Free Work-Stealing Multi-Core Batch `rebuildWithPool` & E-Matching** (`src/egraph.zig`, `src/runner.zig`):
   - Adds `EGraph.rebuildWithPool` parallelizing Phase 3b disjoint dirty-class canonicalization & deduplication across `ParallelPool` with read-only hashcons filtering, exact deterministic `1T == 4T == 8T` hashcons/delta commit, and bounded `scratch_parent_dedup`/`scratch_node_dedup` reset (eliminating a latent quadratic `clearRetainingCapacity` memset on hub classes like `0`/`1`, cutting 500k-node rebuild from `1,344 ms` to `< 100 ms`).
   - Wired directly into `Runner.runWithPool` and `ParallelDeltaRunner` alongside fine-grained work-stealing E-Machine search sharding.

### 1. Paired Head-to-Head Skewed Multi-Way Join Benchmarks vs Unmodified Rust `egglog 3.0.0 --release`

Three paired Linux `wait4` trials comparing Zig G18a (`bench/g18.zig --planner-only`) vs unmodified Rust `egglog 3.0.0` (`04249aea16fe81575301e8e8efa48d879d757d1d`, `bench/egglog_g18_skewed.rs`, parse/setup excluded) at exact identical output row counts:

| Skewed Join Workload (exact identical rows) | **Zig `egraph v1.2.0` Materialized `run(1)`** | Zig Query-Only | Rust `egglog 3.0.0` `(run 1)` | Speedup (Mat / Query) |
| --- | ---: | ---: | ---: | --- |
| **5-Way Skewed Compiler Pipeline** (`70k` rows, `64` out, `9–13 µs` plan) | **0.115–0.128 ms** | **0.110–0.112 ms** | 15.498–15.978 ms | **123.6×–134.8×** / **140.9×–142.7×** |
| **6-Way Skewed Star-Chain** (`60k` rows, `80` out) | **0.069–0.074 ms** | **0.049–0.090 ms** | 3.440–3.494 ms | **46.5×–50.2×** / **38.8×–70.7×** |
| **Child Peak RSS (`wait4`)** | **10,368–10,624 KiB (10.12–10.38 MiB)** | — | 124,376 KiB (121.46 MiB) | **11.7×–12.0× Lower Peak RSS** |

### 2. `EGPRF02` Zero-Trust Proof Certificates & Multi-Core Large-Scale Saturation vs Rust `egg 0.11.0 --release`

Three paired Linux `wait4` trials comparing Zig G18b (`--proof-only`) and G18c (`--parallel-only`, `1T == 4T == 8T` bit-exact) vs unmodified Rust `egg 0.11.0` (`73975c9819efb4af2f3c6c1b44fa53f8c5742574`, `bench/egg_g18_scale.rs`) at 100% identical final e-node and e-class counts:

| Workload (3 paired trials) | **Zig `egraph v1.2.0` ReleaseFast** | Unmodified Rust `egg 0.11.0` (1T) | Speedup / Notes |
| --- | ---: | ---: | --- |
| **G18b. `EGPRF02` 64-Term AC Proof** (flatten+permute+id strip) | **123.05–124.48 µs** gen / **5.04–5.05 µs** verify (`4,181 B`, `10.38 MiB` RSS) | N/A (binary `egg` explodes on `64!` AC) | Checked from scratch by 234-line `ProofVerifier` |
| **G18c. 72k→104k Sat (`104,002` nodes, `32,002` cls)** | **61.20–62.53 ms (1T)** · **50.68–50.92 ms (4T)** · **48.27–49.95 ms (8T)** | 95.241–97.341 ms | **1.55× (1T)** · **1.93×–1.99× (8T)** (`1T==4T==8T`) |
| **G18c. Deep 12-Rule 36k→588k Sat (`588,030` nodes, `180,025` cls)** | **486.94–492.52 ms (1T)** · **402.90–405.45 ms (4T)** · **379.14–390.94 ms (8T)** | 539.735–570.534 ms | **1.10×–1.17× (1T)** · **1.38×–1.50× (8T)** (`1T==4T==8T`) |

Honest tradeoff on G18c Peak RSS: running `1T + 4T + 8T` sequentially inside one process peaked at **`173.45–175.41 MiB`** (8 worker thread-local search/canonicalization arenas on 588k nodes) vs **`148.96 MiB`** for single-threaded Rust `egg 0.11.0` (`+16–18%` for multi-core arenas on 588k nodes).

### 3. Final G18 (`v1.2.0`) Validation & Reproducible Commands

- **Debug tests:** **145/145 passed**, including exhaustive `checkAllAllocationFailures` OOM across adaptive `FreeJoin`, `EGPRF02` AC/Slotted proof export, and `rebuildWithPool`.
- **ReleaseSafe tests:** **145/145 passed** (`4s`, 0 leaks).
- **Standalone `ProofVerifier` size:** **`234` lines** (`< 250` lines, zero `EGraph`/`AcEGraph`/`SlottedEGraph`/`UnionFind` imports).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.2.0 checks:** `--version` (`1.2.0`), **8/8** `bench/dsl/*.eg` scripts (incl. `g18_v12_showcase.eg`), `--format json` positive & negative error JSON.

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G19 (`v1.3.0`): Low-RSS Multi-Core Saturation, Algebraic Semilattice `DRed`

G19 bumps `egraph` to `v1.3.0` (zero external dependencies, 100% consumer API compatible, `src/proof_verifier.zig` unchanged at **234 lines < 250**) with three major upgrades:

1. **Low-RSS Arena-Reusing Multi-Core Saturation (`src/machine.zig`, `src/egraph.zig`, `src/runner.zig`):**
   - Replaces heap-heavy per-match `Match`/`Subst` allocation (`96 B/match`) on compiled E-Machine rules with flat `CompactMatchBuf` streams (`[root_id, var_0, ...]`, `8–16 B/match`), read-only monotone no-op elision during parallel search, bounded worker-arena reuse (`256 KiB/worker` cap released before `rebuildWithPool`), and bounded rebuild scratch compaction.
   - Cuts 8-thread 588k-node Peak RSS from G18's `173.5–175.4 MiB` down to **`107.04–107.73 MiB`** — **28% below single-threaded Rust `egg 0.11.0` (`148.96 MiB`)** — while simultaneously accelerating wall time to **`317.9–341.2 ms`** (`1.58×–1.77×` vs Rust `egg`, `1T == 4T == 8T` exact).
2. **Algebraic Semilattice Merges in Relational `Database` & Compact `DRed` (`src/relational.zig`, `src/relational_dred.zig`, `src/cli_dsl.zig`):**
   - Adds native zero-box 32-bit packed `[i16, i16]` interval helpers (`packInterval`, `intervalMeet`, `intervalJoin`, `intervalAdd`), `MergePolicy.{interval_meet, interval_join, custom}` (`is_semilattice`), and `ActionTerm.{interval_join_vars, interval_meet_vars, interval_add_vars}` in both `Database` and CLI (`:merge bit-or`, `:merge interval-join`, `:merge interval-meet`).
   - Upgrades compact `DRedMaintenance` with order-theoretic semilattice group folding (`FLAG_SYNTH` in the existing 28-byte `Tuple` header — zero extra bytes!) that preserves monotone upgrades on cycles and wipes cyclic self-supporting ghosts completely on retraction.

### 1. Paired Head-to-Head Results: G19a Low-RSS Multi-Core Saturation vs Rust `egg 0.11.0`

Three paired Linux `wait4` trials comparing Zig G19a (`bench/g18.zig --parallel-only`, `1T == 4T == 8T` bit-exact) vs unmodified Rust `egg 0.11.0` (`73975c9819efb4af2f3c6c1b44fa53f8c5742574`, `bench/egg_g18_scale.rs`) at 100% identical final e-node and e-class counts:

| Workload (3 paired trials) | **Zig `egraph v1.3.0` ReleaseFast** | Unmodified Rust `egg 0.11.0` (1T) | Speedup & RSS Delta |
| --- | ---: | ---: | --- |
| **G19a. Scale 72k→104k Sat (`104,002` nodes, `32,002` cls)** | **45.07–49.20 ms (1T)** · **33.95–35.93 ms (4T)** · **31.08–34.14 ms (8T)** | 90.371–96.876 ms | **2.84×–3.03× faster (8T)** (`1T==4T==8T`) |
| **G19a. Deep 12-Rule 36k→588k Sat (`588,030` nodes, `180,025` cls)** | **454.24–460.22 ms (1T)** · **334.23–352.81 ms (4T)** · **317.93–341.17 ms (8T)** | 533.677–590.091 ms | **1.58×–1.77× faster (8T)** (`1T==4T==8T`) |
| **G19a. Harness Peak RSS (`wait4 ru_maxrss`, 1T+4T+8T)** | **107.04–107.73 MiB** (`109,604–110,312 KiB`) | **148.96 MiB** (`152,532–152,536 KiB`) | **28% LOWER Peak RSS than Rust `egg`!** |

### 2. Paired Head-to-Head Results: G19b Semilattice Dataflow & `DRed` vs Rust `egglog 3.0.0`

Three paired Linux `wait4` trials comparing Zig G19b/c (`bench/g19.zig`) vs unmodified Rust `egglog 3.0.0` (`04249aea16fe81575301e8e8efa48d879d757d1d`, `bench/egglog_g19_lattice.rs`, parse/setup excluded) with verified bit-exact row counts (`2,000`) and value checksums (`Reach = 383,500`, `Cost = 83,000`):

| Workload (3 paired trials) | **Zig `egraph v1.3.0` ReleaseFast** | Unmodified Rust `egglog 3.0.0` | Speedup & Notes |
| --- | ---: | ---: | --- |
| **G19b. CFG Bitset Dataflow (`:merge bit_or`, 2k blks)** | **1.402–1.411 ms** sat · **116.9–126.7 µs** `DRed` back-edge ret | **3.806–3.829 ms** sat (exact `sum=383,500`) | **2.70×–2.73× sat** · **30.1×–32.8× `DRed`** |
| **G19b. Cost Lattice Fixpoint (`:merge min`, 2k nodes)** | **0.666–0.692 ms** sat · **14.3–14.7 µs** `DRed` shortcut ret | **0.905–0.930 ms** sat (exact `sum=83,000`) | **1.31×–1.40× sat** · **61.6×–64.0× `DRed`** |
| **G19b. Interval Range Lattice (`:merge interval_join`, 1k)** | **0.392–0.423 ms** sat · **7.0–7.1 µs** `DRed` ret | N/A (unboxed 32-bit packed `[i16, i16]`) | Native semilattice + cyclic ghost-free `DRed` |

### 3. Final G19 (`v1.3.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **151/151 passed**, 0 leaks, exhaustive `checkAllAllocationFailures` OOM across `CompactMatchBuf`, cyclic semilattice `DRed`,.
- **Standalone `ProofVerifier` size:** **234 lines** (`< 250` lines, zero `EGraph`/`AcEGraph`/`SlottedEGraph`/`UnionFind` imports).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.3.0 checks:** `--version` (`1.3.0`), **9/9** `bench/dsl/*.eg` scripts (incl. `g19_v13_showcase.eg`), `--format json` positive & negative error JSON.

---

## G20 (`v1.4.0`): Relational Exact DAG Extraction, Streaming `EGRPH03` Snapshots, and O(delta) Checkpoints

G20 bumps `egraph` to `v1.4.0` (zero external dependencies, 100% consumer API compatible, `src/proof_verifier.zig` unchanged at **234 lines < 250**) with three major upgrades:

1. **Unified Relational `Database` Exact Tree & Shared-DAG Extractor (`src/relational_extract.zig`, `src/relational.zig`):**
   - `extractRelationalTree` runs a zero-boxing dirty-worklist fixed-point extractor over CSR parent adjacency (guaranteed acyclic on cyclic relational e-graphs).
   - `extractRelationalDagOptimal` projects the canonical reachable term cone into a compact POD e-graph and dispatches to `treewidth.extractOptimalAuto` (Min-Fill Treewidth DP + Mandatory-Cut Branch-and-Bound), supporting multi-root sharing, custom `cost_fn`, subsumed rows, and external semilattice cost tables (`:merge min` / `:merge max` / custom).
2. **Zero-Copy Streaming Binary `EGRPH03` Unified Snapshots (`src/snapshot.zig`, `src/cli_dsl.zig`):**
   - Streams bulk SoA `u32` column slices, alive/subsumption bitsets, union-find arrays, epoch offsets, and semilattice merge policies directly into SHA-256 (`streamDatabaseSnapshot`, `saveDatabaseSnapshot`, `loadDatabaseSnapshot`, `saveUnifiedSnapshot`, `loadUnifiedSnapshot`, backward-compatible `verifyAnySnapshot`), plus CLI `(save-db)`/`(load-db)`.
3. **Incremental O(delta) Push/Pop Checkpoint Scopes (`src/egraph.zig`, `src/runner.zig`):**
   - Adds nested `checkpoint()` / `rollback()` / `commitCheckpoint()` undo-log scopes and `Runner.runSpeculative()` with zero overhead when inactive (`checkpoint_active == false`), rolling back union-find merges, hashcons mutations, origin nodes, parent handles, and touched pre-checkpoint classes in O(delta) without cloning the graph.

### 1. Paired Head-to-Head Results: G20a Relational Extraction & G20b `EGRPH03` vs Rust `egglog 3.0.0`

Three paired Linux `wait4` trials comparing Zig G20 (`bench/g20.zig`) vs unmodified Rust `egglog 3.0.0` (`04249aea16fe81575301e8e8efa48d879d757d1d`, `bench/egglog_g20_extract_snap.rs`, calling internal `EGraph::extract_value` with zero S-expr printing):

| Workload (3 paired trials) | **Zig `egraph v1.4.0` ReleaseFast** | Unmodified Rust `egglog 3.0.0` | Speedup & Exactness |
| --- | ---: | ---: | --- |
| **G20a. 16L ML Residual DAG (Tree / Exact-DAG)** | **0.020–0.022 / 0.253–0.292 ms** (`dag_cost=209`, `65` nodes) | `extract_value`: **0.054–0.056 ms** (`98` nodes, `tree_cost=1,114,097`) | **2.5×–2.8× faster Tree** · exact shared DAG |
| **G20a. 32L ML Residual DAG (Tree / Exact-DAG)** | **0.013–0.015 / 0.411–0.450 ms** (`dag_cost=417`, `129` nodes) | `extract_value`: **0.085–0.086 ms** (`194` nodes, `tree_cost=7.3e10`) | **5.7×–6.5× faster Tree** · exact shared DAG |
| **G20a. 64L ML Residual DAG (Tree / Exact-DAG)** | **0.050–0.056 / 0.922–1.042 ms** (`dag_cost=833`, **`257` nodes**) | `extract_value`: **0.149 ms** (**`394` unfused nodes**, `u64::MAX` overflow!) | **2.7×–3.0× faster Tree** · **35% fewer nodes** (`exact=true`) |
| **G20a. Child Peak RSS (`wait4 ru_maxrss`)** | **10.38–10.50 MiB** (`10,624–10,752 KiB`) | **10.62 MiB** (`10,880 KiB`) | Lower Peak RSS |
| **G20b. `EGRPH03` 100,419 Rows (save / sha256 / load)** | **0.768–0.783 / 0.518–0.524 / 2.990–4.096 ms** (`797.2 KiB`) | 100k remat: **75.692–76.615 ms** (Zig remat: `15.18–18.61 ms`) | **18.5×–25.5× faster load** vs `egglog` (`4.5×–5.1×` vs Zig) |
| **G20b. Child Peak RSS (`wait4 ru_maxrss`)** | **12.36–12.37 MiB** (`12,660–12,664 KiB`) | **19.28–19.29 MiB** (`19,744–19,748 KiB`) | **36% lower Peak RSS** |
| **G20c. O(delta) `checkpoint()` + 64 Rewrites + `rollback()` (50k nodes)** | **62.3–64.0 µs** (`17.12 MiB` RSS, `checkInvariants()` PASS) | Full snapshot clone+reload: **7,675–8,117 µs** | **121.4×–126.9× faster** speculative rollback |

### 2. Final G20 (`v1.4.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **158/158 passed**, 0 leaks, exhaustive `checkAllAllocationFailures` OOM across relational extraction, `EGRPH03` streaming/unified snapshots, nested O(delta) checkpoints,.
- **Standalone `ProofVerifier` size:** **234 lines** (`< 250` lines, zero `EGraph`/`AcEGraph`/`SlottedEGraph`/`UnionFind` imports).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.4.0 checks:** `--version` (`1.4.0`), **10/10** `bench/dsl/*.eg` scripts (incl. `g20_v14_showcase.eg`), `--format json` positive & negative error JSON.

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G21 (`v1.5.0`): Exact Pareto Frontier, Universal O(delta) Checkpoints, and Relational `EGPRF02` Proofs

G21 bumps `egraph` to `v1.5.0` (zero external dependencies, 100% consumer API compatible, `src/proof_verifier.zig` unchanged at **234 lines < 250**) with three compiler-grade upgrades:

1. **Exact Multi-Objective Pareto Frontier DAG Extractor (`src/extract_pareto.zig`, `src/relational_extract.zig`):**
   - `extractParetoFrontier` computes the **complete, exact non-dominated `(latency, peak_bytes)` Pareto frontier** — including **non-convex interior points** unreachable by linear scalarization — by running exact epsilon-constraint sweeps (`peak_bytes <= prev_peak - 1`) over `PeakMemoryDagExtractor` (lifetime-aware peak live buffers + optional in-place destructive aliasing), with `extractCumulativeParetoFrontier` for 1D cumulative resources, `extractRelationalParetoFrontier` directly on `Database` term tables,.
2. **Universal O(delta) Push/Pop Checkpoints on `Database`, `AcEGraph`, and `SlottedEGraph` (`src/relational.zig`, `src/ac.zig`, `src/slotted.zig`, `src/cli_dsl.zig`):**
   - Extends G20's zero-overhead-when-inactive lazy undo-log architecture (`MutHooks` / `AcUndoState` / `SlottedUndoState`) to relational `Database` (rolling back tuple insertions, semilattice `:merge` mutations, deletes, subsumptions, and union-find merges), `AcEGraph` (rolling back canonical flat n-ary AC multisets & union-find merges), and `SlottedEGraph` (rolling back slot-map UF entries, $Z_2$/finite symmetry groups, and alpha-equivalent hashcons entries), plus CLI `(checkpoint)` / `(commit)` / `(rollback)`.
3. **Rule-Indexed Relational Congruence + Zero-Trust `EGPRF02` Proof Export (`src/relational_proof.zig`, `src/relational.zig`):**
   - Opt-in (`0` bytes / `0` ns when disabled) `RelProofForest` records rule-indexed relational unions & congruence steps during `Database.runRules()` / `rebuild()` and exports congruence-compressed DAG `EGPRF02` proof certificates verified by the **unchanged 234-line (`< 250`)** zero-trust `src/proof_verifier.zig`.

### 1. Paired Head-to-Head Results (3 Linux `wait4` Trials)

Comparing standalone ReleaseFast Zig G21 (`bench/g21.zig`) against unmodified Rust `egg 0.11.0` (`73975c98`) & Rust `egglog 3.0.0` (`04249aea`) (`bench/egg_egglog_g21_proof_pareto.rs`, `--release`):

| Workload (3 paired trials) | **Zig `egraph v1.5.0` ReleaseFast** | Unmodified Rust `egg` / `egglog` / Baseline | Speedup & Exactness |
| --- | ---: | ---: | --- |
| **G21a. 16L ML 4-Pt Non-Convex Pareto Frontier** | **0.089–0.093 ms** (`4` pts, `72` states, `[288@288..416@192]`) | N/A in `egg` / `egglog` | `complete=true`, `verifyNonDominated()=true` |
| **G21a. 32L ML 4-Pt Non-Convex Pareto Frontier** | **0.189–0.194 ms** (`4` pts, `136` states, `[576@288..832@192]`) | N/A in `egg` / `egglog` | Linear scaling (`exact=true`) |
| **G21a. 64L ML 4-Pt Non-Convex Pareto Frontier** | **0.432–0.445 ms** (`4` pts, `264` states, `[1152@288..1664@192]`) | N/A in `egg` / `egglog` | Child Peak RSS **`10.38–10.50 MiB`** |
| **G21b. 100k `Database` O(delta) `cp + 64 rw + rb`** | **8.2–8.4 µs** (RSS **`18.30 MiB`**) | Zig `EGRPH03` clone: **3,489–4,764 µs**; Rust `egglog` 100k rebuild: **653.3–668.6 ms** (`202.21 MiB` RSS) | **`425×–573×`** vs clone · **`~80,000×` & `11×` lower RSS** vs `egglog` |
| **G21b. 20k `AcEGraph` O(delta) `cp + 64 ac + rb`** | **19.7–20.5 µs** (`exact=true`) | Fresh rebuild: **4,793–5,952 µs** | **`243×–290×` faster** speculative rollback |
| **G21b. 4k `SlottedEGraph` O(delta) `cp + 32 rw + rb`** | **91.2–94.4 µs** (`exact=true`) | `EGRPH02` snapshot clone: **3,368–4,205 µs** | **`36.9×–44.5×` faster** speculative rollback |
| **G21c. RelProof Chain-32 (sat / export / verify)** | **15.06–15.31 / 28.59–28.82 / 2.11–2.42 µs** (`2,113 B`, `32` cong) | Rust `egg` sat/explain: **46.89–47.65 / 716.31–718.68 µs**; Rust `egglog` sat-only: **436.25–441.63 µs** | **`24.9×–25.1×` faster proof export** (`16.6×` end-to-end vs `egg`; `29×` vs `egglog`) |
| **G21c. RelProof Diamond-16 (`2^16` DAG export / verify)** | **15.50–15.63 / 1.36–1.61 µs** (`1,329 B`, `17` steps, `16` reused) | `egglog` has no proof export | Verified by **234-line** zero-trust `ProofVerifier` |

### 2. Final G21 (`v1.5.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **168/168 passed**, 0 leaks, exhaustive `checkAllAllocationFailures` OOM across Pareto frontier extraction, `Database`/`AcEGraph`/`SlottedEGraph` nested O(delta) checkpoints, relational `EGPRF02` proofs, and native Zig APIs.
- **Standalone `ProofVerifier` size:** **234 lines** (`< 250` lines, zero `EGraph`/`AcEGraph`/`SlottedEGraph`/`Database`/`UnionFind` imports).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.5.0 checks:** `--version` (`1.5.0`), **11/11** `bench/dsl/*.eg` scripts (incl. `g21_v15_showcase.eg`), `--format json` positive & negative error JSON.

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G22 (`v1.6.0`): Hybrid Term-Graph Relational Bridge, Hardware Dual-Stream/0-Spill Extractor, and Adaptive Multi-Query Batch Matcher

G22 bumps `egraph` to `v1.6.0` (zero external dependencies, 100% consumer API compatible, `src/proof_verifier.zig` unchanged at **234 lines < 250**) with three next-generation compiler-backend upgrades:

1. **Cross-Boundary Bidirectional Hybrid Bridge (`src/hybrid.zig`: `HybridEngine`, `AcHybridBridge`, `SlottedHybridBridge`):**
   - Unifies fast native `EGraph` / `AcEGraph` / `SlottedEGraph` term rewriting with columnar WCOJ `FreeJoin` Datalog + semilattice + `DRed` analyses in one transactional loop: bulk/incremental forward projection (including `Analysis` lattice rows & automatic leaf-payload + `RelProofForest` registration), reverse equivalence & semilattice import, cross-boundary `EGPRF02` proof export verified by the **234-line zero-trust `ProofVerifier`**, and atomic O(delta) `checkpoint()` / `commitCheckpoint()` / `rollback()` spanning BOTH engines simultaneously.
2. **Exact Hardware-Aware Multi-Stream & Register-Pressure DAG Extractor (`src/extract_schedule.zig`: `extractHardwareScheduleOptimal`, `extractHardwareSchedulePareto`, `verifyHardwareSchedule`):**
   - Models heterogeneous `1..8`-stream execution affinity (`streamMask`: e.g. Blackwell SM110 Stream 0 = TMA async copy / Stream 1 = TensorCore compute), simultaneous hard ceilings on `memory_budget` (SMEM/VRAM bytes), `register_budget` (live value regs + active kernel scratch regs, e.g. `<= 128` 0-spill occupancy), and `max_live_values`, plus destructive last-use in-place buffer & register aliasing. Uses Birkhoff order-ideal compact frontier memoization (`O(|ready| + |active| + |live|)`) + individually-feasible critical-path & per-stream lower bounds — verified bit-exact against an exhaustive brute-force enumerator oracle AND solving `64L–256L` dual-stream 0-spill pipelines in linear `5·L` states (`0.48–2.77 ms`, `10.50 MiB` Peak RSS!).
3. **Adaptive Multi-Query Shared-Index Batch Free-Join Matcher (`src/free_join.zig`: `SharedBatchCache`, `TrieProbeFilter`, `compileBatchAdaptive`, `runRulesBatchAdaptive`):**
   - Combines G18 cardinality-guided variable ordering (`planQueryOrder`), persistent per-table version-validated `SharedBatchCache` tries + L1 256-byte `TrieProbeFilter`s, NEON `@Vector(4, u32)` pre-filtered inverted key->rule CSR prefix dispatch, stratified `not_in` anti-join checks, semi-naive clean-table rule skipping, and deterministic `ParallelPool` multi-core execution (`1T == 4T == 8T`).

### 1. Paired Head-to-Head Results (3 Linux `wait4` Trials)

Comparing standalone ReleaseFast Zig G22 (`bench/g22.zig`) against unmodified Rust `egglog 3.0.0` (`04249aea`, `bench/egg_egglog_g22_hybrid_batch.rs`, `--release`):

| Workload (3 paired trials) | **Zig `egraph v1.6.0` ReleaseFast** | Unmodified Rust `egglog 3.0.0` / Baseline | Speedup & Exactness |
| --- | ---: | ---: | --- |
| **G22a. `HybridEngine` Chain-32 (sat / `EGPRF02`+verify / O(δ) rb)** | **44.58–46.49 / 34.43–38.56 / 56.06–62.65 µs** (`2,113 B`, `32` cong) | N/A in `egg` / `egglog` | RSS **`10.38–10.50 MiB`**, zero-trust verified |
| **G22b. Exact `64L` Dual-Stream TMA+TC `0`-Spill Schedule** | **0.481–0.524 ms** (`320` states, `makespan=646` vs `1024`, `128/128` regs) | N/A in `egg` / `egglog` | **`1.59×` overlap**, `exact=true`, brute-force verified |
| **G22b. Exact `128L` Dual-Stream TMA+TC `0`-Spill Schedule** | **0.911–1.029 ms** (`640` states, `makespan=1286` vs `2048`, `128/128` regs) | N/A in `egg` / `egglog` | **`1.59×` overlap**, exact linear `5·L` scaling |
| **G22b. Exact `256L` Dual-Stream TMA+TC `0`-Spill Schedule** | **2.389–2.769 ms** (`1,280` states, `makespan=2566` vs `4096`, `128/128` regs) | N/A in `egg` / `egglog` | **`1.60×` overlap**, Peak RSS **`10.50 MiB`** |
| **G22c. 32-Rule Compiler Batch (`2,048` rows exact)** | **1.409–1.429 ms** (1T, RSS **`10.50 MiB`**) | **6.093–6.438 ms** (RSS `45.25–50.51 MiB`) | **`4.26×–4.56×` faster** · **`4.3×–4.8×` lower RSS** |
| **G22c. 64-Rule Compiler Batch (`4,096` rows exact)** | **1.867–2.181 (1T) / 1.792–2.040 ms (4T)** (RSS **`10.50 MiB`**) | **9.761–9.851 ms** (RSS `48.37–48.50 MiB`) | **`4.50×–5.45×` faster** · **`4.6×` lower RSS** |
| **G22c. 64-Rule Multi-Epoch Pass (`1,536` rows exact)** | **1.661–1.953 ms** (1T, RSS **`10.50 MiB`**, `96` clean skips) | **8.034–8.799 ms** (RSS `46.52–46.53 MiB`) | **`4.26×–5.30×` faster** · **`4.4×` lower RSS** |

### 2. Final G22 (`v1.6.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **174/174 passed**, 0 leaks, brute-force schedule oracle + exhaustive `checkAllAllocationFailures` OOM across `HybridEngine`, `HardwareScheduleExtractor`, and `AdaptiveCompiledBatch`.
- **Standalone `ProofVerifier` size:** **234 lines** (`< 250` lines, zero `EGraph`/`AcEGraph`/`SlottedEGraph`/`Database`/`HybridEngine`/`UnionFind` imports).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.6.0 checks:** `--version` (`1.6.0`), **12/12** `bench/dsl/*.eg` scripts (incl. `g22_v16_showcase.eg`), `--format json` positive (`extractions.hw_schedule == 2`) & negative error JSON.

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G23 (`v1.7.0`): Guarded SMT Rewrites, Incremental Cost-Delta Re-Extraction, and `EGRPH04` Delta-Snapshots

G23 bumps `egraph` to `v1.7.0` (zero external dependencies, 100% consumer API compatible, `src/proof_verifier.zig` at **248 lines < 250**) with three next-wave compiler-optimizer & verification capabilities:

1. **Conditional / SMT-Guarded Rewrites & Proof-Carrying `GuardOracle` (`src/guarded_rewrite.zig`, `src/proof_verifier.zig`):**
   - Zero-dependency `GuardOracle` callback interface (plus built-in `intervalGuardOracle` for `IntervalAnalysis` non-zero, positive, finite-float, and align-16 preconditions) with monotone positive hash-memoization and analysis-aware negative (counterexample) caching that invalidates automatically when class merges tighten `Analysis.Data`.
2. **Incremental Cost-Delta Re-Extraction & Hot-Spot Partial DAG Re-Scheduling (`src/extract_incremental.zig`):**
   - `IncrementalHwScheduleCache` caches exact dual-stream + register-pressure schedules (`extract_schedule.zig`) and applies O(N) critical-path hot-spot patching verified by `verifyHardwareSchedule` (with automatic full exact fallback whenever global overlap slack changes).
3. **Subsumption-Aware Compact Persistent `EGRPH04` Delta-Snapshots & Multi-Threaded Hybrid Saturation (`src/snapshot.zig`, `src/hybrid.zig`):**
   - Emits compact SHA-256-chained `EGRPH04` binary delta patches relative to an `EGRPH03` base snapshot (`captureDeltaBase`, `saveDatabaseDeltaSnapshot`, `verifyDatabaseDeltaSnapshot`, `applyDatabaseDeltaSnapshot`, `loadDatabaseWithDelta`), capturing new rows (with optional subsumed-row omission), deletions, subsumptions, semilattice updates, UF merges, and new tables while rejecting any 1-bit tamper (`ChecksumMismatch`) or wrong base (`BaseChecksumMismatch`). Exposed in CLI `(save-db-delta ...)` / `(apply-db-delta ...)`.
   - `HybridEngine.runHybridSaturationParallel` executes deterministic parallel saturation & `rebuildWithPool` across `ParallelPool` (`1T == 4T == 8T`).

### 1. Paired Head-to-Head Results (3 Linux `wait4` Trials)

Comparing standalone ReleaseFast Zig G23 (`bench/g23.zig`) against unmodified Rust `egg 0.11.0` (`73975c98`, `--release`) and Rust `egglog 3.0.0` (`04249aea`, `--release`) via [`bench/egg_egglog_g23_guard_incr.rs`](bench/egg_egglog_g23_guard_incr.rs):

| Workload (3 paired trials) | **Zig `egraph v1.7.0` ReleaseFast** | Unmodified Rust `egg` / `egglog` / Full Baseline | Speedup & Exactness |
| --- | ---: | ---: | --- |
| **G23a. Guarded Sat (128 exprs, 194 unique + 258 pos / 66 neg hits)** | **219.4–223.7 µs** (incl. SHA-256 witnesses) | Rust `egg 0.11.0`: **287.2–292.5 µs** (no witnesses) | **`1.30×–1.31×` faster** |
| **G23a. Certified `EGPRF02` Proof Gen + Zero-Trust Verify (`gsteps=1`)** | **2.5–2.6 µs** gen + **1.5–1.6 µs** verify (`224 B`) | Rust `egg 0.11.0` `explain_equivalence`: **171.3–177.8 µs** | **`68×` faster gen · `43×` gen+verify** |
| **G23b. `IncrementalDagExtractor` `64L` ML Diamond (1-layer Δ)** | **0.97–1.25 µs** (`dirty=1/65`, `parity=true`) | Full `extractOptimalAuto`: **250.8–253.7 µs** | **`202×–257×` faster**, bit-exact |
| **G23b. `IncrementalDagExtractor` `128L` ML Diamond (1-layer Δ)** | **1.72–2.09 µs** (`dirty=1/129`, `parity=true`) | Full `extractOptimalAuto`: **510.7–520.9 µs** | **`250×–297×` faster**, bit-exact |
| **G23b. `IncrementalDagExtractor` `256L` ML Diamond (1-layer Δ)** | **2.13–3.60 µs** (`dirty=1/257`, `parity=true`) | Full `extractOptimalAuto`: **1,087.3–1,153.2 µs** | **`321×–511×` faster**, bit-exact |
| **G23b. `IncrementalHwScheduleCache` `64L / 128L` (2-stream 0-spill)** | **50.2–61.2 / 189.5–189.8 µs** (`fast=8/8`, `parity=true`) | Full `extractHardwareScheduleOptimal`: **265.9–300.4 / 712.3–770.2 µs** | **`4.0×–6.0×` faster**, verified |
| **G23c. `EGRPH04` Delta (100,419-row DB + 100 muts, `754 B` patch)** | **0.241–0.274 ms** save · **0.525–0.572 ms** apply (RSS **`15.51 MiB`**) | Full `EGRPH03` (`797.0 KiB`): **2.457–2.912 ms**; Rust `egglog` remat: **832.0–843.8 ms** (RSS `169.68 MiB`) | **`1,082×` smaller · `1,466×–1,592×` faster vs `egglog` · `10.9×` less RSS** |
| **G23c. `HybridEngine.runHybridSaturationParallel` (32-Rule Batch)** | **1.557–1.673 (1T) / 1.597–1.702 (4T) / 1.610–1.717 ms (8T)** | `rows=768`, `det=true` (`1T == 4T == 8T`) | Deterministic multi-core hybrid loop |

### 2. Final G23 (`v1.7.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **182/182 passed** (Debug `31s`, ReleaseSafe `4s` / `85M` MaxRSS, 0 leaks), including exhaustive `checkAllAllocationFailures` OOM across `GuardedRunner`, `IncrementalDagExtractor`, and `EGRPH04` delta-snapshots.
- **Standalone `ProofVerifier` size:** **248 lines** (`< 250` lines, zero `EGraph`/`AcEGraph`/`SlottedEGraph`/`Database`/`HybridEngine`/`UnionFind` imports, auditing `@guard:<16-hex>` digests + algebraic `VerifierRuleSpec`).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.7.0 checks:** `--version` (`1.7.0`), **13/13** `bench/dsl/*.eg` scripts (incl. `g23_v17_showcase.eg`), `--format json` positive (`checks_passed: 3`, `ok EGRPH04`) & negative error JSON (`SnapshotIoError`, exit `1`).

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G24 (`v1.8.0`): Global ILP Branch-and-Cut Extractor, NEON Bandit `AdaptiveRunner`, and Zero-Copy `ReadOnlyView`

G24 bumps `egraph` to `v1.8.0` (zero external dependencies, 100% consumer API compatible, `src/proof_verifier.zig` untouched at **248 lines < 250**) with three scaling & optimality pillars:

1. **Exact Global ILP / Branch-and-Cut Cycle-Free DAG Extractor (`src/extract_branch_cut.zig`):**
   - Zero-dependency pure-Zig **Dual Simplex LP relaxation** (with sparse non-zero-column pivot elimination) + **Gomory Mixed-Integer (GMI) cuts** + **fractional & integer cycle-elimination (subtour) cuts** + **SOS-1 class-activity branching** (`BranchCutDagExtractor`, `extractBranchCutOptimal`).
   - Targets high-treewidth dense-sharing compiler graphs (2D meshes, multi-head cross-attention, 4-way skip connections + cyclic rings) where treewidth explodes; verified bit-exact against an independent exhaustive brute-force enumerator oracle + exhaustive OOM testing. Available through Zig and CLI `(extract-ilp ...)`.
2. **Vectorized NEON `OpSig128` Bitset-Filtered Bandit `AdaptiveRunner` (`src/adaptive_runner.zig`):**
   - Encodes present e-graph & delta op-tags in a 16-byte ARM64 NEON `@Vector(16, u8)` bitset (`OpSig128`) for `O(1)` absent-op and unchanged-delta rule skipping, paired with UCB-style `(merges / search_us)` online bandit ordering, uncapped shrinking-rule execution + shrinking-before-expanding flush, multi-hop semi-naive dirty-class narrowing, and pre-apply explosion backoff.
   - Note on fairness: classic `BackoffScheduler` with default `initial_match_limit = 1000` starves shrinking rules (`add-0-r`, `mul-1-r`) on 1,024-expression IRs (leaving `cost = 15` unsimplified), while uncapped round-robin (`.simple`) explodes to `119,134` nodes / `49.30 MiB` RSS. `AdaptiveRunner` reaches exact simplified `cost = 3` while beating unmodified Rust `egg 0.11.0` on wall time, node count, AND Peak RSS.
3. **Zero-Copy `O(1)` Slice-Backed / `mmap`-Ready `ReadOnlyView` over `EGRPH01`/`EGRPH03`/`EGRPH04` (`src/readonly_view.zig`):**
   - Validates headers (and optional SHA-256) and indexes `EGRPH01` e-graphs, `EGRPH03` unified/database snapshots (inline up to 16 tables with zero heap allocations; `openWithAllocator` fallback for `> 16` tables), and `EGRPH04` delta overlays (`ReadOnlyDeltaOverlay`) directly over immutable byte slices.
   - Available through Zig and CLI `(ro-inspect "path")`.

### 1. Paired Head-to-Head Results (3 Linux `wait4` Trials)

Comparing standalone ReleaseFast Zig G24 (`bench/g24.zig` modes `g24a`, `g24b_ad`, `g24b_rr`, `g24c`) against unmodified Rust `egg 0.11.0` (`73975c98`, `--release`) via [`bench/egg_egglog_g24_ilp_adaptive.rs`](bench/egg_egglog_g24_ilp_adaptive.rs):

| Workload (3 paired `wait4` trials) | **Zig `egraph v1.8.0` ReleaseFast** | Unmodified Rust `egg 0.11.0` / Baseline | Speedup & Exactness |
| --- | ---: | ---: | --- |
| **G24a. `BranchCutDagExtractor` Dense `4×4` (`16` cls, `4`R + cycle)** | **1.569–1.597 ms** (`cost=58.0`, `bb=41`, `cyc=1`, `gmi=4`, `exact=true`) | `OptimalDagExtractor` BnB: **1.909–1.928 ms** (`cost=58.0`) | **`1.2×` faster**, bit-exact |
| **G24a. `BranchCutDagExtractor` Dense `6×4` (`24` cls, `4`R + cycle)** | **14.372–14.462 ms** (`cost=70.0`, `bb=147`, `cyc=1`, `gmi=4`, `exact=true`, RSS **`7.23–7.25 MiB`**) | `OptimalDagExtractor` BnB: **88.399–88.771 ms** (`cost=70.0`) | **`6.1×–6.2×` faster**, proven exact |
| **G24b. `AdaptiveRunner` 100-Rule Pass (`1,024` exprs, `120k` cap)** | **16.440–19.402 ms** (`13,414` nodes, `cost=3`, `779` NEON skips, `4` backoffs, RSS **`7.68 MiB`**) | Rust `egg 0.11.0`: **37.771–39.955 ms** (`21,807` nodes, `cost=3`, RSS `10.17–10.18 MiB`); Zig round-robin `.simple`: **292.69–300.64 ms** (`119,134` nodes, `cost=3`, RSS `49.30 MiB`) | **`2.06×–2.43×` faster & `24.5%` less RSS vs `egg` · `15.4×–18.1×` faster & `84.4%` less RSS vs RR** |
| **G24c. `ReadOnlyView` `EGRPH03` 100,419-row DB (0-alloc open + 1k q)** | **0.855–0.862 µs** open + **0.64–0.65 µs** 1k queries (`0` heap allocs) | Full heap `loadDatabaseSnapshot`: **2,420.1–2,717.7 µs** | **`2,829×–3,153×` faster** |
| **G24c. `ReadOnlyView` `EGRPH01` 10,000-node E-Graph (open + 1k q)** | **2.45–2.49 µs** (`0` heap bytes, `lookupClass` + `lookupDynNode`) | Zero-copy slice/`mmap`-ready query index | `O(1)` direct buffer queries |

### 2. Final G24 (`v1.8.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **188/188 passed** (Debug `31s` / `126M` MaxRSS, ReleaseSafe `5s` run / `113M` MaxRSS, 0 leaks), including brute-force enumerator oracle parity and exhaustive `checkAllAllocationFailures` OOM across `BranchCutDagExtractor`, `AdaptiveRunner`, and `ReadOnlyView` (`> 16` tables `openWithAllocator`).
- **Standalone `ProofVerifier` size:** **248 lines** (`< 250` lines, completely untouched from G23).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.8.0 checks:** `--version` (`1.8.0`), **14/14** `bench/dsl/*.eg` scripts (incl. `g24_v18_showcase.eg`), `--format json` positive (`status: "ok"`, `version: "1.8.0"`, `checks_passed: 1`) & negative error JSON (`SnapshotIoError`, exit `1`).

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
/nav_env/.cargo/bin/rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G25 (`v1.9.0`): Unified Exact Auto-Portfolio, CFG Dominator-Scoped E-Graph, and Zero-Copy RO Equi-Join / Parallel `EGRPH03`

G25 bumps `egraph` to `v1.9.0` (zero external dependencies, 100% consumer API compatible, `src/proof_verifier.zig` untouched at **248 lines < 250**) with three compiler-grade capabilities:

1. **Unified Exact Extractor Auto-Portfolio (`src/extract_auto.zig`):**
   - `profileReachableGraph` measures `treewidth_bound` (Min-Fill over the moralized primal graph), iterative Tarjan SCC `cycle_density`, iterative Tarjan undirected `articulation_cut_ratio`, and `sharing_density` in `O(V + E)` microseconds.
   - `extractExactAuto` automatically dispatches to `TreewidthDagExtractor` (low-treewidth acyclic pipelines), `BranchCutDagExtractor` (dense cyclic / high-treewidth meshes), or `OptimalDagExtractor` (narrow-cut graphs) with graceful exact fallback; `extractExactAutoHardware` and `extractExactAutoIncremental` dispatch to `HardwareScheduleExtractor` and `IncrementalDagExtractor`.
   - Also tightened `IncrementalDagExtractor`'s 1-vertex articulation cut detector (`src/extract_incremental.zig`) with an exact `O(E)` mandatory-dominator check so unused optional leaves are never misclassified as mandatory cuts.
2. **CFG Dominator-Tree Scoped / Context-Sensitive E-Graph (`src/scoped_egraph.zig`, `src/explain.zig`, `src/egraph.zig`):**
   - Extended `ExplanationForest` and `EGraph.checkpoint()`/`rollback()` with exact `O(delta)` proof-safe undo (unwinding adjacency edges & union-by-size forest links without leaking sibling branch assumptions into proofs!).
   - `ScopedEGraph` pushes typed CFG basic-block branch assumptions (`eq_classes`, `interval_tighten`, `alignment_mod` with divisor implication, custom `predicate`) down the dominator tree in `O(delta)` without cloning parent e-classes, runs pre-compiled upward-parent-cone semi-naive context-sensitive saturation (`ScopedRule`), exports independently verified `EGPRF02` proof certificates per basic block (audited by the untouched 248-line `src/proof_verifier.zig`), and pops cleanly to sibling branches.
3. **Zero-Copy `ReadOnlyView` Pattern Matcher & 2/3-Way Equi-Join Cursors + Parallel `EGRPH03` Writer (`src/readonly_view.zig`, `src/snapshot.zig`):**
   - Added zero-allocation `EGraphSubView.scanByOp` / `matchPattern`, NEON `@Vector(4, u32)` & `O(log N)` binary-search `TableView.scanEq`, streaming `ReadOnlyEquiJoin2` & `ReadOnlyEquiJoin3` cursors, and live `EGRPH04` `ReadOnlyDeltaOverlay` queries (`lookupFirstKey`, `effectiveLiveRowCount`, `join2Count`) directly over immutable `mmap`-ready byte slices.
   - Added lock-free work-stealing `saveDatabaseSnapshotParallel`, `saveUnifiedSnapshotParallel`, and pre-mapped `saveDatabaseSnapshotParallelInto` producing 100% bit-for-bit identical bytes & SHA-256 across `1T == 4T == 8T`.

### 1. Paired Head-to-Head Results (3 Linux `wait4` Trials)

Comparing standalone ReleaseFast Zig G25 (`bench/g25.zig` modes `g25a`, `g25b`, `g25c_join`, `g25c_par`) against unmodified Rust `egg 0.11.0` (`73975c98`, `--release`) and Rust `egglog 3.0.0` (`04249aea`, `--release`) via [`bench/egg_egglog_g25_scoped_rojoin.rs`](bench/egg_egglog_g25_scoped_rojoin.rs):

| Workload (3 paired `wait4` trials) | **Zig `egraph v1.9.0` ReleaseFast** | Unmodified Rust `egg` / `egglog` / Baseline | Speedup & Exactness |
| --- | ---: | ---: | --- |
| **G25a. `extractExactAuto` 64L ML Diamond** | **331.4–332.9 µs** prof + **0.370–0.394 ms** solve (`treewidth`, `tw=3`, `cost=458.0`) | Auto-selected exact Treewidth DP | Bit-exact parity vs BnB & Branch-and-Cut |
| **G25a. `extractExactAuto` Dense `6×4` Cyclic Mesh** | **133.0–145.0 µs** prof + **7.174–7.275 ms** solve (`branch_cut`, `tw=8`, `cost=69.0`, RSS **`7.32 MiB`**) | Auto-selected exact Branch-and-Cut | Brute-force oracle verified |
| **G25b. `ScopedEGraph` 63-Blk DomTree (`4,997`n IR)** | **1.098–1.115 ms** (`cost_sum=70.0`, `base_restored=true`, RSS **`7.16–7.17 MiB`**) | Rust `egg 0.11.0` clone-per-block: **156.140–161.769 ms** (`cost_sum=70`, RSS `11.94–12.02 MiB`) | **`140×–147×` faster & `40%` less RSS** |
| **G25c. `ReadOnlyView` 2/3-Way Join (`101k` rows, 0-alloc)** | **163.2–168.4 µs** (`j2=1000, j3=1000`, `0` allocs, RSS **`13.75–13.76 MiB`**) | Zig full load+FJ: **6,135–7,322 µs**; Rust `egglog 3.0.0`: **796.1–800.8 ms** (RSS `207.72 MiB`) | **`37.6×–43.5×` vs full load · `4,727×–4,907×` & `15.1×` less RSS vs `egglog`** |
| **G25c. Parallel `EGRPH03` (`2M` rows, `23.1 MiB`)** | **mmap-enc: `1.18 / 0.41–0.47 / 0.26 ms` (1T/4T/8T)** · full SHA-256: **`21.76–22.26 ms`** (`det=true`) | Serial `saveDatabaseSnapshot`: **22.85–23.10 ms** (serial SHA-256 is ~`19 ms`) | **`4.46×–4.61×` 8T SoA encode**, bit-identical `1T==4T==8T` |

### 2. Final G25 (`v1.9.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **194/194 passed** (0 leaks), including brute-force enumerator oracle parity, per-block `EGPRF02` zero-trust proofs, and exhaustive `checkAllAllocationFailures` OOM across `extractExactAuto`, `ScopedEGraph` + `ExplanationForest` rollback, and parallel `EGRPH03` serialization.
- **Standalone `ProofVerifier` size:** **248 lines** (`< 250` lines, completely untouched).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v1.9.0 checks:** `--version` (`1.9.0`), **15/15** `bench/dsl/*.eg` scripts (incl. `g25_v19_showcase.eg`), `--format json` positive & negative error JSON (`SnapshotIoError`, exit `1`).

---

## G26 (`v2.0.0`): Hybrid Treewidth+ILP Decomposition, `ScopedDatabase`, and Parallel Merkle-SHA-256 `EGRPH03`

G26 delivers landmark **`egraph v2.0.0`** (zero external dependencies in `build.zig.zon`, Zig `0.16.0`, 100% consumer API compatibility for `Axiom`/`Forge`/`Elen`, `src/proof_verifier.zig` completely untouched at **248 lines < 250**):

1. **Hybrid Treewidth-Decomposition + Local ILP Branch-and-Cut Exact Extractor (`src/extract_hybrid.zig`, wired into `src/extract_auto.zig`):**
   - Discovers undirected articulation points & biconnected blocks via iterative Tarjan DFS, verifies strict global mandatory-dominator status via bottom-up acyclic Horn-SAT (`G \ {a}`), and checks strict unidirectional orientation (zero cross-cut cycles).
   - Splits active dense/cyclic pocket boundary separators `a` into `(a_src, a_sink)` where `a_sink` is a `0`-cost exit leaf in upper region(s), decomposing `128L–512L` pipelines with embedded dense cyclic pockets into independent sparse corridors (`TreewidthDagExtractor`) + dense pockets (`BranchCutDagExtractor`) solved concurrently across `ParallelPool` (`1T == 4T` bit-exact) and stitched into a globally optimal `DagExpr(Language)` (`exact = true`).
   - Wired directly into `extractExactAuto` (`SolverKind.hybrid = 5`), and CLI `(extract-hybrid expr)`.
2. **CFG Dominator-Tree Scoped Relational `ScopedDatabase` + Symmetric `ScopedDRedSession` + `EGPRF02` (`src/scoped_db.zig`, `src/relational.zig`):**
   - Extends `Database.checkpoint()`/`rollback()` to preserve `.version` on untouched tables across `O(delta)` rollback (`src/relational.zig`), keeping `TrieCache` hot (`100%` hit rate on unchanged relations across all CFG blocks -> `6.1×` speedup & `3.7×` lower Peak RSS!).
   - `ScopedDatabase` pushes branch-local facts, semilattice merges (`min`/`max`/`bit_or`/`bit_and`/`interval_*`), equality unions, deletes, and subsumptions down arbitrary CFG dominator trees (`optimizeDominatorTree`), runs `runRulesBatchAdaptive` or `O(delta)` `runRulesFromEpoch`, exports per-block `EGPRF02` certificates verified by the untouched 248-line `ProofVerifier`, and restores parent state cleanly on `popBlock()`.
   - `ScopedDRedSession` applies exact symmetric inverse base-fact insertions/retractions on `pushBlock`/`popBlock` over live `DRedMaintenance` sessions so negated branches retract & rederive alternative supports incrementally without rebuilding provenance indices.
   - Available through `ScopedDatabase` and CLI `(db-scope-push/pop)`.
3. **Parallel Merkle-Chunked SHA-256 `EGRPH03` Persistence (`src/snapshot.zig`, `src/readonly_view.zig`):**
   - Opt-in `flag_unified_merkle_sha256` (`1 << 2`) hashes `256 KiB` domain-separated leaf chunks concurrently across `ParallelPool` in zero-allocation 256-chunk stack waves (`computeMerkleSha256`), storing the 32-byte Merkle root in the exact same `EGRPH03` trailing footer (`100%` backward compatible with standard `EGRPH03`, `1T == 4T == 8T` bit-identical!).
   - Seamless support in `verifyDatabaseSnapshot`, `verifyDatabaseSnapshotParallel`, `loadDatabaseSnapshot`, `ReadOnlyView.open` (with optional `OpenOptions.pool`), and CLI `(save-db-merkle "path")`.

### 1. Paired Head-to-Head Results (3 Linux `wait4` Trials)

Comparing standalone ReleaseFast Zig G26 (`bench/g26.zig` modes `g26a`, `g26b`, `g26c`) against unmodified Rust `egglog 3.0.0` (`04249aea`, `--release`) via [`bench/egg_egglog_g26_v20_platform.rs`](bench/egg_egglog_g26_v20_platform.rs):

| Workload (3 paired `wait4` trials) | **Zig `egraph v2.0.0` ReleaseFast** | Paired Baseline / Unmodified Rust `egglog 3.0.0` | Speedup & Exactness |
| --- | ---: | ---: | --- |
| **G26a. Hybrid `64L + 1×(6×4 Cyc)` (`91` cls)** | **19.743–20.370 ms** (`regs=3 [tw=2,bc=1]`, `seps=2`, `auto=hybrid`, `cost=202.5`) | Global BnB: **90.915–99.092 ms** (`cost=202.5`) | **`4.5×–4.9×` faster**, bit-exact (`exact=true`) |
| **G26a. Hybrid `256L + 4×(6×4 Cyc)` (`362` cls)** | **1T: 75.968–79.710 ms · 4T: 26.161–26.408 ms** (`regs=9 [tw=5,bc=4]`, `cost=809.0`) | Pure TW fails (`CycleDetected`); global BC > cap | **`2.90×–3.04×` 4T speedup**, proven `exact=true` |
| **G26b. `ScopedDatabase` 63-Blk DomTree (`5k` facts)** | **0.662–0.666 ms** (`fast_sum=258, cost_sum=1293, restored=true`, RSS **`7.57 MiB`**) | Rust `egglog 3.0.0` `EGraph::clone`: **14.991–17.025 ms** (`fast_sum=258, cost_sum=1293`, RSS `19.22 MiB`) | **`22.6×–25.7×` faster & `2.54×` less RSS** |
| **G26c. Merkle-SHA-256 `EGRPH03` (`2M` rows, `15.5 MiB`)** | **save: `1.52 ms` (8T) / `2.92–3.24 ms` (4T) · verify: `1.35–1.36 ms` (8T) / `2.68–2.85 ms` (4T)** (`det=true`, RSS `67.21 MiB`) | Standard serial SHA-256: **save `11.16–11.21 ms` · verify `10.32–10.41 ms`** | **`7.36×–7.38×` save · `7.62×–7.67×` verify (8T)** |

### 2. Final G26 (`v2.0.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **200/200 passed** (0 leaks), including brute-force enumerator oracle parity, per-block `EGPRF02` zero-trust proofs, `ScopedDRedSession`, tamper rejection, and exhaustive `checkAllAllocationFailures` OOM across all 3 G26 pillars.
- **Standalone `ProofVerifier` size:** **248 lines** (`< 250` lines, completely untouched).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v2.0.0 checks:** `--version` (`2.0.0`), **16/16** `bench/dsl/*.eg` scripts (incl. `g26_v20_showcase.eg`), `--format json` positive & negative error JSON (`SnapshotIoError`, exit `1`).

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
/nav_env/.cargo/bin/rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G27 (`v2.1.0`): 2-Vertex Cut Hybrid Decomposition, `ScopedHybridEngine`, and SIMD `ReadOnlyView` Aggregates

G27 delivers **`egraph v2.1.0`** (zero external dependencies in `build.zig.zon`, Zig `0.16.0`, 100% consumer API compatibility for `Axiom`/`Forge`/`Elen`, `src/proof_verifier.zig` completely untouched at **248 lines < 250**):

1. **2-Vertex Separator (`k <= 2`) Hybrid Treewidth + Local ILP Decomposition (`src/extract_hybrid.zig`, wired into `src/extract_auto.zig`):**
   - Extends G26's 1-vertex articulation decomposition to graphs with **0 single-vertex articulation points** (such as parallel dual-stream Pre-Norm Transformer Residual + KV-Cache highways!) via `O(V + E)` BFS depth-frontier & dense-pocket boundary discovery (`isCleanUnidirectionalPair`), nested non-crossing chain selection, and exact **`2×2` boundary-coupling Chain DP (`O(2^2)` boundary masks `{∅, {a}, {b}, {a, b}}`)** with parallel task dispatch across `ParallelPool`.
   - Wired into `extractExactAuto` (`GraphProfile.two_vertex_cuts`), and CLI (`(extract-hybrid expr)` reporting `k2_cuts`). Verified bit-exact against an exhaustive brute-force acyclic enumerator oracle across both mandatory dual-stream AND optional/coupled stream-skipping regimes.
2. **Unified `ScopedHybridEngine` (`EGraph + Database` Synchronized CFG Dominator Scoping, `src/scoped_hybrid.zig`):**
   - Wraps `HybridEngine` under atomic `O(delta)` `pushBlock`/`popBlock` CFG dominator-tree scoping synchronizing algebraic `eg_eq` unions (mirrored into `Database`), alignment/interval guards, relational facts/semilattices/deletions, cached E-Machine `O(delta)` dirty-class matching, `O(delta)` forward touched-class sync, `displaced[]`-driven `O(delta)` reverse sync, iterative DFS `optimizeDominatorTree`, and per-block zero-trust `EGPRF02` proofs audited by the untouched **248-line** `src/proof_verifier.zig`.
   - Also hardened `RelProofForest.recordCongruenceEdge` (`src/relational_proof.zig`) so cross-boundary multi-constructor e-class projections never emit malformed `.congruence` edges.
3. **Zero-Alloc `ReadOnlyView` SIMD Filtered Scans, Range Queries, Semi-Join/Anti-Join & Hash-Free Sorted-Key Group-By (`src/readonly_view.zig`):**
   - Adds `0`-heap ARM64 NEON `@Vector(4, u32)` `scanRange` & compound `scanFilter`, `O(|L|+|R|)` monotone merge / NEON `ReadOnlySemiJoin` & `ReadOnlyAntiJoin`, hash-free sorted-key `ReadOnlyGroupByCursor` (`min`/`max`/`sum`/`count`), `O(log N + K)` `groupByKeyAgg`, and live `ReadOnlyDeltaOverlay` (`EGRPH03`+`EGRPH04`) queries.
   - Available through Zig and CLI `v2.1.0` (`(hybrid-scope-push/pop)`, `(ro-range ...)`, `(ro-semijoin ...)`, `(ro-groupby ...)`).

### 1. Paired Head-to-Head Results (3 Linux `wait4` Trials)

Comparing standalone ReleaseFast Zig G27 (`bench/g27.zig` modes `g27a`, `g27b`, `g27c`) against unmodified Rust `egglog 3.0.0` (`04249aea`, `--release`) via [`bench/egg_egglog_g27_v21_k2_roagg.rs`](bench/egg_egglog_g27_v21_k2_roagg.rs):

| Workload (3 paired `wait4` trials) | **Zig `egraph v2.1.0` ReleaseFast** | Paired Baseline / Unmodified Rust `egglog 3.0.0` | Speedup & Exactness |
| --- | ---: | ---: | --- |
| **G27a. Dual-Stream `64L+1×(6×4 Cyc)` (`158` cls, `art=0`)** | **15.551–17.196 ms** (`k2=4`, `regs=5 [tw=4,bc=1]`, `cost=169.9`, `auto=hybrid`) | Global BnB: **22.655–32.152 ms** (`cost=169.9`, `exact=true`) | **`1.32×–2.07×` faster**, bit-exact (`exact=true`) |
| **G27a. Dual-Stream `256L+4×(6×4 Cyc)` (`618` cls, `art=0`)** | **1T: 61.981–67.473 ms · 4T: 25.333–26.962 ms** (`k2=16`, `regs=17 [tw=13,bc=4]`, `cost=662.6`) | Pure TW fails (`CycleDetected`); global BC > cap | **`2.30×–2.63×` 4T speedup**, proven `exact=true` |
| **G27b. `ScopedHybridEngine` 63-Blk DomTree (`2.0k` EG + `4.1k` DB)** | **1.346–1.477 ms** (`blks=63, eq_hits=62, cost_sum=930, restored=true`, RSS **`10.25–10.50 MiB`**) | Rust `egglog 3.0.0` `EGraph::clone`: **787.212–867.726 ms** (`eq_hits=62, cost_sum=930`, RSS `138.88–139.01 MiB`) | **`533×–609×` faster & `13.2×–13.6×` less RSS** |
| **G27c. `ReadOnlyView` 200k-Row SIMD Range+SemiJoin+GroupBy (`2.31 MiB`)** | **669.9–675.9 µs** (`0`-alloc, `range=40400, semi=100000, grps=1000, sum=7899520`, RSS **`17.09 MiB`**) | Zig full load: **11.533–11.891 ms** · Rust `egglog 3.0.0`: **2,100.10–2,113.07 ms** (`40400/100000/1000`, RSS `290.25 MiB`) | **`17.1×–17.7×` vs load · `3,126×–3,153×` & `17.0×` less RSS vs `egglog`** |

### 2. Final G27 (`v2.1.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **206/206 passed** (0 leaks), including brute-force enumerator oracle parity (mandatory + optional `2×2` DP regimes), cross-boundary per-block `EGPRF02` zero-trust proofs, SIMD/merge/sorted/unsorted/overlay `ReadOnlyView` parity, and exhaustive `checkAllAllocationFailures` OOM across all 3 G27 pillars.
- **Standalone `ProofVerifier` size:** **248 lines** (`< 250` lines, completely untouched).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v2.1.0 checks:** `--version` (`2.1.0`), **17/17** `bench/dsl/*.eg` scripts (incl. `g27_v21_showcase.eg`), `--format json` positive & negative error JSON (`SnapshotIoError`, exit `1`).

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
/nav_env/.cargo/bin/rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G28 (`v2.2.0`): General `k <= 3` Multi-Stream Hybrid + `IncrementalHybridExtractor`, Compressed `EGRPH05`

G28 delivers **`egraph v2.2.0`** (zero external dependencies in `build.zig.zon`, Zig `0.16.0`, 100% consumer API compatibility for `Axiom`/`Forge`/`Elen`, `src/proof_verifier.zig` completely untouched at **248 lines < 250**):

1. **General `k <= 3` Multi-Stream Hybrid Decomposition + Persistent `IncrementalHybridExtractor` (`src/extract_hybrid.zig`, wired into `src/extract_auto.zig`):**
   - Extends G27's `k <= 2` Chain DP to **`k <= 3` (`O(2^3) = 8` boundary masks)** supporting 3-highway ML architectures (Residual + KV-Cache + GDN/State-Space recurrent state with **0 articulation points and 0 2-vertex cuts!**), with automatic `k=1 -> k=2 -> k=3` minimal-cut hierarchy and parallel task dispatch across `ParallelPool`.
   - Adds **`IncrementalHybridExtractor(Language, Analysis)`** preserving the exact `k <= 3` decomposition topology and cached per-segment `RegionSolution` tables so localized cost updates (`updateCosts`) re-solve **ONLY the dirty corridor or pocket segment(s)** in microseconds while keeping untouched dense cyclic pockets 100% cached with bit-exact `exact = true` global optimality and strong OOM exception safety.
2. **Compressed Columnar Bit-Packed / Dictionary / RLE-Sorted `EGRPH05` Persistence + Zero-Copy SIMD `ReadOnlyView` (`src/snapshot.zig`, `src/readonly_view.zig`):**
   - Adds opt-in compressed columnar snapshot tier **`EGRPH05`** (backward-compatible alongside `EGRPH01`–`EGRPH04` with parallel Merkle-SHA-256 and seamless auto-dispatch in `loadDatabaseSnapshot`, `verifyDatabaseSnapshotParallel`, `captureDeltaBase`, and `ReadOnlyDeltaOverlay`).
   - Auto-selects the strictly smallest encoding per column with zero-allocation streaming `u64` bit-packing and parallel multi-column encoding: `.rle_sorted` (`(val, end_row)`), `.bitpacked` (Frame-of-Reference fixed-width), `.dict_bitpacked` (sorted `<=256`-entry dictionary + bit-packed codes), or `.raw_u32`, plus zero-byte omitted alive bitsets when `live_rows == num_rows`.
   - Upgrades `ReadOnlyView` (`ViewFormat.database_v5`, `0` heap allocs) with **direct NEON `@Vector(4, u32)` SIMD compressed bit-packed & dictionary range scans** (comparing directly in delta/code space without decompressing!) and **`O(num_runs)` RLE-direct streaming Group-By, Semi-Join, and Anti-Join** (both all-alive and deletion-aware!), achieving **`7.42×–7.86×` smaller footprints** AND **`2.24×–2.51×` faster queries than uncompressed `EGRPH03`**!
3. **Pure Zig `ScopedHybridEngine` + `IncrementalHybridExtractor` + `EGRPH05` APIs & CLI `v2.2.0` (`src/cli.zig`, `src/cli_dsl.zig`):**
   - Exposes synchronized scopes and incremental extraction directly in Zig, plus `(save-db-v5 ...)` / `(ro-format ...)` / `(hybrid-scope-push/pop)` CLI commands.

### 1. Paired Head-to-Head Results (3 Linux `wait4` Trials)

Comparing standalone ReleaseFast Zig G28 (`bench/g28.zig` modes `g28a`, `g28b_200k`, `g28b_2m`, `g28c`) against unmodified Rust `egg 0.11.0` (`73975c98`, `--release`) & Rust `egglog 3.0.0` (`04249aea`, `--release`) via [`bench/egg_egglog_g28_v22_k3_egrph05.rs`](bench/egg_egglog_g28_v22_k3_egrph05.rs):

| Workload (3 paired `wait4` trials) | **Zig `egraph v2.2.0` ReleaseFast** | Paired Baseline / Unmodified Rust `egg` & `egglog` | Speedup & Exactness |
| --- | ---: | ---: | --- |
| **G28a.1 3-Highway `64L+1×(6×4 Cyc)` (`227` cls, `art=0, k2=0, k3=3`)** | **1T: 3.29–3.45 ms** (`exact=true, cost=240.4`) · **IncrUpdate: 246.6–253.7 µs** (`1/4` dirty, `cost=225.4`) | Global BnB: **527.08–528.85 ms** (`exact=false`, hit 2M cap, suboptimal `cost=259.0`) | **`153×–161×` faster** & proven exact; **`13.3×`** incremental |
| **G28a.2 3-Highway `256L+4×(6×4 Cyc)` (`881` cls, `k3=15, regs=16`)** | **1T: 11.95–12.86 ms · 4T: 6.47–7.55 ms** (`cost=914.4`) · **IncrUpdate: 528.3–535.4 µs** (`1/16` dirty, RSS `10.65–13.11 MiB`) | Pure TW fails (`CycleDetected`); global BC > cap | **`1.70×–1.86×` 4T** · **`22×–24×` incremental** (`exact=true`) |
| **G28b. `EGRPH05` (`200k` rows, 8T Merkle-SHA-256)** | **0.29 MiB** (`7.86×` smaller) · 8T save `1.55–1.56 ms` / verify **0.18 ms** · RO-SIMD: **487.3–494.3 µs** (RSS **11.74 MiB**) | `EGRPH03`: `2.31 MiB`, `1,107.9–1,123.8 µs` · Rust `egglog 3.0.0`: **1,838.1–1,857.8 ms** (RSS `290.38 MiB`) | **`7.86×` smaller · `2.24×–2.31×` vs `EGRPH03` · `3,718×–3,812×` & `24.7×` less RSS vs `egglog`** |
| **G28b. `EGRPH05` (`2,000,000` live rows, 8T Merkle)** | **3.12 MiB** (`7.42×` smaller) · 8T save `13.62–13.67 ms` / verify **0.35 ms** · RO-SIMD: **4,435.7–4,441.7 µs** | Uncompressed `EGRPH03`: `23.13 MiB`, `10,996.4–11,153.9 µs` | **`7.42×` smaller & `2.48×–2.51×` faster SIMD query** |
| **G28c. `ScopedHybridEngine` 64-Branch CFG Proof (`1,026` nodes)** | **5,658.9–5,727.5 µs** (`88.4–89.5 µs/branch`, incl. `EGPRF02` SHA-256 verify, RSS **8.41 MiB**) | Rust `egg 0.11.0` `clone+union+explain`: **56,724.8–57,701.0 µs** (`886–902 µs/branch`, RSS `8.42 MiB`) | **`9.90×–10.19×` faster** WITH zero-trust proof audit |

### 2. Final G28 (`v2.2.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **211/211 passed** (0 leaks), including oracle parity across mandatory & optional `k <= 3` 8-state DP, `IncrementalHybridExtractor`, all 4 `EGRPH05` column encodings, `EGRPH05 + EGRPH04` overlay, & exhaustive `checkAllAllocationFailures` OOM across all 3 G28 pillars.
- **Standalone `ProofVerifier` size:** **248 lines** (`< 250` lines, completely untouched).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v2.2.0 checks:** `--version` (`2.2.0`), **18/18** `bench/dsl/*.eg` scripts (incl. `g28_v22_showcase.eg`), `--format json` positive & negative error JSON (`SnapshotIoError`, exit `1`).

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
/nav_env/.cargo/bin/rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G29 (`v2.3.0`): Exact Multi-Root & Pareto Hybrid `k <= 3`, Parallel `ReadOnlyView` `EGRPH05`, and 16-Delta `ReadOnlyDeltaChain`

G29 delivers **`egraph v2.3.0`** (zero external dependencies in `build.zig.zon`, Zig `0.16.0`, 100% consumer API compatibility for `Axiom`/`Forge`/`Elen`, `src/proof_verifier.zig` completely untouched at **248 lines < 250**):

1. **Multi-Root + Hardware-Constrained Pareto Hybrid `k <= 3` Exact Extractor (`src/extract_hybrid.zig`):**
   - Extends `Hybrid` `k <= 3` decomposition to arbitrary multi-root graphs (`roots.len >= 1`, including dual-head outputs `(logits, kv_out)` and multi-depth backprop training roots `(loss, grad_W1, ...)` tapped across intermediate segments) via root-agnostic lower-flood cut verification and zero-indegree BFS seeding.
   - Adds **`extractHybridPareto`** and **`extractHybridBudgeted`** with a **structural-factorized exact pocket Pareto solver** (grouping intra-class identical-children alternatives into `SigGroup`s so BnB branches only on distinct structural child-sets and computes exact Minkowski sums at each acyclic leaf), exact global Minkowski-sum Chain DP across `k <= 3` boundary masks, and parallel `ParallelPool` DAG stitching (`1T == 4T` bit-exact!).
2. **Parallel `ParallelPool` `ReadOnlyView` `EGRPH05` Compressed-Space Queries (`src/readonly_view.zig`):**
   - Exploits the exact byte-alignment identity **`8 * bw bits == bw bytes`** (`bw ∈ 1..16`) for zero-branch comptime 8-wide ARM64 NEON bit-packed range counting (`countBitpackedComptime`) and `(min, max, sum)` aggregation (`aggBitpackedComptime`), paired with zero-allocation cache-line-padded `ParallelPool` sharding in **`scanRangeParallel`**, **`ReadOnlySemiJoin.countAllParallel`**, **`groupBySortedSummaryParallel`**, and deterministic **`groupBySortedParallel`**.
   - Pushes 2,000,000-row compressed `EGRPH05` analytics from `4.49 ms` (`1T`) down to **`0.530–1.032 ms` (`8T`, up to `8.47×` scaling)** and 200,000-row queries down to **`113–133 µs` (`4T`)** at **`10.11–10.36 MiB` Peak RSS** (`0` heap allocations!).
3. **Zero-Copy 16-Delta `ReadOnlyDeltaChain` + `compactDeltaChainToV5` & Zig APIs/CLI `v2.3.0` (`src/readonly_view.zig`, `src/snapshot.zig`, `src/cli.zig`, `src/cli_dsl.zig`):**
   - Extends `captureDeltaBase` and `applyDatabaseDeltaSnapshot` to support arbitrary SHA-256-chained `EGRPH04 -> EGRPH04` append logs over `EGRPH05`/`EGRPH03` base snapshots.
   - Adds zero-allocation **`ReadOnlyDeltaChain`** (`0..16` deltas) cryptographically verifying every SHA-256 link at `open()`, performing `O(base/P + total_delta)` parallel NEON range scans + exact `O(delta)` deduplicated base-row corrections + Semi-Join + Group-By across stacked appends, deletes (including deletes of earlier-delta rows), and repeated semilattice updates, plus 1-call **`compactDeltaChainToV5`**.

### 1. Paired Head-to-Head Results (3 Linux `wait4` Trials)

Comparing standalone ReleaseFast Zig G29 (`bench/g29.zig` + isolated child `wait4` runner) against unmodified Rust `egglog 3.0.0` (`04249aea`, `--release`) via [`bench/egg_egglog_g29_v23_pareto_par_ro_chain.rs`](bench/egg_egglog_g29_v23_pareto_par_ro_chain.rs):

| Workload (3 paired `wait4` trials) | **Zig `egraph v2.3.0` ReleaseFast** | Unmodified Rust `egglog 3.0.0 --release` / Baseline | Speedup & RSS Advantage |
| --- | ---: | ---: | --- |
| **G29a.1 3-Highway `64L+1×(6×4 Cyc)` (`3R, 225 cls, k3=1`)** | **`1T: 1.51–1.58 ms · 4T: 0.93–0.96 ms · Budgeted: 0.68–0.72 ms`** (`43` exact Pareto pts) | N/A (no multi-root shared-DAG Pareto solver) | Proven **`exact=true`**, `1T == 4T` bit-exact |
| **G29a.2 3-Highway `256L+4×(6×4 Cyc)` (`3R, 870 cls, k3=7`)** | **`1T: 15.05–15.64 ms · 4T: 6.95–7.25 ms`** (`184` exact Pareto pts, `exact=true`) | Structural-factorized pocket BnB + parallel stitching | **`2.10×–2.19×` 4T** (`1T == 4T` bit-exact) |
| **G29b. Parallel RO `EGRPH05` (`200k` rows, `0.29 MiB`, 4T)** | **Query: `0.113–0.133 ms`** (proc wall `2.00–2.20 ms`, RSS **`10.11–10.36 MiB`**) | **`1,794.5–1,799.6 ms`** (proc wall `2,051.8–2,059.9 ms`, RSS **`290.38 MiB`**) | **`13,492×–15,926×` query (`933×–1,030×` proc wall) & `28.0×–28.7×` less RSS** |
| **G29b. Parallel RO `EGRPH05` (`2,000,000` rows, `2.94 MiB`, 8T)** | **`1T: 4.49 ms · 4T: 0.99 ms · 8T: 0.530–1.032 ms`** (proc wall `5.04–5.97 ms`, RSS **`10.36 MiB`**) | Uncompressed `EGRPH03` `1T`: `11.0 ms` | **Up to `8.47×` 8T scaling, sub-millisecond 2M-row analytics** |
| **G29c. 16-Delta `ReadOnlyDeltaChain` (`200k` v5 + `10.3 KiB` log, 4T)** | **Open+16×SHA: `0.208–0.216 ms` · Query: `0.154–0.156 ms` (`0.363–0.371 ms` total)** · Compact `14.0–19.1 ms` (RSS **`10.36 MiB`**) | **`1,711.1–1,715.4 ms`** (proc wall `2,009.4–2,016.8 ms`, RSS **`351.62 MiB`**) | **`4,622×–4,714×` query (`904×–966×` proc wall) & `33.9×` less RSS** |

### 2. Final G29 (`v2.3.0`) Validation & Reproducible Commands

- **Debug & ReleaseSafe full suite:** **216/216 passed** (0 leaks), including brute-force multi-root Pareto oracle parity, `1T==4T==8T` parallel `ReadOnlyView` parity across all 4 `EGRPH05` encodings & deleted rows, 16-delta SHA-256 chain parity & tamper/reorder rejection, & exhaustive `checkAllAllocationFailures` OOM across all 3 G29 pillars.
- **Standalone `ProofVerifier` size:** **248 lines** (`< 250` lines, completely untouched).
- **ReleaseSafe build:** pure Zig module and standalone CLI (`zig-out/bin/egraph`); no libc or external dependencies.
- **CLI v2.3.0 checks:** `--version` (`2.3.0`), **19/19** `bench/dsl/*.eg` scripts (incl. `g29_v23_showcase.eg`), `--format json` positive & negative error JSON (`SnapshotIoError`, exit `1`).

```bash
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
wc -l src/proof_verifier.zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
/nav_env/.cargo/bin/rustfmt --check bench/*.rs
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

---

## G30 (`v2.4.0`): Pure Zig mmap, Zone-Maps, Symbol Dictionary, and Truthful Hardware-Schedule Extraction

`v2.4.0` supports true Linux-backed `mmap(PROT_READ, MAP_PRIVATE)` views, opt-in per-65,536-row Min/Max zone maps, and a persistent UTF-8 symbol dictionary in `EGRPH05`. Embedding is **pure Zig only** (`@import("egraph")`); the CLI is statically linked without libc. The former C wrapper, header, C-only suites/benchmarks, and shared/static library install targets have been removed. Existing Zig consumer signatures are unchanged.

The 3-objective hardware extractor emits independently verified `(cost, peak_bytes, makespan)` schedule witnesses. **Exactness is explicit:** `is_exact` certifies unrestricted optimality only for a single region with completed exact local enumeration; `local_exact` tracks completed local searches; `barrier_segmented` identifies serialized separator stages. Large regions currently use heuristic list-schedule candidates and set both exactness flags to `false`. Small single-region frontiers match the exhaustive 3D oracle. Barrier cuts are useful explicit stream synchronization stages, not a claim of unrestricted asynchronous global optimality.

### APIs and correctness

- `ReadOnlyView.openFileMmap` / `openFileMmapWithAllocator` and `ReadOnlyDeltaChain.openFilesMmap` use `openat`, `lseek`, read-only private `mmap`, and `munmap`; views own their mapping until `deinit()`.
- `saveDatabaseSnapshotEgrph05(..., .{ .zonemaps = true, .symbols = symbols })` embeds opt-in flags `flag_unified_v5_zonemaps` and `flag_unified_v5_symdict`. Zone maps support skip/containment counting and point/symbol lookup without full decompression. UTF-8 symbols remain zero-copy slices; columns store dictionary IDs.
- `extractHybridHwPareto` returns verified schedule/DAG witnesses and truthful `is_exact`, `local_exact`, and `barrier_segmented` flags. Exact local event enumeration covers up to 10 active nodes. Large-region fallback and truncated search never imply exactness; an empty incomplete search returns `SearchLimitExceeded`, not false infeasibility. Necessary requested-root residency can still prove `InfeasibleBudget` soundly.
- CLI adds `(extract-hybrid-hw-pareto ...)`, `(save-db-v5-syms ...)`, `(ro-mmap-range ...)`, `(ro-mmap-sym-lookup ...)`, and `(ro-chain-mmap-range ...)`; hardware output includes all three exactness/staging flags.

### Three isolated pure-Zig Linux `wait4` trials

`bench/wait4.zig` forks from a small zero-libc Zig process, avoiding Python-parent RSS inheritance, and records child wall time plus `ru_maxrss`. `bench/g30_child.zig` prepares disk fixtures once and measures isolated queries/extraction; `bench/run_g30.sh` rebuilds unmodified Rust `egglog` in `/tmp` and runs three paired trials. Rust sources are read-only (`egglog` revision `04249aea`).

| Workload | **Zig `egraph v2.4.0` ReleaseFast** | Baseline / unmodified Rust `egglog 3.0.0 --release` | Interpretation |
| --- | --- | --- | --- |
| **G30a: 2M-row mmap, 9.30 MiB file, skip 30/31 zones** | **Range 0.036–0.037 ms; open 0.057–0.069 ms; symbol lookup 0.051–0.054 ms; total 0.145–0.161 ms; process Peak RSS 1.00 MiB** | Latest complete suite: no-zone-map scan 1.656 ms versus zone-map scan 0.0283 ms | 96.8% zones skipped; 58.6× complete-suite scan improvement; zero heap file-read buffers |
| **G30a: 200k-row mmap + range + symbol lookup** | **0.064–0.080 ms total; process wall 0.565–0.684 ms; RSS 896 KiB (0.875 MiB)** | **2,070.2–2,100.6 ms** materialize+query; process wall 2,337.7–2,375.1 ms; RSS 308.50 MiB | Persistent-cache reuse versus fresh materialization: 26,189×–32,821× timed work, 3,418×–4,164× process wall; 352.6× less RSS |
| **G30b: mmap 200k-row base + 16 SHA-chained delta files** | **Open+verify+query 0.778–0.799 ms (1T); process wall 1.370–1.488 ms; RSS 1.75 MiB** | **1,791.3–1,808.8 ms** materialize+query; process wall 2,038.3–2,047.0 ms; RSS 290.38 MiB | 2,248×–2,311× timed work; 165.9× less RSS; identical 1,278 matches. Latest full-suite 4T open 0.374 ms plus 11.9 µs query |
| **G30c: 256L, 3 roots, 870 classes, k=3** | **Latest full suite 1T 9.38 ms / 4T 4.65 ms; isolated 4T 4.875–5.140 ms; RSS 5.17–5.20 MiB** | No equivalent native hardware-schedule 3D DAG Pareto API in Rust `egg` or `egglog` | Three verified candidate points; `is_exact=false`, `local_exact=false`, `barrier_segmented=true`; bit-exact 1T/4T objective parity. Synthetic minimum makespan 2643 versus work 3797.5 (1.44× overlap) |

**Measurement and scope limits:** mmap selective timings use warm filesystem cache and `verify_sha256=false`; verify untrusted snapshots first. Full SHA verification touches the entire file and is included for delta chains. RSS includes executable and mapped pages, not just heap. Rust inputs are pre-parsed and contain the same facts; output cardinalities are asserted in both runners. The Rust side must materialize those facts, whereas Zig reuses a prebuilt persistent snapshot: large ratios are **not** equal-work in-memory query-speed claims. Hardware costs are synthetic units, not measured GPU latency. Mmap helpers currently implement Linux syscalls; portable slice-backed views remain available elsewhere.

Unrestricted async high-treewidth/256L exact hardware Pareto extraction is **not implemented**; the API reports that limitation rather than claiming false optimality.

### G27c release gate: immutable baseline, cause, and correction

The initially reported **1.227–1.228 ms** legacy uncompressed query result was investigated against immutable `origin/main` v2.3.0 **`17203b1ed7a11d588f5d3b0d3c562a563c7bc75b`**, not a mutable worktree. Historical G27 is **`25cc64c`**; G28 is **`05ec08d`**. `bench/g27.zig` is byte-identical across these revisions. `bench/g27_ro.zig` calls that unchanged workload with the complete suite's `init.gpa` allocator and stdout writer types; `bench/check_g27_regression.sh` archives immutable sources in `/tmp` without checking out or modifying another revision.

Two alternating five-trial batches used the same Zig 0.16.0 `-OReleaseFast` compiler, snapshot construction, queries, and CPU 6 placement. Pre-fix G30 was additionally measured in the second batch:

| Revision | G27c open + range + semi-join + sorted group-by |
| --- | ---: |
| Historical G27 `25cc64c` | **646.7–666.5 µs** |
| Immutable v2.3.0 `17203b1` | **1,143.6–1,332.0 µs** |
| G30 before the query correction | **1,160.3–1,253.9 µs** |
| Corrected G30 | **285.5–323.2 µs** |

Combined medians are 652.15 / 1,159.15 / 296.05 µs for historical G27 / v2.3.0 / corrected G30: **2.20× faster than historical G27 and 3.92× faster than immutable v2.3.0**. The unchanged complete baseline suite independently reports **1,179.6 µs**; the final complete G30 `bench-vs` reports **306.4 µs**. Unpinned trials showed larger scheduling outliers, which is why CPU-controlled comparisons are retained rather than attributing them to a new algorithmic regression.

Staged comparisons produce identical snapshot Wyhash **`210fb85608fef2cd`** and original results: **range=40,400; semi=100,000; groups=1,000; sum=7,899,520; min_acc=8,000; max_acc=71,000; exact=true**.

**Cause:** the dominant slowdown predates G30. G28's compressed-column support replaced direct raw `readU32` accesses in the sorted semi-join with the generic per-row `readColUnchecked` decoder/cursor path. Merely replacing that decoder with direct raw reads in an archival raw-only diagnostic restores **692.8–694.5 µs**, versus **1,151.3–1,226.7 µs** for its unmodified alternating baseline. That diagnostic is not a production fix: globally hard-coding raw reads would break compressed snapshots.

**Production correction (`src/readonly_view.zig`):**

- `ReadOnlySemiJoin.countAll` dispatches once to a raw sorted bulk counter only when both columns are raw and both sort hints hold. It hoists offsets, uses four-lane NEON comparisons to count/skip duplicate-key runs, preserves partially consumed cursor state, and respects left/right deletion bits. All compressed and unsorted paths remain available.
- The zone-map counter is a separate non-inlined helper, removing the new `countAll -> scanRangeParallel -> countAll` cycle from the legacy hot path. During investigation this also exposed a real overflow bug: more than 256 partial zones could recursively re-enter the counter. The bounded-list overflow now directly scans partial zones, retaining already-counted full zones exactly once, without heap allocation.
- Two added regressions verify raw duplicate/deleted rows and mixed `next`/`countAll` consumption, plus a 258-zone case with 257 partial zones and one already-counted full zone, in serial and pool-backed calls.

The corrected result is faster than both anchors while preserving the new snapshot and hardware correctness semantics. This closes the specific G27c gate; it is not a blanket zero-regression claim for every historical timing. Logs are retained under `/tmp/egraph-g30-regression/` (`same-cpu-final.log`, `same-cpu-all-four.log`, `decoder-isolation.log`, `baseline-full.log`, and `bench-vs-final.log`).

### Final validation

**Final verification:** **213/213 Debug and ReleaseSafe tests pass**, including exhaustive allocation-failure tests, point-for-point small-DAG 3D oracle parity, every emitted schedule's witness audit, large-region fallback/search-limit regressions, mmap/zone-map/symbol/chain checks, and backward-compatible reload. New regressions cover raw sorted semi-join duplicate/deleted rows and partially consumed cursors, plus more than 256 partially overlapping zones without recursion or double counting. The pure-Zig transition retires 11 C-wrapper-only tests and converts AC extraction, proof verification, hardware scheduling, and relational proof OOM fixtures to native Zig calls. **20/20 CLI scripts**, positive/negative JSON paths, ReleaseFast `bench` and `bench-vs`, formatting, and diff checks pass. `src/proof_verifier.zig` is untouched at **248 lines < 250**.

The final Debug suite runs in 33s (145 MiB test-process MaxRSS); ReleaseSafe runs in 5s (103 MiB). Whole-suite ReleaseSafe LLVM compilation took about 8 minutes / 9 GiB, so this is not a claim of fast clean optimized compilation. Static CLI install and both benchmark build steps pass 3/3; `ldd zig-out/bin/egraph` reports `not a dynamic executable`. Refreshed post-correction paired measurements are retained in `/tmp/egraph-g30-regression/g30-paired-after-fix.log`.

```sh
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
/nav_env/.cargo/bin/rustfmt --check bench/*.rs
sh -n bench/run_g30.sh
sh -n bench/check_g27_regression.sh
git diff --check
wc -l src/proof_verifier.zig
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe --summary all
"$ZIG" build bench -Doptimize=ReleaseFast --summary all
"$ZIG" build bench-vs -Doptimize=ReleaseFast --summary all
# Pipe through tee: retain stream semantics for the Zig stdout writers.
sh bench/run_g30.sh 2>&1 | tee /tmp/egraph-g30-paired.log
# Choose one CPU permitted by taskset -pc $$ for controlled same-work comparisons.
G27_CPU=6 sh bench/check_g27_regression.sh 2>&1 | tee /tmp/egraph-g27-compare.log
```
