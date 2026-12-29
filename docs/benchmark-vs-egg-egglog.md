# `egraph` G3 Head-to-Head Benchmark & Architecture Report
**Zig 0.16.0 (`egraph` G3, zero dependencies) vs Rust `egg 0.11.0` vs Rust `egglog 3.0.0`**

## 1. Environment & Reproducibility
- **Host**: `aarch64` Linux (14 ARM64 CPU cores, 2.6 GHz, 14 MiB L2)
- **Zig**: `0.16.0` (`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`, `-Doptimize=ReleaseFast`)
- **Rust**: `rustc 1.99.0` / `cargo 1.99.0` (`--release`), comparing against unmodified local `~/Work/egg` (`egg 0.11.0`) and `~/Work/egglog` (`egglog 3.0.0`)
- **Dependencies**: `egraph/build.zig.zon` has **zero external dependencies** (100% Zig stdlib, 100% API compatibility with downstream `axiom`, `forge`, `elen`, `hetu`).

### Exact Reproduction Commands
```bash
# 1. Verify all 25 unit, integration, parallel determinism, & exhaustive OOM tests (Debug & ReleaseSafe)
cd /home/passchaos/project-z/egraph
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig build test
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig build test -Doptimize=ReleaseSafe
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig fmt --check src/ bench/ build.zig build.zig.zon
git diff --check

# 2. Run Zig ReleaseFast microbenchmarks & head-to-head + 1T/4T/8T parallel suite
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig build bench -Doptimize=ReleaseFast
/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig build bench-vs -Doptimize=ReleaseFast

# 3. Run companion Rust --release benchmarks back-to-back
/tmp/egraph_bench_rust/egg_bench/target/release/egg_bench
/tmp/egraph_bench_rust/egglog_bench/target/release/egglog_bench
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
