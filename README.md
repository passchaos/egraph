# egraph

A standalone, zero-dependency **Zig 0.16.0** E-Graph, Equality Saturation, and Relational Free-Join (WCOJ) engine inspired by [`egg`](https://egraphs-good.github.io/) and [`egglog`](https://github.com/egraphs-good/egglog), engineered for **ML compilers** (tensor graph cluster fusion & measured kernel racing), **symbolic physics / CAS optimizers**, **Datalog / relational program analyses**, and **general compiler IRs**.

## Highlights & Capabilities

- **High-Throughput Generic `EGraph(Language, Analysis)`**:
  - Compact `Id` (`enum(u32)`), lazy `UnionFind` with single-pass path halving & deterministic canonical root selection (`@min(r1, r2)`).
  - Single-probe Swiss-tag `FlatHashcons` (1-byte metadata fingerprints, single contiguous aligned allocation, straight-line 1st-slot fast path).
  - Zero-malloc chunked `node_slabs` for singleton e-classes, **32-byte power-of-2 `EClass`** layout, and ultra-compact **8-byte HEAD-inserted parent handles**.
  - Batched deferred congruence closure (`union_` + `rebuild()`) with persistent zero-steady-state-allocation scratch buffers, semilattice `Analysis`, `SmallIds(N)` for variable-arity ops, optional `clone`/`deinit` for heap-backed languages, and exhaustive OOM safety verified via `std.testing.checkAllAllocationFailures`.
- **Compiled Bytecode E-Machine, Semi-Naive Delta Matching & Composable Schedules (`CompiledProgram`, `Pattern`, `MultiPattern`, `Runner`, `Schedule`)**:
  - Flat bytecode E-Machine (`bind`, `compare`, `lookup`, `scan`) with comptime `opTag` inverted class index, hoisted ground-constant resolution, specialized fast paths, and automatic semi-naive delta epoch tracking.
  - **`MultiPattern` & `MultiRewrite`** (analogous to `egg`'s `multipattern.rs`): simultaneous multi-root pattern matching with shared-variable unification, cardinality-guided join ordering, and O(1) direct class probes.
  - **Composable `Schedule` Combinators** (`run_ruleset`, `seq`, `repeat`, `saturate`): declarative multi-stage optimization pipelines (matching `egglog`'s `run-schedule`) for both `Runner.runSchedule` and `relational.Database.runSchedule`.
  - **Opt-In Deterministic Multi-Threaded Search** (`RunnerConfig.num_threads`): Linux futex-backed `ParallelPool` (0% idle CPU during Apply/Rebuild) with bit-for-bit identical saturation across thread counts.
- **Columnar Relational E-Graph & Worst-Case Optimal Free-Join (`relational.Database`)**:
  - Structure-of-Arrays (SoA) columnar `Relation` tables, lattice `MergePolicy` (`overwrite`, `keep_old`, `min`, `max`, `union_val`, `custom`), adaptive O(delta) dense occurrence-index congruence closure.
  - **First-class Row Deletion & Subsumption** (`deleteRow`/`deleteKey`, `subsumeRow`/`subsumeKey`, declarative `RuleAction.delete` & `RuleAction.subsume`, and zero-allocation in-place tombstone compaction): subsumed rows stop firing rules while staying alive and extractable.
  - **Arena-Backed Radix-Sorted `PackedTrie` + AGM-Ordered WCOJ `FreeJoin`** with automatic semi-naive fixpoint (`runRules` / `runSchedule`) and **multi-threaded partitioned `FreeJoin`** (`queryFreeJoinParallel` / `runRulesParallel` / `runScheduleParallel`).
  - `EGraphRelationalView` bridge projecting live `EGraph` nodes into relational tables for cyclic multi-way WCOJ queries.
- **Optimal Tree & Shared-Node DAG Extraction (`TreeExtractor`, `DagExtractor`, `MeasuredCost`)**:
  - Dirty-worklist bottom-up `TreeExtractor` (guaranteed cycle-free even on zero-cost cycles).
  - Single-root & multi-root **`DagExtractor`** combining exact Branch-and-Bound (provably globally optimal on small/medium graphs, no external ILP solver required!) with fast incremental local search + CSR coordinated shared-subexpression swaps scaling to 20,000+ nodes in milliseconds.
- **Optional Zero-Overhead Explanations & Visualization (`ExplanationForest`, `serialize`)**:
  - Opt-in Nieuwenhuis-Oliveras LCA proof forest (`enableExplanations`) plus **BFS shortest-proof compression** (`explainShortestEquivalence`) exploiting redundant shortcut unions — 0 bytes and 0 ns overhead when disabled.
  - Zero-dependency Graphviz `.dot` (`serialize.toDot`) and `egraph-serialize`-compatible JSON (`serialize.toJson`, directly compatible with `egg`/`egglog` and `egraph-visualizer`).

---

## Comparison vs Rust `egg` & `egglog`

Measured back-to-back on **ARM64 Linux (`aarch64`, 14 cores, 2.6 GHz)** comparing **Zig `egraph` (`-Doptimize=ReleaseFast`, Zig 0.16.0)** against unmodified local **Rust `egg 0.11.0` (`--release`, `rustc 1.99.0`)** and **Rust `egglog 3.0.0` (`--release`, pre-parsed AST)** on identical expressions, rules, and scheduler parameters (producing exact bit-for-bit identical e-graph sizes, extracted costs, and query outputs). Full methodology and history are recorded in [`docs/benchmark-vs-egg-egglog.md`](docs/benchmark-vs-egg-egglog.md).

| Workload | **Zig `egraph`** (`ReleaseFast`) | Rust `egg 0.11.0` (`--release`) | Rust `egglog 3.0.0` (`--release`) | **Zig `egraph` Speedup** |
|---|---:|---:|---:|---|
| **M1. `add + hashcons` (10k nodes)** | **92.0–99.1 ns/node** | 110.7 ns/node | — | **1.12×–1.20× faster than `egg`** |
| **M2. `union + rebuild` (2k chain)** | **145.0–145.4 ns/merge** | 215.4 ns/merge | — | **1.48× faster than `egg`** |
| **W1. Math Algebra Backoff** (`669 nodes, 88 classes, cost=11`) | **0.893–0.926 ms** | 1.046 ms | 2.161 ms | **1.13×–1.18× vs `egg`**, **2.33× vs `egglog`** |
| **W1b. Math Algebra Simple (4 iters)** (`253 nodes, 74 classes`) | **0.096 ms** | 0.168 ms | — | **1.75× faster than `egg`** |
| **W2. 12-Layer ML Fusion + TreeExtract** (`265 nodes`) | **0.061 ms** | 0.118 ms | 2.509 ms | **1.93× vs `egg`**, **41.1× vs `egglog`** |
| **W2b. 12-Layer ML Fusion + Exact DagExtract** | **0.127 ms** (`cost=828` vs `319,410`) | *(no native DAG solver)* | *(no native DAG solver)* | **385× lower cost (zero ILP deps)** |
| **W3. 20k-Node Physics SSA Saturate + Extract** | **7.008 ms** | 17.200 ms | 508.411 ms | **2.45× vs `egg`**, **72.5× vs `egglog`** |
| **W4a. Relational Cyclic Triangle WCOJ** (`2,633 triangles`) | **1.372 ms** | *(no relational WCOJ)* | 38.557 ms | **28.1× faster than `egglog`** |
| **W4b. Relational Semi-Naive TransClosure** (`10k paths`) | **1.880 ms** | *(no Datalog fixpoint)* | 9.193 ms | **4.89× faster than `egglog`** |
| **W4c. Relational Congruence Closure** (`5k cascade`) | **1.030 ms** | *(no relational tables)* | 6,130.985 ms | **5,952× faster than `egglog`** |
| **Peak RSS (Serial Head-to-Head Suite)** | **11.1 MB (`11,104 KB`)** | 12.8 MB (`12,752 KB`) | 158.4 MB (`158,424 KB`) | **12.9% less than `egg`**, **14.3× less than `egglog`** |
| **Parallel W4a-XL 800v Triangle WCOJ (`1T → 4T → 8T`)** | **14.03 → 5.03 → 3.93 ms** | — | — | **3.04×–3.57× deterministic scaling** |

### Why `egraph` Is Fast (And Honest Scope Positioning)
- **Genuine Algorithmic & Systems Wins**:
  - Flat Structure-of-Arrays (SoA) columnar tables, 8-byte pooled parent handles, 32-byte `EClass` structs, lazy `UnionFind`/`class_slots` materialization, and single-allocation Swiss-tag `FlatHashcons` minimize cache misses and heap fragmentation (eliminating per-class `Vec` allocations).
  - Comptime-specialized `opTag` inverted indexing + semi-naive delta epoch tracking avoid full-graph re-scans on every saturation iteration.
  - Adaptive O(delta) dense occurrence-index congruence closure turns deep cascades (W4c) from quadratic sweeps into linear incremental updates.
  - Arena-backed LSD radix-sorted `PackedTrie`s + direct O(1) key probes + futex-backed partitioned parallel `FreeJoin` eliminate per-query heap churn and lock/Arc contention.
- **Honest Architectural Context**:
  - `egraph` is a **statically compiled, embedded Zig library** designed to be compiled directly into compilers and optimizers (zero interpreter, zero dynamic AST/S-expression dispatch, zero runtime string interning on hot paths).
  - Rust `egglog` also provides an interactive dynamic S-expression REPL/DSL with runtime sort checking and dynamic command execution, which adds flexibility for standalone scripting at the cost of dynamic-interpreter overhead compared to statically typed embedded Zig rules.

---

## Consuming in `build.zig.zon`

```zig
// build.zig.zon
.{
    .dependencies = .{
        .egraph = .{
            .path = "../egraph",
        },
    },
}
```

```zig
// build.zig
const egraph_dep = b.dependency("egraph", .{
    .target = target,
    .optimize = optimize,
});
my_mod.addImport("egraph", egraph_dep.module("egraph"));
```

---

## Quick-Start Examples

### 1. Equality Saturation with Composable `Schedule` + Exact `DagExtractor`

```zig
const std = @import("std");
const eg = @import("egraph");

const Math = union(enum) {
    num: i64,
    sym: u8,
    add: [2]eg.Id,
    mul: [2]eg.Id,
    shl: [2]eg.Id,

    pub fn children(self: *const Math) []const eg.Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*c| c,
            .mul => |*c| c,
            .shl => |*c| c,
        };
    }

    pub fn childrenMut(self: *Math) []eg.Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .add => |*c| c,
            .mul => |*c| c,
            .shl => |*c| c,
        };
    }
};

pub fn optimizeWithSchedule(allocator: std.mem.Allocator) !void {
    var g = eg.EGraph(Math, eg.NoAnalysis).init(allocator);
    defer g.deinit();

    const x = try g.add(.{ .sym = 'x' });
    const zero = try g.add(.{ .num = 0 });
    const two = try g.add(.{ .num = 2 });
    const root = try g.add(.{ .mul = .{ try g.add(.{ .add = .{ x, zero } }), two } });

    const v0: eg.Id = .fromIndex(0);
    const v1: eg.Id = .fromIndex(1);
    const alg_rules = [_]eg.Rewrite(Math, eg.NoAnalysis){
        eg.Rewrite(Math, eg.NoAnalysis).init(
            "add-zero",
            eg.Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 0 } }, .{ .enode = .{ .add = .{ v0, v1 } } } }),
            eg.Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
        ),
    };
    const lower_rules = [_]eg.Rewrite(Math, eg.NoAnalysis){
        eg.Rewrite(Math, eg.NoAnalysis).init(
            "mul-two-shl",
            eg.Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 2 } }, .{ .enode = .{ .mul = .{ v0, v1 } } } }),
            eg.Pattern(Math).fromSlice(&.{ .{ .variable = .fromIndex(0) }, .{ .enode = .{ .num = 1 } }, .{ .enode = .{ .shl = .{ v0, v1 } } } }),
        ),
    };

    const rulesets = [_][]const eg.Rewrite(Math, eg.NoAnalysis){ &alg_rules, &lower_rules };
    const s_alg = eg.Schedule.run(.fromIndex(0));
    const s_lower = eg.Schedule.run(.fromIndex(1));
    const plan = eg.Schedule.sequence(&.{
        eg.Schedule.saturateBody(&s_alg),
        eg.Schedule.repeatN(1, &s_lower),
    });

    const runner = eg.Runner(Math, eg.NoAnalysis).init(.{ .num_threads = 1 });
    var report = try runner.runSchedule(&g, &rulesets, plan);
    defer report.deinit(allocator);

    const ast = eg.AstSize(Math){};
    const extractor = eg.DagExtractor(Math, eg.NoAnalysis, eg.AstSize(Math)).init(allocator, &g, &ast, .{});
    var best = try extractor.extract(root);
    defer best.deinit(allocator);
}
```

### 2. Relational E-Graph, Parallel `FreeJoin`, Subsumption & `runSchedule`

```zig
const rel = eg.relational;

var db = rel.Database.init(allocator);
defer db.deinit();

const edge_tbl = try db.addTable(.{ .name = "Edge", .arity = 2, .n_keys = 2 });
const path_tbl = try db.addTable(.{ .name = "Path", .arity = 2, .n_keys = 2 });
_ = try db.insert(edge_tbl, &.{ 0, 1 });
_ = try db.insert(edge_tbl, &.{ 1, 2 });
_ = try db.insert(path_tbl, &.{ 0, 1 });
_ = try db.insert(path_tbl, &.{ 1, 2 });

const tc_rules = [_]rel.RelationalRule{.{
    .name = "tc-step",
    .query = .{ .atoms = &.{
        .{ .table = path_tbl, .terms = &.{ .{ .variable = 0 }, .{ .variable = 1 } } },
        .{ .table = edge_tbl, .terms = &.{ .{ .variable = 1 }, .{ .variable = 2 } } },
    } },
    .actions = &.{
        .{ .insert = .{ .table = path_tbl, .args = &.{ .{ .variable = 0 }, .{ .variable = 2 } } } },
    },
}};

const rulesets = [_][]const rel.RelationalRule{&tc_rules};
const step = eg.Schedule.run(.fromIndex(0));
_ = try db.runScheduleParallel(&rulesets, eg.Schedule.saturateBody(&step), 50, 4);
// Subsumed rows stop firing rules while remaining extractable via db.lookup():
_ = try db.subsumeKey(path_tbl, &.{ 0, 1 });
```

### 3. `MultiPattern`, Shortest-Proof Explanations & `.dot` / JSON Export

```zig
var g = eg.EGraph(Math, eg.NoAnalysis).init(allocator);
defer g.deinit();
try g.enableExplanations(); // 0 overhead when omitted!

const a = try g.add(.{ .sym = 'a' });
const b = try g.add(.{ .sym = 'b' });
const c = try g.add(.{ .sym = 'c' });
_ = try g.unionWithReason(a, b, "step-1");
_ = try g.unionWithReason(b, c, "step-2");
_ = try g.unionWithReason(a, c, "direct-shortcut");
_ = try g.rebuild();

// BFS shortest-proof compression finds the 1-step "direct-shortcut" proof!
var proof = try g.explainShortestEquivalence(allocator, a, c);
defer proof.deinit(allocator);

// Zero-dependency Graphviz .dot & egraph-serialize JSON export:
const dot = try eg.serialize.toDot(Math, eg.NoAnalysis, allocator, &g, .{});
defer allocator.free(dot);
const json = try eg.serialize.toJson(Math, eg.NoAnalysis, allocator, &g, .{ .root_eclasses = &.{a} });
defer allocator.free(json);
```

---

## Architecture & Module Map

| File | Responsibility |
| --- | --- |
| `src/root.zig` | Public API surface and test discovery |
| `src/id.zig` | Compact `Id` (`enum(u32)`) and deterministic path-halving `UnionFind` |
| `src/language.zig` | Comptime language validation, fast FxHash/wyhash mixer, `opTag`, `SmallIds(N)`, `RecExpr`, `DagExpr` |
| `src/hashcons.zig` | Single-allocation Swiss-tag open-addressed `FlatHashcons` |
| `src/analysis.zig` | `DidMerge`, `NoAnalysis`, and comptime `Analysis` adapters |
| `src/egraph.zig` | `EGraph(Language, Analysis)`, chunked node slab, 8-byte parent handles, deferred congruence closure, op-tag index, epoch tracking |
| `src/machine.zig` | Flat-bytecode compiled E-Machine (`CompiledProgram`) with specialized fast paths & ground-constant hoisting |
| `src/pattern.zig` | `Var`, inline `Subst`, `Pattern`, `PatternBuilder`, `Rewrite`, `MultiPattern`, `MultiRewrite` |
| `src/schedule.zig` | Composable `RulesetId` and `Schedule` combinators (`run_ruleset`, `seq`, `repeat`, `saturate`) |
| `src/runner.zig` | Bounded `Runner` (`run`, `runSchedule`), `SimpleScheduler`, `BackoffScheduler`, opt-in parallel search |
| `src/parallel.zig` | Zero-dependency futex-backed `ParallelPool` for deterministic multi-core search & WCOJ |
| `src/relational.zig` | Columnar SoA `Relation`/`Database`, `delete`/`subsume`/compaction, adaptive congruence closure, radix-sorted `PackedTrie`, WCOJ `FreeJoin`, semi-naive `runRules`/`runSchedule` |
| `src/extract.zig` | `CostOps`, `AstSize`, `AstDepth`, `MeasuredCost`, dirty-worklist `TreeExtractor`, exact + incremental `DagExtractor` |
| `src/explain.zig` | Opt-in Nieuwenhuis-Oliveras LCA `ExplanationForest` + BFS shortest-proof compression |
| `src/serialize.zig` | Zero-dependency Graphviz `.dot` and `egraph-serialize`-compatible JSON exporters |
| `src/tests.zig` | 29 unit, ML fusion, physics/symbolic, relational, parallel determinism, & exhaustive OOM tests |
| `bench/bench.zig` | Core microbenchmark suite (`zig build bench -Doptimize=ReleaseFast`) |
| `bench/vs_egg_egglog.zig` | Reproducible head-to-head + 1T/4T/8T parallel suite (`zig build bench-vs -Doptimize=ReleaseFast`) |

## Build, Test & Benchmark

```bash
zig fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
zig build test --summary all
zig build test -Doptimize=ReleaseSafe --summary all
zig build bench -Doptimize=ReleaseFast
zig build bench-vs -Doptimize=ReleaseFast
```
