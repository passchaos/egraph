# egraph

A standalone, zero-dependency **Zig 0.16.0** E-Graph & Equality Saturation library inspired by [`egg`](https://egraphs-good.github.io/) and tailored for **ML compilers** (tensor graph cluster fusion & measured kernel racing), **symbolic physics / CAS optimizers**, and **general compiler IRs**.

## Features

- **Core Generic `EGraph(Language, Analysis)`**:
  - Compact strongly-typed `Id` (`enum(u32)`) and `UnionFind` with path compression & strictly deterministic canonical root selection (`@min(r1, r2)`).
  - Automatic canonicalization & O(1) hashconsing (`add`, `lookup`, `addEquivalent`, `addRecExpr`, `addDagExpr`).
  - Batched deferred congruence closure (`union_` + `rebuild()`) with amortized small-to-large class merging and full invariant verification (`checkInvariants()`).
  - Semilattice `Analysis` (`make` / `merge` / optional `modify` & `deinitData`, supporting both stateless and stateful analyses).
  - First-class multi-implementation & opaque macro-node support (structural subgraphs and lowered kernels like `FlashAttention` or `FusedEpilogue` coexist in the same e-class; includes zero-allocation `SmallIds(N)` for variable-arity ops and optional `clone`/`deinit` support for heap-backed languages).
  - Explicit `std.mem.Allocator` everywhere, zero hidden globals, OOM-safe rollback verified under `std.testing.checkAllAllocationFailures`.
- **Pattern Matching & Equality Saturation (`Pattern`, `Rewrite`, `Runner`)**:
  - Comptime-constructible (`Pattern.fromSlice`) and dynamic (`PatternBuilder`) e-matching with non-linear pattern variables and inline zero-allocation `Subst` (up to 16 vars inline).
  - Conditional guards inspecting `Analysis.Data` plus custom `Searcher`/`Applier` callbacks.
  - Bounded `Runner` (`iter_limit`, `node_limit`, wall-clock `time_limit_ns` via Zig 0.16 `std.Io`), `SimpleScheduler` and `egg`-style exponential `BackoffScheduler`, and structured `RunReport` / `IterationStats`.
- **Optimal Tree & Shared-Node DAG Extraction (`TreeExtractor`, `DagExtractor`, `MeasuredCost`)**:
  - **`TreeExtractor(Language, Analysis, CostFn)`**: classic monotone bottom-up fixed-point tree extraction supporting unsigned integer and `f64` costs, guaranteed cycle-free even with zero-cost cycles.
  - **`DagExtractor(Language, Analysis, CostFn)`**: shared-subexpression-aware **single-root and multi-root** DAG extraction paying each shared e-class cost **once**! Combines acyclic tree initialization, **exact active-frontier Branch-and-Bound** (admissible MRV lower bounds, provably globally optimal on small/medium graphs), and **iterative local + coordinated shared-subexpression swap refinement** for large graphs.
  - **`MeasuredCost(Language)`**: attach real benchmarked latencies (e.g., GPU kernel microseconds/nanoseconds) directly to canonical e-nodes with optional fallback heuristics.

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

## Quick Example

```zig
const std = @import("std");
const eg = @import("egraph");

const Math = union(enum) {
    num: i64,
    sym: u8,
    mul: [2]eg.Id,
    div: [2]eg.Id,

    pub fn children(self: *const Math) []const eg.Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .mul => |*c| c,
            .div => |*c| c,
        };
    }

    pub fn childrenMut(self: *Math) []eg.Id {
        return switch (self.*) {
            .num, .sym => &.{},
            .mul => |*c| c,
            .div => |*c| c,
        };
    }
};

pub fn simplify(allocator: std.mem.Allocator) !void {
    var g = eg.EGraph(Math, eg.NoAnalysis).init(allocator);
    defer g.deinit();

    const x = try g.add(.{ .sym = 'x' });
    const two = try g.add(.{ .num = 2 });
    const mul = try g.add(.{ .mul = .{ x, two } });
    const root = try g.add(.{ .div = .{ mul, two } });

    const v0: eg.Id = .fromIndex(0);
    const v1: eg.Id = .fromIndex(1);
    const rules = [_]eg.Rewrite(Math, eg.NoAnalysis){
        // (?x * ?y) / ?y -> ?x
        eg.Rewrite(Math, eg.NoAnalysis).init(
            "cancel-mul-div",
            eg.Pattern(Math).fromSlice(&.{
                .{ .variable = .fromIndex(0) },
                .{ .variable = .fromIndex(1) },
                .{ .enode = .{ .mul = .{ v0, v1 } } },
                .{ .enode = .{ .div = .{ .fromIndex(2), v1 } } },
            }),
            eg.Pattern(Math).fromSlice(&.{.{ .variable = .fromIndex(0) }}),
        ),
    };

    const runner = eg.Runner(Math, eg.NoAnalysis).init(.{});
    var report = try runner.run(&g, &rules);
    defer report.deinit(allocator);

    const ast = eg.AstSize(Math){};
    const extractor = eg.DagExtractor(Math, eg.NoAnalysis, eg.AstSize(Math)).init(allocator, &g, &ast, .{});
    var best = try extractor.extract(root);
    defer best.deinit(allocator);
    // best.dag.rootNode().* == Math{ .sym = 'x' }
}
```

## Architecture & Module Map

| File | Responsibility |
| --- | --- |
| `src/root.zig` | Public API surface and test discovery |
| `src/id.zig` | `Id` (`enum(u32)`) and deterministic `UnionFind` |
| `src/language.zig` | Language validation, structural hash/eql/matches, `SmallIds(N)`, `RecExpr`, `DagExpr` |
| `src/analysis.zig` | `DidMerge`, `NoAnalysis`, and comptime `Analysis` adapters |
| `src/egraph.zig` | `EGraph(Language, Analysis)`, hashconsing, deferred congruence closure, `rebuild()`, `checkInvariants()` |
| `src/pattern.zig` | `Var`, inline `Subst`, `Pattern`, `PatternBuilder`, `OwnedPattern`, e-matching, `Rewrite` |
| `src/runner.zig` | `Runner`, `SimpleScheduler`, `BackoffScheduler`, `StopReason`, `RunReport` |
| `src/extract.zig` | `CostOps`, `AstSize`, `AstDepth`, `MeasuredCost`, `TreeExtractor`, `DagExtractor` |
| `src/tests.zig` | Unit, ML fusion, physics/symbolic, and OOM allocation-failure tests |
| `bench/bench.zig` | Microbenchmark suite (`zig build bench -Doptimize=ReleaseFast`) |

## Build, Test & Benchmark

```bash
zig fmt --check src/ bench/ build.zig
zig build test
zig build test -Doptimize=ReleaseSafe
zig build bench -Doptimize=ReleaseFast
```
