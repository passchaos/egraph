# egraph

A standalone, **pure Zig**, zero-dependency **Zig 0.16.0** E-Graph, Equality Saturation, and Relational Free-Join (WCOJ) engine inspired by [`egg`](https://egraphs-good.github.io/) and [`egglog`](https://github.com/egraphs-good/egglog), engineered for **ML compilers** (tensor graph cluster fusion & measured kernel racing), **symbolic physics / CAS optimizers**, **Datalog / relational program analyses**, and **general compiler IRs**.

The supported embedding interface is the idiomatic Zig module `@import("egraph")`; the CLI is also pure Zig and links no libc. There are no C ABI, shared-library, or header-install targets. Existing Zig consumer APIs remain source-compatible.

## Highlights & Capabilities

- **High-Throughput Generic `EGraph(Language, Analysis)`**:
  - Compact `Id` (`enum(u32)`), lazy `UnionFind` with single-pass path halving & deterministic canonical root selection (`@min(r1, r2)`).
  - **SIMD `@Vector(16, u8)` Swiss-Tag `FlatHashcons`**: portable 16-slot parallel tag probing (compiling directly to ARM64 NEON `CMEQ.16B` + zero-cost `u64` `@ctz` / x86-64 SSE2 `PCMPEQB`) with a 16-byte trailing mirror sentinel, 2-instruction 1st-slot fast path, and single contiguous aligned allocation.
  - Zero-malloc chunked `node_slabs` for singleton e-classes, **32-byte power-of-2 `EClass`** layout, and ultra-compact **8-byte HEAD-inserted parent handles**.
  - Batched deferred congruence closure (`union_` + `rebuild()`) with persistent zero-steady-state-allocation scratch buffers, semilattice `Analysis`, `SmallIds(N)` for variable-arity ops, optional `clone`/`deinit` for heap-backed languages, and exhaustive OOM safety verified via `std.testing.checkAllAllocationFailures`.
- **Compiled Bytecode E-Machine, True Semi-Naive Delta Plans & Composable Schedules (`CompiledProgram`, `semi_naive`, `Pattern`, `MultiPattern`, `Runner`, `Schedule`)**:
  - Flat bytecode E-Machine (`bind`, `compare`, `lookup`, `scan`) with comptime `opTag` inverted class index, hoisted ground-constant resolution, clean-egraph specialized fast paths, and exact per-epoch **`DeltaNodeTracker`** semi-naive matching (`RunnerConfig.semi_naive`, up to `3.32×` faster multi-iteration saturation over large IRs with bit-for-bit identical output).
  - **`MultiPattern` & `MultiRewrite`** (analogous to `egg`'s `multipattern.rs`): simultaneous multi-root pattern matching with shared-variable unification, cardinality-guided join ordering, and O(1) direct class probes.
  - **Composable `Schedule` Combinators** (`run_ruleset`, `seq`, `repeat`, `saturate`): declarative multi-stage optimization pipelines (matching `egglog`'s `run-schedule`) for both `Runner.runSchedule` and `relational.Database.runSchedule`.
  - **Deterministic Parallel Semi-Naive E-Machine Saturation (`ParallelDeltaRunner`, `Runner.runWithPool`, `Runner.runScheduleWithPool`)**: persistent pre-warmed Linux futex-backed `ParallelPool` + per-worker zero-contention thread-local `ArenaAllocator`s + semi-naive `DeltaNodeTracker` sharding + zero-copy canonical Apply, achieving up to `2.31×` 8T scaling with bit-for-bit identical output across thread counts.
- **Builtin Composable Lattice E-Class Analyses (`KnownSign`, `I64Interval`, `F64FiniteRange`, `IntervalAnalysis`, `ProductAnalysis`, `ConditionalPredicates`)**:
  - Zero-allocation semilattice analyses with automatic tightening `meet` on e-class merge (`[0, 100] ⊓ [10, 200] = [10, 100]`), explicit IEEE-754 `NaN`/`±Inf`/`-0.0` tracking (`F64FiniteRange.isStrictlyNonNegativeNoNegZero`), and comptime `ProductAnalysis(A, B)` composition.
  - Ergonomic `ConditionalPredicates` (`varNonZero`, `varPositive`, `varNonNegative`, `varFiniteNonNaN`, `varLeVar`, `andCond`) for sound compiler rewrites (`x / x -> 1`, `sqrt(x * x) -> x`, `min/max` folding) via `Rewrite.initConditional`.
- **Colored / Contextual E-Graphs (`ColoredEGraph`, `ColorId`, `Assumption`)**:
  - Lightweight Copy-on-Write assumption-scoped equivalence layers sharing the base `EGraph`'s immutable hashcons & union-find (zero base cloning!).
  - Supports hierarchical assumption trees (`base -> Color A (x >= +0.0) -> Color A1 (M % 128 == 0)` vs isolated sibling `Color B`), scoped congruence closure (`rebuildColor`), domain-guarded rewrites (`applyGuardedRewrite` / `saturateColor`), and color-scoped optimal extraction (`extractBestInColor`).
- **Columnar Relational E-Graph, Stratified Negation & Lattice-Monotone Free-Join (`relational.Database`, `DeltaPlan`, `TrieCache`)**:
  - Structure-of-Arrays (SoA) columnar `Relation` tables, full monotone lattice `MergePolicy` (`overwrite`, `keep_old`, `min`, `max`, `sum_sat`, `bit_or`, `bit_and`, `union_val`, `custom`), arithmetic action terms (`add_vars`, `add_var_const`, `bit_or_vars`, `bit_and_vars`), and adaptive O(delta) dense occurrence-index congruence closure.
  - **Stratified Negation (`Query.not_in` anti-join & `Database.runStratified` / `runStratifiedParallel`)**: Bellman-Ford dependency stratification with static safety (`error.UnboundNegatedVar`) and negative-cycle rejection (`error.NegativeCycle`), evaluating each stratum to exact semi-naive fixpoint in topological order (both serial & parallel).
  - **First-class Row Deletion & Subsumption** (`deleteRow`/`deleteKey`, `subsumeRow`/`subsumeKey`, declarative `RuleAction.delete` & `RuleAction.subsume`, and zero-allocation in-place tombstone compaction): subsumed rows stop firing rules while staying alive and extractable.
  - **Delta-Partitioned `DeltaPlan` + Persistent Version-Validated `TrieCache` + AGM-Ordered WCOJ `FreeJoin`**: skips empty-delta branches before allocation, preserves O(1) key probes on full-table spans, and caches unchanged relation tries across semi-naive fixpoint iterations (`6.11×–6.26×` faster than naive on Datalog Transitive Closure), plus **multi-threaded partitioned `FreeJoin`** (`3.62×–3.90×` @ 8T).
  - `EGraphRelationalView` bridge projecting live `EGraph` nodes into relational tables for cyclic multi-way WCOJ queries.
- **Compact Zero-Copy Binary Snapshot Serialization (`EGRPH01` in `src/snapshot.zig`)**:
  - Deterministic, little-endian, **SHA-256 checksummed** (`std.crypto.hash.sha2.Sha256` + constant-time `timing_safe.eql`) binary persistence (`saveSnapshot`, `verifySnapshot`, `loadSnapshot`) with automatic comptime `DefaultCodec(Language)` plus custom `Codec` support for heap-backed languages.
  - Preserves every `Id`, exact `UnionFind` canonical roots, `FlatHashcons`, `parent_pool`, and `Analysis` fixpoint with zero realloc churn — saving 5,000 nodes (`69.9 KB`) in **`0.090 ms`**, SHA-256 verifying in **`0.046 ms`**, and sub-millisecond reloading in **`0.513 ms`** while rejecting any 1-bit corruption, truncation, or `Language` type mismatch.
- **Optimal Tree, Heuristic DAG & Lagrangian-Bounded 48L Exact Multi-Root ILP-Free DAG Extraction (`TreeExtractor`, `DagExtractor`, `OptimalDagExtractor`, `extractMultiRootOptimal`, `MeasuredCost`)**:
  - Dirty-worklist bottom-up `TreeExtractor` (guaranteed cycle-free even on zero-cost cycles).
  - Fast single-root & multi-root **`DagExtractor`** with incremental local search + CSR coordinated shared-subexpression swaps scaling to 20,000+ nodes in milliseconds.
  - Zero-dependency **Exact & Anytime `OptimalDagExtractor` / `extractMultiRootOptimal`**: provably finds the global minimum shared-subexpression DAG cost across single or multiple output roots with private-subtree collapsing, cascading dominance pruning, **`O(V · (V/64))` Bitset Hypergraph Dominators + Iterative Tarjan SCC + Reverse-CSR Mandatory-Cut Decomposition**, and **Lagrangian / Fractional LP-Dual Lower Bound Pruning** — solving 24L 4-root Transformer DAGs in **`0.548 ms`** and adversarial 32L/48L coupled dense diamond 3-root DAGs in **`0.435 ms` / `0.902 ms`** (`exact=true, states=0`) with zero external ILP deps! When `state_budget` is hit on non-cut graphs, returns a verified acyclic anytime DAG with proven `lower_bound` and exact `optimality_gap_pct`.
- **Slotted E-Graphs & Parallel `SlottedRunner` (`src/slotted.zig`: `SlottedEGraph`, `SlottedRunner`, `SlottedRewrite`, `Slot`, `SlotMap`, `AppliedId`, `SymmetryGroup`)**:
  - First-class slot-mapped alpha-equivalence & group-theoretic symmetry orbit redundancy elimination (inspired by Rudi Schneider's *Slotted E-Graphs*, PLDI 2024): normalizes free slots to canonical `$0, $1, ...` and bound slots to `#0, #1, ...`, giving **O(1) hashcons alpha-equivalence** for lambdas (`λx. λy. app(x, y) == λp. λq. app(p, q)`) and **Einstein tensor contractions** (`sum_i sum_j A[i,j]*B[j,k] == sum_p sum_q A[p,q]*B[q,k]`) without de Bruijn index shifting.
  - Includes finite `SymmetryGroup` orbit closure & lex-minimal representative collapsing, capture-avoiding `substitute`, and **`SlottedRunner`** supporting declarative `einsum_loop_interchange`, `einsum_factor_hoist` (`let`-floating/LICM), `dead_binder_elim`, `contraction_assoc`, `commute_op`, `beta_reduce`, and `eta_reduce` with parallel read-only sharding over `ParallelPool` and **bit-exact `1T == 4T == 8T` determinism**.
- **Multi-Dimensional Resource-Constrained Optimal DAG Extraction (`extractConstrainedOptimal` & `extractMultiBudgetOptimal` in `src/extract.zig`)**:
  - Minimizes total DAG latency subject to **simultaneous `K`-dimensional (`K = 1..4`) hard cumulative & per-node hardware ceilings** (e.g. Thor SM110 `[SMEM <= 227 KiB, Regs <= 128, Workspace <= 4 MiB]`) using `(K + 1)`-D Pareto-frontier dominance pruning, coordinate-ascent / projected-subgradient Lagrangian dual multipliers (`λ ∈ R^K_+`), weak Lagrangian dual lower bounds, and hard feasibility pruning — solving an 8-layer GPU pipeline under 1D SMEM (`227 KiB`) in **`0.062 ms`** and simultaneous 3D `[SMEM, Regs, Scratch]` ceilings in **`0.116 ms`** (`exact=true`), returning `error.InfeasibleBudget` when unsatisfiable.
- **Parallel Polynomial-Time Min-Fill Treewidth DP Exact Solver (`src/treewidth.zig`: `TreewidthDagExtractor`, `extractTreewidthOptimal`, `extractTreewidthOptimalParallel`, `extractOptimalAuto`)**:
  - Computes a heap-accelerated incremental Min-Fill elimination tree decomposition (`O(N · tw^3 + N log N)`) and runs a compact sparse 3-state (`{inactive, need_node, has_node}`) bottom-up bag DP backed by dense `AutoArrayHashMapUnmanaged` tables and zero-contention per-worker `ArenaAllocator`s across `ParallelPool` — delivering **bit-exact `1T == 4T == 8T` determinism** and solving **`64L` in `0.780 ms`**, **`128L` in `1.553 ms`**, **`256L` in `2.361 ms` (4T)**, and **`512L` in `4.729 ms` (4T)** (`tw = 4, exact = true`), with `extractOptimalAuto` seamlessly falling back to `OptimalDagExtractor` (BnB) on high-treewidth or cyclic graphs.
- **Cost-Guided / Beam-Pruned Equality Saturation (`GuidedRunner`, `GuidedRuleBudget`, `EGraph.subsumeClassNodes` / `compactClassNodes`)**:
  - Worklist bottom-up additive costs, a lowest-cost frontier plus pinned roots/their current representative cone, deterministic rule priorities, and productive-application budgets prevent no-op matches from starving useful rewrites. Current tree-cost witnesses survive subsumption; unused class-node buffer capacity is compacted when the allocator supports in-place shrinking.
  - The AC/distributivity fixture reaches **cost `3` with both Zig schedules**, using **`32` vs `202` live nodes (`6.3×` fewer)** in **`0.034–0.035` vs `0.284–0.309 ms` (`8.3×–8.8×` faster)**. This is an **opt-in heuristic**, not a completeness proof for unrestricted saturation or global shared-DAG extraction. Memo/origin records remain for stable Ids and deduplication, so live-node reduction is not a claim of proportional RSS reduction. `GuidedRunReport.search_limited` exposes restricted search.
- **Incremental Slotted Congruence & Higher-Order Reductions (`src/slotted.zig`)**:
  - Parent-adjacency dirty-class worklists repair only affected classes and their upward cone, with OOM-safe mutation commits and full-rebuild retry/audit support. Merged memo aliases remain visible throughout each apply batch; identity slot frames are reparented directly, and live-node budget checks are O(1). Capture-avoiding `subst`, `betaReduce` / `etaReduce` / `betaEtaSaturate`, and Einsum `contractKroneckerStep` normalize **256 Einsums + 256 lambda applications in `1.998–2.118 ms`** (`512` merges). Paired 20-run measurements of a local mutation in a 4k-class graph take **`3.63 µs`** vs **`1002.3 µs`** for a full audit (**`276.5×`**), touching **`1` vs `4096`** classes.
- **SHA-256 Slotted E-Graph Binary Snapshots & Exact-Extraction CLI (`EGRPH02`, `src/cli_dsl.zig`)**:
  - Persists `SlotMap` UF chains, `SymmetryGroup` automorphisms, and canonical binder/public slots with constant-time digest comparison (`59.9 KB`: **`save 0.131 ms`**, **`verify 0.039 ms`**, **`load 0.209 ms`**). CLI commands include `(save-snapshot ... :slotted)`, auto-detected `(load-snapshot ...)`, `(verify-snapshot ...)`, `(extract-treewidth ...)`, and 1–4D `(extract-budget ...)`, including `(roots e1 e2 ...)` multi-output extraction. The reproducible multi-pass compiler script runs in **`32.3–39.0 µs`** in-process.
- **Lifetime-Aware Peak-Live-Memory Extraction (`extractPeakMemoryOptimal`, `src/optimal_extract.zig`)**:
  - Jointly selects kernels and a topological schedule minimizing additive latency under a hard live-buffer budget. Each selected class executes once; output plus scratch is allocated while inputs are live, last-use inputs are freed afterward, and requested roots remain live to completion. `CF.outputBytes` is required; `CF.scratchBytes` defaults to zero.
  - Min-fill orders the search without restricting valid schedules. Frontier DP handles identical-dependency alternatives; general dependency-changing choices use exact branching plus schedule DP. Caps return a feasible `is_exact=false` result or `SearchLimitExceeded`, never a false infeasibility claim. Independent exhaustive small-DAG oracles and OOM tests verify the model.
  - The 16L/32L/64L Transformer fixture extracts exactly at a 227 KiB ceiling in **`0.094–0.101 / 0.307–0.327 / 0.888–0.923 ms`**, with **224 KiB actual peak**, treewidth 2, and 98/194/386 states. Fixture latency units are illustrative, not measured GPU times.
- **Authoritative-Base Incremental Relational Maintenance (`Database.beginMaintenance`, `src/relational_maintenance.zig`)**:
  - `insertFact`, `retractFact`, and `updateFact` preserve exact derived truth across positive rules, stratified negation, and functional lattice strata. Positive set insertions use semi-naive deltas; destructive changes conservatively rederive affected produced relations while preserving unrelated tables. This is relation-granularity maintenance, not per-proof DRed.
  - Grouped `sum`/`count`/`min`/`max` consume distinct active rows once, maintaining row memberships and dirty groups. Sum/count are reductions, **not idempotent lattice joins**; the existing `MergePolicy` APIs remain unchanged. Unsupported mutable-UF/fresh-ID/custom actions are rejected explicitly, and pre-materialized databases require explicit authoritative fact tables.
- **Low-RSS Flat-Slab Per-Tuple Support-Counted `DRed` & Subsumed-Lattice Provenance (`Database.beginDRedMaintenance`, `src/relational_dred.zig`)**:
  - Opt-in per-tuple Delete-and-Rederive (`DRedMaintenance`) backed by **flat index-packed CSR/pool slabs** (28-byte `Tuple`, 20-byte `Derivation`, 1-bit packed `derivation_active` bitset, flat `value_pool`/`premise_pool`/`edge_pool`, open-addressed `u32` ID hash tables, zero `groups` allocation for set tables, and rule-analyzed selective column indexing — zero per-tuple or per-derivation heap allocations).
  - On 10,098-fact and 100,419-fact 32-deep transitive-closure graphs with local alternative paths, exact retraction takes **`45.7–74.0 µs`** and **`105.5–113.5 µs`** (**`20.5×–24.4×`** and **`124×–133×`** faster than G14 relation-level resets; **`110×–179×`** and **`667×–714×`** faster than Rust `egglog 3.0.0` exact fresh recomputation), with **`13.08 MiB` provenance (`137 B/fact`)** and **`19.06 MiB` standalone child Peak RSS** (a **`7.45×`** drop from G15's `141.93 MiB` — lower than stateless Rust `egglog 3.0.0`'s `19.62 MiB`!).
- **Built-In Associative-Commutative (AC) Flattening, Live Analysis Guards, Exact Extraction (`AcRegistry`, `AcEGraph`, `AcDomainData`, `extractAcOptimal`, `src/ac.zig`)**:
  - Opt-in canonical n-ary AC normalization flattening nested AC operators (`Add`/`Mul`/`Concat`/`Max`) into sorted flat `Id` multisets with identity stripping, absorber collapse, idempotent dedup, cyclic-AC termination guards, single-pass `foldAcConstants`, and opt-in **live semilattice `AcDomainData`** (`KnownSign`, `I64Interval`, `F64FiniteRange`, `constant`, `upper_bound`) propagated to fixpoint on `union_`/`rebuild()` so unsafe rewrites (e.g. `0/0`) are pruned *before* RHS instantiation.
  - **`extractAcOptimal`** performs exact multi-root DAG extraction directly over `AcEGraph`, choosing provably minimum cost between **fused `k`-ary AC kernels** (e.g. 4-way/8-way fused reductions) and **balanced binary trees** (`16`-term sum: `cost 150 / depth 5` → `cost 48 / depth 3` in **`1.54–1.90 µs`**).
  - On 10-term pure AC sums, `AcEGraph` holds **`27` e-nodes** in **`4.7–4.9 µs`** vs **`57,012` e-nodes** in Rust `egg 0.11.0` (**`1,211–1,330 ms`**) and Rust `egglog 3.0.0` (**`473–552 ms`**) (**`2,112×` fewer nodes**, **`96,500×–283,000×` faster**).
- **Congruence-Compressed `EGPRF01`/`EGPRF02` DAG Proof Certificates for `EGraph`, `AcEGraph` & `SlottedEGraph` + Independent Zero-Trust `ProofVerifier` (`src/proof_cert.zig`, `src/proof_verifier.zig`)**:
  - Compiles equational proofs from `ExplanationForest`, `AcEGraph.exportAcProofCert` (`ac_canon` flattening/permutation/identity-stripping), and `SlottedEGraph.exportAlphaProofCert` (`alpha_eq` capture-avoiding binder renaming) into deduplicated topological DAG certificates (`EGPRF01` + backward-compatible `EGPRF02`) with SHA-256 integrity and Alethe/`lemma`-compatible S-expression output.
  - Audited from scratch by a standalone **234-line (`< 250`) zero-trust `ProofVerifier`** (`src/proof_verifier.zig`) importing **zero** `EGraph`, `AcEGraph`, `SlottedEGraph`, or `UnionFind` code — verifying 64-term AC proofs in **`5.04–5.05 µs`** and 32-binder alpha-equivalence proofs in **`3.93–4.25 µs`**, and exposed through `verifyProofBytes` and CLI `(verify-proof ...)`.
- **Adaptive Cardinality-Guided `FreeJoin` Planner + Yannakakis Semi-Join Reduction + ARM64 NEON `@Vector(4, u32)` SIMD (`src/free_join.zig`, `src/relational.zig`)**:
  - `planQueryOrder` estimates constant selectivity, exact O(1) key probes, and functional key fanout (`n_keys < arity`) in `~9–13 µs`, picking connected min-cardinality-first variable orders that avoid intermediate Cartesian spikes, while integrated **Yannakakis semi-join domain propagation** + O(1) functional key probes beat unmodified Rust `egglog 3.0.0 --release` by **`124×–135×`** on skewed 5-way compiler joins (70k rows) and **`47×–50×`** on skewed 6-way chain joins (60k rows) at **`11.7×–12.0×` lower Peak RSS** (`10.1–10.4 MiB` vs `121.5 MiB`).
  - Vectorizes sorted `u32` trie intersections with 4×4 NEON block merges (`1.53×–1.55×`) and monotonic NEON galloping (`7.35×–7.67×`), plus `compileBatch` / `runRulesBatchCompiled` beating `egglog 3.0.0` by **`1.21×–2.34×`** on dense cyclic joins.
- **Low-RSS Arena-Reusing Multi-Core `rebuildWithPool` & Compact E-Matching (`src/machine.zig`, `src/egraph.zig`, `src/runner.zig`)**:
  - Flat `CompactMatchBuf` streams (`8–16 B/match` vs `96 B` for full `Subst`) + parallel read-only monotone no-op elision + bounded worker-arena reuse (`256 KiB/worker` cap released before `rebuildWithPool`) scale 72k–588k node saturation across `4T`/`8T` ARM64 cores with **bit-exact `1T == 4T == 8T`** parity while beating unmodified Rust `egg 0.11.0 --release` on **BOTH wall time (`2.84×–3.03×` at 104k, `1.58×–1.77×` at 588k) AND Peak RSS (`107.0–107.7 MiB` vs `149.0 MiB`, 28% lower!)**.
- **Algebraic Semilattice Merges in Relational `Database` & Compact `DRed` (`src/relational.zig`, `src/relational_dred.zig`, `src/cli_dsl.zig`)**:
  - First-class monotone semilattice policies (`min`, `max`, `bit_or`, `bit_and`, packed 32-bit `[i16, i16]` `interval_meet` / `interval_join`, and user-defined `.custom` semilattices with `is_semilattice = true`) plus `interval_add_vars` / `interval_join_vars` / `interval_meet_vars` actions inside BOTH `Database.runRules` AND cyclic ghost-free `DRedMaintenance` — beating unmodified Rust `egglog 3.0.0 --release` by **`2.70×–2.73×`** on 2k-block CFG bitset dataflow (`30×–33×` on incremental `DRed` back-edge retraction) and **`1.31×–1.40×`** on 2k-node cost lattices (`62×–64×` on `DRed` shortcut retraction) at lower Peak RSS.
- **Unified Relational `Database` Tree & Exact Shared-DAG Extractor (`src/relational_extract.zig`: `extractRelationalTree`, `extractRelationalDagOptimal`)**:
  - Extracts provably optimal trees (dirty-worklist CSR propagation, **`2.5×–6.5×` faster** than Rust `egglog 3.0.0`'s internal `extract_value`) AND globally optimal shared-subexpression DAGs (Min-Fill Treewidth DP + Mandatory-Cut Branch-and-Bound, supporting custom `cost_fn` and `:merge min` lattice cost tables) directly over `Database` term tables — solving 64-layer residual ML DAGs to exact shared cost **`833` (`257` nodes) in `0.922–1.042 ms`** where Rust `egglog 3.0.0`'s tree cost overflows `u64::MAX` and emits `394` unfused nodes!
- **Zero-Copy Streaming Binary `EGRPH03` Unified Snapshots (`src/snapshot.zig`, CLI `(save-db)`/`(load-db)`)**:
  - Streams bulk SoA columnar `u32` arrays + bitsets + union-find + semilattice merge policies directly into SHA-256 (`saveDatabaseSnapshot`, `streamDatabaseSnapshot`, `saveUnifiedSnapshot`, `loadDatabaseSnapshot`, `loadUnifiedSnapshot`, backward-compatible `verifyAnySnapshot` for `EGRPH01`/`02`/`03`), saving 100,419 rows (`797.2 KiB`) in **`0.77–0.78 ms`**, SHA-256 verifying in **`0.52 ms`**, and reloading in **`2.99–4.10 ms`** (**`18.5×–25.5×` faster** than re-materializing in Rust `egglog 3.0.0` at **36% lower RSS**!).
- **Cross-Boundary Term-Graph <-> Relational `Database` Bidirectional Bridge & Transactional Hybrid Saturation (`src/hybrid.zig`: `HybridEngine`, `AcHybridBridge`, `SlottedHybridBridge`)**:
  - Couples fast native E-Machine / `AcEGraph` / `SlottedEGraph` rewriting with columnar WCOJ `FreeJoin` + semilattice + `DRed` Datalog analyses in one transactional loop: bulk/incremental forward projection (`syncEGraphToDb` + `Analysis` lattice rows), reverse union & semilattice import (`syncDbToEGraph`), cross-boundary `EGPRF02` proof export verified by the **234-line (`< 250`) zero-trust `ProofVerifier`**, and **atomic O(delta) `checkpoint()`/`rollback()` spanning BOTH engines simultaneously** (`44.6–46.5 µs` Chain-32 hybrid sat, `34.4–38.6 µs` proof+verify, `56.1–62.7 µs` dual-engine rollback @ `10.50 MiB` RSS).
- **Exact Hardware-Aware Multi-Stream / Parallel-Schedule & Register-Pressure DAG Extractor (`src/extract_schedule.zig`: `extractHardwareScheduleOptimal`, `extractHardwareSchedulePareto`, `verifyHardwareSchedule`)**:
  - Jointly optimizes **heterogeneous `1..8`-stream overlap** (`streamMask` affinity, e.g. Blackwell SM110 Stream 0 = TMA async copy / Stream 1 = TensorCore compute) under simultaneous hard ceilings on **peak live memory (`memory_budget`), live register pressure (`register_budget`, e.g. `<= 128` 0-spill occupancy), and live SSA values (`max_live_values`)** plus destructive last-use in-place buffer & register aliasing. Uses Birkhoff order-ideal compact frontier memoization + tight feasible-candidate critical-path/per-stream lower bounds — verified bit-exact against an exhaustive brute-force enumerator oracle AND solving **64L / 128L / 256L** dual-stream 0-spill pipelines in **`0.48 / 0.91 / 2.39 ms`** (`exact=true`, `1.59×–1.60×` dual-stream overlap, linear `5·L` states, `10.50 MiB` Peak RSS!).
- **Adaptive Multi-Query Shared-Index Batch Free-Join Matcher (`src/free_join.zig`: `SharedBatchCache`, `TrieProbeFilter`, `compileBatchAdaptive`, `runRulesBatchAdaptive`)**:
  - Combines G18 cardinality-guided variable ordering, per-table versioned persistent `SharedBatchCache` tries + L1 256-byte `TrieProbeFilter`s, NEON `@Vector(4, u32)` pre-filtered inverted key->rule CSR prefix dispatch, stratified `not_in` anti-joins, and semi-naive clean-table rule skipping — beating unmodified Rust `egglog 3.0.0 --release` by **`4.26×–5.45×`** across 32-rule, 64-rule (1T/4T), and 64-rule multi-epoch compiler passes at **`4.3×–4.8×` LOWER Peak RSS** (`10.50 MiB` vs `45.25–50.51 MiB`)!
- **Exact Multi-Objective `(latency, peak_memory/resource)` Pareto Frontier DAG Extractor (`src/extract_pareto.zig`, `src/relational_extract.zig`)**:
  - Computes the **complete, provably non-dominated `(latency, peak_bytes)` Pareto frontier** — including **non-convex interior points** unreachable by linear scalarization (`λ₁·lat + λ₂·mem`) — via exact epsilon-constraint sweeps over `PeakMemoryDagExtractor` (lifetime-aware peak live buffers + optional in-place aliasing) AND `ConstrainedDagExtractor` (cumulative resource ceilings), plus `extractRelationalParetoFrontier` directly on `Database` term tables . Solves 4-point non-convex frontiers on 16L / 32L / 64L ML Transformer graphs in **`0.089 / 0.192 / 0.439 ms`** (`complete=true`, Peak RSS `10.38–10.50 MiB`).
- **Incremental O(delta) Push/Pop Checkpoint Scopes Across ALL Four Engines (`EGraph`, `Database`, `AcEGraph`, `SlottedEGraph`, CLI `(checkpoint)`/`(commit)`/`(rollback)`)**:
  - Zero-overhead-when-inactive lazy undo-log scopes for speculative compiler rewriting without cloning the graph — rolling back union-find merges, hashcons entries, semilattice `:merge` updates, deletes/subsumptions, flat n-ary AC multisets, and slotted $Z_2$ symmetry groups in O(delta): **`62.3–64.0 µs`** on 50k `EGraph` (`121×–149×`), **`8.2–8.4 µs`** on 100k `Database` (`425×–573×` vs snapshot-clone), **`19.7–20.5 µs`** on 20k `AcEGraph` (`243×–290×`), and **`91.2–94.4 µs`** on 4k `SlottedEGraph` (`37×–45×`).
- **Rule-Indexed Relational Congruence + Zero-Trust `EGPRF02` Proof Export (`src/relational_proof.zig`, `src/relational.zig`)**:
  - Opt-in (`0` overhead when disabled) `RelProofForest` tracks rule-indexed relational unions & congruence steps during `Database.runRules` / `rebuild()` and exports congruence-compressed DAG `EGPRF02` certificates verified by the **same 234-line (`< 250`) zero-trust `src/proof_verifier.zig`** — running Chain-32 saturation (`15.1–15.3 µs`) + `EGPRF02` export (`28.6–28.8 µs`) + zero-trust verify (`2.1–2.4 µs`) **`25×` faster** on proof export than Rust `egg 0.11.0`'s `explain_equivalence` (`716–719 µs`) and **`29×` faster** than Rust `egglog 3.0.0`'s proof-free saturation (`436–442 µs`)!
- **In-Place Buffer Aliasing, Exact `k`-Stream Concurrent Peak-Memory Extraction (`src/optimal_extract.zig`, `src/stream_extract.zig`)**:
  - `PeakMemoryDagExtractor` models optional destructive last-use equal-sized non-root input aliasing (`CF.aliasInput`, `CF.requiresAlias`, `verifyPeakScheduleWithAliases`), saving a full activation buffer slot on pointwise/norm ops.
  - `extractConcurrentPeakMemoryOptimal` performs exact event-frontier scheduling across `1..8` concurrent non-preemptive streams with joint `(makespan, peak_bytes, cost)` Pareto witnesses, explicit deliberate-idling search (never falsely assuming non-delay schedules are optimal), independent verification of every reported Pareto point (`verifyStreamSchedule`), and optional `ParallelPool` dispatch. Solves 64L / 128L fork-join Transformer fixtures under a 227 KiB ceiling in **`4.23–4.33 ms`** / **`15.75–16.22 ms`** (2 streams, `exact=true`, cutting makespan `1.48×` from `1984 -> 1344` and `3968 -> 2688`, while in-place aliasing trims `12.5%` vs out-of-place). On multi-topology structural fusion e-graphs (64 distinct DAGs), `ParallelPool` scales **`1.81×–1.84×` @ 4T** and **`2.19×–2.32×` @ 8T** deterministically.
- **Live-Analysis `DomainCostModel` Plug-In, Persistent Slotted `DeltaPlan` & Composable `SlottedRelationalView` (`src/guided.zig`, `src/slotted.zig`, `src/slotted_relational.zig`)**:
  - `DomainCostModel` lets `GuidedRunner` evaluate live canonical `Analysis` domain bounds (`analyzedNodeCost`, `allowRewrite`) to prune infeasible rewrites *before* RHS instantiation (reported in `GuidedRunReport.domain_pruned_matches`).
  - `SlottedDeltaTracker` + `SlottedRunner.runIncrementalWithPool` track bounded change events across incremental slotted batches (**`6.6–9.2 µs` vs `137.4–163.0 µs`** full scan over 10k unrelated terms = **`14.9×–24.6×`** with exact node/class parity), and `SlottedRelationalView` incrementally projects slotted e-classes into `Database`/`DRedMaintenance` tables, retiring merged owners cleanly.
- **Conditional / SMT-Guarded Rewrites & Proof-Carrying Side-Condition Oracle (`src/guarded_rewrite.zig`)**:
  - Zero-dependency `GuardOracle` callback interface (plus built-in `intervalGuardOracle` for `IntervalAnalysis` non-zero / positive / finite-float / align-16 preconditions) with monotone positive hash-memoization and analysis-aware negative (counterexample) caching that automatically invalidates upon class merges tightening `Analysis.Data`.
  - Every fired guarded rewrite embeds a SHA-256 witness digest (`"<rule>@guard:<16-hex>"`) directly into `EGPRF02` proof certificates, audited independently by the **248-line (`< 250`) zero-trust `src/proof_verifier.zig`**.
- **Incremental Cost-Delta Re-Extraction & Hot-Spot Partial DAG Re-Scheduling (`src/extract_incremental.zig`)**:
  - `IncrementalDagExtractor` partitions reachable DAGs along exact 1-vertex articulation cuts and maintains an `opTag -> segments` index so single-layer/op profiling updates re-solve ONLY the affected segments (**`202×–511×` faster** on 64L–256L ML diamond DAGs with **100% bit-exact cost parity** vs full `extractOptimalAuto`).
  - `IncrementalHwScheduleCache` caches exact dual-stream + register-pressure schedules (`extract_schedule.zig`) and performs O(N) verified critical-path patching on local hot-spot kernel/register mutations (**`4.0×–6.0×` faster** on 64L–128L Blackwell TMA+TC pipelines with bit-exact `makespan`/`peak_regs` parity).
- **Subsumption-Aware Compact Persistent `EGRPH04` Delta-Snapshots & Multi-Threaded Hybrid Saturation (`src/snapshot.zig`, `src/hybrid.zig`)**:
  - Streams SHA-256-chained `EGRPH04` binary delta patches relative to an `EGRPH03` base snapshot (tracking row additions with optional subsumed-row omission, deletions, subsumptions, semilattice merges, new tables, and UF unions — **`1,082×` smaller** on 100k-row DB + 100 mutations), exposed via CLI `(save-db-delta ...)` / `(apply-db-delta ...)`.
  - `HybridEngine.runHybridSaturationParallel` scales bidirectional term-graph + adaptive multi-query Free-Join saturation deterministically across `ParallelPool` (`1T == 4T == 8T`).
- **Exact Global ILP / Branch-and-Cut Cycle-Free DAG Extractor (`src/extract_branch_cut.zig`)**:
  - Pure-Zig zero-dependency **Dual Simplex LP relaxation + Gomory Mixed-Integer (GMI) cuts + fractional/integer cycle-elimination (subtour) cuts + SOS-1 class-activity branching** (`BranchCutDagExtractor`, `extractBranchCutOptimal`) for high-treewidth dense-sharing compiler graphs (2D meshes, multi-head cross-attention, skip-connection rings) where treewidth explodes.
  - Uses sparse non-zero-column pivot elimination and solves dense 6×4 cross-coupled cyclic meshes (`24` classes, `4` roots) to proven `exact = true` optimality in **`14.37–14.46 ms`** vs `OptimalDagExtractor` BnB `88.40–88.77 ms` (**`6.1×–6.2×` faster**, `7.23–7.25 MiB` Peak RSS), verified bit-exact against an exhaustive brute-force enumerator oracle and available through Zig and CLI `(extract-ilp ...)`.
- **NEON SIMD `OpSig128` Bitset-Filtered Bandit `AdaptiveRunner` (`src/adaptive_runner.zig`)**:
  - Vectorized ARM64 NEON `@Vector(16, u8)` 128-bit op-signature pre-filtering (`OpSig128`) skips absent-op and delta-unchanged rules in `O(1)`, paired with online UCB-style `(merges / search_us)` bandit scheduling, uncapped shrinking-before-expanding flush, multi-hop semi-naive dirty-class narrowing, and pre-apply explosion backoff.
  - On 1,024 IR expressions × 100 compiler rules (`120k` node cap, exact `cost = 3`), saturates in **`16.44–19.40 ms`** (`13,414` nodes, `779` NEON skips, `7.68 MiB` Peak RSS) vs unmodified Rust `egg 0.11.0 --release` **`37.77–39.96 ms`** (`21,807` nodes, `10.18 MiB` RSS — **`2.06×–2.43×` faster & `24.5%` less RSS**) and classic round-robin `292.7–300.6 ms` (`119,134` nodes, `49.30 MiB` RSS — **`15.4×–18.1×` faster & `84.4%` less RSS**).
- **Zero-Copy `O(1)` Slice-Backed / `mmap`-Ready `ReadOnlyView` over `EGRPH01`/`EGRPH03`/`EGRPH04` (`src/readonly_view.zig`)**:
  - Opens immutable `EGRPH01`, `EGRPH03`, and `EGRPH04` snapshot byte buffers with **zero heap allocations** (inline table index up to 16 tables + `openWithAllocator` fallback for `> 16` tables) for direct `O(1)` e-class, canonical node, columnar relation row, and delta-overlay queries (`ReadOnlyView`, `ReadOnlyDeltaOverlay`) — opening a 100,419-row `EGRPH03` DB in **`0.855–0.862 µs`** + 1,000 queries in **`0.64–0.65 µs`** (**`2,829×–3,153×` faster** than full heap load `2.42–2.72 ms`), available through Zig and CLI `(ro-inspect ...)`.
- **Unified Exact Extractor Auto-Portfolio (`src/extract_auto.zig`)**:
  - `profileReachableGraph` computes `treewidth_bound` (Min-Fill over the moralized primal graph), exact Tarjan SCC `cycle_density`, exact Tarjan undirected `articulation_cut_ratio`, and `sharing_density` in `O(V + E)` microseconds, then `extractExactAuto` dispatches automatically to `TreewidthDagExtractor` (low-treewidth acyclic pipelines), `BranchCutDagExtractor` (dense cyclic/high-treewidth meshes), or `OptimalDagExtractor` (narrow-cut graphs) — plus `extractExactAutoHardware` (`HardwareScheduleExtractor`) and `extractExactAutoIncremental` (`IncrementalDagExtractor`) — with 100% bit-exact cross-solver parity, and CLI `(extract-auto expr)`.
- **CFG Dominator-Tree Scoped / Context-Sensitive E-Graph (`src/scoped_egraph.zig`)**:
  - Extends `EGraph`'s `O(delta)` `checkpoint()`/`rollback()` (now also proof-safe with `O(delta)` `ExplanationForest` checkpoint/rollback in `src/explain.zig`!) into a dominator-tree basic-block stack (`ScopedEGraph`) supporting typed branch assumptions (`x == 0`, `stride % 128 == 0` with divisor implication, `M >= 4096` interval tightening, custom predicates), context-guarded `ScopedRule`s, per-block zero-trust `EGPRF02` proof certificates (audited by the untouched 248-line `src/proof_verifier.zig`), and automated single-pass DFS `optimizeDominatorTree` — running a 63-block CFG dominator tree over a 4,997-node IR in **`1.10–1.12 ms`** (`7.17 MiB` RSS) vs unmodified Rust `egg 0.11.0` clone-per-block **`156.1–161.8 ms`** (`12.02 MiB` RSS = **`140×–147×` faster & `40%` less RSS**!), available through Zig and CLI `(scope-push/assume/pop)`.
- **Zero-Copy `ReadOnlyView` Pattern Matcher, 2/3-Way Equi-Join Cursors & Parallel `EGRPH03` Writer (`src/readonly_view.zig`, `src/snapshot.zig`)**:
  - Direct `0`-allocation AST pattern matching (`EGraphSubView.scanByOp` / `matchPattern`), NEON `@Vector(4, u32)` / `O(log N)` binary-search `TableView.scanEq`, streaming `ReadOnlyEquiJoin2` & `ReadOnlyEquiJoin3` cursors, and live `EGRPH04` `ReadOnlyDeltaOverlay` queries/joins (`lookupFirstKey`, `join2Count`) executing directly over immutable `mmap`-ready buffers — running 101k-row 2-way + 3-way equi-joins in **`163.2–168.4 µs`** (`0` allocs, `13.75 MiB` RSS) vs full load+FreeJoin `6.14–7.32 ms` (**`38×–44×` faster**) and unmodified Rust `egglog 3.0.0` `796.1–800.8 ms` (`207.72 MiB` RSS = **`4,727×–4,907×` faster & `15.1×` less RSS**!).
  - Multi-threaded `saveDatabaseSnapshotParallel` / `saveUnifiedSnapshotParallel` / `saveDatabaseSnapshotParallelInto` scale pre-mapped 2M-row (`23.1 MiB`) columnar SoA encoding **`4.46×–4.61×` at 8T** (`1.18 -> 0.26 ms`) while producing 100% bit-for-bit identical bytes & SHA-256 across `1T == 4T == 8T`.
- **Hybrid Treewidth-Decomposition + Local ILP Branch-and-Cut Exact Extractor (`src/extract_hybrid.zig`)**:
  - Decomposes deep compiler graphs (`128L–512L`) containing localized high-treewidth or cyclic dense pockets at **clean mandatory unidirectional articulation separators** (verified via Tarjan biconnected blocks + bottom-up acyclic Horn-SAT!), splits each active separator `a` into a `0`-cost exit sink `a_sink` and entry root `a_src`, solves sparse corridors via linear-time `TreewidthDagExtractor` and dense cyclic pockets via `BranchCutDagExtractor` **in parallel across `ParallelPool`**, and stitches a globally optimal `DagExpr(Language)` (`exact = true`) — wired directly into `extractExactAuto` (`SolverKind.hybrid = 5`), and CLI `(extract-hybrid expr)`.
- **CFG Dominator-Tree Scoped Relational `ScopedDatabase` + Symmetric `ScopedDRedSession` + `EGPRF02` (`src/scoped_db.zig`)**:
  - Brings G25's `O(delta)` dominator-tree scoping to `relational.Database` (preserving untouched table `.version` across `rollback()` so `TrieCache` hits 100% on unchanged relations!), supporting branch-local facts, semilattice merges (`min`/`max`/`bit_or`/`bit_and`/`interval_*`), deletions, subsumptions, `runRulesBatchAdaptive` / `O(delta)` `runRulesFromEpoch`, per-block zero-trust `EGPRF02` proof certificates audited by the untouched **248-line** `src/proof_verifier.zig`, and live symmetric `ScopedDRedSession` over support-counted `DRedMaintenance` — running a 63-block CFG dominator tree over a 5,000-fact semilattice IR in **`0.662–0.666 ms`** (`7.57 MiB` RSS) vs unmodified Rust `egglog 3.0.0` `EGraph::clone()` **`14.99–17.03 ms`** (`19.22 MiB` RSS = **`22.6×–25.7×` faster & `2.54×` less RSS**!), available through Zig and CLI `(db-scope-push/pop)`.
- **Parallel Merkle-Chunked SHA-256 `EGRPH03` Persistence (`src/snapshot.zig`, `src/readonly_view.zig`)**:
  - Adds opt-in `flag_unified_merkle_sha256` (`256 KiB` domain-separated leaf chunks hashed in parallel across `ParallelPool` with zero heap allocations and 100% wire-format backward compatibility with standard `EGRPH03`!), scaling 2,000,000-row (`15.5 MiB`) end-to-end **`save` by `7.36×–7.38×`** (`11.16 -> 1.52 ms` on 8T) and **`verify` by `7.62×–7.67×`** (`10.33 -> 1.35 ms` on 8T) with `1T == 4T == 8T` bit-for-bit determinism, seamless `ReadOnlyView.open` support, and CLI `(save-db-merkle "path")`.
- **2-Vertex Separator (`k <= 2`) Hybrid Treewidth + Local ILP Decomposition (`src/extract_hybrid.zig`, wired into `src/extract_auto.zig`)**:
  - Upgrades G26's 1-vertex articulation decomposition to detect **2-vertex mandatory & optional cut-pairs `{a, b}`** in parallel dual-stream graphs with **0 single-vertex articulation points** (e.g., Pre-Norm Transformer Residual + KV-Cache highways!) via `O(V + E)` BFS depth-frontier & dense-pocket boundary discovery + exact **`2×2` boundary-coupling Chain DP (`O(2^2)` boundary states)** solved concurrently across `ParallelPool`.
  - Solves `64L + 1×(6×4 Cyc)` (`158` cls, `art=0`) in **`15.55–17.20 ms`** (`1.32×–2.07×` faster than global BnB, bit-exact `169.9`, `auto=hybrid`) and `256L + 4×(6×4 Cyc)` (`618` cls, `art=0`) in **`25.33–26.96 ms` on 4T** (**`2.30×–2.63×` 4T speedup**, `k2=16, regs=17 [tw=13,bc=4], exact=true`).
- **Unified `ScopedHybridEngine` (`EGraph + Database` Synchronized CFG Dominator Scoping, `src/scoped_hybrid.zig`)**:
  - Composes `HybridEngine` under a single atomic `O(delta)` `pushBlock`/`popBlock` CFG dominator-tree API synchronizing algebraic `EGraph` unions, alignment/interval guards, relational facts, semilattice merges, and `displaced[]`-driven `O(delta)` reverse sync — exporting per-block zero-trust `EGPRF02` certificates audited by the untouched **248-line** `src/proof_verifier.zig`.
  - Walks a 63-block binary CFG dominator tree (`2.0k` E-Graph nodes + `4.1k` relational semilattice facts) in **`1.346–1.477 ms`** (`10.25–10.50 MiB` RSS) vs unmodified Rust `egglog 3.0.0` `EGraph::clone` **`787.2–867.7 ms`** (`138.9–139.0 MiB` RSS) — **`533×–609×` faster & `13.2×–13.6×` less RSS**!
- **Zero-Alloc `ReadOnlyView` SIMD Filtered Scans, Range Queries, Semi-Join/Anti-Join & Hash-Free Sorted-Key Group-By (`src/readonly_view.zig`)**:
  - Extends `ReadOnlyView` (`EGRPH03`/`EGRPH04` + Merkle-SHA-256!) with zero-heap ARM64 NEON `@Vector(4, u32)` `scanRange` & compound `scanFilter`, `O(|L|+|R|)` merge / SIMD `ReadOnlySemiJoin` & `ReadOnlyAntiJoin`, hash-free sorted-key `ReadOnlyGroupByCursor` (`min`/`max`/`sum`/`count`), `O(log N + K)` `groupByKeyAgg`, and live `ReadOnlyDeltaOverlay` aggregates.
  - Executes all 3 queries (SIMD range scan + semi-join + 1,000-group `GROUP BY`) over a `200,000`-row Merkle `EGRPH03` snapshot (`2.31 MiB`) in **`669.9–675.9 µs`** (`0` heap allocs, `17.09 MiB` RSS) — **`17.1×–17.7×` faster** than full snapshot reload and **`3,126×–3,153×` faster & `17.0×` less RSS** than unmodified Rust `egglog 3.0.0` (`2,100–2,113 ms`, `290.25 MiB` RSS).
- **True POSIX `mmap` Zero-Copy `ReadOnlyView` & `ReadOnlyDeltaChain` + `EGRPH05` Per-64K-Row Min/Max Zone-Maps & Persistent UTF-8 Symbol Dictionary (`src/readonly_view.zig`, `src/snapshot.zig`)**:
  - Maps persisted `EGRPH01/03/04/05` snapshots directly into process address space via zero-dependency Linux `openat` + `mmap(PROT_READ, MAP_PRIVATE)` (`ReadOnlyView.openFileMmap`, `ReadOnlyDeltaChain.openFilesMmap`), eliminating heap file-read buffers completely so untouched OS pages are **never faulted into RAM**.
  - Opt-in `EGRPH05` per-64K-row Min/Max Zone-Map skip headers (`flag_unified_v5_zonemaps`, `v5_zone_rows = 65_536`) prune 95–99% of irrelevant zones directly in `mmap` space (with `O(1)` full-zone containment short-circuits) AND embed a persistent UTF-8 string/symbol dictionary (`flag_unified_v5_symdict`) for zero-copy secondary lookups (`findSymbolId`, `lookupBySymbol`, `lookupPoints`) — querying a **2,000,000-row (`9.30 MiB`)** file in **`0.035–0.036 ms`** (skipping `30/31` zones) at **`1.00 MiB` true OS Peak RSS (`9.3×` smaller than the file on disk!)**!
- **3-Objective Hardware-Schedule Hybrid `k <= 3` Extractor (`Cost × PeakMemory × DualStreamMakespan`, `src/extract_hybrid.zig`)**:
  - Extends `Hybrid` `k <= 3` multi-root decomposition with bounded exact local search and deterministic dual-stream schedule candidates (`extractHybridHwPareto`, independent zero-trust `verifyHybridHwSchedule` witness auditor) trading off additive latency, peak live SRAM/VRAM workspace (including scratch buffers + cross-segment cut-tensor residency), and 2-stream makespan on 256L+ 3-highway cyclic training graphs (`4.15–5.12 ms` @ 4T, `is_exact=false` for segmented/heuristic cases, bit-exact 1T/4T objectives, `1.44×–1.46×` synthetic overlap). Small exact single-region cases match the exhaustive 3D oracle; every emitted witness is independently verified.
- **Standalone Zero-Dependency `egraph` v2.4.0 CLI & S-Expression DSL (`zig-out/bin/egraph`, `src/cli.zig`, `src/cli_dsl.zig`)**:
  - Adds `(extract-hybrid-hw-pareto mem_budget r1 [r2 ...])`, `(save-db-v5-syms "path.eg5" sym0 sym1 ...)`, `(ro-mmap-range "path.eg5" Table col lo hi)`, `(ro-mmap-sym-lookup "path.eg5" Table col "sym")`, `(ro-chain-mmap-range "base.eg5" "d0" ... Table col lo hi)`, and `--version` `2.4.0`.
  - Adds `(save-db-v5 "path.eg5")` compressed columnar `EGRPH05` persistence (auto-selecting RLE-sorted, FoR bit-packed, sorted dictionary+bitpack, or raw `u32` + parallel Merkle-SHA-256), `(ro-format "path")`, `k3_cuts` reporting in `(extract-hybrid expr)`, and `--version` `2.4.0`.
  - Also includes `(hybrid-scope-push "label")`, `(hybrid-scope-pop)`, `(ro-range "path" Table col lo hi)`, `(ro-semijoin "path" RelA colA RelB colB)`, and `(ro-groupby "path" Table keyCol valCol)`.
  - Also includes `(extract-hybrid expr)`, `(db-scope-push/pop)`, `(save-db-merkle "path")`, `(extract-auto expr)`, `(scope-push/assume/pop)`, `(ro-join ...)`, `(run-adaptive N)`, `(extract-ilp expr)`, and `(ro-inspect "path")`.
  - Includes `(extract-auto expr)`, `(scope-push/assume/pop)`, `(ro-join ...)`, `(run-adaptive N)`, `(extract-ilp expr)`, and `(ro-inspect "path")`.
  - Adds `(save-db-delta "base.egdb" "patch.egdelta")` and `(apply-db-delta "base.egdb" "patch.egdelta")` plus `ok EGRPH04` in `(verify-snapshot ...)`.
  - Adds `(set-hw Ctor out_regs [scr_regs [stream_mask]])`, `(hw-schedule-extract expr mem_budget reg_budget num_streams)`, `(sync-egraph-to-db)`, and `(sync-db-to-egraph Rel)`, plus `extractions.hw_schedule` in `--format json` telemetry.
  - Adds `(checkpoint)`, `(commit)`, and `(rollback)` interactive/batch speculative scopes across both the e-graph and relational database, plus `(save-db "path")` / `(load-db "path")` `EGRPH03` persistence.
  - Adds `(enable-explanations)`, `(explain e1 e2 [:sexpr])`, `(save-proof e1 e2 "path")`, and `(verify-proof "path")` backed by `EGPRF01` + zero-trust `ProofVerifier`, plus `proofs_verified` in `--format json` telemetry.
  - Runs `egglog`-style S-expression scripts from `.eg` files, `-e "..."`, or stdin, plus `--version` and `--format json` machine-readable telemetry (wall time, command/check counts, e-graph/slotted/relational stats, DRed & extraction counters, structured JSON errors).
  - Supports `(datatype ...)`, `(relation ...)`, `(function ... :merge ...)`, `(let ...)`, `(union ...)`, `(set ...)`, `(delete ...)`, `(subsume ...)`, `(rewrite ...)`, `(rule ... (not ...) ...)`, `(run N)`, `(extract ...)`, `(extract-treewidth ...)`, `(extract-budget ...)`, `(set-memory ...)`, `(peak-extract ...)`, `(stream-extract ...)`, `(check-dred ...)`, `(query ...)`, `(check ...)`, and SHA-256 `EGRPH01`/`EGRPH02` snapshots.
- **Reactive Incremental Re-Saturation & Self-Checking Proof Certificates (`addAndReSaturate`, `ProofCertificate`, `ExplanationForest`, `serialize`)**:
  - `EGraph.addAndReSaturate` / `addExprAndReSaturate` & `Runner.runIncremental` append new expressions into an already-saturated e-graph and run O(delta) semi-naive re-saturation via `DeltaNodeTracker` (**`65.0 µs` vs `288.7 µs` full** on a 10,000-node saturated e-graph, `4.4×` speedup!).
  - Opt-in Nieuwenhuis-Oliveras LCA proof forest (`enableExplanations`), **BFS shortest-proof compression** (`explainShortestEquivalence`), and **self-checking `ProofCertificate`** (`certifyEquivalence` / `verifyProofCertificate`) independently auditing connectivity, acyclicity, and recorded justification edges — 0 bytes and 0 ns overhead when disabled.
  - Zero-dependency Graphviz `.dot` (`serialize.toDot`) and `egraph-serialize`-compatible JSON (`serialize.toJson`, directly compatible with `egg`/`egglog` and `egraph-visualizer`).

---

## Comparison vs Rust `egg` & `egglog`

Measured back-to-back on **ARM64 Linux (`aarch64`, 14 cores, 2.6 GHz)** comparing **Zig `egraph` (`-Doptimize=ReleaseFast`, Zig 0.16.0)** against unmodified local **Rust `egg 0.11.0` (`--release`, `rustc 1.99.0`)** and **Rust `egglog 3.0.0` (`--release`, pre-parsed AST)** on identical expressions, rules, and scheduler parameters (producing exact bit-for-bit identical e-graph sizes, extracted costs, and query outputs). Full methodology and history are recorded in [`docs/benchmark-vs-egg-egglog.md`](docs/benchmark-vs-egg-egglog.md).

| Workload | **Zig `egraph`** (`ReleaseFast`) | Rust `egg 0.11.0` (`--release`) | Rust `egglog 3.0.0` (`--release`) | **Zig `egraph` Speedup** |
|---|---:|---:|---:|---|
| **M1. `add + hashcons` (10k nodes, SIMD `@Vector(16, u8)`)** | **84.5–90.3 ns/node** | 108.5 ns/node | — | **1.20×–1.28× faster than `egg`** |
| **M2. `union + rebuild` (2k chain)** | **145.0–161.4 ns/merge** | 212.7 ns/merge | — | **1.32×–1.47× faster than `egg`** |
| **W1. Math Algebra Backoff** (`669 nodes, 88 classes, cost=11`) | **0.893–0.929 ms** | 1.045 ms | 2.422 ms | **1.13×–1.17× vs `egg`**, **2.61× vs `egglog`** |
| **W1b. Math Algebra Simple (4 iters)** (`253 nodes, 74 classes`) | **0.096–0.102 ms** | 0.169 ms | — | **1.66×–1.76× faster than `egg`** |
| **W2. 12-Layer ML Fusion + TreeExtract** (`265 nodes`) | **0.064 ms** | 0.114 ms | 2.491 ms | **1.78× vs `egg`**, **38.9× vs `egglog`** |
| **W2b. 12-Layer ML Fusion + `DagExtractor`** | **0.126 ms** (`cost=828` vs `319,410`) | *(no native DAG solver)* | *(no native DAG solver)* | **385× lower cost (zero ILP deps)** |
| **W2c. 12-Layer ML + Exact `OptimalDagExtractor`** | **0.264 ms** (`exact=true, cost=828`) | *(requires external ILP)* | *(requires external ILP)* | **10.5× faster vs G6; provably optimal, 0 ILP deps** |
| **W3. 20k-Node Physics SSA Saturate + Extract** | **6.791 ms** (**4.35 ms** @ 4T) | 12.571 ms | 496.757 ms | **1.85×–2.89× vs `egg`**, **73.1× vs `egglog`** |
| **W4a. Relational Cyclic Triangle WCOJ** (`2,633 triangles`) | **1.315 ms** | *(no relational WCOJ)* | 37.070 ms | **28.2× faster than `egglog`** |
| **W4b. Relational Semi-Naive TransClosure** (`10k paths`) | **1.845–1.915 ms** | *(no Datalog fixpoint)* | 9.124 ms | **4.76×–4.95× faster than `egglog`** |
| **W4c. Relational Congruence Closure** (`5k cascade`) | **1.018–1.026 ms** | *(no relational tables)* | 6,199.998 ms | **6,043× faster than `egglog`** |
| **Peak RSS (Serial Head-to-Head Suite)** | **10.17–11.7 MB (`10,416–11,984 KB`)** | 12.45 MB (`12,748 KB`) | 154.6 MB (`158,264 KB`) | **6%–18% less than `egg`**, **13.2×–15.2× less than `egglog`** |
| **G6a. Deep Algebraic E-Machine (Naive → Semi-Naive)** | **0.465 → 0.140 ms** | — | — | **3.32× faster (exact parity)** |
| **G6c. W4b Datalog TC (Naive → Semi-Naive + `TrieCache`)** | **11.546 → 1.845 ms** (`12` hits) | — | 9.207 ms | **6.26× vs naive**, **4.99× vs `egglog`** |
| **G6d. `ColoredEGraph` (3 Scoped Colors + Guarded Sat + Ext)** | **0.012 ms** (`12 µs`) | — | — | **Zero base cloning, 100% sibling isolation** |
| **G6e. 8L 3-Root `extractMultiRootOptimal`** | **0.069 ms** (`69 µs`, `exact=true, cuts=47`) | *(requires external ILP)* | *(requires external ILP)* | **4.3× faster vs G6; provably optimal** |
| **G7. 16L / 24L 4-Root `extractMultiRootOptimal`** | **0.275 ms (16L)** / **0.548 ms (24L)** | *(requires external ILP)* | *(requires external ILP)* | **Sub-ms 24L exact multi-root (`exact=true, cuts=149`)** |
| **G8a. Stratified SSSP (`min`) + `not_in` Anti-Join (`500v`)** | **0.334 ms** (`31 iters, dist=400, dead=100`) | *(no stratified Datalog)* | — | **2-stratum semi-naive + lattice merge** |
| **G8b. Compiler Register-Interference Anti-Join (`80 blk`)** | **1.325 ms** (`2,496 edges`) | *(no anti-join)* | — | **O(1) key-probe `not_in` coalesced-move filter** |
| **G8c. `EGRPH01` SHA-256 Binary Snapshot (`5k nodes, 69.9 KB`)** | **save `0.090 ms` / sha256 `0.046 ms` / load `0.513 ms`** | *(JSON only)* | *(no binary cache)* | **Sub-ms zero-churn reload + tamper rejection** |
| **G8d. 32L / 48L Dense Diamond 3-Root (Lagrangian LP-Dual)** | **0.423 ms (32L)** / **0.907 ms (48L)** | *(requires external ILP)* | *(requires external ILP)* | **`exact=true, states=0` + anytime `optimality_gap_pct`** |
| **G9a. Slotted Einsum (`100` renamed → `1` canonical class)** | **0.119 ms** (`5` classes) | *(no slotted alpha-equiv)* | *(no slotted alpha-equiv)* | **O(1) hashcons alpha-equivalence & symmetry orbits** |
| **G9b. Slotted Lambda Capture-Avoiding Beta + Eta (`50` redexes)** | **0.070 ms** | *(requires de Bruijn)* | *(requires de Bruijn)* | **Zero de Bruijn shifting explosion** |
| **G9c. Reactive `addAndReSaturate` (`10k` saturated nodes)** | **65.0 µs** (vs `288.7 µs` full) | — | — | **4.4× faster incremental O(delta) re-saturation** |
| **G9d. Standalone CLI S-Expr DSL End-to-End (+`EGRPH01`)** | **25.8 µs** | — | — | **Zero-dep native `zig-out/bin/egraph` binary** |
| **G10a. Parallel `SlottedRunner` (128 Einsums, `1T==4T==8T`, current G13)** | **6.268–6.543 ms (1T)** (`896 cls, 1792 nodes`) | *(no slotted saturation)* | *(no slotted saturation)* | **G12 retained-node parity restored; all tested thread counts below 9.2 ms** |
| **G10b. `extractConstrainedOptimal` (8L, `227 KiB` SMEM cap)** | **0.062 ms** (`lat=112 µs, 224 KiB`) | *(requires external ILP)* | *(requires external ILP)* | **Exact hardware-budgeted GPU DAG extraction** |
| **G11a. 3D `extractMultiBudgetOptimal` (8L `[SMEM, Regs, Scratch]`)** | **0.116 ms** (`lat=138 µs, [212,560,296]`) | *(requires external ILP)* | *(requires external ILP)* | **Simultaneous 3D hardware-budget exact extraction** |
| **G11b. Treewidth DP Exact 3-Root (`64L` / `128L` Shared Diamonds)** | **0.780 ms (64L)** / **1.553 ms (128L)** | *(requires external ILP)* | *(requires external ILP)* | **`O(N · 2^tw)` exact (`tw=4, max_st=14`, 3.8× faster in G12)** |
| **G12a. `EGRPH02` Slotted Snapshot (59.9 KB, SHA-256)** | **0.132 ms save / 0.039 ms verify / 0.184 ms load** | *(no slotted snapshot)* | *(no slotted snapshot)* | **Preserves `SlotMap` + `SymmetryGroup` + tamper-rejected** |
| **G12b. Parallel Treewidth DP Exact (`256L` / `512L`, 1T → 4T)** | **2.361 ms (256L 4T)** / **4.729 ms (512L 4T)** | *(requires external ILP)* | *(requires external ILP)* | **Bit-exact `1T == 4T == 8T` (`tw=4, max_st=8`)** |
| **G13a. Guided vs Unguided Zig Saturation (AC + Distributivity)** | **0.034–0.035 vs 0.284–0.309 ms (`32` vs `202` live nodes)** | — | — | **`8.3×–8.8×` faster & `6.3×` fewer live nodes; cost `3` for both** |
| **G13b. 256-Einsum + 256-Lambda Incremental Normalization** | **1.998–2.118 ms** (`512` merges) | *(no native slotted e-graph)* | *(no native slotted e-graph)* | **Parent-worklist slotted congruence + capture-avoiding reductions** |
| **G13b. Local Mutation vs Full Slotted Rebuild (4k Classes)** | **3.63 vs 1002.3 µs (20 paired runs)** (`1` vs `4096` classes touched) | — | — | **Identical local mutation; sparse-worklist benefit** |
| **G13c. CLI Multi-Pass (`extract-treewidth` + 2D `extract-budget` + `EGRPH02`)** | **32.3–39.0 µs (in-process)** | — | — | **`bench/dsl/compiler_multipass.eg`; native CLI smoke-tested** |

G13's guided/full and incremental/full comparisons are **Zig-to-Zig comparisons**, not new Rust measurements. Earlier rows retain their verified milestone readings. The dense regression came from prematurely evicting merged-owner memo aliases during a rewrite batch, plus repeated full-class scans for node-limit checks; both are fixed. The unchanged three-iteration G10 forest now retains G12's `1792` nodes and runs in `6.268–6.543 ms` (1T), versus about `9.05 ms` in G12. Full-rebuild parity and `1T == 4T == 8T` tests pass. Shared-host timings vary: cached five-run suites measured sparse repair at `3.9–4.0 µs` vs `937.6–981.7 µs`, while paired 20-run measurements of the byte-identical final implementation measured `3.63` vs `1002.3 µs` (`276.5×`). The first post-build suite had an `8.2 µs` short-kernel timing outlier; unchanged cached reruns and paired measurements verified that this was not a persistent sparse regression. See the [G13 diagnostic report](docs/benchmark-vs-egg-egglog.md#g13-follow-up-dense-slotted-regression-diagnosis-and-fix).

### G14: Production-Scale Compiler Extraction & Exact Relational Updates

`bench/g14.zig` runs standalone or within `bench-vs`; [`bench/egglog_g14.rs`](bench/egglog_g14.rs) reconstructs the live isolated Rust runner. The current unmodified `egglog 3.0.0` checkout is `04249aea16fe81575301e8e8efa48d879d757d1d`.

| Workload | Zig `egraph` ReleaseFast | Baseline / verification |
| --- | ---: | --- |
| Peak-live Transformer, 16L / 32L / 64L @ 227 KiB | **0.094–0.101 / 0.307–0.327 / 0.888–0.923 ms** | Exact costs 336/672/1344, peak 224 KiB; no native comparable Rust lifetime solver |
| Exact closure retraction, 16 independent chains + 5k unrelated facts | **209.7–212.2 µs** (closure-only process) | Correct Rust fresh recomputation **39.344–40.213 ms**; approximately **188×** faster at identical 1856 paths. Zig fresh recomputation is 370.8–373.5 µs |
| Matched closure-process Peak RSS | **10,624–10,752 KiB** | Rust **14,608 KiB**; **26%–27% less RSS**. This is not the larger 100k-row benchmark's RSS |
| One functional update, 100k rows, 4 grouped reducers | **19.1–36.9 µs** | Zig fresh construction/materialization **38.2–44.5 ms**; only 4/4000 groups touched, exact sum/count/min/max values. This comparison is **Zig-to-Zig** |

The Rust comparison excludes parsing and builtin initialization, but includes typed command processing and plan execution; Zig uses compiled rules. Rust's faster `delete + run` retains **1920 stale paths** rather than the required **1856**, so it is **not** presented as a semantically equivalent baseline. The fresh-recompute comparison is honest, not a claim of a 188× isolated Free-Join kernel speedup. Native timings vary with allocator/cache state: full suites measured 185.8–189.5 µs for retraction versus 333.7–404.7 µs fresh. The larger complete G14 binary's serial RSS is about 12,752–12,760 KiB, above historical G13's smaller image; the 100k-row G14 process reaches about 45,000 KiB, so neither is silently compared to the smaller Rust closure workload. Detailed commands and retained measurements are in the [G14 report](docs/benchmark-vs-egg-egglog.md#g14-production-scale-compiler-extraction-and-exact-maintenance).

The upstream associative-clique coordinated-swap underflow is fixed: inactive parents are skipped, and only actually applied swaps occupy the rollback prefix. A five-input clique reproduces the old underflow at `removeChildren`; a separate skipped-middle-parent fixture proves why the guard alone is insufficient. Both fixtures and exhaustive allocation failures pass in **Debug and ReleaseSafe (99/99)**. The dense G10 forest still retains **1792 nodes** at **6.544–7.101 / 7.946–8.400 / 8.265–8.571 ms (1T/4T/8T)**; sparse slotted repair remains **3.5–3.6 vs 949.7–968.8 µs**, touching **1 vs 4096 classes**.

### G15: Per-Tuple `DRed`, In-Place / Multi-Stream Peak Scheduling & Guided/Slotted Integration

`bench/g15.zig` runs standalone or inside `bench-vs`; [`bench/egglog_g15.rs`](bench/egglog_g15.rs) is the isolated Rust `egglog 3.0.0` (`04249aea16fe81575301e8e8efa48d879d757d1d`) companion on the exact same 32-deep transitive-closure retraction workloads.

| Workload | Zig `egraph` ReleaseFast | Baseline / honest verification |
| --- | ---: | --- |
| **G15a. Per-tuple `DRed` exact retraction (10,098 facts, 32-deep chains)** | **109.7–171.1 µs** | G14 reset **1.104–1.167 ms** (`6.8×–10.1×`); Rust `egglog 3.0.0` exact fresh **8.347–8.412 ms** (**`48.8×–76.1×`** at identical `9,500` paths). Rust `delete+run` (`0.051–0.053 ms`) leaves `9,504` stale paths (excluded) |
| **G15a. Per-tuple `DRed` exact retraction (100,419 facts, 32-deep chains)** | **211.6–235.6 µs** | G14 reset **13.668–14.489 ms** (**`61.5×–66.6×`**); Rust `egglog 3.0.0` exact fresh **77.043–77.588 ms** (**`357×–366×`** at identical `94,508` paths). Rust `delete+run` (`0.055–0.056 ms`) leaves `94,512` stale paths (excluded) |
| **G15b. Fork/Join 64L @ 227 KiB (1 vs 2 streams, in-place vs out-of-place)** | **5.26 ms (1s) / 4.23 ms (2s)** | `exact=true`; 2 streams cut makespan `1984 -> 1344` (`1.48×`) & peak `224 -> 192 KiB`; disabling in-place rises to `1536` (`+14.3%`) |
| **G15b. Fork/Join 128L @ 227 KiB (1 vs 2 streams, in-place vs out-of-place)** | **19.39–19.75 ms (1s) / 15.75–16.22 ms (2s)** | `exact=true`; 2 streams cut makespan `3968 -> 2688` (`1.48×`) & peak `224 -> 192 KiB`; disabling in-place rises to `3072` |
| **G15b. Multi-Topology 6-Stage (64 DAGs, `ParallelPool` 1T → 4T → 8T)** | **0.291 → 0.161 → 0.125 ms** | **`1.81×` @ 4T / `2.32×` @ 8T**, bit-exact `makespan=156, states=442, exact=true` |
| **G15c. Persistent `SlottedDeltaTracker` / 10k unrelated classes** | **6.6–9.2 µs** | Full slotted scan **137.4–163.0 µs** (**`14.9×–24.6×`**), `32` searched classes across 10 batches, exact node/class parity |
| **G15d. `GuidedRunner` live-analysis domain pruning (256 terms)** | **326.9 µs** | Unguarded **368.0 µs**, `448` infeasible matches pruned before RHS instantiation (`544` vs `768` nodes) |

Honest tradeoffs: opt-in `DRedMaintenance` retains full per-tuple derivation provenance (~145.3 MiB child Peak RSS at 100,419 facts in the 3-way harness vs 20.3 MiB for Rust `egglog`'s stateless fresh run) and has higher initial build time than stateless `runRules`; use `DRedMaintenance` for repeated incremental retractions and `Database.beginMaintenance` / `runRules` when memory is tight. Similarly, on `same_deps` linear chains without cross-worker Pareto sharing, 1T stream search explores fewer states than prefix-splitting (4T/8T shines on genuine multi-topology `same_deps == false` graphs). All **121/121** Debug & ReleaseSafe tests (including exhaustive OOM and small-DAG brute-force oracles), and 5/5 CLI scripts pass. See the [G15 report](docs/benchmark-vs-egg-egglog.md#g15-per-tuple-dred-in-place-and-concurrent-stream-scheduling-and-guidedslotted-integration).

### `egraph v2.3.0` (G29): Exact Multi-Root & Pareto Hybrid `k <= 3`, Parallel `ParallelPool` `ReadOnlyView` `EGRPH05` Analytics, & Zero-Copy 16-Delta `ReadOnlyDeltaChain`

`v2.3.0` extends `Hybrid` `k <= 3` decomposition to **multi-root ML graphs** (dual-head outputs + intermediate backprop roots) with **structural-factorized exact `(cost, resource)` Pareto frontiers** (`extractHybridPareto`, `extractHybridBudgeted`), adds **zero-branch comptime 8-wide NEON parallel `ReadOnlyView` queries** (`scanRangeParallel`, `ReadOnlySemiJoin.countAllParallel`, `groupBySortedSummaryParallel`, `groupBySortedParallel`) pushing 2M-row compressed-space analytics below `1 ms`, and introduces **zero-copy `ReadOnlyDeltaChain`** (`1..16` SHA-256-chained `EGRPH04` append deltas over `EGRPH05` + 1-call `compactDeltaChainToV5`) with pure Zig APIs & CLI `v2.3.0` support:

| Workload (3 paired `wait4` trials) | **Zig `egraph v2.3.0` ReleaseFast** | Paired Baseline / Unmodified Rust `egglog 3.0.0` | Verified Advantage |
| --- | ---: | ---: | --- |
| **G29a. Multi-Root Pareto Hybrid `64L+1×(6×4 Cyc)` (`3R, 225 cls, k3=1`)** | **`1T: 1.51–1.58 ms · 4T: 0.93–0.96 ms · Budgeted: 0.68–0.72 ms`** (`43` exact Pareto pts, `1T == 4T`) | No native multi-root shared-DAG Pareto solver in `egg`/`egglog` | Proven **`exact=true`** across dual heads + backprop root |
| **G29a. Multi-Root Pareto Hybrid `256L+4×(6×4 Cyc)` (`3R, 870 cls, k3=7`)** | **`1T: 15.05–15.64 ms · 4T: 6.95–7.25 ms`** (`184` exact Pareto pts, `exact=true`, `1T == 4T`) | Structural-factorized pocket BnB + parallel DAG stitching | **`2.10×–2.19×` 4T** & exact 184-point global Pareto frontier |
| **G29b. Parallel RO `EGRPH05` (`200k` rows, `0.29 MiB`, 4T)** | **Query: `0.113–0.133 ms`** (proc wall `2.00–2.20 ms`, RSS **`10.11–10.36 MiB`**) | Rust `egglog 3.0.0`: **`1,794.5–1,799.6 ms`** (proc wall `2,051.8–2,059.9 ms`, RSS **`290.38 MiB`**) | **`13,492×–15,926×` faster query (`933×–1,030×` proc wall) & `28.0×–28.7×` less RSS** |
| **G29b. Parallel RO `EGRPH05` (`2,000,000` rows, `2.94 MiB`, 8T)** | **`1T: 4.49 ms · 4T: 0.99 ms · 8T: 0.530–1.032 ms`** (proc wall `5.04–5.97 ms`, RSS **`10.36 MiB`**) | Uncompressed `EGRPH03` `1T`: `11.0 ms`; `10×` larger than Rust `egglog` 200k | **Sub-millisecond 2M-row analytics (up to `8.47×` 8T) at `10.36 MiB` RSS** |
| **G29c. 16-Delta `ReadOnlyDeltaChain` (`200k` v5 + `10.3 KiB` log, 4T)** | **Open+16×SHA: `0.208–0.216 ms` · Query: `0.154–0.156 ms` (`0.363–0.371 ms` total)** · Compact `14.0–19.1 ms` (RSS **`10.36 MiB`**) | Rust `egglog 3.0.0` 16-session remat+query: **`1,711.1–1,715.4 ms`** (proc wall `2,009.4–2,016.8 ms`, RSS **`351.62 MiB`**) | **`4,622×–4,714×` faster (`904×–966×` proc wall) & `33.9×` less RSS** |

All **216/216** Debug & ReleaseSafe tests (including brute-force multi-root Pareto oracle parity, `1T==4T==8T` parallel `ReadOnlyView` parity across all 4 `EGRPH05` encodings + deleted rows, 16-delta SHA-256 chain parity + tamper/reorder rejection, & exhaustive OOM across all 3 G29 pillars), **248-line** (`< 250`) untouched zero-trust `ProofVerifier`, and **19/19** CLI `v2.3.0` scripts pass. See the [G29 report](docs/benchmark-vs-egg-egglog.md#g29-v230-exact-multi-root--pareto-hybrid-k--3-parallel-readonlyview-egrph05-and-16-delta-readonlydeltachain).

### `egraph v2.4.0` (G30): Pure Zig mmap/Zone-Map/Symbol APIs and Truthful 3D Hardware-Schedule Extraction

`v2.4.0` supports true Linux-backed `mmap(PROT_READ, MAP_PRIVATE)` views, opt-in per-65,536-row Min/Max zone maps, and a persistent UTF-8 symbol dictionary in `EGRPH05`. Embedding is **pure Zig only** (`@import("egraph")`); the CLI is statically linked without libc. The former C wrapper, header, C-only suites/benchmarks, and shared/static library install targets have been removed. Existing Zig consumer signatures are unchanged.

The 3-objective hardware extractor emits independently verified `(cost, peak_bytes, makespan)` schedule witnesses. **Exactness is explicit:** `is_exact` certifies unrestricted optimality only for a single region with completed exact local enumeration; `local_exact` tracks completed local searches; `barrier_segmented` identifies serialized separator stages. Large regions currently use heuristic list-schedule candidates and set both exactness flags to `false`. Small single-region frontiers match the exhaustive 3D oracle. Barrier cuts are useful explicit stream synchronization stages, not a claim of unrestricted asynchronous global optimality.

| Workload | **Zig `egraph v2.4.0` ReleaseFast** | Baseline / unmodified Rust `egglog 3.0.0 --release` | Interpretation |
| --- | --- | --- | --- |
| **G30a: 2M-row mmap, 9.30 MiB file, skip 30/31 zones** | **Range 0.036–0.037 ms; open 0.057–0.069 ms; symbol lookup 0.051–0.054 ms; total 0.145–0.161 ms; process Peak RSS 1.00 MiB** | Latest complete suite: no-zone-map scan 1.656 ms versus zone-map scan 0.0283 ms | 96.8% zones skipped; 58.6× complete-suite scan improvement; zero heap file-read buffers |
| **G30a: 200k-row mmap + range + symbol lookup** | **0.064–0.080 ms total; process wall 0.565–0.684 ms; RSS 896 KiB (0.875 MiB)** | **2,070.2–2,100.6 ms** materialize+query; process wall 2,337.7–2,375.1 ms; RSS 308.50 MiB | Persistent-cache reuse versus fresh materialization: 26,189×–32,821× timed work, 3,418×–4,164× process wall; 352.6× less RSS |
| **G30b: mmap 200k-row base + 16 SHA-chained delta files** | **Open+verify+query 0.778–0.799 ms (1T); process wall 1.370–1.488 ms; RSS 1.75 MiB** | **1,791.3–1,808.8 ms** materialize+query; process wall 2,038.3–2,047.0 ms; RSS 290.38 MiB | 2,248×–2,311× timed work; 165.9× less RSS; identical 1,278 matches. Latest full-suite 4T open 0.374 ms plus 11.9 µs query |
| **G30c: 256L, 3 roots, 870 classes, k=3** | **Latest full suite 1T 9.38 ms / 4T 4.65 ms; isolated 4T 4.875–5.140 ms; RSS 5.17–5.20 MiB** | No equivalent native hardware-schedule 3D DAG Pareto API in Rust `egg` or `egglog` | Three verified candidate points; `is_exact=false`, `local_exact=false`, `barrier_segmented=true`; bit-exact 1T/4T objective parity. Synthetic minimum makespan 2643 versus work 3797.5 (1.44× overlap) |

**Final verification:** **213/213 Debug and ReleaseSafe tests pass**, including exhaustive allocation-failure tests, point-for-point small-DAG 3D oracle parity, every emitted schedule's witness audit, large-region fallback/search-limit regressions, mmap/zone-map/symbol/chain checks, and backward-compatible reload. New regressions cover raw sorted semi-join duplicate/deleted rows and partially consumed cursors, plus more than 256 partially overlapping zones without recursion or double counting. The pure-Zig transition retires 11 C-wrapper-only tests and converts AC extraction, proof verification, hardware scheduling, and relational proof OOM fixtures to native Zig calls. **20/20 CLI scripts**, positive/negative JSON paths, ReleaseFast `bench` and `bench-vs`, formatting, and diff checks pass. `src/proof_verifier.zig` is untouched at **248 lines < 250**.

**Measurement and scope limits:** mmap selective timings use warm filesystem cache and `verify_sha256=false`; verify untrusted snapshots first. Full SHA verification touches the entire file and is included for delta chains. RSS includes executable and mapped pages, not just heap. Rust inputs are pre-parsed and contain the same facts; output cardinalities are asserted in both runners. The Rust side must materialize those facts, whereas Zig reuses a prebuilt persistent snapshot: large ratios are **not** equal-work in-memory query-speed claims. Hardware costs are synthetic units, not measured GPU latency. Mmap helpers currently implement Linux syscalls; portable slice-backed views remain available elsewhere.

Unrestricted async high-treewidth/256L exact hardware Pareto extraction is **not implemented**; the API reports that limitation rather than claiming false optimality.

**G27c release-gate correction:** immutable `origin/main` v2.3.0 (`17203b1`) already reproduces the large legacy slowdown; G28's generic per-row compressed-column decoder/cursor path is the main cause, not a new G30 2× regression. A raw sorted semi-join bulk counter now hoists metadata and counts duplicate runs with NEON; the zone counter is isolated from the legacy hot path and handles more than 256 partial zones safely. With unchanged benchmark/data/compiler and CPU 6 placement, corrected G30 measures **0.286–0.323 ms**, versus immutable v2.3.0 **1.144–1.332 ms** and historical G27 (`25cc64c`) **0.647–0.667 ms**. The complete `bench-vs` reports **306.4 µs**, with every original output unchanged. This resolves this specific gate, not a blanket claim about every historical timing.

Reproduce G30 with `sh bench/run_g30.sh 2>&1 | tee /tmp/egraph-g30-paired.log`, and the immutable G27c comparison with `G27_CPU=6 sh bench/check_g27_regression.sh 2>&1 | tee /tmp/egraph-g27-compare.log` (choose an allowed CPU). See the [G30 report](docs/benchmark-vs-egg-egglog.md#g30-v240-pure-zig-mmap-zone-maps-symbol-dictionary-and-truthful-hardware-schedule-extraction).

### G31: Optional Fixed-DAG MILP Scheduling

`egraph.schedule_milp` provides a solver-neutral, owned integer formulation and an independent physical-schedule validator for fixed DAGs (at most 16 tasks, two lanes, integer horizon at most 64). The optional actual `extremum.Model` consumer pins the independently reviewed **v0.1.1** Git archive; the default library/CLI still has no external dependency. Every decoded schedule is validated, while `is_exact=false` and `search_complete=false` explicitly avoid claiming a complete MILP optimality proof. Memory/register/liveness/alias requirements are rejected rather than ignored.

Parent full regression: **219/219 Debug and ReleaseSafe**, static zero-libc CLI **20/20 scripts**, plus independent exact enumeration of **44 DAGs** and **90 real pinned solver calls per mode** in Debug/ReleaseSafe/ReleaseFast. On three tiny paired fixtures the solver matches the existing extractor's makespans **4/4/3**, but is substantially slower; the FIFO trap improves schedule quality **6 -> 4**, not runtime versus the existing extractor. The consumer-source manifest requires all seven named source hashes and rejects incomplete/tampered provenance before compilation. See [contracts, measured timings and limits](docs/g31-scheduling-milp.md) and [parent verification](bench/PARENT_VERIFICATION_G31.md).

### G32: Opt-In Bounded Native Asynchronous Cross-Separator Refinement

`refineDagHardwareSchedule` (`src/extract_schedule.zig`) and `refineHybridHwSchedule` (`src/extract_hybrid.zig`) provide an opt-in, pure-Zig, zero-dependency refinement pass over a single already-selected fixed DAG, reusing `HardwareScheduleExtractor`'s native event-driven frontier engine (`runJobShared`) with lossless dynamic LIFO undo stacks to eliminate artificial separator barriers while enforcing hard memory, register, and live-value ceilings.

- **Strict fail-closed invariants**: `verifyDagScheduleStrict` and `verifyDagScheduleStrictOrdered` check Kahn acyclicity (including zero-duration cycles), affinity masks, strict duration consistency (`finish == start` iff `duration == 0`, rejecting positive-duration collapse and unrepresentable time-origin precision loss), pairwise precedence, per-stream non-overlap, three-phase `O(N log N)` causal resource replay (`positive finishes -> zero-duration ops -> positive starts`, carrying explicit witness `order` for same-timestamp instantaneous trade-offs), and live-slot structural/dataflow Wyhash root digest replay (`semantic_digest`). Accepted refinements guarantee `refined_makespan <= baseline_makespan` with zero silent fallback; invalid/cyclic/tampered/over-budget inputs fail closed.
- **Honest completeness flags**: bounded runs (`max_states > 0`, default `512`) always report `is_exact = false` and `search_complete = false`; `refineHybridHwSchedule` unconditionally reports `is_exact = false` and `search_complete = false` for global e-graph optimality (exposing `fixed_dag_exact` strictly for exhaustive fixed-DAG search completion). Native execution stays default and G31 MILP remains strictly optional.
- **Paired CPU 6 ReleaseFast benchmarks (5 alternating trials vs immutable `a8cb7bb9`)**: `small-crosscut-4` improves makespan **`12.0 -> 10.0`** in `66.7 µs` (`329×` faster than optional G31 MILP's `21.96 ms`); `med-64L` (`224` nodes) improves **`660.0 -> 658.5`** and peak memory **`47104 -> 45056 B`** (`+623.9 µs`); `large-256L` (`866` nodes) improves **`2643.0 -> 2605.5`** and peak memory **`47104 -> 45056 B`** (`+1.46 ms`, `+5.1%` process wall, `+132 KiB` RSS). Single-region exact (`small-4`) and zero-slack (`serial-64`) inputs retain their incumbents at `+38.0 µs` and `+131.3 µs` respectively, confirming opt-in usage. See [design, invariants, benchmarks and limits](docs/g32-async-refinement.md).

### G33: Opt-In Bounded Multi-Choice E-Graph + Async Hardware-Schedule Co-Selection & `f64` Boundary Hardening

`refineHybridHwCoSelect` (`src/extract_hybrid.zig`, re-exported via `src/root.zig`) extends G32's fixed-DAG async refinement with opt-in bounded **multi-choice e-node + hardware-schedule co-selection**, while keeping all existing G32 APIs 100% preserved by default and hardening all 3 `f64` boundary behaviors in `src/extract_schedule.zig`.

- **3 `f64` boundary fixes (`src/extract_schedule.zig`)**:
  1. **Extreme dynamic-range fallback**: when `big / small >= 3.3e13` causes a reordered schedule's `st + d` to lose IEEE-754 `f64` duration representability, `solveFixedDagSchedule` / `refineDagHardwareScheduleWithBaseOrder` fall back cleanly to the verified incumbent (`kept_incumbent = true`, `is_exact = false`, `search_complete = false`) instead of aborting valid inputs with `error.InvalidSchedule`.
  2. **Sub-`1e-12` duration tie precision & large-DAG lower-bound admissibility**: replaced hardcoded absolute `1e-12` epsilons in `betterMetrics` / `labelDominates` with exact tie comparisons, Knuth `TwoSum` downward-rounded lower-bound accumulation (`f64AddDown` / `f64SubDownNonNeg`), and vertex-count-scaled `max(64, 4 * active_count) * floatEps(f64)` tolerances (`scaledMkTol`), preserving exact optimality from `floatTrueMin(f64)` up through `2000`-node DAGs.
  3. **Legacy `verifyHardwareSchedule` hardening**: aligned with `verifyDagScheduleStrict` to reject non-finite additive cost (`+Inf` -> `error.InvalidCost`) and `> 1e-3 * d` `f64` rounding distortion (e.g. `-28.6%` at `st = 2^52`).
- **Bounded multi-choice co-selection (`refineHybridHwCoSelect`, `verifyDagEGraphEquivalence`)**: identifies reachable decision e-classes (`>= 2` acyclic feasible e-nodes, prioritized by baseline residency, stream-mask/arity diversity, and critical-path/footprint impact), enumerates alternative cycle-free shared DAGs within strict `max_choice_classes`, `max_candidates`, `max_states_per_candidate`, and `max_frontier_points` caps, verifies **every** candidate fail-closed via `verifyDagEGraphEquivalence` + `verifyDagScheduleStrictOrdered`, guarantees monotonic non-worsening vs the G32 single-DAG baseline, and certifies `is_exact = search_complete = true` **only** when the entire reachable acyclic choice space and every candidate's fixed-DAG schedule search completed without truncation, alias skipping, peak capping below budget, or `f64` fallback (verified bit-exact across a **72-case independent brute-force E-Graph × Schedule oracle** and exhaustive `checkAllAllocationFailures` OOM tests).
- **Paired CPU 6 ReleaseFast benchmarks (5 alternating fresh-process `wait4` trials, `bench/run_g33.sh`)**:
  - **Wins**: `fused-vs-split-exact` cuts makespan **`9.0 -> 4.0 (-55.6%)`** with a 2-point Pareto frontier and `is_exact = true` (`63.5` vs `27.4 µs`); `pipeline-4stage-split` cuts makespan **`36.0 -> 16.0 (-55.6%)`** (`284.0` vs `31.7 µs`); `scratch-swap-4stage` simultaneously cuts makespan **`20.0 -> 18.0 (-10.0%)`** and peak scratch **`16384 -> 8192 B (-50.0%)`** across a 5-point Pareto frontier (`270.8` vs `30.6 µs`); cyclic 3-root `med-3highway-co` cuts makespan **`50.0 -> 40.5 (-19.0%)`** beyond G32's `84.0 -> 50.0` at equal `9216 B` peak (`4.46` vs `0.21 ms`, `21.34×`).
  - **Honest ties / overhead**: `tight-budget-tie` (`4096 B` ceiling blocks all splits) keeps the incumbent at **0% gain** (`182.2` vs `32.4 µs`, `5.62×`), and zero-choice `serial-nochoice-64` keeps the incumbent at **0% gain** (`225.2` vs `192.5 µs`, `1.17×`, `+0 KiB` RSS), confirming G33 must remain opt-in. See [design, oracle verification, benchmarks and limits](docs/g33-co-selection.md).

### G34: True Multi-Objective Single-DAG & E-Graph Pareto Scheduling

`solveFixedDagParetoSchedule` / `refineDagHardwareParetoSchedule` retain the complete feasible **`(makespan, peak_workspace [, peak_regs])`** frontier instead of one minimum-makespan schedule per DAG. Workspace preserves the hardware model's live-output-plus-active-scratch semantics. `refineHybridHwCoSelect(.pareto_mode = .full_multi_objective)` and `refineHybridHwTruePareto` merge each reachable candidate DAG's frontier; the default `.per_dag_min_makespan` mode preserves G33 behavior.

- **Sound exact-frontier search**: downward-safe Knuth `TwoSum` makespan bounds, vertex-scaled tolerances, integer resource bounds, and verified-incumbent dominance B&B retain slower lower-resource schedules. Every point passes strict ordered replay and, for co-selection, e-graph equivalence. Exactness requires unbounded effective state search and no precision fallback, state/choice/candidate/vertex omissions, per-DAG/global frontier eviction, alias skipping or incumbent peak capping below the requested budgets. Positive non-hit state caps still report `is_exact = search_complete = false`.
- **G34 v2 decimal exactness repairs**: both Pareto and legacy G33 engines compare canonical running-node **exact finish timestamps**, not just rounded remaining durations, and use invariant node-index total cost instead of launch-order cost. Dedicated seven-/five-node decimal regressions retain the true `4.3 / 1000 B / 100 regs` point and `60` rather than `110` registers, across 2D/3D, pruning on/off, co-selection, reversed node IDs and swapped lanes.
- **Independent exhaustive verification**: **G34 v2 246/246 Debug and ReleaseSafe tests** pass from separate fresh caches; the immutable independent audit also passes **6/6 in both modes**, including **80 integer + 80 fractional DAGs** and exhaustive OOM. **60 single DAGs + 64 multi-choice e-graphs**, each in 2D and 3D, match an all-valid-schedules Pareto oracle bit-for-bit; coverage includes zero-duration operations, hard resource ceilings, all exactness disqualifiers, subnormals, a 4096-node decimal chain, and exhaustive allocation-failure testing of both APIs with heap-owned payloads.
- **G34 v1 paired CPU 6 ReleaseFast measurements (5 alternating fresh-process trials, modeled compiler DAGs, not new v2 timing claims or GPU runs)**:
  - Near-critical 3D trade-off: **`100 → 102` makespan (+2%)** buys **`240 → 160 KiB` workspace and `96 → 64` registers (-33.3%)**, with a 2-point exact frontier (`84.6` vs `80.6 µs`). The 10-node 2D/3D fixtures discover **7/12 exact points**, including workspace **`400 → 208 KiB`**, at `2.49×/3.24×` minimum-makespan-only scheduling cost.
  - Three-candidate co-selection adds **`2 → 4` exact frontier points**, improving the fastest retained point below 228 KiB **`18 → 14` (-22.2%)** (`214.4` vs `136.3 µs`); the bounded 3D pipeline improves **`36 → 24` (-33.3%)** with `5 → 8` points (`is_exact=false`). These compare frontier filtering, not a new G33 solve given the tighter budget.
  - Dominance B&B yields **`2.01× / 1.45× / 1.79×`** speedup over the same exact memoized engine with incumbent B&B disabled, with identical frontiers. The serial no-choice case stays tied on all metrics but costs **`359.7` vs `257.8 µs` (`1.40×`)**, confirming strictly opt-in use. See [objective semantics, exactness, verification, benchmarks and limits](docs/g34-pareto-scheduling.md).

### G35: Exact Heterogeneous 1–8-Lane Pareto Scheduling & Proof-Carrying Replay

`extractMultiLaneParetoOptimal` / `refineHybridHwMultiLanePareto` extend the shared G34 engine and G33 choice enumerator to **1–8 non-preemptive lanes**, per-node lane masks and optional per-lane latencies. Existing G32/G33/G34 APIs remain unchanged. The new `verifyMultiLaneDagScheduleStrictOrdered` / `verifyMultiLaneDagSchedulePoint` replay every lane, lifetime peak, cost and structural/dataflow digest; this is a schedule-model certificate, not cryptographic or numerical kernel proof.

- **Exact collision-safe search**: downward-safe critical/exclusive-work bounds, exact canonical running finishes, injective selected-lane history, and a checked **2176-bit positive-f64 superaccumulator rounded once** prevent IEEE-754 memo/tie collisions. Costs are node-permutation-independent; Same-model M=2 fixtures preserve G34 primary/resource frontiers, while decimal cost bits intentionally use the new exact sum. Homogeneous idle-lane symmetry is enabled only after checking every node's complete affinity/latency profile. Truncation, precision fallback, alias exclusions and tightened peak caps disqualify exactness.
- **Qualification**: **254/254 Debug and ReleaseSafe** from separate fresh caches, **72 integer/dense-decimal DAGs**, **20 four-choice E-Graphs**, all M=1/2/3/4/8, both objectives, symmetry on/off, strict tampering/precision controls and exhaustive heap-payload OOM. An independent `Fraction` replay passes **4096/4096 costs**, including **118 overflow controls** and reverse-order invariance. Static CLI **20/20 DSL + 4/4 JSON**, G31 **22+1**, and immutable consumer controls pass; the proof verifier remains byte-identical.
- **Paired CPU6 ReleaseFast, five alternating fresh-process trials (modeled compiler costs, zero GPU runs)**: four/eight lanes cut the four-engine fixture **`19→8.5/7` makespan (-55.3%/-63.2%)**, with 8/9 exact frontier points versus 6. Fast points need **336/360 KiB**; filtering ≤228 KiB improves **`26→14` (-46.2%)**. This costs **`1.75/19.46 ms` vs `0.238 ms` (7.36×/81.88×)** CPU work, and eight lanes add no tight-budget gain over four.
- **Co-selection and symmetry**: three-choice frontiers grow **`2→4`**, improving **`14→9` (-35.7%)** at `176.3/240.2` vs `132.4 µs`; M=4 and M=8 tie on quality but M=8 costs more. Certified symmetry preserves identical frontiers while giving **4.65×/137.60×** M=4/M=8 speedups over the same engine without lane symmetry (`263` vs `1689/42065` states). Wide exact search remains opt-in and can be expensive. See [model, proof contract, oracle coverage, benchmark trade-offs and limits](docs/g35-multilane-pareto.md).

### G36: Inter-Lane Transfer Barriers & Known-Bits/Interval E-Class Analysis

G35 scheduling gains an opt-in `MultiLaneParetoConfig.transfers: MultiLaneSpec`: directed fixed latency, per-output-byte latency and an optional distinct-edge sync-event cap. Consumers wait for every selected-lane arrival, including periods with no running operation. The all-zero/null default preserves G35 exactly. Full config replay checks every transfer deadline, exact cost and `sync_events`; both fixed-DAG and E-Graph co-selection carry the same spec.

- **G36 v2 transfer repairs**: lane-conditioned downward-safe suffix bounds and exact event-time/completed-producer lane/finish memo histories remain intact. **Every active spec disables local idle-lane symmetry**, including uncapped specs whose sync-event tie-breaker distinguishes fixed producer origins. The six-node audit now retains **2 rather than 4 events**, and co-selection selects the correct **tag90 / 4-event DAG**, with consistent improvement flags and full event replay. Transfer delays are independent edge barriers—not occupied lanes or measured GPU events. A producer taking `2` with `8 B`, fixed delay `3` and rate `0.5` gives consumer start `9`, makespan/cost `10`, and one event. An adversarial producer-origin diamond retains the true **`13 / cost20 / events1`** point.
- **Built-in zero-allocation analysis**: `KnownBits64`, `IntRange64`, `KnownBitsRange64` and `KnownBitsAnalysis(Language, Adapter)` combine exact mutual bit/interval tightening via fixed-size digit DP, wrapping arithmetic, bitwise operators, saturating logical/arithmetic shifts, signed/unsigned min/max and select. **V2 bounded cyclic refinement** keeps learned bits, accepts at most eight interval-only tightenings per bit phase, then widens/freezes to their canonical bit envelope: at most **585 class changes**, with the two huge audit cycles terminating in **20/13 make calls**. Exact standalone domain reduction remains unchanged; widening may leave contradictory cycles unknown. Constant/alignment/nonzero queries enable client-side folds/guards; manually constructed facts must call `reduce` before querying. Bottom joins reduce both paths, constants/unary operations ignore unused operands, and malformed arities return conservative top.
- **V2 independent exhaustive qualification**: **270/270 Debug + ReleaseSafe** from fresh caches, adapted cc08 audit **9/9 in both modes** (185-DAG/345-solve +40-EGraph oracle,140,000+ soundness checks), and **150 symmetry on/off DAGs**. Static CLI **20/20 DSL +4/4 JSON**, G31 **22+1**, and unchanged default G35 benchmark quality **10/10** pass. **60 integer/dense-decimal transfer DAGs** across all `M=1..8`, a full-affinity eight-lane fixture, **12 E-Graph model/event-cap combinations**, both objectives, strict certificate/tampering/precision controls and exhaustive OOM. **81×81 four-bit cubes**, **64×64 six-bit concrete pairs**, nonconstant six-bit joint facts and **1,498,176 exact reduced-product truth sets** have zero unsound claims. A **4096-node aligned address chain** incrementally folds to `65568`; each fact occupies at most 64 bytes. See [API, model semantics, soundness proofs, verification and limits](docs/g36-transfers-known-bits.md).

### G41: Multi-Register-Class Instruction-Selection Exact Pareto Extraction & Wrapping-Sound Pointer-Alignment / Alias-Disjointness / Vectorization-Legality Analysis

`src/extract_isel.zig` and `src/alias_align_analysis.zig` (wired into `src/extract_hybrid.zig` and `src/root.zig`) add exact multi-register-class instruction-selection & register-pressure Pareto extraction and wrapping-sound `N`-bit (`width = 4..64`) pointer-alignment, alias-disjointness & vectorization-legality E-Graph analysis directly serving Axiom's pure-Zig `ssa_ir + ssa_opt + direct target/ptx` compiler (and future Metal/SPIR-V/CPU backends). All existing G1–G40 APIs and the 248-line proof verifier remain untouched.

- **Multi-register-class instruction-selection & register-pressure exact Pareto extractor (`extractIselParetoOptimal`, `verifyIselScheduleStrict`, `refineHybridHwIselPareto`, `RegClassBudgetPreset`, `PtxRegClass`, `CpuRegClass`)**: solves exact bounded Pareto B&B over multi-register-class (`1..8` simultaneous register files, e.g. PTX `pred`/`u32_gpr`/`f32`/`f64`/`vec`/`smem_desc`/`tmem`/`mbarrier` or CPU `gpr`/`simd`/`flags`; `reg_caps` `0` = hard zero-reg cap, `maxInt(u32)` = uncapped), pipelined multi-issue (`1..8` lanes, `issue_cycles <= latency` including `0.0`), tied-input register reuse (`can_tie_input`), optional spill store/reload partitioning (`IselSpillConfig`, unified `max_reloads_per_value <= 15`), Sethi–Ullman / minimum-cut live-set lower bounds, and an exact **`u2560` RNE superaccumulator** across 5 Pareto objective modes (`latency_regs`, `latency_spill_regs`, `latency_cost_regs`, `latency_spill_memory`, `multi_class_regs`). Co-selects FMA contraction, 3-op indexed address modes, shared-memory vs register-resident intermediates, and `v4` vector pack/unpack directly over E-Graphs via `refineHybridHwIselPareto` to enforce a **no-spill abstract register-budget model** (hardware spill counts still require backend measurement) while rejecting `NaN`/`±Inf`, `>16`-child arity, `latency_budget`/register-cap violations, forged tied reuses, duplicate reload groups, and bit-tampered metrics in fail-closed `verifyIselScheduleStrict`.
- **Wrapping-sound N-bit pointer-alignment, alias-disjointness & vectorization-legality analysis (`AliasAlign64`, `AliasAlignAnalysisWidth`, `AliasAlignAnalysis`, `AddrSpace`, `RegionSpec`)**: extends G39's modular affine `TensorLayout(width)` (`width = 4..64`) with an `AddrSpace` semilattice (`.global`/`.shared`/`.local`/`.constant`/`.param`/`.generic`) and in-bounds symbolic `RegionFact` tracking via strictly monotonic in-place `modify()` (**zero cyclic `rebuild()` infinite loops**). Certifies exact `2^k` alignment & `gcd` stride (`analyzeAlignment`, `provenRelativeAlignPow2`), pairwise non-aliasing (`analyzeAlias`, `proveNoAlias`), vector load/store widening (`ld.global.v4.b32` / `st.global.v4.b32` / `ld.shared.v4.b32` via `proveLoadStoreListWidenLegal` / `proveLaneVectorWidenLegal`, enforcing uniform address space across all lanes), `cp.async.cg` (`16B`) & Blackwell `UTMALDG.2D` (`16B`/`128B`/`4096B` swizzle via `proveCpAsyncCgLegal` / `proveUtmaldg2dLegal`, enforcing 2D tile non-aliasing, `dst_smem` row/col invariance, and unconditional `gmem_row_stride_align_bytes`), and cross-iteration loop-carried alias disjointness (`analyzeLoopIterAlias`, `proveNoAliasAcrossIterations`), protected by unconditional `!graph.clean`/`Id.invalid`/`inv_bounds` guards and a global `[V6-B2]` multi-node equational soundness audit.
- **Verification (G41 v2):** **357/357 ReleaseSafe** (`39s` run, `0` leaks) from fresh cache and targeted `-Dtest-filter=G41` **22/22 Debug (`35s`) + 22/22 ReleaseSafe (`6s`)** (`0` leaks); clean-room unpruned brute-force oracle across **64 randomized multi-class/pipelined/tied/spill DAGs** (192 solves -> `0` discrepancies) + **500-DAG multi-root/sink pruned vs unpruned equivalence check (`0` discrepancies)**; fail-closed `verifyIselScheduleStrict` negative/tampering battery, per-plan vs global limit separation & verbatim conservative `is_exact`, joint E-Graph co-selection (FMA/SMEM + 3-op address mode & `v4` pack/unpack), explicit `[G41-V1-B1..B8]` independent-audit regressions, and exhaustive `checkAllAllocationFailures` OOM with heap-owned `Language` payloads (`0` leaks, `0` double-frees); **3,000-graph 4-bit randomized cyclic E-Graph fuzzer** against exhaustive concrete `[0..15]^2` oracle across alignment, alias, vector widening, `cp.async`, `UTMALDG.2D`, and cross-iteration alias (`0` hangs, `0` unsound claims) + **1,000-graph 64-bit cyclic termination fuzzer** (`0` hangs) + `[V6-B2]` cross-component vacuous-truth regression + exhaustive OOM (`0` leaks). Static ReleaseSafe CLI (`NO_INTERP_NO_DYNAMIC`, `20/20` DSL + `4/4` JSON), G31 `22+1` manifest & immutable consumer (`2/2` Debug/RS + `9/9` RF), `zig fmt --check .`, and `git diff --check` all pass. See [multi-class instruction-selection Pareto extraction, pointer alignment/alias proofs and verification](docs/g41-isel-alias-analysis.md).

### G40: Exact Software-Pipelined Producer-Consumer Schedule Synthesis & Wrapping-Sound 64-Bit Loop-Carried Dependence Analysis

`src/extract_pipeline.zig` and `src/loop_dependence_analysis.zig` (wired into `src/extract_hybrid.zig` and `src/root.zig`) add exact multi-stage asynchronous software-pipelined modulo scheduling and wrapping-sound 64-bit loop-carried dependence / circular ring-buffer disjointness analysis directly serving Blackwell SM110 FA4/GEMM double/triple-buffered loops, Forge, and Elen (and fix G39's minor doc symbol typo `placeArenaFixedSchedule` -> `extractArenaPlacementForSchedule`). All existing G32–G39 APIs and the 248-line proof verifier remain untouched.

- **Exact software-pipelined producer-consumer schedule synthesis (`extractPipelineParetoOptimal`, `extractPipelineForSchedule`, `verifyPipelineScheduleStrict`, `refineHybridHwPipelinePareto`)**: solves exact bounded Pareto B&B over multi-stage asynchronous software-pipelined loops (`stages S = 1..8`, producer/consumer lanes `M = 1..8`, initiation interval `II`, explicit intra-/cross-iteration dependence distances `d >= 0`, optional G36 `MultiLaneSpec` transfers/sync caps) via exact continuous-time `i2688` difference-constraint Bellman-Ford longest-path solving and an exact **`u2560` RNE superaccumulator** decomposing `prologue + steady_state + epilogue == (N - 1)*II + iter_latency` with zero intermediate rounding. Models double/triple-buffered circular stage memory (`(iter % S)`), rotating registers, and explicit full/empty `mbarrier` token & parity-phase channels across 4 Pareto objective modes (`ii_memory`, `latency_memory`, `ii_latency_memory`, `ii_memory_mbarriers`). Synthesizes exact 3-point single/double/triple-buffered frontiers (`S=3: II=10/73.7 KiB`, `S=2: II=14/49.2 KiB`, `S=1: II=27/24.6 KiB` on a 3-lane TMA->WGMMA->Epilogue fixture), enforces exact `RecMII` on `d >= 1` recurrences, escapes `(iter % 2)` slot aliasing via `S = 3`, and rejects invalid budgets, violated `d >= 0` dependences, `(iter % S)` slot aliasing, mbarrier phase/token forgeries, modulo lane overlaps, and bit-tampered metrics in fail-closed `verifyPipelineScheduleStrict`.
- **Wrapping-sound 64-bit loop-carried dependence & circular ring-buffer disjointness analysis (`LoopDependence64`, `LoopDependenceAnalysis`)**: extends G38's `RelationalAffineAnalysis` and G39's `TensorLayoutAnalysis` (`MAX_TERMS = 5` bounded widening, `DidMerge.none` idempotence, finite-height cyclic convergence) to prove RAW/WAR/WAW loop-carried independence across `d in [1..D_max]` modulo `2^64` (with O(1) zero-crossing splitting for stencils like `A[i+2] = A[i]` and rejection of wrap-around traps like `base + 128*i` at `d = 2^57`), circular ring-buffer `(iter mod S)` producer-write vs consumer-read disjointness with independent inner-tile coordinates (proving Blackwell `16 KiB` double/triple-buffered SMEM tiles disjoint while catching off-by-one tile overflow, `lag % S == 0` same-slot collisions, and 64-bit wrap-around), and legal loop unroll-by-`U`, 2D interchange (including out-of-bounds row-wrap catches), and 2D tiling (`tile_outer = 4` vs `5` on `A[i-4][j+1]`) without wrap-around false aliasing.
- **Verification (G40):** **335/335 Debug + 335/335 ReleaseSafe** from separate fresh caches and targeted G40 **22/22** in both modes (`4s` ReleaseSafe); clean-room unpruned brute-force oracle across **48 randomized multi-lane/multi-stage DAGs** (`M = 1..8`, `S = 1..8`, `d >= 0`, transfers, zero-duration, decimals, all 4 objectives, 96 pruned/unpruned solves -> `0` discrepancies); fail-closed `verifyPipelineScheduleStrict` negative/tampering battery (including rotating-register `out_regs > 0` slot aliasing, exact `u2560` budget pruning prior to `f64` rounding, overflow-free `u2560` ceiling arithmetic, and unbounded `extractPipelineForSchedule`), per-plan `max_plan_states` vs global `max_total_states`/`max_expansions` & verbatim conservative `is_exact` checks, and joint E-Graph co-selection; exhaustive 4-bit exact concrete wrapping oracle (`2,500` loop-carried + `2,000` ring-buffer + `1,500` unroll/interchange/tiling -> `0` unsound claims) + `100,000` randomized 64-bit adversarial wrapping checks + bidirectional equational seed taint, strict `scalarContainsQuantifiedDomain` seed-domain superset validation & global 3-color bottom-up equational polynomial/alias audit across all E-Classes (blocking caller-bound, zero-bounds 1-seed/2-seed/seed+base/non-affine/invariant E-Class narrowing, backward single-node propagation, shared external `raw` symbols, depth-2/mutual alias cycles, order-dependent non-affine node drops, duplicate canonical `tile_bounds`, and `>2048`-class `all_varying` scale-cap escapes), dirty-graph (`!graph.clean`), and `Id.invalid`/OOB fail-closed regressions; cyclic termination & exhaustive `checkAllAllocationFailures` OOM on both modules (`0` leaks, `0` double-frees). Static ReleaseSafe CLI (`20/20` DSL + `4/4` JSON), G31 `22+1` manifest & immutable consumer (`2/2` Debug/RS + `9/9` RF), `zig fmt --check .`, and `git diff --check` all pass. See [software-pipelined schedule synthesis, loop-carried dependence proofs and verification](docs/g40-pipeline-dependence.md).

### G39: Exact Contiguous Aligned Arena Placement, Zero-Copy In-Place Aliasing & Wrapping-Sound ND Tensor Layout Analysis

`src/extract_arena.zig` and `src/tensor_layout_analysis.zig` (wired into `src/extract_hybrid.zig` and `src/root.zig`) upgrade `egraph` beyond scalar live-byte scheduling and 1D relational affine analysis toward hardware-accurate GPU/NPU contiguous arena assignment and multi-dimensional tensor layout verification. All existing G32–G38 APIs and the 248-line proof verifier remain untouched.

- **Exact contiguous aligned arena placement & zero-copy in-place buffer aliasing (`extractArenaParetoOptimal`, `extractArenaPlacementForSchedule`, `verifyArenaScheduleStrict`, `refineHybridHwArenaPareto`)**: solves exact bounded Pareto B&B over scheduled and co-scheduled multi-lane DAGs (`M = 1..8`, exact `u2176` timestamps, optional `MultiLaneSpec` transfers/sync caps) allocating aligned `[offset, offset + aligned_size)` byte ranges (power-of-two alignments such as `16B`/`128B`/`1024B`/`4096B`) via Acyclic Orientation Branch-and-Bound over the 3-phase interference graph, plus explicit `in_place_input_mask` zero-copy buffer reuse (`offset_out == offset_in`) across 4 Pareto objective modes (`makespan_arena`, `makespan_arena_inplace`, `makespan_arena_regs`, `arena_only`). Strictly beats greedy first-fit (`4 B` vs `5 B` on fragmented chains), proves unavoidable 2D fragmentation (`peak_live = 6 B -> arena = 8 B`), and cuts diamond arena usage (`320 B -> 256 B`) via zero-copy in-place reuse while rejecting any misalignment, `u64` overflow, pairwise live overlap, or unsound in-place alias in `verifyArenaScheduleStrict`.
- **Wrapping-sound ND affine tensor layout, vector contiguity & SMEM bank-conflict analysis (`TensorLayout64`, `TensorLayoutAnalysis`, `SmemBankConfig`)**: tracks canonical sorted multi-dimensional affine forms `sum_{k=0}^{D-1} stride_k * idx_k + offset mod 2^W` (`MAX_DIMS = 4`) integrated with `ModularStride x KnownBits x IntRange` and union-find canonicalization in a strictly monotone finite-height lattice (`DidMerge.none` idempotence, cyclic convergence). Provides wrapping-sound `proveSliceNoAliasWrappingSafe` (circular separation, power-of-two interleaved strides, non-wrapping bounding intervals, rejecting wrap-around traps like `base + 128*i` at `i = 2^57`), `proveVectorContiguous` (`16B` `LDG.E.128` / `128B` TMA with alignment and zero-wrap certification), and `proveSmemBankConflictFree` / `analyzeSmemBankConflicts` across 32-bank `4B`/`8B` SMEM with Blackwell TMA XOR swizzle presets (`SWIZZLE_128B`/`64B`/`32B`, proving `8/4/2`-way tile conflicts drop to `1`-way conflict-free).
- **Verification (G39):** **314/314 Debug + 314/314 ReleaseSafe** from separate fresh caches and targeted G39 **16/16** in both modes (`3s` ReleaseSafe); clean-room unpruned `u2304` brute-force oracle across **48 randomized multi-lane DAGs** (`M = 1..8`, alignments, in-place, multi-roots, zero-duration, repeated operands, transfers, all 4 objectives, 96 pruned/unpruned solves -> `0` discrepancies); fail-closed `verifyArenaScheduleStrict` negative/tampering controls, per-plan `max_plan_states` vs global `max_total_states`/`max_expansions` & conservative `is_exact` checks, and joint E-Graph co-selection; exhaustive 4-bit concrete wrapping oracle (`376,320` transfer valuations + `82,944` ND slice + `11,520` vector + `4,096` SMEM checks -> `0` unsound claims) + `100,000` randomized 64-bit wrapping checks; cyclic termination & exhaustive `checkAllAllocationFailures` OOM on both new modules. Static ReleaseSafe CLI (`20/20` DSL + `4/4` JSON), G31 `22+1` manifest & immutable consumer (`2/2` Debug/RS + `9/9` RF), `zig fmt --check .`, and `git diff --check` all pass. See [arena placement, in-place aliasing, ND tensor layout proofs and verification](docs/g39-arena-packing-tensor-layout.md).

### G38: Wrapping-Sound 64-Bit Relational Affine Analysis & Tiered Memory-Spill + Rematerialization Pareto B&B

`src/relational_affine_analysis.zig` and `src/extract_spill.zig` (wired into `src/extract_hybrid.zig` and `src/root.zig`) extend G36 (`KnownBits64 x IntRange64`) and G37 (`ModularStrideAnalysis` + `extract_remat.zig`) with wrapping-sound symbolic pointer reasoning and 3-action Tier-1/Tier-2 schedule co-optimization. Existing G32–G37 contracts and the 248-line proof verifier remain untouched.

- **Wrapping-sound 64-bit relational affine analysis (`RelationalAffine64`, `RelationalAffineAnalysis`)**: tracks canonical `(base_id, scale, offset)` modulo `2^64` alongside `ModularStride x KnownBits x IntRange`, with deterministic union-find base canonicalization, transitive dereference (`b == a + 64`, `b + 100 -> a + 164`), algebraic base cancellation (`(base + 128) - (base + 0) == 128`), `relativeDiff`, strictly wrapping-safe `proveNoAliasWrappingSafe` (rejecting wrap-around traps like `base - 16` or `base + x * 128` at `x = 2^57`, proving disjointness only when every valuation satisfies `len1 <= (p2 - p1) mod 2^64 <= 2^64 - len2`), and `proveRelativeAlignment` (`(base + 128*row_a) - (base + 128*row_b) ≡ 0 mod 128` for Blackwell 2D TMA swizzle). Strictly monotone finite-height cyclic widening & scale-countdown immunity guarantee bounded convergence and idempotent `DidMerge.a_changed == false`.
- **3-action tiered memory-spill + remat Pareto B&B (`extractTieredParetoOptimal`, `verifyTieredScheduleStrict`, `refineHybridHwTieredPareto`)**: each eligible source tensor selects among `{keep_resident, rematerialize, spill_to_tier2}` over 1–8 lanes with exact `u2176` timestamps, explicit `spill_store_latency` + `spill_reload_latency`, Tier-2 `tier2_memory_budget` and `spill_traffic_bytes`, and 2D/3D/4D Pareto modes (`makespan_scratch`, `makespan_scratch_regs`, `makespan_scratch_traffic`, `makespan_scratch_regs_traffic`). On expensive intermediates (`d = 10`, store+reload = `3`, `200 B/20 regs`), `spill_to_tier2` achieves **`makespan = 20.0`** (`19.0` with Compute+DMA overlap) vs **`27.0`** for remat while freeing Tier-1 from **`250 → 150 B`**, whereas on cheap ops (`d = 1`), `rematerialize` wins at **`9.0`** (`0 B` traffic) and side-effecting ops spill safely without re-execution.
- **Verification (G38):** **299/299 Debug + 299/299 ReleaseSafe** from separate fresh caches and targeted G38 **15/15** in both modes; exhaustive 4-bit wrapping soundness oracle (`322,560` transfer valuations + `73,984` sound-and-complete exact alias checks + interval sweeps -> `0` unsound claims) + `100,000` random 64-bit checks; clean-room `u2304` brute-force oracle across **48 randomized multi-lane DAGs** (`M = 1..8`, all 4 objectives, 96 pruned/unpruned solves -> `0` discrepancies); fail-closed strict verifier tampering/budget/missing-reload controls, per-expansion `scheduling.max_states` vs global `max_total_states`/`max_expansions` & conservative `is_exact` checks, joint E-Graph co-selection, and exhaustive OOM. Static ReleaseSafe CLI (`20/20` DSL + `4/4` JSON), G31 `22+1` manifest & immutable consumer (`2/2` Debug/RS + `9/9` RF), `zig fmt --check .`, and `git diff --check` all pass. See [relational affine proofs, tiered spill semantics, verification and limits](docs/g38-relational-affine-tiered-spill.md).

### G37: Exact Bounded Rematerialization & Sound Modular-Strided Analysis

`extractRematParetoOptimal` / `refineHybridHwRematPareto` add opt-in pure recomputation over canonical consumer partitions and 1–8-lane event schedules. `verifyRematScheduleStrict` checks original/clone value trees, eligibility, live inputs, lane/transfer legality and exact resource/event metrics. Witness times are **`u2176` multiples of `2^-1074`**, with makespan/cost rounded once; legacy G36 binary64 schedules are unchanged. Exactness certifies only the requested bounded choice × duplication × schedule space, and every state/plan/vertex/frontier omission clears it.

- **Modeled pressure escape, not free compute:** a long-lived activation improves **`250→150 B`, `25→15 registers`**, making a `200 B/20-register` budget feasible, while makespan rises **`8→9`**. A real e-class choice plus recomputation unlocks the same budget where both once-only choices are infeasible. Recursive input-tree recomputation gives **`11/180 B`** with two extra executions; forbidding input recomputation correctly makes it infeasible. These are deterministic CPU model fixtures, not GPU or timing measurements.
- **Modular stride × known bits/ranges:** exact GCD join and `u128` CRT support singleton/top/bottom, non-power strides and low-bit alignment. Arbitrary add/sub/mul moduli survive only with proven no-wrap bounds; otherwise `gcd(m,2^64)` retains the sound power-of-two factor. Bounded **`3*x+1` vs `3*y+2`** proves disjointness, while unrestricted wrapping correctly retains the concrete **`x=0xaaaa_aaaa_aaaa_aaab`, `3*x+1==2`** witness. Built-in cyclic merging bounds class transitions by **`585+64=649`**; conservative non-bottom is not a satisfiability proof.
- **Verification (G37 v2):** **285/285 Debug + ReleaseSafe** from separate fresh caches and targeted G37 **16/16** (including G37 v2 regressions for `verifyRematScheduleStrict` fail-closed `NaN`/negative `makespan_budget`, per-expansion `scheduling.max_states` continuation vs global `max_total_states`, and `is_exact` cap semantics). Independent unpruned `u2304` event/resource and limb-RNE cost oracle over **64 integer/decimal DAGs**, all M=1..8, both objectives, active transfer/event/resource caps, **256 pruned/unpruned production solves**, V≤10 and cascading recomputation; **61,440** small concrete modular transfer cases + **100,000** random64 checks, GCD/CRT/divisor-chain and non-power tile-alignment controls, cyclic idempotence, strict tampering/cap controls and exhaustive OOM including co-selection/frontier eviction. Static CLI **20/20 DSL + 4/4 JSON**, G31 **22+1** and immutable consumer **2/2 in both modes** pass; proof bytes, empty dependencies and pure-Zig/CPU-only discipline remain intact. See [API, bounded exactness, proof contract, wrapping semantics and limits](docs/g37-remat-modular-stride.md).

### `egraph v2.2.0` (G28): General `k <= 3` Multi-Stream Hybrid + `IncrementalHybridExtractor`, Compressed Columnar `EGRPH05` Persistence

All paired ReleaseFast measurements collected on the same ARM64 host across 3 Linux `wait4` trials (wall-clock + Peak RSS) against unmodified Rust `egg 0.11.0` (`73975c98`, `--release`) and Rust `egglog 3.0.0` (`04249aea`, `--release`) via [`bench/g28.zig`](bench/g28.zig) & [`bench/egg_egglog_g28_v22_k3_egrph05.rs`](bench/egg_egglog_g28_v22_k3_egrph05.rs):

| Workload (3 paired `wait4` trials) | **Zig `egraph v2.2.0` ReleaseFast** | Paired Baseline / Unmodified Rust `egg` & `egglog` | Verified Advantage |
| --- | ---: | ---: | --- |
| **G28a. 3-Highway `64L+1×(6×4 Cyc)` (`227` cls, `art=0, k2=0, k3=3`)** | **Hybrid 1T: `3.29–3.45 ms`** (`exact=true, cost=240.4`) · **IncrUpdate: `246.6–253.7 µs`** (`1/4` dirty, `cost=225.4`) | Global BnB: **`527.08–528.85 ms`** (`exact=false`, hit 2M cap, suboptimal `cost=259.0`) | **`153×–161×` faster** & proven optimal; **`13.3×`** incremental update |
| **G28a. 3-Highway `256L+4×(6×4 Cyc)` (`881` cls, `k3=15, regs=16`)** | **`1T: 11.95–12.86 ms · 4T: 6.47–7.55 ms`** (`exact=true, cost=914.4`) · **IncrUpdate: `528.3–535.4 µs`** (`1/16` dirty, RSS `10.65–13.11 MiB`) | Pure TW fails (`CycleDetected`); global BC > cap | **`1.70×–1.86×` 4T** · **`22×–24×` incremental update** (`exact=true`) |
| **G28b. Compressed `EGRPH05` (`200k` rows, 8T Merkle-SHA-256)** | **`0.29 MiB`** (`7.86×` smaller!) · 8T save `1.55–1.56 ms` / verify **`0.18 ms`** · RO-SIMD: **`487.3–494.3 µs`** (RSS **`11.74 MiB`**) | `EGRPH03`: `2.31 MiB`, `1,107.9–1,123.8 µs` · Rust `egglog 3.0.0`: **`1,838.1–1,857.8 ms`** (RSS **`290.38 MiB`**) | **`7.86×` smaller · `2.24×–2.31×` faster than `EGRPH03` · `3,718×–3,812×` & `24.7×` less RSS vs `egglog`** |
| **G28b. Compressed `EGRPH05` (`2,000,000` live rows, 8T Merkle)** | **`3.12 MiB`** (`7.42×` smaller!) · 8T save `13.62–13.67 ms` / verify **`0.35 ms`** · RO-SIMD: **`4,435.7–4,441.7 µs`** (`4.44 ms`) | Uncompressed `EGRPH03`: `23.13 MiB`, `10,996.4–11,153.9 µs` (`11.0 ms`) | **`7.42×` smaller on disk/RAM & `2.48×–2.51×` faster SIMD query** |
| **G28c. `ScopedHybridEngine` 64-Branch CFG Proof (`1,026` nodes)** | **`5,658.9–5,727.5 µs`** (`88.4–89.5 µs/branch`, incl. `EGPRF02` zero-trust SHA-256 verify, RSS **`8.41 MiB`**) | Rust `egg 0.11.0` `clone+union+explain`: **`56,724.8–57,701.0 µs`** (`886–902 µs/branch`, RSS `8.42 MiB`) | **`9.90×–10.19×` faster** WITH zero-trust SHA-256 proof audit! |

All **211/211** Debug & ReleaseSafe tests (including oracle parity across mandatory & optional `k <= 3` 8-state DP, `IncrementalHybridExtractor`, all 4 `EGRPH05` column encodings, `EGRPH05 + EGRPH04` overlay, & exhaustive OOM across all 3 G28 pillars), **248-line** (`< 250`) untouched zero-trust `ProofVerifier`, and **18/18** CLI `v2.2.0` scripts pass. See the [G28 report](docs/benchmark-vs-egg-egglog.md#g28-v220-general-k--3-multi-stream-hybrid--incrementalhybridextractor-compressed-egrph05).

### `egraph v2.1.0` (G27): 2-Vertex Cut Hybrid Decomposition, `ScopedHybridEngine` & Zero-Alloc SIMD `ReadOnlyView` Aggregates

All paired ReleaseFast measurements collected on the same ARM64 host across 3 Linux `wait4` trials (wall-clock + Peak RSS) against unmodified Rust `egglog 3.0.0` (`04249aea`, `--release`) via [`bench/g27.zig`](bench/g27.zig) & [`bench/egg_egglog_g27_v21_k2_roagg.rs`](bench/egg_egglog_g27_v21_k2_roagg.rs):

| Workload (3 paired `wait4` trials) | **Zig `egraph v2.1.0` ReleaseFast** | Paired Baseline / Unmodified Rust `egglog 3.0.0` | Verified Advantage |
| --- | ---: | ---: | --- |
| **G27a. Dual-Stream `64L+1×(6×4 Cyc)` (`158` cls, `art=0`)** | **`15.551–17.196 ms`** (`k2=4`, `regs=5 [tw=4,bc=1]`, `cost=169.9`, `exact=true`, `auto=hybrid`) | Global BnB: **`22.655–32.152 ms`** (`cost=169.9`, `exact=true`) | **`1.32×–2.07×` faster**, bit-exact (`0` 1-cuts!) |
| **G27a. Dual-Stream `256L+4×(6×4 Cyc)` (`618` cls, `art=0`)** | **`1T: 61.98–67.47 ms · 4T: 25.33–26.96 ms`** (`k2=16`, `regs=17 [tw=13,bc=4]`, `cost=662.6`, `exact=true`) | Pure TW fails (`CycleDetected`); global BC > cap | **`2.30×–2.63×` 4T speedup**, proven `exact=true` |
| **G27b. `ScopedHybridEngine` 63-Blk DomTree (`2.0k` EG + `4.1k` DB)** | **`1.346–1.477 ms`** (`blks=63, eq_hits=62, cost_sum=930, restored=true`, RSS **`10.25–10.50 MiB`**) | Rust `egglog 3.0.0` `EGraph::clone`: **`787.21–867.73 ms`** (`eq_hits=62, cost_sum=930`, RSS **`138.9–139.0 MiB`**) | **`533×–609×` faster & `13.2×–13.6×` less RSS** |
| **G27c. `ReadOnlyView` 200k-Row SIMD Range + SemiJoin + GroupBy** | **`669.9–675.9 µs`** (`0` allocs, `range=40400, semi=100000, grps=1000`, RSS **`17.09 MiB`**) | Zig full load: **`11.53–11.89 ms`** · Rust `egglog 3.0.0`: **`2,100.1–2,113.1 ms`** (RSS **`290.25 MiB`**) | **`17.1×–17.7×` vs load · `3,126×–3,153×` & `17.0×` less RSS vs `egglog`** |

All **206/206** Debug & ReleaseSafe tests (including brute-force oracle for mandatory & optional `2×2` DP regimes, cross-boundary `EGPRF02` proofs, & exhaustive OOM across all 3 G27 pillars), **248-line** (`< 250`) untouched zero-trust `ProofVerifier`, and **17/17** CLI `v2.1.0` scripts pass. See the [G27 report](docs/benchmark-vs-egg-egglog.md#g27-v210-2-vertex-cut-hybrid-decomposition-scopedhybridengine-and-simd-readonlyview-aggregates).

### Landmark `egraph v2.0.0` (G26): Complete Advantage Over Unmodified Rust `egg 0.11.0` & `egglog 3.0.0`

All paired ReleaseFast measurements collected on the same ARM64 host across 3 Linux `wait4` trials (wall-clock + Peak RSS) against unmodified Rust `egg 0.11.0` (`73975c98`, `--release`) and Rust `egglog 3.0.0` (`04249aea`, `--release`) with verified exact output parity:

| Production Compiler Capability | **Zig `egraph v2.0.0` ReleaseFast** | Unmodified Rust `egg 0.11.0` / `egglog 3.0.0` | Verified Advantage |
| --- | ---: | ---: | --- |
| **G26a. Hybrid TW+ILP (`256L + 4×(6×4 Cyc)`, `362` cls)** | **`26.16–26.41 ms`** (4T, `exact=true`, `regs=9 [5 TW, 4 BC]`) | Pure TW fails (`CycleDetected`); global BnB `91–99 ms` for just `1` pocket (`~4.7×` slower on `64L+1p`) | **`4.5×–4.9×` vs BnB (1p) · `2.90×–3.04×` 4T scaling** |
| **G26b. `ScopedDatabase` 63-Blk DomTree (`5k` facts)** | **`0.662–0.666 ms`** (`7.57 MiB` RSS, `restored=true`) | Rust `egglog 3.0.0` `EGraph::clone`: **`14.99–17.03 ms`** (`19.22 MiB` RSS) | **`22.6×–25.7×` faster & `2.54×` less RSS** |
| **G26c. Parallel Merkle-SHA-256 `EGRPH03` (`2M` rows)** | **save `1.52 ms` · verify `1.35 ms`** (8T, `det=true`) | Standard serial SHA-256: `save 11.16–11.21 ms` · `verify 10.32–10.41 ms` | **`7.36×–7.38×` save · `7.62×–7.67×` verify (8T)** |
| **G25b. `ScopedEGraph` 63-Blk DomTree (`4,997`n IR)** | **`1.098–1.115 ms`** (`7.17 MiB` RSS) | Rust `egg 0.11.0` clone-per-block: **`156.1–161.8 ms`** (`12.02 MiB` RSS) | **`140×–147×` faster & `40%` less RSS** |
| **G25c. `ReadOnlyView` 2/3-Way Join (`101k` rows)** | **`163.2–168.4 µs`** (`0` allocs, `13.75 MiB` RSS) | Rust `egglog 3.0.0`: **`796.1–800.8 ms`** (`207.72 MiB` RSS) | **`4,727×–4,907×` faster & `15.1×` less RSS** |
| **G24b. NEON Bandit `AdaptiveRunner` (100-Rule Pass)** | **`16.44–19.40 ms`** (`7.68 MiB` RSS) | Rust `egg 0.11.0`: **`37.77–39.96 ms`** (`10.18 MiB` RSS) | **`2.06×–2.43×` faster & `24.5%` less RSS** |
| **G19/G18. Multi-Core 588k-Node E-Graph Sat (8T)** | **`330 ms`** (`107–111 MiB` RSS) | Rust `egg 0.11.0`: **`541 ms`** (`149 MiB` RSS) | **`1.64×` faster & `28%` less RSS** |
| **G17. Zero-Trust `EGPRF01/02` Proofs (`248L` verifier)** | **`25.1 µs` gen / `3.1 µs` verify** | Rust `egg 0.11.0` `explain_equivalence`: **`736–739 µs`** | **`29×` faster + `< 250`-line zero-trust verifier** |
| **G16. Compact Flat-Slab `DRed` (`100k` facts)** | **`105–114 µs`** (`19.06 MiB` RSS) | Rust `egglog 3.0.0` remat: **`~76 ms`** (`19.62 MiB` RSS) | **`667×–714×` faster at lower RSS** |

#### G26 (`v2.0.0`) Paired 3-Trial `wait4` Details

\`bench/g26.zig\` runs standalone (\`g26a\`/\`g26b\`/\`g26c\`/\`all\`) or inside \`bench-vs\`; [\`bench/egg_egglog_g26_v20_platform.rs\`](bench/egg_egglog_g26_v20_platform.rs) runs the matched Rust \`egglog 3.0.0 --release\` baseline.

| Workload (3 paired `wait4` trials) | Zig `egraph v2.0.0` ReleaseFast | Paired Baseline |
| --- | ---: | --- |
| **G26a. Hybrid `64L + 1×(6×4 Cyc)` (`91` cls)** | **19.743–20.370 ms** (`regs=3 [tw=2,bc=1]`, `seps=2`, `auto=hybrid`, `cost=202.5`, `exact=true`) | Global BnB: **90.915–99.092 ms** (`cost=202.5`) — **`4.5×–4.9×` faster**, bit-exact! |
| **G26a. Hybrid `256L + 4×(6×4 Cyc)` (`362` cls)** | **1T: 75.968–79.710 ms · 4T: 26.161–26.408 ms** (`regs=9 [tw=5,bc=4]`, `cost=809.0`, `exact=true`) | **`2.90×–3.04×` 4T speedup** across 4 independent cyclic pockets (pure TW fails; global BC > cap) |
| **G26b. `ScopedDatabase` 63-Blk DomTree (`5k` facts)** | **0.662–0.666 ms** (`fast_sum=258, cost_sum=1293, restored=true`, RSS **`7.57 MiB`**) | Rust `egglog 3.0.0` `EGraph::clone`: **14.991–17.025 ms** (`fast_sum=258, cost_sum=1293`, RSS `19.22 MiB`) — **`22.6×–25.7×` faster & `2.54×` less RSS!** |
| **G26c. Merkle-SHA-256 `EGRPH03` (`2M` rows, `15.5 MiB`)** | **save: `1.52 ms` (8T) / `2.92–3.24 ms` (4T) · verify: `1.35–1.36 ms` (8T) / `2.68–2.85 ms` (4T)** (`det=true`) | Standard serial SHA-256: `save 11.16–11.21 ms` · `verify 10.32–10.41 ms` — **`7.36×–7.38×` save & `7.62×–7.67×` verify on 8T!** |

All **200/200** Debug & ReleaseSafe tests (including brute-force oracle, per-block `EGPRF02` zero-trust proofs, `ScopedDRedSession`, & exhaustive OOM across all 3 G26 pillars), **248-line** (`< 250`) untouched zero-trust `ProofVerifier`, and **16/16** CLI `v2.0.0` scripts pass. See the [G26 report](docs/benchmark-vs-egg-egglog.md#g26-v200-hybrid-treewidthilp-decomposition-scopeddatabase-and-parallel-merkle-sha-256-egrph03).

### G25 (`v1.9.0`): Unified Exact Auto-Portfolio, CFG Dominator-Scoped `ScopedEGraph` & Zero-Copy RO Equi-Join / Parallel `EGRPH03`

`bench/g25.zig` runs standalone (`g25a`/`g25b`/`g25c_join`/`g25c_par`/`all`) or inside `bench-vs`; [`bench/egg_egglog_g25_scoped_rojoin.rs`](bench/egg_egglog_g25_scoped_rojoin.rs) compares head-to-head against unmodified Rust `egg 0.11.0` (`73975c98`, `--release`) and Rust `egglog 3.0.0` (`04249aea`, `--release`) across 3 paired Linux `wait4` trials (exact output parity on every workload).

| Workload (3 paired `wait4` trials) | Zig `egraph v1.9.0` ReleaseFast | Unmodified Rust `egg 0.11.0` / `egglog 3.0.0` / Baseline |
| --- | ---: | --- |
| **G25a. `extractExactAuto` 64L ML Diamond (low-tw)** | **331.4–332.9 µs** prof + **0.370–0.394 ms** solve (`solver=treewidth`, `tw=3`, `cost=458.0`, `exact=true`) | Auto-selected polynomial Treewidth DP; bit-exact parity vs BnB & Branch-and-Cut |
| **G25a. `extractExactAuto` Dense `6×4` Cyclic Mesh (`4`R)** | **133.0–145.0 µs** prof + **7.174–7.275 ms** solve (`solver=branch_cut`, `tw=8`, `cost=69.0`, `exact=true`, RSS **`7.32 MiB`**) | Auto-selected ILP Branch-and-Cut; brute-force oracle verified |
| **G25b. `ScopedEGraph` 63-Blk CFG DomTree (`4,997`n base)** | **1.098–1.115 ms** (`cost_sum=70.0`, `base_restored=true`, RSS **`7.16–7.17 MiB`**) | Rust `egg 0.11.0` clone-per-block: **156.140–161.769 ms** (`cost_sum=70`, RSS `11.94–12.02 MiB`) — **`140×–147×` faster & `40%` less RSS!** |
| **G25c. `ReadOnlyView` 2/3-Way Equi-Join (`101k` rows, 0-alloc)** | **163.2–168.4 µs** (`j2=1000, j3=1000`, `0` allocs, RSS **`13.75–13.76 MiB`**) | Zig full load+FreeJoin: **6,135–7,322 µs** (**`37.6×–43.5×` faster**); Rust `egglog 3.0.0`: **796.1–800.8 ms** (RSS `207.72 MiB`) — **`4,727×–4,907×` faster & `15.1×` less RSS!** |
| **G25c. Parallel `EGRPH03` Writer (`2M` rows, `23.1 MiB`)** | **mmap-enc: `1.18 -> 0.41–0.47 -> 0.26 ms` (1T/4T/8T = `4.46×–4.61×`)** · full SHA-256: `21.76–22.26 ms` (`det=true`) | 100% bit-for-bit identical bytes & SHA-256 (`1T == 4T == 8T`); serial SHA-256 accounts for ~`19 ms` of full save |

All **194/194** Debug & ReleaseSafe tests (including brute-force oracle, per-block `EGPRF02` zero-trust proofs, & exhaustive OOM across all 3 G25 pillars), **248-line** (`< 250`) untouched zero-trust `ProofVerifier`, and **15/15** CLI `v1.9.0` scripts pass. See the [G25 report](docs/benchmark-vs-egg-egglog.md#g25-v190-unified-exact-auto-portfolio-cfg-dominator-scoped-e-graph-and-zero-copy-ro-equi-join--parallel-egrph03).

### G24 (`v1.8.0`): Global ILP Branch-and-Cut DAG Extractor, NEON Bandit `AdaptiveRunner` & Zero-Copy `ReadOnlyView`

`bench/g24.zig` runs standalone (`g24a`/`g24b_ad`/`g24b_rr`/`g24c`/`all`) or inside `bench-vs`; [`bench/egg_egglog_g24_ilp_adaptive.rs`](bench/egg_egglog_g24_ilp_adaptive.rs) compares head-to-head against unmodified Rust `egg 0.11.0` (`73975c98`) `--release` (`BackoffScheduler`) across 3 paired Linux `wait4` trials on identical 1,024-expression × 100-rule compiler passes (all achieving exact simplified `cost = 3`).

| Workload (3 paired `wait4` trials) | Zig `egraph v1.8.0` ReleaseFast | Unmodified Rust `egg 0.11.0` / Baseline |
| --- | ---: | --- |
| **G24a. `BranchCutDagExtractor` Dense `4×4` Mesh+Cycle (`16` cls, `4`R)** | **1.569–1.597 ms** (`cost=58.0`, `bb=41`, `cyc=1`, `gmi=4`, `exact=true`) | `OptimalDagExtractor` BnB: **1.909–1.928 ms** (`cost=58.0`) — **`1.2×` faster**, oracle-verified |
| **G24a. `BranchCutDagExtractor` Dense `6×4` Mesh+Cycle (`24` cls, `4`R)** | **14.372–14.462 ms** (`cost=70.0`, `bb=147`, `cyc=1`, `gmi=4`, `exact=true`, RSS **`7.23–7.25 MiB`**) | `OptimalDagExtractor` BnB: **88.399–88.771 ms** (`cost=70.0`) — **`6.1×–6.2×` faster**, zero external ILP deps! |
| **G24b. `AdaptiveRunner` 100-Rule Pass (`1,024` exprs, `120k` cap)** | **16.440–19.402 ms** (`13,414` nodes, `cost=3`, `779` NEON skips, `4` backoffs, RSS **`7.68 MiB`**) | Rust `egg 0.11.0`: **37.771–39.955 ms** (`21,807` nodes, `cost=3`, RSS `10.17–10.18 MiB`) — **`2.06×–2.43×` faster, `38.5%` fewer nodes & `24.5%` less RSS**; classic round-robin: **292.7–300.6 ms** (`119,134` nodes, `49.30 MiB`) — **`15.4×–18.1×` faster & `84.4%` less RSS!** |
| **G24c. `ReadOnlyView` `EGRPH03` 100,419-row DB (0-alloc open + 1k q)** | **0.855–0.862 µs** open + **0.64–0.65 µs** 1k queries (`0` heap allocs) | Full heap `loadDatabaseSnapshot`: **2,420.1–2,717.7 µs** (**`2,829×–3,153×` faster!**); Rust `egglog 3.0.0` remat: `832–844 ms` |
| **G24c. `ReadOnlyView` `EGRPH01` 10,000-node E-Graph (open + 1k q)** | **2.45–2.49 µs** (`0` heap bytes, direct `O(1)` `lookupClass` + `lookupDynNode`) | Zero-deserialization slice/`mmap`-ready build-cache query index |

All **188/188** Debug & ReleaseSafe tests (including brute-force enumerator oracle & exhaustive OOM across all 3 G24 pillars), **248-line** (`< 250`) zero-trust `ProofVerifier`, and **14/14** CLI `v1.8.0` scripts pass. See the [G24 report](docs/benchmark-vs-egg-egglog.md#g24-v180-global-ilp-branch-and-cut-extractor-neon-bandit-adaptiverunner-and-zero-copy-readonlyview).

### G23 (`v1.7.0`): Conditional SMT-Guarded Rewrites, Incremental Cost-Delta Re-Extraction & Compact `EGRPH04` Delta-Snapshots

`bench/g23.zig` runs standalone or inside `bench-vs`; [`bench/egg_egglog_g23_guard_incr.rs`](bench/egg_egglog_g23_guard_incr.rs) compares head-to-head against unmodified Rust `egg 0.11.0` (`73975c98`) `--release` (`ConditionalApplier` + `explain_equivalence`) and Rust `egglog 3.0.0` (`04249aea`) `--release` across 3 paired Linux `wait4` trials.

| Workload (3 paired trials) | Zig `egraph v1.7.0` ReleaseFast | Unmodified Rust `egg 0.11.0` / `egglog 3.0.0` / Full Baseline |
| --- | ---: | --- |
| **G23a. Guarded Sat + SHA-256 Witness `EGPRF02` (128 exprs)** | **219.4–223.7 µs** sat · **2.5–2.6 µs** proof · **1.5–1.6 µs** verify (`gsteps=1`, `224 B`, `258` pos / `66` neg hits) | Rust `egg 0.11.0`: **287.2–292.5 µs** sat · **171.3–177.8 µs** explain (no witness/verifier) — **`1.30×` faster sat, `68×` faster proof gen, `2.05×` faster end-to-end!** |
| **G23b. `IncrementalDagExtractor` `64L / 128L / 256L` (1-layer Δ)** | **0.97–1.25 / 1.72–2.09 / 2.13–3.60 µs** (`dirty=1/{65,129,257}`, `parity=true`) | Full exact `extractOptimalAuto`: **250.8–253.7 / 510.7–520.9 / 1,087.3–1,153.2 µs** — **`202×–511×` faster with bit-exact cost parity!** |
| **G23b. `IncrementalHwScheduleCache` `64L / 128L` (2-stream 0-spill)** | **50.2–61.2 / 189.5–189.8 µs** (`fast=8/8`, `parity=true`) | Full exact `extractHardwareScheduleOptimal`: **265.9–300.4 / 712.3–770.2 µs** — **`4.0×–6.0×` faster with bit-exact schedule parity!** |
| **G23c. `EGRPH04` Delta (100,419-row DB + 100 muts)** | **0.241–0.274 ms** save · **0.525–0.572 ms** apply (**`754 B`** patch vs `797.0 KiB` = **`1,082×` smaller!**, RSS **`15.51 MiB`**) | Full `EGRPH03` load: **2.457–2.912 ms** (`5×` faster); Rust `egglog 3.0.0` remat: **832.0–843.8 ms** (RSS `169.68 MiB`) — **`1,466×–1,592×` faster & `10.9×` less RSS!** |
| **G23c. `HybridEngine.runHybridSaturationParallel` (32-Rule)** | **1.557–1.673 ms (1T) / 1.597–1.702 ms (4T) / 1.610–1.717 ms (8T)** (`rows=768`, `det=true`) | Deterministic `1T == 4T == 8T` bit-identical term+relational saturation |

All **182/182** Debug & ReleaseSafe tests (including exhaustive OOM across all 3 pillars), **248-line** (`< 250`) zero-trust `ProofVerifier`, and **13/13** CLI `v1.7.0` scripts pass. See the [G23 report](docs/benchmark-vs-egg-egglog.md#g23-v170-guarded-smt-rewrites-incremental-cost-delta-re-extraction-and-egrph04-delta-snapshots).

### G22 (`v1.6.0`): Cross-Boundary Bidirectional Hybrid Bridge, Hardware Dual-Stream/0-Spill Register Extractor & Adaptive Multi-Query Batch Matcher

`bench/g22.zig` runs standalone or inside `bench-vs`; [`bench/egg_egglog_g22_hybrid_batch.rs`](bench/egg_egglog_g22_hybrid_batch.rs) compares head-to-head against unmodified Rust `egglog 3.0.0` (`04249aea`) `--release` across 3 paired Linux `wait4` trials (bit-for-bit identical row counts).

| Workload (3 paired trials) | Zig `egraph v1.6.0` ReleaseFast | Unmodified Rust `egg` / `egglog 3.0.0` / Baseline |
| --- | ---: | --- |
| **G22a. `HybridEngine` Chain-32 (sat / `EGPRF02`+verify / O(δ) rb)** | **44.58–46.49 / 34.43–38.56 / 56.06–62.65 µs** (`2,113 B`, `32` cong, RSS `10.50 MiB`) | Neither `egg` nor `egglog` combines native E-Graph/AC/Slotted + relational Datalog/semilattice + zero-trust `EGPRF02` + dual-engine O(δ) rollback |
| **G22b. Exact `64L / 128L / 256L` Blackwell TMA+TC Dual-Stream `0`-Spill** | **0.481–0.524 / 0.911–1.029 / 2.389–2.769 ms** (`exact=true`, `1.59×–1.60×` overlap, `128/128` regs, RSS **`10.50 MiB`**) | Linear `5·L` states (`320 / 640 / 1,280`), brute-force oracle verified; N/A in `egg` / `egglog` |
| **G22c. 32-Rule Skewed Compiler Batch (`2,048` rows exact)** | **1.409–1.429 ms** (1T, RSS **`10.50 MiB`**) | Rust `egglog 3.0.0`: **6.093–6.438 ms** (RSS `45.25–50.51 MiB`) — **`4.26×–4.56×` faster & `4.3×–4.8×` less RSS!** |
| **G22c. 64-Rule Skewed Compiler Batch (`4,096` rows exact)** | **1.867–2.181 ms (1T) / 1.792–2.040 ms (4T)** (RSS **`10.50 MiB`**) | Rust `egglog 3.0.0`: **9.761–9.851 ms** (RSS `48.37–48.50 MiB`) — **`4.50×–5.45×` faster & `4.6×` less RSS!** |
| **G22c. 64-Rule 2-Stage Multi-Epoch Pass (`1,536` final rows exact)** | **1.661–1.953 ms** (1T, RSS **`10.50 MiB`**, `96` clean skips) | Rust `egglog 3.0.0`: **8.034–8.799 ms** (RSS `46.53 MiB`) — **`4.26×–5.30×` faster & `4.4×` less RSS!** |

All **174/174** Debug & ReleaseSafe tests (including brute-force schedule oracle & exhaustive OOM), **234-line** (`< 250`) zero-trust `ProofVerifier`, and **12/12** CLI `v1.6.0` scripts pass. See the [G22 report](docs/benchmark-vs-egg-egglog.md#g22-v160-hybrid-term-graph-relational-bridge-hardware-dual-stream0-spill-extractor-and-adaptive-multi-query-batch-matcher).

### G21 (`v1.5.0`): Exact Pareto Frontier DAG Extractor, Universal O(delta) Checkpoints (`Database`/`AcEGraph`/`SlottedEGraph`), & Relational `EGPRF02` Proof Export

`bench/g21.zig` runs standalone or inside `bench-vs`; [`bench/egg_egglog_g21_proof_pareto.rs`](bench/egg_egglog_g21_proof_pareto.rs) compares head-to-head against unmodified Rust `egg 0.11.0` (`73975c98`) `--release` (`explain_equivalence`) and Rust `egglog 3.0.0` (`04249aea`) `--release` across 3 paired Linux `wait4` trials.

| Workload (3 paired trials) | Zig `egraph v1.5.0` ReleaseFast | Unmodified Rust `egg 0.11.0` / `egglog 3.0.0` / Baseline |
| --- | ---: | --- |
| **G21a. Exact 4-Pt Non-Convex Pareto Frontier (16L / 32L / 64L ML)** | **0.089–0.093 / 0.189–0.194 / 0.432–0.445 ms** (`complete=true`, RSS `10.38–10.50 MiB`) | Neither `egg` nor `egglog` supports lifetime-aware peak-memory scheduling or non-convex multi-objective Pareto frontiers |
| **G21b. 100k `Database` O(delta) `checkpoint` + 64 rewrites + `rollback`** | **8.2–8.4 µs** (`exact=true`, RSS **`18.30 MiB`**) | Zig `EGRPH03` clone: `3,489–4,764 µs` (**`425×–573×`**); Rust `egglog` 100k rebuild: `653–669 ms` @ `202.21 MiB` (**`~80,000×` & `11×` less RSS**) |
| **G21b. 20k `AcEGraph` / 4k `SlottedEGraph` O(delta) `cp+rw+rb`** | **19.7–20.5 µs** (`Ac`) / **91.2–94.4 µs** (`Slotted`) | Fresh/snapshot baseline: `4,793–5,952 µs` (**`243×–290×`**) / `3,368–4,205 µs` (**`36.9×–44.5×`**) |
| **G21c. Relational Proof Chain-32 (sat / `EGPRF02` export / zero-trust verify)** | **15.06–15.31 / 28.59–28.82 / 2.11–2.42 µs** (`2,113 B`, `32` cong) | Rust `egg` sat/explain: `46.9–47.7 / 716.3–718.7 µs` (**`25×` faster proof**, **`16.6×` end-to-end**); Rust `egglog` sat-only: `436.3–441.6 µs` (**`29×` faster**) |
| **G21c. Relational Proof Diamond-16 (`2^16` DAG export / verify)** | **15.50–15.63 / 1.36–1.61 µs** (`1,329 B`, `17` steps, `16` reused) | Exponential DAG congruence compressed linearly (`O(D)` vs `O(2^D)`), verified by **234-line** `< 250` `src/proof_verifier.zig` |

All **168/168** Debug & ReleaseSafe tests (including exhaustive OOM), **234-line** (`< 250`) zero-trust `ProofVerifier`, and **11/11** CLI `v1.5.0` scripts pass. See the [G21 report](docs/benchmark-vs-egg-egglog.md#g21-v150-exact-pareto-frontier-universal-odelta-checkpoints-and-relational-egprf02-proofs).

### G20 (`v1.4.0`): Relational Exact Shared-DAG Extractor, Streaming `EGRPH03` Snapshots & O(delta) Checkpoints

`bench/g20.zig` runs standalone or inside `bench-vs`; [`bench/egglog_g20_extract_snap.rs`](bench/egglog_g20_extract_snap.rs) runs unmodified Rust `egglog 3.0.0` (`04249aea`) `--release` directly against its internal `extract_value` (`TermDag`, zero S-expr printing) and 100k-row re-materialization (3 paired `wait4` trials).

| Workload | Zig `egraph v1.4.0` ReleaseFast | Unmodified Rust `egglog 3.0.0` / Baseline |
| --- | ---: | --- |
| **G20a. RelExtract 16L / 32L / 64L ML DAG (Tree)** | **0.020–0.022 / 0.013–0.015 / 0.050–0.056 ms** | Rust `egglog` `extract_value`: **0.054–0.056 / 0.085–0.086 / 0.149 ms** (**`2.5×–6.5×` faster**; RSS `10.38–10.50` vs `10.62 MiB`) |
| **G20a. RelExtract 16L / 32L / 64L ML DAG (Exact Shared-DAG)** | **0.253–0.292 / 0.411–0.450 / 0.922–1.042 ms** (`cost=209/417/833`, `257` nodes at 64L) | Rust `egglog` 64L `tree_cost` overflows `u64::MAX` (`18446744073709551615`), emitting **`394` unfused nodes** (`35%` larger!) |
| **G20b. Streaming `EGRPH03` 100,419 Rows (save / sha256 / load)** | **0.77–0.78 / 0.52 / 2.99–4.10 ms** (`797.2 KiB`, RSS **`12.36 MiB`**) | Rust `egglog` 100k remat: **75.69–76.62 ms** (RSS `19.29 MiB`) — **`18.5×–25.5×` faster load & `36%` lower RSS!** (`4.5×–5.1×` vs Zig remat) |
| **G20c. O(delta) `checkpoint()` + 64 Rewrites + `rollback()` (50k nodes)** | **62.3–64.0 µs** (`checkInvariants()` exact) | Full snapshot clone+reload: **7,675–8,117 µs** (**`121×–127×` faster**, zero full-graph copy!) |

All **158/158** Debug & ReleaseSafe tests (including exhaustive OOM), **234-line** (`< 250`) zero-trust `ProofVerifier`, and **10/10** CLI `v1.4.0` scripts pass. See the [G20 report](docs/benchmark-vs-egg-egglog.md#g20-v140-relational-exact-dag-extraction-streaming-egrph03-snapshots-and-odelta-checkpoints).

### G19 (`v1.3.0`): Low-RSS Multi-Core Saturation, Algebraic Semilattice `DRed`

`bench/g19.zig` runs standalone or inside `bench-vs`; [`bench/egg_g18_scale.rs`](bench/egg_g18_scale.rs) and [`bench/egglog_g19_lattice.rs`](bench/egglog_g19_lattice.rs) run unmodified Rust `egg 0.11.0` (`73975c98`) and Rust `egglog 3.0.0` (`04249aea`) `--release` on identical graphs, node/class counts, and verified value checksums (3 paired `wait4` trials).

| Workload | Zig `egraph v1.3.0` ReleaseFast | Unmodified Rust Baseline / Verification |
| --- | ---: | --- |
| **G19a. Scale 72k→104k Sat (`104,002` nodes, `32,002` cls, 1T / 4T / 8T)** | **45.1–49.2 / 34.0–35.9 / 31.1–34.1 ms** (`1T==4T==8T`) | Rust `egg 0.11.0` (1T): **90.37–96.88 ms** (**`2.84×–3.03×` 8T**) |
| **G19a. Deep 12-Rule 36k→588k Sat (`588,030` nodes, `180,025` cls, 1T / 4T / 8T)** | **454–460 / 334–353 / 317.9–341.2 ms** (**Peak RSS `107.0–107.7 MiB`!**) | Rust `egg 0.11.0` (1T): **533.7–590.1 ms** (Peak RSS **`148.96 MiB`**) — **`1.58×–1.77×` faster AND `28%` lower RSS!** |
| **G19b. CFG Bitset Dataflow (`:merge bit_or`, 2k blks, exact `sum=383,500`)** | **1.402–1.411 ms** sat / **116.9–126.7 µs** `DRed` back-edge ret | Rust `egglog 3.0.0`: **3.806–3.829 ms** (**`2.70×–2.73×` sat / `30×–33×` `DRed`**, RSS `10.50` vs `10.86–10.95 MiB`) |
| **G19b. Cost Lattice Fixpoint (`:merge min`, 2k nodes, exact `sum=83,000`)** | **0.666–0.692 ms** sat / **14.3–14.7 µs** `DRed` shortcut ret | Rust `egglog 3.0.0`: **0.905–0.930 ms** (**`1.31×–1.40×` sat / `62×–64×` `DRed`**) |
| **G19b. Interval Range Lattice (`:merge interval_join`, 1k nodes)** | **0.392–0.423 ms** sat / **7.0–7.1 µs** `DRed` ret | Zero-box packed 32-bit `[i16, i16]` interval semilattice + cyclic ghost-free `DRed` |

All **151/151** Debug & ReleaseSafe tests (including exhaustive OOM), **234-line** (`< 250`) zero-trust `ProofVerifier`, and **9/9** CLI `v1.3.0` scripts pass. See the [G19 report](docs/benchmark-vs-egg-egglog.md#g19-v130-low-rss-multi-core-saturation-algebraic-semilattice-dred).

### G18 (`v1.2.0`): Adaptive Cardinality `FreeJoin` Planner, `EGPRF02` AC/Slotted Proofs & Work-Stealing Multi-Core Saturation

`bench/g18.zig` runs standalone or inside `bench-vs`; [`bench/egglog_g18_skewed.rs`](bench/egglog_g18_skewed.rs) and [`bench/egg_g18_scale.rs`](bench/egg_g18_scale.rs) run unmodified Rust `egglog 3.0.0` (`04249aea`) and Rust `egg 0.11.0` (`73975c98`) `--release` on identical inputs, row counts, and final e-node/e-class counts (3 paired `wait4` trials).

| Workload | Zig `egraph v1.2.0` ReleaseFast | Unmodified Rust Baseline / Verification |
| --- | ---: | --- |
| **G18a. Skewed 5-Way Compiler Join (70k rows, exact `64` rows)** | **0.115–0.128 ms** mat (`0.110–0.112 ms` query; `9–13 µs` plan) | Rust `egglog 3.0.0`: **15.50–15.98 ms** (**`124×–135×` mat / `141×–143×` query**, Peak RSS **`10.1–10.4` vs `121.5 MiB`**) |
| **G18a. Skewed 6-Way Chain Join (60k rows, exact `80` rows)** | **0.069–0.074 ms** mat (`0.049–0.090 ms` query) | Rust `egglog 3.0.0`: **3.44–3.49 ms** (**`47×–50×` mat**) |
| **G18b. `EGPRF02` 64-Term AC / 32-Binder Alpha Proof (gen / zero-trust verify)** | **123–124 / 5.04–5.05 µs** (`4,181 B`) · **119–122 / 3.93–4.25 µs** (`3,885 B`) | Independent **234-line** `ProofVerifier` (zero `EGraph`/`UF` imports) (`10.38 MiB` RSS) |
| **G18c. Scale 72k→104k Sat (`104,002` nodes, `32,002` cls, 1T / 4T / 8T)** | **61.2–62.5 / 50.7–50.9 / 48.3–49.9 ms** (`1T==4T==8T`) | Rust `egg 0.11.0` (1T): **95.24–97.34 ms** (**`1.55×` 1T / `1.93×–1.99×` 8T**) |
| **G18c. Deep 12-Rule 36k→588k Sat (`588,030` nodes, `180,025` cls, 1T / 4T / 8T)** | **486.9–492.5 / 402.9–405.5 / 379.1–390.9 ms** (`1T==4T==8T`) | Rust `egg 0.11.0` (1T): **539.74–570.53 ms** (**`1.10×–1.17×` 1T / `1.38×–1.50×` 8T**; 8T harness RSS `173.5–175.4 MiB` vs `149.0 MiB` 1T `egg`) |

All **145/145** Debug & ReleaseSafe tests (including exhaustive OOM), and **8/8** CLI `v1.2.0` scripts pass. See the [G18 report](docs/benchmark-vs-egg-egglog.md#g18-v120-adaptive-cardinality-freejoin-planner-egprf02-acslotted-proofs-and-work-stealing-multi-core-saturation).

### G17 (`v1.1.0`): Guarded AC + Exact Extraction, Zero-Trust `EGPRF01` Proofs & NEON Multi-Query `FreeJoin`

`bench/g17.zig` runs standalone or inside `bench-vs`; [`bench/egg_g17_proof.rs`](bench/egg_g17_proof.rs) and [`bench/egglog_g17_joins.rs`](bench/egglog_g17_joins.rs) run unmodified Rust `egg 0.11.0` (`73975c98`) and Rust `egglog 3.0.0` (`04249aea`) `--release` on identical graphs and match counts (3 paired `wait4` trials).

| Workload | Zig `egraph v1.1.0` ReleaseFast | Unmodified Rust Baseline / Verification |
| --- | ---: | --- |
| **G17a. Guarded AC 16-Term Sat + `extractAcOptimal` (Bin / Fused-8)** | **3.84–5.09 µs** sat / **1.87–2.37 / 1.54–1.94 µs** extract | Live `AcDomainData` prunes `0/0`; Fused-8 drops cost `150 (d5) → 48 (d3)` (`exact=true`) |
| **G17b. `EGPRF01` Chain-32 (gen / SHA-256 save / zero-trust verify)** | **25.06–25.40 / 4.63–4.80 / 3.05–3.17 µs** (`33` steps, `2,088 B`) | Rust `egg 0.11.0` `explain_equivalence`: **735.84–739.01 µs** (**`29.0×–29.5×` faster gen**, **`22.2×–22.5×` end-to-end**) |
| **G17b. `EGPRF01` Diamond-8 / 12 / 16 (`2^8..2^16` leaves, gen / verify)** | **4.7 / 8.4 / 10.3 µs** gen + **0.83 / 1.07 / 1.47 µs** verify (`9/13/17` DAG steps) | Rust `egg 0.11.0` `explain_equivalence` (tree): **27.6–28.8 / 39.2–39.6 / 52.3–52.5 µs** (**`4.6×–6.1×` faster**) |
| **G17c. NEON `@Vector(4, u32)` Sorted Intersections (16k bal / 128×16k skew)** | **36.5–36.6 µs** / **3.55–3.56 µs** | vs scalar two-pointer `56.0–56.6 µs` (**`1.53×–1.55×`**) / `26.1–27.3 µs` (**`7.35×–7.67×`**) |
| **G17c. 3-Way Triangle (400v/4k edges, exact `15,600` rows)** | **2.62–2.69 ms** mat (`1.11–1.13 ms` query) | Rust `egglog 3.0.0`: **3.24–3.47 ms** (**`1.21×–1.32×` mat / `2.87×–3.12×` query**) |
| **G17c. 4-Way 4-Clique (400v/4k edges, exact `32,000` rows)** | **6.37–6.64 ms** mat (`3.18–3.20 ms` query) | Rust `egglog 3.0.0`: **14.59–14.89 ms** (**`2.20×–2.34×` mat / `4.57×–4.69×` query**) |
| **G17c. 5-Way Cyclic Tensor Ring (200d, exact `17,200` rows)** | **2.87–3.00 ms** mat (`1.05–1.07 ms` query) | Rust `egglog 3.0.0`: **6.60–6.63 ms** (**`2.20×–2.31×` mat / `6.16×–6.33×` query**) |
| **G17c. 4-Rule Shared-Prefix Batch (exact `87,600` rows, 1T / 4T)** | **14.75–16.19 / 12.09–13.60 ms** mat (`4.40–4.44 / 2.14–2.25 ms` query) | Rust `egglog 3.0.0`: **22.77–22.96 ms** (**`1.67×–1.90×` mat**; **`2.44×–2.56×` 4T query vs seq**; lower RSS `19.8–21.1 MiB` vs `23.5 MiB`) |

All **139/139** Debug & ReleaseSafe tests (including exhaustive OOM), and **7/7** CLI `v1.1.0` scripts pass. See the [G17 report](docs/benchmark-vs-egg-egglog.md#g17-v110-guarded-ac-zero-trust-egprf01-proofs-and-neon-multi-query-freejoin).

### G16 (`v1.0.0`): Low-RSS Flat-Slab `DRed`, Canonical N-Ary AC Flattening & CLI Telemetry

`bench/g16.zig` runs standalone or inside `bench-vs`; [`bench/egg_egglog_g16_ac.rs`](bench/egg_egglog_g16_ac.rs) runs unmodified Rust `egg 0.11.0` (`73975c98`) and Rust `egglog 3.0.0` (`04249aea`) `--release` on identical 6/8/10-term AC workloads.

| Workload | Zig `egraph` ReleaseFast | Unmodified Rust Baseline / Verification |
| --- | ---: | --- |
| **G16a. Compact Flat-Slab `DRed` (100,419 facts, 32-deep chains)** | **105.5–113.5 µs** (`13.08 MiB = 137 B/fact`) | G14 reset **13.83–14.03 ms** (**`124×–133×`**); Rust `egglog 3.0.0` exact fresh **75.73–76.39 ms** (**`667×–714×`** at identical `94,508` paths). Standalone child Peak RSS **`19.06 MiB`** (**`7.45×` lower** than G15's `141.93 MiB`, below stateless Rust `egglog`'s `19.62 MiB`!) |
| **G16a. Compact Flat-Slab `DRed` (10,098 facts, 32-deep chains)** | **45.7–74.0 µs** (`1.32 MiB = 137 B/fact`) | G14 reset **1.12–1.17 ms** (**`20.5×–24.4×`**); Rust `egglog 3.0.0` exact fresh **8.16–8.36 ms** (**`110×–179×`** at identical `9,500` paths) |
| **G16b. Pure AC Finite Saturation — 6 / 8 / 10 terms (`comm+assoc`)** | **2.2 / 3.3 / 4.7–4.9 µs** (`15 / 21 / 27` nodes) | Rust `egg 0.11.0` **1.61 / 36.6 / 1,211–1,330 ms** (`608 / 6,058 / 57,012` nodes); Rust `egglog 3.0.0` **1.51 / 18.8 / 473–552 ms** (`608 / 6,058 / 57,012` nodes) → **`2,112×` fewer nodes** & **`96,500×–283,000×` faster** at 10 terms |
| **G16b. AC Cancellation — 6 / 8 / 10 terms (`s0+...+neg(s0)`)** | **3.5–3.9 / 4.8–4.9 / 6.3–6.4 µs** (`13 / 17 / 21` nodes, `sat=true`) | Rust `egg 0.11.0` **122.9–136.3 / 171.3–194.3 / 74.7–91.1 ms** (`21,754 / 37,404 / 41,038` live nodes; **fails to simplify at 10 terms** before 50k node limit) |
| **G16b. AC 8-Term Distributive Factoring** | **6.0 µs** (`17` e-nodes, `sat=true`) | Matches `a*b + x1..x6 + a*c -> a*(b+c) + x1..x6` directly over sorted multisets |
| **G16c. CLI v1.0.0 Showcase (`check-dred` + `peak-extract` + `stream-extract`)** | **29.3–29.5 µs** (in-process) | `bench/dsl/g16_v1_showcase.eg`; `--format json` telemetry & error JSON verified |

All **130/130** Debug & ReleaseSafe tests (including exhaustive OOM), and **6/6** CLI scripts pass with zero core regressions (`bench` M1 `88.6 ns/node`). See the [G16 report](docs/benchmark-vs-egg-egglog.md#g16-v100-low-rss-compact-dred-canonical-ac-flattening-and-cli-telemetry).

### Head-to-Head Standalone CLI Benchmark (`zig-out/bin/egraph` ReleaseFast vs Rust `egglog 3.0.0` `--release`)

Cold-start process wall-clock (20 runs via `posix_spawn + wait4`) and true child Peak RSS (`ru_maxrss`) on reproducible scripts under [`bench/dsl/`](bench/dsl/):

| CLI Script (`bench/dsl/*.eg`) | **Zig `egraph` CLI (`ReleaseFast`)** | Rust `egglog 3.0.0` (`--release`) | **Wall-Clock Speedup** | **Zig Peak RSS** | Rust `egglog` Peak RSS | **Memory Savings** |
|---|---:|---:|---:|---:|---:|---:|
| **`algebra.eg`** (12 rules, 6 iters + check + extract) | **1.480 ms** (`min 1.369 ms`) | 3.966 ms (`min 3.467 ms`) | **2.68× faster** | **1,536 KB (1.50 MB)** | 7,168 KB (7.00 MB) | **4.67× less RAM** |
| **`transitive_closure.eg`** (60v → 3,600 paths) | **1.326 ms** (`min 1.244 ms`) | 4.673 ms (`min 4.340 ms`) | **3.52× faster** | **1,280 KB (1.25 MB)** | 6,784 KB (6.63 MB) | **5.30× less RAM** |
| **`sssp.eg`** (80v weighted `:merge min`) | **0.817 ms** (`min 0.757 ms`) | 4.110 ms (`min 3.670 ms`) | **5.03× faster** | **1,152 KB (1.13 MB)** | 6,784 KB (6.63 MB) | **5.89× less RAM** |
| **`stratified_liveness.eg`** (100v + `not` anti-join) | **1.287 ms** (`min 1.197 ms`) | *(no native `not_in`)* | — | **1,408 KB (1.38 MB)** | — | — |
| **Parallel Deep 8-Rule E-Machine Sat (`1T → 4T → 8T`)** | **1.520 → 0.799 → 0.719 ms** | — | — | **2.11×–2.31× bit-exact deterministic scaling** |
| **Parallel W4a-XL 800v Triangle WCOJ (`1T → 4T → 8T`)** | **13.08 → 4.54 → 3.62 ms** | — | — | **3.62×–3.90× deterministic scaling** |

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

### 4. Colored / Contextual E-Graphs (`ColoredEGraph`) & Multi-Root Exact Extraction

```zig
var cg = try eg.ColoredEGraph(Math, eg.NoAnalysis).init(allocator, &g);
defer cg.deinit();

// Sibling assumption branches stay 100% isolated while sharing `g` with zero cloning!
const color_a = try cg.createColor(.base, .{ .label = "x == 0", .tag = 1, .eq_lhs = x, .eq_rhs = zero });
const color_b = try cg.createColor(.base, .{ .label = "x == 1", .tag = 2, .eq_lhs = x, .eq_rhs = one });
// Child color inherits all `.base` + `color_a` equivalences & domain tags:
const color_a1 = try cg.createColor(color_a, .{ .label = "M % 128 == 0", .tag = 3 });
_ = color_a1;

// Multi-root globally optimal shared-subexpression DAG extraction (no external ILP!):
var opt = try eg.extractMultiRootOptimal(Math, eg.NoAnalysis, eg.AstSize(Math), allocator, &g, &ast, &.{ root_a, root_b }, .{});
defer opt.deinit(allocator);
```

---

### 4. Multi-Pass CLI, Exact Hardware Budgets & Slotted Snapshots

The checked script [`bench/dsl/compiler_multipass.eg`](bench/dsl/compiler_multipass.eg) runs ordinary `(datatype)`, `(rewrite)`, `(run)`, and `(union)` passes, followed by the native exact-extraction and slotted-snapshot extensions:

```bash
# Reproduce on this ARM64 host with the pinned Zig 0.16.0 toolchain:
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
"$ZIG" build -Doptimize=ReleaseSafe
./zig-out/bin/egraph bench/dsl/compiler_multipass.eg
rm -f /tmp/egraph-g13-slotted.egsnap
```

Output:
```text
(FastSmem (FastSmem x))
(FastSmem (Balanced x))
ok EGRPH02
```

- `(set-cost Ctor latency)` and `(set-resource Ctor dim amount)` set finite nonnegative weights (`dim = 0..3`).
- `(extract-treewidth expr [max_tw])` requests exact treewidth DAG extraction.
- `(extract-budget expr (total_caps...) [(node_caps...)])` (alias: `extract-multi-budget`) enforces 1–4 cumulative DAG resource limits plus optional per-node limits; shared nodes are charged once. It is not a lifetime-aware kernel scheduler.
- Use `(roots e1 e2 ...)` instead of `expr` for shared multi-output extraction.
- `(slotted-add name op (binders...) (slots...) (children...))`, `(slotted-union a b)`, and `(slotted-check-equiv a b)` construct and audit slotted terms.
- `(save-snapshot "path" :slotted)` writes `EGRPH02`; `(load-snapshot "path")` auto-detects `EGRPH01`/`EGRPH02`; `(verify-snapshot "path")` checks the header and SHA-256 digest. Snapshots store graph state, not constructor schemas, cost tables, symbol names, or DSL bindings; redeclare the script context in a fresh process. These extraction/slotted commands are extensions, not commands accepted by unmodified Rust `egglog`.

## Architecture & Module Map

| File | Responsibility |
| --- | --- |
| `src/root.zig` | Public API surface and test discovery |
| `src/id.zig` | Compact `Id` (`enum(u32)`) and deterministic path-halving `UnionFind` |
| `src/language.zig` | Comptime language validation, fast FxHash/wyhash mixer, `opTag`, `SmallIds(N)`, `RecExpr`, `DagExpr` |
| `src/hashcons.zig` | Single-allocation SIMD `@Vector(16, u8)` Swiss-Tag open-addressed `FlatHashcons` (NEON `CMEQ.16B` / SSE2 `PCMPEQB`) |
| `src/analysis.zig` | `DidMerge`, `NoAnalysis`, `KnownSign`, `I64Interval`, `F64FiniteRange`, `IntervalData`, `ProductAnalysis`, `IntervalAnalysis`, & `ConditionalPredicates` |
| `src/egraph.zig` | `EGraph(Language, Analysis)`, chunked node slab, 8-byte parent handles, deferred congruence closure, op-tag index, epoch tracking, live-node subsumption/compaction |
| `src/machine.zig` | Flat-bytecode compiled E-Machine (`CompiledProgram`) with clean-egraph fast paths & ground-constant hoisting |
| `src/pattern.zig` | `Var`, inline `Subst`, `Pattern`, `PatternBuilder`, `Rewrite`, `MultiPattern`, `MultiRewrite` |
| `src/schedule.zig` | Composable `RulesetId`/`Schedule` combinators and per-rule `GuidedRuleBudget` priorities/limits |
| `src/runner.zig` | Bounded `Runner`, pre-warmed `ParallelDeltaRunner`, backoff scheduling, and opt-in cost-guided `GuidedRunner` |
| `src/parallel.zig` | Zero-dependency futex-backed `ParallelPool` for deterministic multi-core search & WCOJ |
| `src/relational.zig` | Columnar SoA `Relation`/`Database`, `delete`/`subsume`/compaction, adaptive congruence closure, radix-sorted `PackedTrie`, WCOJ `FreeJoin`, semi-naive `runRules`/`runSchedule`, and `beginMaintenance` |
| `src/relational_maintenance.zig` | Authoritative base facts, exact retraction/update maintenance, stratification, and incremental grouped sum/count/min/max |
| `src/semi_naive.zig` | Semi-naive `DeltaNodeTracker`, relational `DeltaPlan`/`DeltaPartition`, and version-validated persistent `TrieCache` |
| `src/colored.zig` | Copy-on-Write `ColoredEGraph`, `ColorId`, `Assumption`, scoped congruence closure, guarded rewrites, & color-scoped extraction |
| `src/extract.zig` | `CostOps`, `AstSize`, `AstDepth`, `MeasuredCost`, `TreeExtractor`, `DagExtractor`, & Bitset-Dominator/Tarjan-SCC `OptimalDagExtractor` / `extractMultiRootOptimal` |
| `src/explain.zig` | Opt-in Nieuwenhuis-Oliveras LCA `ExplanationForest` + BFS shortest-proof compression |
| `src/serialize.zig` | Zero-dependency Graphviz `.dot` and `egraph-serialize`-compatible JSON exporters |
| `src/snapshot.zig` | SHA-256 `EGRPH01`–`EGRPH05` persistence, compression, zone maps, and symbol dictionaries |
| `src/readonly_view.zig` | Slice/mmap read-only queries and SHA-chained delta views |
| `src/relational_affine_analysis.zig` | G38 wrapping-sound 64-bit relational affine (`scale * base + offset mod 2^W`), union-find base canonicalization, wrapping-safe `noAlias`, and relative alignment |
| `src/extract_spill.zig` | G38 exact bounded 3-action `{keep_resident, rematerialize, spill_to_tier2}` tiered memory-spill + remat Pareto B&B and fail-closed `verifyTieredScheduleStrict` |
| `src/extract_arena.zig` | G39 exact contiguous aligned arena placement (`[offset, offset + aligned_size)`), zero-copy `in_place_input_mask` aliasing Pareto B&B, and fail-closed `verifyArenaScheduleStrict` |
| `src/tensor_layout_analysis.zig` | G39 wrapping-sound ND affine tensor layout (`MAX_DIMS = 4`), `proveSliceNoAliasWrappingSafe`, `proveVectorContiguous`, and XOR-swizzled 32-bank SMEM conflict analysis |
| `src/extract_hybrid.zig` | Hybrid decomposition, exact cost/resource extraction, and truthfully flagged hardware schedule candidates (including G37 remat, G38 tiered spill, & G39 arena co-selection) |
| `src/slotted.zig` | Slot-mapped alpha-equivalence, symmetry groups, incremental congruence, higher-order/Einsum reductions, and `SlottedRunner` |
| `src/treewidth.zig` | Min-Fill tree decomposition, serial/parallel bag DP, hybrid exact extraction, and reusable schedule-search ordering |
| `src/optimal_extract.zig` | Exact latency/peak-live-buffer frontier DP, general kernel-choice branching, and independent schedule verification |
| `src/cli_dsl.zig`, `src/cli.zig` | Standalone DSL/CLI, resource-cost tables, exact extraction, and slotted snapshots |
| `src/tests.zig`, `src/tests_g*.zig` | Unit/integration tests covering engine, relational/parallel/colored/slotted capabilities, snapshots, exact/peak-live extraction, independent DAG oracles, coordinated-swap regressions, exhaustive OOM paths, and atomic mutation retries |
| `bench/bench.zig` | Core microbenchmark suite (`zig build bench -Doptimize=ReleaseFast`) |
| `bench/vs_egg_egglog.zig` | Reproducible head-to-head + 1T/4T/8T parallel suite (`zig build bench-vs -Doptimize=ReleaseFast`) |
| `bench/g14.zig` | G14 peak-live compiler, exact closure/aggregation maintenance benchmarks; standalone `--closure-only` mode |
| `bench/egglog_g14.rs` | Reproducible Rust closure companion built in an isolated `/tmp` Cargo workspace |

## Build, Test & Benchmark

```bash
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
"$ZIG" build test --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --summary all
"$ZIG" build -Doptimize=ReleaseSafe
"$ZIG" build bench -Doptimize=ReleaseFast
"$ZIG" build bench-vs -Doptimize=ReleaseFast
```

See `sh bench/run_g30.sh | tee /tmp/egraph-g30-paired.log` for current isolated measurements and the [G14 reproduction commands](docs/benchmark-vs-egg-egglog.md#g14-production-scale-compiler-extraction-and-exact-maintenance) for isolated native/Rust comparisons and child Peak RSS measurement.
