# G37: bounded pure rematerialization and modular-stride analysis

G37 adds opt-in APIs; G32–G36 scheduling and analysis APIs retain their existing contracts. Everything is pure Zig, CPU-only and dependency-free. Supplied latency/resource models are not GPU measurements, and the existing 248-line proof verifier is unchanged.

## Exact bounded rematerialization

`extractRematParetoOptimal(Language, CostFn, allocator, source, cost_fn, config)` returns owned `RematScheduleWitness(Language)` points and honest completeness/limit telemetry. `verifyRematScheduleStrict` independently replays a point against the source, cost model and full config. Call `result.deinit(allocator)`; points own both the original and expanded DAGs, origins, exact timestamps, lane assignments and trace order.

Eligibility is opt-in: `CostFn.canRemat(*const Node)` or `Node.can_remat`, alternatively a positive `maxRematDuplications`/`max_remat_duplications`. A declared `hasSideEffects`/`side_effecting` overrides eligibility. The effective per-vertex duplication cap is the minimum of its declared cap and `config.max_duplications`. Unmarked operations, barriers and side-effecting operations are never duplicated. Clients are responsible for declaring semantic purity correctly; this checker proves identical supplied value trees, not the numerical implementation of arbitrary kernels.

`RematScheduleConfig` defaults:

| Field | Default |
| --- | ---: |
| `scheduling` | Existing `MultiLaneParetoConfig` |
| `max_original_vertices` | 10 |
| `max_expanded_vertices` | 20 |
| `max_duplications` | 1 extra execution per eligible vertex |
| `max_expansions` | 64 |
| `max_total_states` | 32768 |

The event engine has a hard maximum of 24 executions. A zero expansion/state/frontier cap means unbounded enumeration within the vertex and duplication limits. `scheduling.max_states` applies separately to each expanded DAG (stopping only that expansion's DFS while still setting `hit_limit = true`); `max_total_states` and `max_expansions` apply globally to the whole fixed-DAG remat solve. Exceeding the expanded-vertex limit is an omission and clears exactness. Invalid source size/model/topology and `NaN`/negative `makespan_budget` fail closed (`error.InvalidCost` for invalid `makespan_budget`). Matching G34–G36's conservative exactness convention, positive `scheduling.max_states` or `max_total_states` caps always disqualify `is_exact` and `search_complete` (even if not hit), while positive `max_expansions`, frontier (`max_frontier_points`), or choice (`max_choice_classes` / `max_candidates`) caps can still yield `is_exact = search_complete = true` when the full requested space completes without hitting any limit and both state caps are zero.

### Search space and witness contract

1. Process source vertices in reverse topological order. Each distinct expanded consumer is a use token; repeated operands of one original producer are one lifetime demand. Original roots are pinned tokens. Canonical restricted-growth partitions assign consumer subsets to at most the permitted number of executions, removing only copy-label permutations. Every source vertex executes at least once; useless additional copies are not introduced. Root copies are pinned until the schedule ends.
2. Each copy is a structural clone of its original vertex, with each operand supplied by an execution of the correct original child. Recursively partitioning producers also supports recomputing a pure input tree. Lane masks, durations and output/workspace/register models are read from original vertices, not synthetic execution IDs.
3. Enumerate non-preemptive schedules on 1–8 lanes. Input outputs must have completed and still be live at recompute start; they remain live through the corresponding consumer completion, matching the G36 lifetime model. Outputs occupy storage from start through last consumer completion. Independent directed transfer barriers occupy no lane; distinct cross-lane edges count events when the spec is active.
4. Exact event timestamps are `u2176` integers in units of `2^-1074`. Every finite nonnegative binary64 duration and modeled edge delay converts exactly. Addition is overflow-checked. Makespan and total selected-duration/edge-delay cost are rounded **once**, to nearest binary64 with ties to even. Projected binary64 starts/ends are not the witness: a tiny positive operation after a huge event can have identical rounded endpoints while its exact interval is strictly positive. G36's existing binary64 witness API is unchanged.
5. Completion/release, instantaneous topological operations, then positive starts form the same ordered three-phase timestamp discipline. Strict replay checks source identity, origin counts and eligibility, all operand/root trees, topology/order, exact durations/deadlines, masks/non-overlap, live inputs, resource peaks, events and every carried metric. A `witness_validated` flag is not trusted in place of replay.

Resource/makespan lower bounds and incumbent Pareto dominance are admissible. The new bounded event engine deliberately has no lossy memo or lane-symmetry quotient. `is_exact` and `search_complete` certify the **requested bounded partition × event-schedule space**, not unrestricted rematerialization, arbitrary spilling, preemption, or unbounded duplication. Empty exact frontiers certify infeasibility only in that space. State/plan/vertex/frontier omissions clear exactness. Scratch here means the established modeled peak of live outputs plus active operation workspace; registers and live values use the same G36 semantics.

### Joint algebraic choice and recomputation

`refineHybridHwRematPareto` takes an e-graph, roots, a valid unconstrained `HybridHwParetoPoint`, cost model and `HybridHwRematParetoConfig`. Its choice-class/candidate/frontier defaults are 6/32/32; `scheduling` contains the remat config.

It reuses the existing demand-driven acyclic choice enumerator, visiting every structurally verified candidate **before non-remat feasibility or schedule-frontier filtering**. The collector relaxes only seed resource/event budgets, so a once-only DAG rejected by the requested remat budgets is not lost. Each collected DAG is independently solved under the actual full remat config; every returned source is checked with `verifyDagEGraphEquivalence`. The legacy co-selection entry point passes no visitor and preserves its behavior. Global exactness additionally requires complete reachable acyclic choice enumeration, no alias/vertex/candidate/class exclusions, and complete remat search for every candidate. `choice_space_complete` and `candidates_evaluated` expose that distinction.

### Concrete quality trade-offs

These are deterministic supplied CPU models, not timing or GPU benchmark claims:

- A cheap `1`-unit, `100 B/10-register` activation feeds an early operation and a late epilogue across a `5`-unit, `150 B/15-register` operation. Once-only scheduling has `(makespan=8, peak=250 B, registers=25)`. One recomputation yields `(9, 150 B, 15)`, making `200 B/20-register` budgets feasible. The unconstrained two-point frontier honestly retains the faster higher-pressure point as well.
- A real e-class offers the same activation as either non-rematerializable or pure/rematerializable. Both once-only choices are infeasible under those budgets; joint enumeration visits both and retains the pure choice's strictly verified `9/150 B/15` schedule.
- Cascading recomputation of a `100 B` input and its `80 B` activation yields `11/180 B` with two recomputations under a `200 B` budget. Forbidding input recomputation leaves no feasible schedule: recompute inputs cannot be assumed free or dead.

## Modular stride × known bits × ranges

`ModularStride64` represents `x ≡ residue (mod modulus)` over mathematical representatives `0..2^64-1`: modulus 0 is a singleton, modulus 1 is top, and bottom is explicit. Canonical residues satisfy `r<m` for positive moduli. Join is exactly `gcd(m1,m2,abs(r1-r2))`; meet uses overflow-safe `u128` CRT. If the CRT period exceeds the word domain, the intersection is either one representable singleton or bottom. Strict nonzero join weakening divides the modulus by at least two; including the initial singleton step gives at most 64 changes. The stride lattice itself needs **no widening**.

`ModularStrideRange64` combines a base stride with `KnownBitsRange64`. `effectiveStride()` intersects the base stride with the maximal fixed low-bit prefix by CRT. Power-of-two factors of the effective modulus share low bits; exact residue arithmetic tightens signed and unsigned endpoint bounds, and known-bit digit-DP reduction reciprocally tightens facts. Mutual reduction uses at most three bounded passes, not an exhaustive solver for arbitrary high-bit/modulus correlations. Facts over-approximate concrete values; conservative non-bottom is never a satisfiability proof. Manually assembled facts must call `reduce` before queries.

`isAligned(alignment)` accepts any positive alignment, including non-power-of-two tile sizes: the effective residue and modulus must both be divisible by it (a singleton checks its value). Zero alignment and bottom fail closed.

`ModularStrideAnalysis(Language, Adapter)` uses the existing incremental EGraph analysis hooks. The adapter supplies `op` and `constantValue`, optionally `inputFacts`. Supported operators include add/sub/mul, bitwise operators, saturating shifts, signed/unsigned min/max and select; malformed recognized arities return conservative top. Constants/unary operators ignore unused operands. A stride-aware meet proves incompatible residues bottom.

### Wrapping arithmetic is not integer arithmetic

For add/sub/mul, arbitrary moduli survive only when exact `u128` unsigned bounds prove that the operation does not wrap. Otherwise the modulus weakens to `gcd(m,2^64)`, retaining only the low power-of-two factor. This is semantic weakening, not cyclic-analysis widening. Multiplication uses the exact congruence polynomial GCD. Constant shifts preserve appropriate power factors; unsupported precision falls back conservatively.

- Bounded `0≤x,y≤100` proves non-wrapping `3*x+1 ≡1 mod3` and `3*y+2 ≡2 mod3`; their equality meet is bottom.
- Unrestricted wrapping `3*x+1` must **not** be declared disjoint from 2. The concrete witness `x=0xaaaa_aaaa_aaaa_aaab` gives `3*x+1 == 2` in wrapping `u64`.
- A `12k+4` value in `[5,100]` rounds to `[16,100]` and proves four-byte alignment; 16/128/1024-byte low-bit alignments are also supported.

### Cyclic convergence and merge policy

Standalone stride joins/meets remain exact. Built-in class merging uses exact GCD base-stride weakening, while retaining sound known-bit constraints and the G36 `K=8` bounded interval policy. Effective CRT strengthening is **not** fed back as a new base modulus, avoiding strengthen/weaken oscillation. Each bit phase accepts at most eight interval-only refinements before widening/freezing to the retained-bit envelope; new bits restart a phase. At most **585+64=649** class transitions occur. Immediate contradictions still produce bottom. Identical already-reduced merges report `DidMerge.a_changed=false` without restarting mutual reduction. Deliberate interval relaxation can lose cyclic constants or leave contradictory cycles unknown.

## Verification

`tests_g37_remat.zig` has an independent, unpruned `u2304` event/resource oracle with a separate limb-based cost RNE implementation. **64 integer/dense-decimal DAGs**, all `M=1..8`, both Pareto objectives, active directed/per-byte transfers and event/resource budgets compare complete original/one-copy frontiers against the production pruned and unpruned engines: **256 solves**, with exact metric equality and strict witness replay. The fixtures are bounded `V≤10`, including a ten-vertex boundary and a recursively recomputed input tree. Negative controls cover eligibility/side effects, origins, metrics, exact timestamp overflow, invalid `NaN`/negative `makespan_budget` rejection in `verifyRematScheduleStrict`, per-expansion `scheduling.max_states` continuation vs global `max_total_states` / `max_expansions`, `is_exact` cap semantics, vertex limits and witness flags. Joint e-graph infeasibility escape and exhaustive allocation-failure tests include frontier eviction and per-expansion limit continuation.

`tests_g37_modular.zig` checks exact small GCD/CRT tables and a 64-step divisor chain, 3/12/16/128/1024 congruences, approved wrapping/non-wrapping controls, **64×64×15=61,440** concrete transfer cases (including all four-bit values), **100,000** random 64-bit soundness checks, huge cyclic caps and merge idempotence, e-class disjointness and exhaustive analysis/rebuild OOM.

G37 v2 qualification passed **285/285 Debug + 285/285 ReleaseSafe** from separate fresh caches, and targeted G37 **16/16**. Debug wall was **218.252s**, compile/test MaxRSS **5G/472M**; ReleaseSafe was **644.752s**, **11G/205M**, with a 14s test run. Static ReleaseSafe CLI (`egraph 2.4.0`, zero-libc) passed **20/20 DSL + 4/4 JSON**, G31 **22 negatives + 1 positive** and immutable consumer **2/2 Debug + 2/2 ReleaseSafe** plus ReleaseFast **9/9** trials. Formatting/diff checks and untouched proof-verifier/empty-dependency/no-C-ABI invariants passed. Commands should stream output (`2>&1 | tee log`) because Zig 0.16 can use offset-zero positional writes on seekable stdout. No new GPU runs or Git commits/pushes are part of G37.
