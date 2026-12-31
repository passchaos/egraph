# G38: wrapping-sound relational affine analysis and tiered memory-spill + rematerialization Pareto B&B

G38 adds opt-in APIs extending G36 (`KnownBits64 x IntRange64`) and G37 (`ModularStrideAnalysis` + `extract_remat.zig`) while keeping all existing G32–G37 APIs and contracts unchanged. Everything is pure Zig `0.16.0`, CPU-only, `.dependencies = .{}`, zero C ABI/FFI, and `src/proof_verifier.zig` (248 lines, `d5eb7a14...`) is strictly untouched. Supplied latency and memory models are deterministic CPU compiler models, not GPU measurements.

## 1. Wrapping-sound 64-bit relational affine base+offset & disjointness analysis

Non-relational analyses (`KnownBits64`, `IntRange64`, `ModularStrideAnalysis`) cannot relate two pointers derived from a shared symbolic base `base`. `src/relational_affine_analysis.zig` implements width-generic `RelationalAffine(width)` (`RelationalAffine64 = RelationalAffine(64)`) and `RelationalAffineAnalysis(Language, Adapter)`.

Each e-class carries:
- Non-relational `scalar: ModularStrideRange(width)` (`ModularStride x KnownBits x IntRange`).
- Optional relational affine form `(base: Id, scale: u64, offset: ModularStrideRange(width))` representing the modular invariant `value ≡ scale * base + offset (mod 2^width)`.

### Supported operations & algebraic cancellation

- Constants, `add`, `sub`, `neg`, `mul` by constant, `shl` by constant, `bit_not` (`~x ≡ -x - 1 mod 2^W`), `select`, `umin`/`umax`/`smin`/`smax`, and all remaining bitwise/shift ops on `scalar`.
- **Algebraic base cancellation**: when two operands share the same canonical `(base, scale)` in `sub` (or complementary scales in `add`), the symbolic base cancels completely (`scale == 0`) and tightens `scalar` directly with the exact/bounded offset difference — e.g. `(base + 128) - (base + 0) == 128` inside the E-Graph itself.
- **Even-scale low-bit transfer**: when `scale` is divisible by `2^k`, `gcd(2^k, offset_modulus)` transfers low-bit modular facts directly into `scalar`.

### Union-find canonicalization & cyclic convergence

- `modify(graph, id)` assigns canonical self-root `(base = canon, scale = 1, offset = 0)` to non-constant base-free classes and canonicalizes `base` downward through live union-find roots (`base <= canon` is an inductive invariant).
- `canonicalize(graph, id)` resolves `graph.find(base)` and transitively substitutes strictly decreasing base chains (`next_base < base`), eliminating stale IDs after E-Class merges (including transitive chains like `b == a + 64` and `b + 100 -> a + 164`).
- `relativeDiff(graph, e1, e2)` additionally performs a 1-level e-class node scan on query miss, resolving reverse-order unions such as `union_(a, b + 4)` when querying `relativeDiff(b + 128, a) == 124`.
- **Finite lattice height & idempotence**:
  - `scalar` merges use G37's bounded merge (`<= 649` transitions for 64-bit).
  - `base` transitions from `invalid` to valid at most once and strictly decreases in canonical `u32` `Id` thereafter.
  - For a fixed `base`, same-scale merges intersect `offset` via G37's bounded merge (`<= 649` transitions) and detect immediate disjoint-offset contradictions (`bottom`). Different-scale merges check power-of-two linear congruence solvability (`gcd(|s1 - s2|, 2^W)` must divide `o2 - o1`, catching contradictions like `3*v + 1 == v + 2` while retaining satisfiable equations like `w == 2*w`) and allow at most one transition to unit scale (`scale == 1`), blocking cyclic scale-countdown loops (`y == y - base`).
  - Equal inputs short-circuit immediately with `DidMerge.none` (`a_changed == false`).

### Wrapping-safe disjointness & relative alignment queries

- `relativeDiff(graph, e1, e2) -> RelativeDiff`: returns exact/bounded unsigned and signed ranges plus `ModularStride` for `(e1 - e2) mod 2^W`, together with `shared_base` and `is_bottom`.
- `proveNoAliasWrappingSafe(graph, e1, len1, e2, len2) -> bool`: strictly wrapping-aware non-overlap check over `Z / 2^W Z`. For nonzero lengths, byte sets `{(p1 + i) mod 2^W : 0 <= i < len1}` and `{(p2 + j) mod 2^W : 0 <= j < len2}` are disjoint if and only if `len1 <= delta <= 2^W - len2` where `delta = (p2 - p1) mod 2^W` (which strictly implies **both** circular wrap-around disjointness and linear `[p1, p1 + len1) ∩ [p2, p2 + len2) = ∅` disjointness!). Fails closed (`false`) on `bottom` or whenever address arithmetic can wrap around `2^64`:
  - `base + 0` (`len=128`) vs `base + 128` (`len=128`) -> `true`; `len1 = 129` -> `false`.
  - `base + 0` (`len=128`) vs `base - 16` (`len=128`) -> `false` (wraps past `base`); with `len2 = 16` -> `true`.
  - `base + 0` vs `base + x * 128` (`len=128`): unbounded `x` and `x in [1, 2^57]` -> `false` (`2^57 * 128 ≡ 0 mod 2^64` wraps and aliases!); `x in [1, 2^57 - 1]` -> `true` (wrap-free for `len2 = 128`, `false` for `len2 = 129`).
- `proveNoWrapAccess(graph, e, len)` and `proveNoAliasNoWrapStrict(graph, e1, len1, e2, len2)`: additionally certify that neither individual access wraps past `2^W - 1`.
- `proveRelativeAlignment(graph, e1, e2, modulus) -> bool`: proves `(e1 - e2) ≡ 0 (mod modulus)` by combining relational base cancellation with `ModularStride` (failing closed on `modulus == 0` or `bottom`):
  - Blackwell 2D TMA swizzle: `(base + 128 * row_a) - (base + 128 * row_b) ≡ 0 (mod 128)` holds even for unknown `base` alignment and unbounded `row_a, row_b`.
  - Non-power-of-two tile strides (`12 * i + 4` vs `12 * j + 4`): wrapping subtraction automatically weakens `mod 12` to `gcd(12, 2^64) = 4`, while proven non-wrapping subtraction preserves `mod 12`.

## 2. Tiered memory-spill + rematerialization Pareto B&B co-optimization

`src/extract_spill.zig` (wired into `src/extract_hybrid.zig` and `src/root.zig`) extends G37's exact bounded rematerialization engine so each source tensor chooses among **3 hardware actions** (`TensorAction`):

1. `keep_resident`: single `compute` execution kept resident in Tier-1 SMEM/registers across its live range.
2. `rematerialize`: canonical restricted-growth consumer partitions (`>= 2` `compute` copies) for pure eligible ops (same eligibility & side-effect prohibition as G37).
3. `spill_to_tier2`: single `compute` execution + explicit `spill_store` execution (Tier-1 -> Tier-2 VRAM/L2, freeing Tier-1 storage once immediate Tier-1 consumers and the store finish) + `1..max_reloads` canonical `spill_reload` executions (Tier-2 -> Tier-1) before later uses (and/or root epilogue finalization).

### Hardware & witness contract

- **Explicit Tier-2 accounting**: `SpillModelConfig` models `store_fixed_latency`, `store_per_byte_latency`, `reload_fixed_latency`, `reload_per_byte_latency` (plus optional per-node `spillStoreLatency` / `spillReloadLatency`), optional `store_lane_mask` / `reload_lane_mask` (enabling compute + DMA lane overlap), transient Tier-1 `store_scratch_*` / `reload_scratch_*`, hard `tier2_memory_budget` (simultaneous Tier-2 live bytes), hard `max_spill_traffic_bytes` (cumulative store + reload bytes), `max_reloads`, and `max_spilled_tensors`.
- **4 Pareto objective modes (`TieredParetoObjectives`)**:
  - `.makespan_scratch`: 2D `(makespan, peak_bytes)`
  - `.makespan_scratch_regs`: 3D `(makespan, peak_bytes, peak_regs)`
  - `.makespan_scratch_traffic`: 3D `(makespan, peak_bytes, spill_traffic_bytes)`
  - `.makespan_scratch_regs_traffic`: 4D `(makespan, peak_bytes, peak_regs, spill_traffic_bytes)`
- **Exact `u2176` event timestamps**: every compute, `spill_store`, `spill_reload`, and inter-lane transfer duration is represented exactly in units of `2^-1074` with overflow-checked addition and rounded **once** to nearest binary64 (ties to even) for reported `makespan` and `cost`.
- **Zero-trust `verifyTieredScheduleStrict`**: independently replays `source`, `actions`, CSR `(kinds, origins, deps_offsets, deps_flat, root_execs)`, `starts`, `ends`, `lanes`, `order`, and `metrics` against the full `TieredScheduleConfig`. Rejects `NaN`/negative budgets or spill latencies (`error.InvalidCost`), Tier-1/Tier-2/traffic/sync/makespan budget overflows (`error.InfeasibleBudget`), missing reload before use or un-reloaded roots (`error.InvalidTieredSchedule`), side-effect rematerialization, non-spillable spills, lane overlaps, dependency/liveness violations, `u2176` overflow, `witness_validated == false`, and any tampered metric bit pattern.
- **Limit separation & conservative `is_exact`**: `scheduling.max_states` limits states per expansion (`plan_hit_limit`, continuing to later expansions while setting `hit_limit = true`), whereas `max_total_states` and `max_expansions` halt globally (`global_hit_limit`). Matching G34–G37, any positive `scheduling.max_states` or `max_total_states` clears `is_exact` and `search_complete` even if not hit; positive non-hit `max_expansions`, `max_frontier_points`, `max_choice_classes`, or `max_candidates` preserve `is_exact = search_complete = true` when both state caps are `0` and no omissions occurred.
- **Joint E-Graph co-selection (`refineHybridHwTieredPareto`)**: enumerates every structurally verified acyclic choice DAG with relaxed seed budgets before tiered spill+remat solving, verifying every returned source DAG with `verifyDagEGraphEquivalence` and every witness with `verifyTieredScheduleStrict`.

### Modeled quality trade-offs (CPU model fixtures)

- Expensive intermediate (`d = 10`, `100 B / 10 regs`, store = `1.5`, reload = `1.5`, Tier-1 budget `200 B / 20 regs`): `keep_resident` is infeasible (`250 B / 25 regs`); `spill_to_tier2` achieves **`makespan = 20.0`, `peak = 150 B / 15 regs`, `peak_tier2 = 100 B`, `traffic = 200 B`**, beating `rematerialize` (`makespan = 27.0`). On 2 lanes (Compute L0 + DMA L1), overlapping `spill_store` with the early consumer improves makespan further to **`19.0`**.
- Cheap intermediate (`d = 1`, store = `1.5`, reload = `1.5`): `rematerialize` achieves **`makespan = 9.0`, `traffic = 0 B`**, strictly beating `spill_to_tier2` (`11.0`, `200 B`).
- Side-effecting intermediate (`side_effecting = true, can_remat = true, can_spill = true`): `rematerialize` is forbidden, while `spill_to_tier2` safely saves and reloads the computed tensor without re-executing the side-effecting op.
- Simultaneous mixed DAG: cheap `n0` selects `.rematerialize` while expensive `n1` selects `.spill_to_tier2` in the same globally optimal schedule.
- Unconstrained 4D Pareto frontier retains all 3 points: `keep_resident` `(17.0, 250 B, 0 B)`, `spill_to_tier2` `(20.0, 150 B, 200 B)`, and `rematerialize` `(27.0, 150 B, 0 B)`.

## 3. Verification summary

- `src/tests_g38_relational.zig` (7 tests): algebraic base cancellation, Blackwell 2D TMA swizzle (`mod 128`), Axiom workspace disjointness, wrapping-safety traps (`base - 16`, `x * 128` at `x = 2^57` vs `2^57 - 1`, non-power-of-two `mod 12` vs `mod 4`), E-Class union-find base canonicalization & transitive/reverse/deferred merges, **exhaustive 4-bit wrapping soundness oracle** (`322,560` concrete transfer valuations + `73,984` exact singleton `(len1, len2)` sound-and-complete checks + interval alias & alignment sweeps -> `0` unsound claims), **100,000 randomized 64-bit wrapping checks** (`25,000 x 4` transfer/diff/alignment/alias -> `0` unsound claims), cyclic bounded convergence & scale-countdown immunity + merge idempotence, and exhaustive `checkAllAllocationFailures` OOM.
- `src/tests_g38_spill.zig` (7 tests): 3-action tradeoffs (spill > remat on expensive ops, remat > spill on cheap ops, side-effecting safe spill, mixed-action DAG, Compute+DMA 2-lane overlap, 4D frontier), **independent clean-room `u2304` brute-force oracle** over **48 randomized multi-lane DAGs** (`M = 1..8`, integer & dense-decimal latencies, all 4 Pareto objectives, active transfers/sync caps, Tier-1/Tier-2/traffic budgets, pruned vs unpruned -> **96 solves, 0 discrepancies**), fail-closed `verifyTieredScheduleStrict` negative & tampering controls, per-expansion `scheduling.max_states` vs global `max_total_states`/`max_expansions` & conservative `is_exact` semantics, repeated-operand / zero-duration / multi-root spill-and-reload, joint E-Graph `refineHybridHwTieredPareto` infeasibility escape, and exhaustive `checkAllAllocationFailures` OOM.
- Qualification gates (Zig `0.16.0`, fresh distinct caches):
  - **Debug**: **299/299 PASS** (`342s` wall, compile `1m MaxRSS:6G`, test run `3m MaxRSS:233M`); targeted `-Dtest-filter=G38` **15/15 PASS**.
  - **ReleaseSafe**: **299/299 PASS** (`691s` wall, compile `10m MaxRSS:11G`, test run `18s MaxRSS:190M`); targeted `-Dtest-filter=G38` **15/15 PASS** (`4s`).
  - **Static ReleaseSafe CLI** (`egraph 2.4.0`, statically linked, zero-libc): **20/20 DSL + 4/4 `--format json`** PASS.
  - **G31 provenance**: `python3 -B bench/check_g31_manifest.py` **22 negative + 1 positive sentinel** PASS; immutable consumer `bench/run_g31.sh` **2/2 Debug + 2/2 ReleaseSafe + 9/9 ReleaseFast** PASS.
  - Hygiene: `zig fmt --check .`, `git diff --check`, `.dependencies = .{}`, zero C ABI/FFI, `src/proof_verifier.zig` strictly untouched (`248` lines, `d5eb7a14...`).
