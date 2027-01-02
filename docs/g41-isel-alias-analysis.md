# G41: Multi-Register-Class Instruction-Selection Exact Pareto Extraction & Wrapping-Sound Pointer-Alignment / Alias-Disjointness / Vectorization-Legality Analysis

G41 upgrades `egraph` with two pure-Zig, zero-dependency compiler backend engines directly powering Axiom's target-independent `ssa_ir + ssa_opt + direct target/ptx` compiler (and future Metal/SPIR-V/CPU backends) while keeping all existing G1–G40 APIs and the 248-line zero-trust proof verifier (`src/proof_verifier.zig`) strictly untouched.

## 1. Register-pressure & instruction-selection exact Pareto extractor (`src/extract_isel.zig`)

`src/extract_isel.zig` (wired into `src/extract_hybrid.zig` via `refineHybridHwIselPareto` and exported from `src/root.zig`) implements exact bounded Pareto Branch-and-Bound over multi-register-class, multi-issue instruction selection and scheduling (`extractIselParetoOptimal`) plus joint E-Graph co-selection (`refineHybridHwIselPareto`).

### Mathematical & target-hardware contract

- **Multi-register-class hardware presets & model (`RegClassBudgetPreset`, `PtxRegClass`, `CpuRegClass`, `IselNodeModel`, `IselSpillConfig`, `IselScheduleConfig`)**:
  - Supports up to `MAX_REG_CLASSES = 8` independent register files simultaneously with hard per-class live-register ceilings (`reg_caps: [8]u32`, where `0` enforces a hard cap of `0` registers and `std.math.maxInt(u32)` is uncapped):
    - **PTX GPU preset (`RegClassBudgetPreset.ptx_gpu`)**: 8 register classes (`pred`, `u32_gpr`, `f32`, `f64`, `vec`, `smem_desc`, `tmem`, `mbarrier`, matching `PtxRegClass`), enforcing the declared abstract register budgets. This is not a measured hardware zero-spill guarantee: lowering, register allocation and backend resource reports must separately validate actual local-memory use.
    - **CPU presets (`RegClassBudgetPreset.cpu_aarch64`, `RegClassBudgetPreset.cpu_x86_avx2`)**: 3 register classes (`gpr`, `simd`, `flags`, matching `CpuRegClass`).
    - **Custom**: arbitrary `1..8` register classes and `1..8` pipelined issue lanes (`num_issue_lanes`).
  - Graph capacity validation (fail-closed in `readIselNodeModels`): `n <= config.max_vertices <= max_original_vertices` (`16`), every node arity `node.children().len <= max_original_vertices` (`16`), and total edges `<= 256` (`error.GraphTooLarge` on overflow; zero OOB panics).
  - Per-instruction `IselNodeModel` carries:
    - Exact binary64 `latency` (plus optional per-lane `lane_latencies`), pipelined `issue_cycles` (`<= latency`, including `0.0` zero-issue-occupancy ops), optional additive `instr_cost`, allowed `issue_mask` across `1..8` lanes;
    - Output register vectors `out_regs[0..C]` and temporary clobber/scratch vectors `clobber_regs[0..C]` per register class;
    - Shared/scratchpad memory footprint (`out_bytes`, `scr_bytes`) and spillability (`spillable`, optional override `spill_bytes`);
    - **Tied-input register reuse (`can_tie_input: u64`)**: bitmask of input operands whose dead last-use live register file may be reused in-place for the instruction's output registers when `allow_tied_inputs == true` and the input's `out_regs[c]` covers the tied reuse at launch.
  - Spill parameters live on `IselSpillConfig`: `allow_spill`, `max_spilled_values`, `max_reloads_per_value` (validated `<= max_reloads_per_value_cap = 15` consistently across `validate()`, `buildExpandedPlan()`, `enumCandidates()`, and `verifyIselScheduleStrict()`), `store_latency`, `store_per_reg_latency`, `store_issue_cycles`, `reload_latency`, `reload_per_reg_latency`, `reload_issue_cycles`, `store_lane_mask`, `reload_lane_mask`, `store_clobber_regs`, `reload_clobber_regs`, `bytes_per_reg`, `spill_cost_per_store`, `spill_cost_per_reload`, `spill_cost_per_byte`, `max_spill_bytes`, `max_spill_traffic_bytes`, and `max_spill_cost`.
- **Exact `u2560` RNE superaccumulator (`IselTime = u2560`, `IselExactSum`, `iselTimeUnits`, `iselTimeFloat`)**:
  - Every finite non-negative binary64 latency, issue occupancy, spill store/reload latency, and additive cost is accumulated exactly in quanta of `2^-1074` (`462` bits of headroom above `floatMax(f64)`), making sums permutation-invariant and eliminating intermediate rounding drift.
  - All hard floating-point budgets (`latency_budget`, `cost_budget`, `max_spill_cost`) are compared **exactly in `u2560` prior to single-RNE conversion** (`1.0 + 2^-53 > 1.0` is strictly rejected).
- **Exact pipelined live-register lifetime & spill semantics (`IselExecKind`, `IselExecStep`, `IselSpillConfig`, `IselScheduleWitness`, `IselScheduleMetrics`)**:
  - Models every instruction execution `e` (`compute`, `spill_store`, or `spill_reload`) at exact `u2560` `start_units`, `issue_end_units`, and `finish_units` on lane `lane`:
    - While executing (`[start, finish)`), live register pressure per class `c` includes all currently live outputs (including outputs newly allocated at `start` minus tied dead-input reuse) plus active clobber/scratch registers `clobber_regs[c]` on running operations.
    - When a value reaches its final consumer's completion (and is not a required output root), its live register footprint is reclaimed; requested roots remain live to schedule completion.
    - When `spill.spillingActive()` is true, `ExpandedPlan` explores exact spill-store / spill-reload consumer partitions (up to `max_reloads_per_value <= 15` reload groups and `max_expanded_vertices <= 24` total executions) and tracks exact `peak_spill_bytes`, `spill_traffic_bytes`, `num_spills`, `num_reloads`, and `spill_cost`.
- **Sethi–Ullman / minimum-cut live-set lower bounds & dominance memoization (`computeSethiUllmanLowerBounds`, `MemoKey`, `MemoLabel`)**:
  - Computes admissible per-class Sethi–Ullman / remaining-live-set register lower bounds (`lb_regs[c]`) and admissible critical-path / exclusive-lane / multi-lane issue-throughput (`now + avg_span`) makespan and additive-cost lower bounds without over-pruning multi-root or sink DAGs.
  - `MemoKey` indexes `(completed_mask, running_mask, free_lane_mask)` with exact component-wise `MemoLabel.dominates` across all active register classes, lane availability times, running completion times, spill bytes, memory bytes, cost, and tied reuses.
- **5 Pareto objective modes (`IselParetoObjectives`)**:
  - `.latency_regs`: 2D `(makespan, total_peak_regs)`
  - `.latency_spill_regs`: 3D `(makespan, peak_spill_bytes, total_peak_regs)`
  - `.latency_cost_regs`: 3D `(makespan, total_cost, total_peak_regs)`
  - `.latency_spill_memory`: 3D `(makespan, peak_spill_bytes, peak_memory_bytes)`
  - `.multi_class_regs`: `(1 + C)`-D `(makespan, peak_regs[0..C-1])`
- **Fail-closed zero-trust `verifyIselScheduleStrict`**:
  - Independently validates every config field and budget (`NaN`/`±Inf`/negative rejected with `error.InvalidCost`, invalid lanes/classes/cycles/`max_reloads_per_value > 15` rejected), DAG acyclicity, node arity `<= 16`, total edges `<= 256`, `orig_input_offsets`/`orig_input_execs` supplier integrity, lane issue occupancy (`error.IssueSlotViolation`), strict producer-consumer dependence ordering (including zero-latency topological rank), exact tied-input legality (`error.InvalidTiedInput`), spill-action legality (`error.InvalidSpillAction`, `error.SpillBudgetExceeded`, no root spilling, unique `(orig_node, reload_group)` pairs in `1..15`, exact `u2560` `max_spill_cost`), per-class hard `reg_caps` (`error.RegisterCapExceeded`), `memory_budget`, `latency_budget`, `cost_budget`, and bit-for-bit equality (`@bitCast(u64)`) on every reported metric in `IselScheduleMetrics`.
- **Strict limit separation & verbatim conservative `is_exact` / `search_complete`**:
  - `max_plan_states` (`0` = unbounded) bounds states per spill plan (`plan_hit_limit`, continuing other plans); `max_total_states` and `max_expansions` (`0` = unbounded) bound states/plans globally (`global_hit_limit`).
  - `is_exact` and `search_complete` are `true` if and only if `!hit_limit and !frontier_truncated and !precision_fallback and config.max_plan_states == 0 and config.max_total_states == 0` (and in `refineHybridHwIselPareto`, additionally `choice_space_complete and all_exact`).
- **Joint E-Graph co-selection (`refineHybridHwIselPareto`, `HybridHwIselParetoConfig`)**:
  - Enumerates verified acyclic E-Graph choice DAGs (e.g. FMA contraction `fma(a, b, c)` vs `add(mul(a, b), c)`, 3-op indexed address mode folding `ld_3op(base, idx)` vs `ld(add(base, shl(idx, 2)))`, shared-memory vs register-resident intermediates, and `v4` vector pack/unpack vs 4× scalar), runs `extractIselParetoOptimal` on each candidate, deduplicates the global Pareto frontier, and certifies every emitted point with both `verifyDagEGraphEquivalence` and `verifyIselScheduleStrict`.

## 2. Wrapping-sound N-bit pointer-alignment, alias-disjointness & vectorization-legality analysis (`src/alias_align_analysis.zig`)

`src/alias_align_analysis.zig` (exported from `src/root.zig`) implements a zero-allocation, finite-height, wrapping-sound `N`-bit (`width = 4..64`) E-Class analysis (`AliasAlign(width)`, `AliasAlign64`, `AliasAlignAnalysisWidth`, `AliasAlignAnalysis`) built with strictly monotonic in-place `modify()` and **zero cyclic `rebuild()` infinite loops**.

### Lattice & finite-height cyclic convergence

- Composes G39's canonical multi-dimensional modular affine layout (`TensorLayout(width)`: sorted `MAX_DIMS = 4` + base `MAX_TERMS = 5`, `ModularStride x KnownBits x IntRange` reduced product, union-find canonicalization, bounded widening) with:
  - **Address-space semilattice (`AddrSpace`)**: `.unknown > .generic > {.global, .shared, .local, .constant, .param}`, where incompatible disjoint spaces meet to `null` (poisoning to `bottom`) and distinct concrete spaces (`.global` vs `.shared` vs `.local` vs `.constant` vs `.param`) are provably non-aliasing.
  - **In-bounds symbolic base-region fact (`RegionFact`)**: tracks `(region_id, region_size, base_align_pow2, offset: Scalar)` for declared symbolic base pointers (`RegionSpec`), certifying non-wrapping pointer arithmetic (`add` when `offset.umax + off.umax <= region_size < 2^W`; `sub` when `off.umax <= offset.umin`), exact alignment transfer (`align_pow2` preserved under aligned offsets and contiguous align-down masks `ptr & ~((1 << k) - 1)`), and strict rejection of one-past-the-end overflows and `2^W` wrap-around traps.
  - **Monotonic in-place `modify()` with zero cyclic `rebuild()` loops**: never adds new E-Nodes or performs new `union_`s inside `modify()`; updates class data strictly downward in the finite-height product lattice with exact `DidMerge.none` idempotence.
  - **Unconditional `!graph.clean`, `Id.invalid`/OOB, `inv_bounds` validation, and global `[V6-B2]` equational soundness audit (`auditQuantifiedQuery`)**:
    - Every public E-Graph query rejects un-rebuilt graphs (`!graph.clean`), `Id.invalid`, out-of-bounds `Id`s, empty/contradictory `bounds`/`inv_bounds` (prior to any early `no_alias = true` return), and `bottom` classes fail-closed (`is_bottom = true`).
    - All quantified queries (`proveLaneVectorWidenLegal`, `proveUtmaldg2dLegal`, `analyzeLoopIterAlias`) validate every quantified induction variable against its full concrete domain (`scalarContainsQuantifiedDomain`), compute bidirectional equational taint closure across non-constant classes (including strict `dst_smem` invariance in `proveUtmaldg2dLegal`), and enforce a global multi-node class soundness audit rejecting any non-`isPureIdenticalAffineClass` multi-node equation (blocking cross-component `[V6-B2]` vacuous-truth escapes such as `bit_xor(inv, 1) == add(inv, 0)`).

### Wrapping-sound pointer, alias & vectorization queries

1. **Exact alignment & stride (`analyzeAlignment`, `provenAlignPow2`, `provenAlignBytes`, `provenGcdStride`, `relativeDiff`, `provenRelativeAlignPow2`)**:
   - Extracts exact proven `2^k` byte alignment (`provenAlignBytes()` combining `KnownBits` trailing zeros and `ModularStride` power-of-two factor), exact `gcd` byte stride (`StrideInfo`), and relative alignment between two pointers modulo `2^W`.
2. **Pairwise alias disjointness (`analyzeAlias`, `proveNoAlias`, `analyzeAliasFacts`)**:
   - Proves byte-range `[p1, p1 + s1)` and `[p2, p2 + s2)` disjoint modulo `2^W` via:
     1. Distinct concrete `AddrSpace`s (e.g. `.global` vs `.shared`);
     2. Distinct non-wrapping `RegionSpec` allocations (`region_id_1 != region_id_2`, both in-bounds `[offset, offset + size <= region_size]`, rejecting one-past-the-end and wrap-around);
     3. Exact wrapping-safe `i256` circular affine difference separation, power-of-two modular stride separation, and non-wrapping bounding-interval disjointness.
3. **Vector load/store widening (`proveLoadStoreListWidenLegal`, `proveLaneVectorWidenLegal`, `proveLaneVectorWidenFacts`, `VectorWidenSpec`)**:
   - Certifies widening `L` scalar accesses (`elem_bytes`, `vec_lanes`, `required_align_bytes`) into wide PTX vector instructions (`ld.global.v4.b32`, `st.global.v4.b32`, `ld.shared.v4.b32` at `16B` alignment) both from explicit pointer lists (`proveLoadStoreListWidenLegal`, enforcing uniform address space across all lanes even when `required_space == .unknown`) and from a lane-parameterized E-Class `addr(lane)` (`proveLaneVectorWidenLegal`), checking exact contiguous stride `elem_bytes`, base alignment, address space match, and zero `2^W` wrap across all `L` lanes.
4. **Asynchronous copy & Blackwell TMA 2D legality (`proveCpAsyncCgLegal`, `proveUtmaldg2dLegal`, `CpAsyncSpec`, `Tma2dSpec`, `TmaSwizzleMode`)**:
   - **`cp.async.cg` (`16B` bypass-L1) / `cp.async.ca` (`4B`/`8B`/`16B`)**: proves `.global -> .shared` address-space legality (when `require_typed_spaces == true`), `16B` source & destination alignment, zero `2^W` wrap, and source/destination non-aliasing.
   - **Blackwell `UTMALDG.2D` (`16B` / `128B` / `4096B` swizzle)**: certifies `.global -> .shared` address spaces (and full 2D tile non-aliasing between `[gmem_base, gmem_base + gmem_span)` and `[dst_smem, dst_smem + smem_span)` whenever spaces are not provably disjoint), strict `dst_smem` invariance across `row_dim`/`col_dim`, `gmem_align_bytes` (`>= 16B`), unconditional `gmem_row_stride_align_bytes` (`>= 16B`) & non-overlap (`row_stride >= box_width`) across all `(row_dim, col_dim)` combinations, `smem_align_bytes` (`16B` / `128B` / `4096B`), `box_width` alignment, and full 2D tile non-wrapping in both global and shared memory.
5. **Cross-iteration loop-carried alias disjointness (`analyzeLoopIterAlias`, `proveNoAliasAcrossIterations`, `LoopIterAliasSpec`)**:
   - Validates `inv_bounds` fail-closed before any early return, then certifies that access `p1(k)` and access `p2(k + d)` do not alias modulo `2^W` across `d in [min_dist, max_dist]` for `k in [0, trip_count)`, rejecting wrap-around traps (`base + 128*i` at `d = 2^57`), non-affine loop-varying index expressions, and vacuous-truth E-Graph equations.

## 3. Verification summary

- **`src/tests_g41_isel.zig` (11 tests)**:
  - Exact `u2560` RNE superaccumulator, tie-to-even, permutation invariance & exact `u2560` budget pruning (`1.0 + 2^-53 > 1.0`).
  - Sethi–Ullman asymmetric binary & ternary trees proving multi-class peak register optimal ordering.
  - Multi-register-class PTX GPU (`pred`/`u32_gpr`/`f32`/`f64`/`vec`/`smem_desc`/`tmem`/`mbarrier`) & CPU (`gpr`/`simd`/`flags`) presets, pipelined multi-issue (`issue_cycles < latency`), tied-input register reuse & `0B` local spill guarantees.
  - Spill-enabled exact Pareto trade-offs across all 5 objective modes (`latency_regs`, `latency_spill_regs`, `latency_cost_regs`, `latency_spill_memory`, `multi_class_regs`).
  - **Independent clean-room unpruned brute-force oracle across 64 randomized multi-class / pipelined / tied-input / spill DAGs** (`1..3` register classes, `1..2` lanes, `issue_cycles in {0.0, 0.5, lat}`, decimal latencies, tied inputs, spill-enabled & spill-disabled, pruned vs unpruned -> **192 solves, 0 discrepancies**).
  - Fail-closed `verifyIselScheduleStrict` negative & bit-tampering battery (invalid budgets/configs, over-`reg_cap`, lane overlap, dependence violation, forged tied-input reuse, duplicate `(orig_node, reload_group)`, root spilling, disallowed spilling, exact `u2560` spill-cost ceiling, bit-tampered metrics).
  - Per-plan `max_plan_states` continuation vs global `max_expansions`/`max_total_states` halt & conservative `is_exact`/`search_complete`.
  - Joint E-Graph `refineHybridHwIselPareto` co-selection: FMA contraction + SMEM-vs-register `0B`-spill escape, plus 3-op indexed address mode folding + vector `v4` pack/unpack Pareto frontier.
  - **G41 v2 audit regressions (`[G41-V1-B1..B3]`)**: exact 3-node multi-root & single-root-plus-sink `latency_budget = null` / `12.0` repros + **500-DAG multi-root/sink randomized brute-force pruned vs unpruned equivalence check (`0` discrepancies)**, unified `max_reloads_per_value_cap = 15` validation & verified 11-node 9-reload witness, and fail-closed `> 16`-child node arity (`error.GraphTooLarge`).
  - Exhaustive `std.testing.checkAllAllocationFailures` OOM with heap-owned `Language` payloads (`0` leaks, `0` double-frees).
- **`src/tests_g41_alias.zig` (10 tests)**:
  - Exact `2^k` alignment, `gcd` stride, relative alignment & wrapping-sound pointer arithmetic (including align-down masks `ptr & ~15`).
  - Distinct address spaces, in-bounds `RegionSpec` disjointness, one-past-the-end & wrap-around trap rejection.
  - Vector load/store widening (`ld.global.v4.b32`, `st.global.v4.b32`, `ld.shared.v4.b32`) positive & negative traps (unaligned base, non-contiguous stride, wrong address space, wrap-around).
  - `cp.async.cg` (`16B`) & Blackwell `UTMALDG.2D` (`16B`/`128B`/`4096B` swizzle) legality proofs & traps.
  - Cross-iteration loop-carried alias disjointness + vacuous-truth equational audit + dedicated **`[V6-B2]` cross-component unsatisfiable non-affine equation adversarial regression** (`bit_xor(inv, 1) == add(inv, 0)`).
  - **3,000-graph 4-bit randomized cyclic E-Graph fuzzer**: zero infinite loops and exhaustive `[0..15]^2` concrete soundness oracle checking `analyzeAlignment`, `analyzeAlias`, `proveLoadStoreListWidenLegal`, `proveLaneVectorWidenLegal`, `proveCpAsyncCgLegal`, `proveUtmaldg2dLegal`, and `analyzeLoopIterAlias` (**0 hangs, 0 unsound claims**).
  - **1,000-graph 64-bit randomized cyclic E-Graph termination & adversarial Mode A/B/C fuzzer**: zero hangs across self-cycles, mutual cycles, scale-countdown loops, and contradictory equations.
  - **G41 v2 audit regressions (`[G41-V1-B4..B8]`)**: `UTMALDG.2D` `.generic` self-aliasing rejection + disjoint offset/region positive controls, `dst_smem` row/col/non-affine invariance enforcement + invariant stage control, unconditional `gmem_row_stride_align_bytes` enforcement with `row_dim == Id.invalid, col_dim != Id.invalid`, `proveLoadStoreListWidenLegal` mixed-space rejection under `required_space == .unknown`, and `analyzeLoopIterAlias` fail-closed `inv_bounds` validation across all 4 early-return paths.
  - Dirty-graph (`!graph.clean`), `Id.invalid`/OOB `Id`, bottom poisoning & exhaustive `std.testing.checkAllAllocationFailures` OOM (`0` leaks).
- **Qualification gates (Zig `0.16.0`, fresh distinct caches under `/tmp`)**:
  - Targeted `-Dtest-filter=G41` **Debug**: **22/22 PASS** (`35s` run, `MaxRSS: 18M`, `0` leaks).
  - Targeted `-Dtest-filter=G41` **ReleaseSafe**: **22/22 PASS** (`6s` run, `MaxRSS: 36M`, `0` leaks).
  - Full `zig build test -Doptimize=ReleaseSafe --summary all`: **357/357 PASS** (`15m` compile `MaxRSS: 13G`, `39s` run `MaxRSS: 210M`, `0` leaks).
  - Static ReleaseSafe CLI (`egraph 2.4.0`, `NO_INTERP_NO_DYNAMIC`, zero-libc): **20/20 DSL + 4/4 `--format json`** PASS.
  - G31 provenance: `python3 -B bench/check_g31_manifest.py` **22 negative + 1 positive sentinel** PASS; `bench/run_g31.sh` **2/2 Debug + 2/2 ReleaseSafe + 9/9 ReleaseFast** PASS.
  - Hygiene: `zig fmt --check .`, `git diff --check`, `.dependencies = .{}`, zero C ABI/FFI, `src/proof_verifier.zig` strictly untouched (`248` lines, `d5eb7a14e9ac7185247fe6367aecf2ede9b893522ab63aba6f81659c95a976de`).
