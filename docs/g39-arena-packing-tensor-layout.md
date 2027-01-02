# G39: exact contiguous aligned arena placement, zero-copy in-place buffer aliasing, and wrapping-sound ND tensor layout analysis

G39 adds two opt-in compiler-grade capabilities directly upgrading `egraph` beyond scalar live-byte scheduling and 1D relational affine analysis while keeping all existing G32–G38 APIs and contracts unchanged. Everything is pure Zig `0.16.0`, CPU-only, `.dependencies = .{}`, zero C ABI/FFI, and `src/proof_verifier.zig` (248 lines, `d5eb7a14...`) is strictly untouched. Supplied latency, memory, and bank-layout models are deterministic CPU compiler models, not GPU measurements.

## 1. Exact contiguous aligned arena placement & zero-copy in-place buffer aliasing co-optimization

Real GPU/NPU arenas allocate **contiguous aligned byte ranges `[offset, offset + aligned_size)`** with power-of-two alignments (e.g., `16B` `LDG.E.128`, `128B` cacheline, `1024B`/`4096B` Blackwell TMA swizzle), where 2D interval-graph fragmentation can strictly exceed scalar `peak_live_bytes`, and elementwise/pointwise/residual operations with explicit `in_place_input_mask` can zero-copy overwrite a dying input buffer (`offset_out == offset_in`) without allocating new arena space.

`src/extract_arena.zig` (wired into `src/extract_hybrid.zig` via `refineHybridHwArenaPareto` and exported from `src/root.zig`) implements exact bounded Pareto Branch-and-Bound over scheduled (`extractArenaPlacementForSchedule`) and co-scheduled (`extractArenaParetoOptimal`) multi-lane DAGs (`M = 1..8`).

### Hardware & placement contract

- **Aligned buffer & in-place model (`ArenaNodeModel`, `ArenaScheduleConfig`)**:
  - Power-of-two `out_alignment` (`outputAlignment`) and `scr_alignment` (`scratchAlignment`), rounding nonzero sizes up with overflow-checked `u64` arithmetic to `aligned_out_bytes` / `aligned_scr_bytes`.
  - Explicit `in_place_input_mask: u64` bitmask of operand indices eligible for zero-copy overwrite when:
    1. `config.allow_in_place == true`,
    2. the source vertex `p` appears at **exactly one** operand index `k < 64` of `u` (no duplicate-operand corruption) with bit `k` set in `in_place_input_mask`,
    3. `p` is **not** a pinned root and **dies on `u`** (last remaining use, no concurrent or future consumer),
    4. `aligned_out_bytes[u] > 0`, `aligned_out_bytes[p] >= aligned_out_bytes[u]`, and `out_alignment[p] >= out_alignment[u]`,
    5. `offset_out == offset_in` (strict zero-copy aliasing; when `aligned_out_bytes[u] < aligned_out_bytes[p]`, tail bytes `[offset + aligned_out_bytes[u], offset + aligned_out_bytes[p])` are freed upon `u`'s completion while `[offset, offset + aligned_out_bytes[u])` remains occupied for `u`'s lifetime!).
- **Exact Acyclic Orientation Branch-and-Bound placement**:
  - Every valid contiguous aligned placement of the 3-phase interference graph induces an acyclic vertical orientation over interfering objects (each interfering pair `(a, b)` satisfies either `off_a + d(a -> b) <= off_b` or `off_b + d(b -> a) <= off_a`), and conversely every acyclic orientation yields its unique component-wise minimal aligned offset assignment via topological critical-path longest-path relaxation (`off_v = alignUp(max_{u -> v}(off_u + d(u -> v)), align_v)`).
  - Exact separation `d(a -> b)` accounts for in-place chains (`offset_u == offset_p`), shrinking tail lifetimes, transient scratch buffers, zero-duration operations, multi-roots, and repeated operands.
  - Strictly dominates greedy first-fit packers on fragmented multi-size DAGs (e.g., packing `(1, 2, 1, 2)` chains to `4 B` where first-fit fragments to `5 B`) and proves unavoidable 2D interval-graph fragmentation (`peak_live = 6 B`, optimal `arena_bytes = 8 B`).
- **4 Pareto objective modes (`ArenaParetoObjectives`)**:
  - `.makespan_arena`: 2D `(makespan, arena_bytes)`
  - `.makespan_arena_inplace`: 3D `(makespan, arena_bytes, -inplace_reuses)` (maximizing zero-copy in-place reuses)
  - `.makespan_arena_regs`: 3D `(makespan, arena_bytes, peak_regs)`
  - `.arena_only`: 1D `(arena_bytes)`
- **Exact `u2176` event timestamps**: every task duration and inter-lane `MultiLaneSpec` transfer barrier uses exact `u2176` multiples of `2^-1074` with overflow-checked addition, rounded once to binary64 RNE in reported `makespan` and `cost`.
- **Fail-closed zero-trust `verifyArenaScheduleStrict`**: independently validates all config budgets (`NaN`/negative/`±inf` rejected with `error.InvalidCost`), power-of-two alignments (`error.InvalidAlignment`), `u64` offset+size overflow, misalignment (`offset % alignment != 0`), `offset + aligned_size > arena_bytes` or `> arena_budget`, exact 3-phase timeline replay of lane non-overlap / dependency liveness / transfer barriers / pairwise byte-range non-overlap across ALL concurrently live outputs and scratches (`[off_a, off_a + size_a) ∩ [off_b, off_b + size_b) != ∅`), every in-place reuse condition (mask bit, non-root, last-use, no duplicate-operand conflict, size/alignment compatibility, `offset_out == offset_in`), `witness_validated == false`, and exact metric parity (`arena_bytes`, `peak_live_bytes`, `fragmentation_bytes`, `inplace_reuses`, `peak_regs`, `peak_live_values`, `sync_events`, `makespan`, `cost`).
- **Strict limit separation & conservative `is_exact` / `search_complete`**:
  - `max_plan_states` (`0` = unbounded) bounds states per in-place plan (`plan_hit_limit = true`, `hit_limit = true`), continuing to evaluate remaining plans.
  - `max_total_states` and `max_expansions` (`0` = unbounded) bound total states / plans globally (`global_hit_limit = true`, `hit_limit = true`) and halt immediately.
  - **Verbatim exactness contract**: `is_exact` and `search_complete` are `true` if and only if `!hit_limit and !frontier_truncated and !precision_fallback and config.max_plan_states == 0 and config.max_total_states == 0` (and for `refineHybridHwArenaPareto`, additionally `choice_space_complete and all_exact`). **Any positive `max_plan_states` or `max_total_states` clears `is_exact` and `search_complete` even if not hit.** Positive non-hit `max_expansions`, `max_frontier_points`, `max_choice_classes`, or `max_candidates` preserve `is_exact = search_complete = true` when both state caps are `0` and no omissions occur.
- **Joint E-Graph co-selection (`refineHybridHwArenaPareto`)**: enumerates all structurally verified acyclic choice DAGs before arena/in-place Pareto solving, verifying every returned DAG with `verifyDagEGraphEquivalence` and every witness with `verifyArenaScheduleStrict` (e.g., escaping a tight `128 B` arena budget by choosing an in-place-capable rewrite where the non-in-place choice requires `256 B`).

### Modeled quality trade-offs (CPU model fixtures)

- **Fragmentation dominance**: on the classic `(A=1B, B=2B, C=1B, D=2B)` staggered lifetime chain, greedy first-fit packs to `5 B` whereas exact Acyclic Orientation B&B achieves **`4 B`** (`fragmentation_bytes = 0`).
- **Unavoidable 2D interval-graph fragmentation**: on the 5-buffer cyclic overlap fixture (`peak_live = 6 B`), exact B&B proves optimal contiguous placement requires **`arena_bytes = 8 B`** (`fragmentation_bytes = 2 B`).
- **Shrinking in-place reuse & Pareto trade-off**: on a 2-lane diamond (`n0=128B`, `n1=128B` in-place on `n0`, `n2=64B`, `n3=64B`), parallel execution yields `(makespan=6.0, arena=320 B, reuses=0)` while serializing `n2` before `n1` unlocks zero-copy in-place reuse on `n0` for **`(makespan=10.0, arena=256 B, reuses=1)`**; shrinking `256 B -> 128 B` in-place releases the upper `128 B` tail for subsequent tensors.

## 2. Wrapping-sound multi-dimensional affine tensor layout, contiguity & SMEM bank-conflict analysis

`src/tensor_layout_analysis.zig` (exported from `src/root.zig`) extends G38's 1D `RelationalAffine(width)` (`src/relational_affine_analysis.zig`) to multi-dimensional affine tensor indexing modulo `2^width`:

`value ≡ sum_{k=0}^{D-1} stride_k * idx_k + offset (mod 2^width)`

using fixed stack-friendly canonical sorted `(dim_id, stride)` terms (`MAX_DIMS = 4` index dimensions + 1 base symbol => `MAX_TERMS = 5`, zero heap allocations per fact) integrated with non-relational `ModularStride x KnownBits x IntRange` and union-find canonicalization.

### Supported operations, canonicalization & finite-height convergence

- Constants, `add`, `sub`, `neg`, `bit_not` (`~x ≡ -x - 1 mod 2^W`), `mul` by constant, `shl` by constant, `select`, `umin`/`umax`/`smin`/`smax`, and all remaining bitwise/shift ops on `scalar`.
- **Multi-dimensional algebraic cancellation**: cancelling matching `(dim_id, stride)` terms across `sub` and `add` collapses shared bases and common loop terms directly inside the E-Graph (e.g., `(base + 1024*b + 128*i + 4*j + 16) - (base + 1024*b + 128*i + 4*j) == 16`).
- **Even-stride low-bit transfer**: when all active term strides are divisible by `2^k`, `gcd(2^k, offset_modulus)` transfers low-bit alignment directly into `scalar`.
- **Union-find canonicalization & strictly monotone finite-height lattice**:
  - `modify` assigns canonical self-term `(dim_id = canon, stride = 1, offset = 0)` to non-constant affine-free classes and canonicalizes every `dim_id` downward (`dim_id <= canon`) via union-find roots and bounded transitive substitution (`next_dim < dim_id`) whenever term count stays within `MAX_TERMS`.
  - Equal inputs short-circuit with `DidMerge.none` (`a_changed == false`).
  - `scalar` merges use G37's bounded merge (`<= 649` transitions for 64-bit). Affine merges strictly tighten same-term-set offsets (`<= 649` transitions) or detect disjoint-offset contradictions (`bottom`), check power-of-two linear congruence solvability on 1-term different-stride equations (`gcd(|s1 - s2|, 2^W)` divides `o2 - o1`), and transition strictly downward in a finite `(term_rank, canonical_dim_lex)` well-ordering — guaranteeing bounded cyclic E-Class termination and immunity to cyclic scale-countdown loops (`y == y - base`).

### Wrapping-sound tensor layout queries

1. **`proveSliceNoAliasWrappingSafe` / `proveSliceNoAliasWrappingSafeFacts`**:
   - Proves two ND affine accesses with bounded index intervals `[min_k, min_k + extent_k)` and element widths `(len1, len2)` are pairwise disjoint modulo `2^width`.
   - Combines exact `i256` circular separation (`len1 <= (p2 - p1) mod 2^W <= 2^W - len2`), power-of-two interleaved modular stride separation, and non-wrapping bounding-interval disjointness.
   - Fails closed (`false`) on `bottom`, invalid/contradictory bounds (`extent == 0` or `min + extent > 2^W`), or any wrap-around overlap risk (e.g., `base + 128*i` with `i in [0, 2^57]` aliases `base + 0` at `i = 2^57` because `2^57 * 128 ≡ 0 mod 2^64`).
2. **`proveVectorContiguous` / `proveVectorContiguousFacts`**:
   - Proves an ND affine access along target warp/thread index `lane_dim_id` has exact stride `elem_bytes`, alignment `vec_bytes` at `lane == 0` (`addr_0 ≡ 0 mod vec_bytes`, e.g. `16B` `LDG.E.128` or `128B` TMA), and **zero wrap** across `lane in [0, vec_lanes)` (`addr_0.umax + elem_bytes * vec_lanes <= 2^width`).
3. **`proveSmemBankConflictFree` / `analyzeSmemBankConflicts` / `analyzeSmemBankConflictsFacts`**:
   - Evaluates 2D/ND shared-memory tile accesses across `lanes` (`1..256`, default `32`), power-of-two `num_banks` (default `32`), and power-of-two `bank_width` (`4B` or `8B`) under optional XOR swizzle:
     `bank(addr) = ((addr / bank_width) ^ ((addr >> swizzle_shift) & swizzle_mask)) mod num_banks`.
   - Built-in Blackwell TMA / CuTe `Swizzle<B, M=4, S=3>` presets (`SmemBankConfig.fromPreset`):
     - `bank_width = 4B` (`>> 2`): `swizzle_shift = 5`, `swizzle_mask = 0x04` (`swizzle_32b`), `0x0c` (`swizzle_64b`), `0x1c` (`swizzle_128b`).
     - `bank_width = 8B` (`>> 3`): `swizzle_shift = 6`, `swizzle_mask = 0x02` (`swizzle_32b`), `0x06` (`swizzle_64b`), `0x0e` (`swizzle_128b`).
   - Returns `SmemBankResult` (`is_conflict_free`, sound `max_conflict_bound`, `exact`, `is_bottom`), proving column-major `8×4` tile conflicts drop from `8`-way (`128B` row stride), `4`-way (`64B`), and `2`-way (`32B`) down to strictly **`1`-way (`is_conflict_free = true`)** under `SWIZZLE_128B` / `SWIZZLE_64B` / `SWIZZLE_32B`, while failing closed whenever base alignment is insufficient for the swizzle period.

## 3. Verification summary

- `src/tests_g39_arena.zig` (7 tests): exact placement beating first-fit (`4 B` vs `5 B`), unavoidable 2D fragmentation (`peak_live = 6 B`, `arena = 8 B`), shrinking zero-copy in-place reuse, all 4 Pareto objective modes & fixed-schedule placement, **independent clean-room `u2304` brute-force grid oracle** across **48 randomized multi-lane DAGs** (`M = 1..8`, mixed power-of-two alignments, `in_place_input_mask`, multi-roots, zero-duration tasks, repeated operands, transient scratches, active cross-lane transfers & sync caps, all 4 objectives, pruned vs unpruned -> **96 solves, 0 discrepancies**), fail-closed `verifyArenaScheduleStrict` negative & tampering controls (budgets, alignments, overlap, misaligned/overflow offsets, unsound in-place on root/still-live/duplicate/unmasked/wrong-size/wrong-align/mismatched-offset, tampered metrics), per-plan `max_plan_states` vs global `max_total_states`/`max_expansions` & conservative `is_exact` semantics, joint E-Graph `refineHybridHwArenaPareto` tight-budget escape, and exhaustive `checkAllAllocationFailures` OOM (`0` leaks).
- `src/tests_g39_layout.zig` (8 tests): 4D affine indexing (`base + 1024*b + 128*i + 4*j + k`), algebraic cancellation, even-stride transfer, union-find base canonicalization, wrapping-safe ND slice no-alias & wrap-around traps (`x = 2^57`, `base - 16`, contradictory bounds), `proveVectorContiguous` (`16B` `LDG.E.128` & `128B` TMA with zero-wrap & negative controls), 32-bank SMEM conflict analysis (`4B` & `8B` banks, linear vs Blackwell `SWIZZLE_128B`/`64B`/`32B`), **exhaustive 4-bit concrete wrapping oracle** (`376,320` concrete transfer valuations + `82,944` ND slice no-alias checks + `11,520` vector contiguity checks + `4,096` exact/sound SMEM bank checks -> `0` unsound claims), **100,000 randomized 64-bit concrete wrapping oracle checks** (`25,000` each for transfers, ND slice no-alias, vector contiguity, and 32-bank SMEM -> `0` unsound claims), cyclic E-Graph termination / scale-countdown immunity / `DidMerge.none` idempotence, and exhaustive `checkAllAllocationFailures` OOM (`0` leaks).
- Doc-comment clarification in `src/relational_affine_analysis.zig` lines 14–15 & 1091–1093 documenting constant-class merging with a higher-ID symbolic class; no behavioral changes to G38.
- Qualification gates (Zig `0.16.0`, fresh distinct caches under `/tmp`):
  - **Debug**: **314/314 PASS** (`6m40.4s` wall, compile `1m MaxRSS: 6G`, test run `4m MaxRSS: 206M`); targeted `-Dtest-filter=G39` **16/16 PASS** (`1m13.2s`, `MaxRSS: 8M`).
  - **ReleaseSafe**: **314/314 PASS** (`11m57.6s` wall, compile `11m MaxRSS: 12G`, test run `21s MaxRSS: 214M`); targeted `-Dtest-filter=G39` **16/16 PASS** (`56.5s` wall / `3s` run, `MaxRSS: 6M`).
  - **Static ReleaseSafe CLI** (`egraph 2.4.0`, statically linked ARM64 ELF, zero-libc): **20/20 DSL + 4/4 `--format json`** PASS.
  - **G31 provenance**: `python3 -B bench/check_g31_manifest.py` **22 negative + 1 positive sentinel** PASS; immutable consumer `bench/run_g31.sh` **2/2 Debug + 2/2 ReleaseSafe + 9/9 ReleaseFast** PASS.
  - Hygiene: `zig fmt --check .`, `git diff --check`, `.dependencies = .{}`, zero C ABI/FFI, `src/proof_verifier.zig` strictly untouched (`248` lines, `d5eb7a14e9ac7185247fe6367aecf2ede9b893522ab63aba6f81659c95a976de`).
