# G35: Exact Heterogeneous 1–8-Lane Pareto Scheduling

G35 generalizes G34's event-driven fixed-DAG Pareto branch-and-bound to **one through eight non-preemptive lanes**. Lane affinity and latency can differ per node and per lane. It also extends the existing E-Graph choice enumerator to merge complete multi-lane schedule frontiers, without replacing any G32/G33/G34 API.

All execution and benchmarks are CPU-only. TensorCore, CUDA, TMA/DMA and collective lane names below describe synthetic compiler cost tables, **not measured Blackwell kernel timing or occupancy**. Core dependencies remain empty; the 248-line proof verifier is untouched.

## 1. Public API and model

`src/root.zig` exports:

- `MultiLaneNodeHwModel`, `readMultiLaneNodeHwModel`, `exactMultiLaneCost`;
- `MultiLaneParetoConfig`, `MultiLaneParetoPoint`, `MultiLaneParetoResult`;
- `extractMultiLaneParetoOptimal`, `refineMultiLaneDagParetoWithBaseOrder`;
- `verifyMultiLaneDagScheduleStrictOrdered`, `verifyMultiLaneDagSchedulePoint`;
- `HybridHwMultiLaneParetoConfig`, `refineHybridHwMultiLanePareto`.

The new fixed-DAG API reuses G34's point/result ownership and objective definitions. Every point owns node-indexed starts, finishes and lanes, a canonical causal launch order, verified metrics and a structural/dataflow root digest. Call `result.deinit(allocator)`; the input DAG and cost model remain caller-owned.

### Hardware attributes

The existing cost-model methods `nodeCost`, `outputBytes`, `scratchBytes`, `outputRegs` and `scratchRegs` retain their meanings. Additional optional attributes are:

- **Affinity:** `CF.laneMask(node)`, otherwise a node's `lane_mask` field, otherwise legacy `CF.streamMask(node)`, otherwise all configured lanes. Bit `l` permits lane `l`. A zero mask is invalid; a mask with no permitted configured lane is rejected.
- **Latency:** `CF.laneDurations(node)` or a node's `lane_durations: ?[8]f64`; null falls back to `nodeCost(node)`. Every supplied element must be finite and non-negative, including unused entries. The chosen lane's latency is also its additive cost contribution, as in the existing hardware model; there is no separate energy objective.
- Destructive in-place aliasing remains unsupported in these strict out-of-place schedules. A reachable excluded alias alternative disables global exactness.

**Workspace is live output storage plus active operation scratch, not scratch-only allocation.** Outputs are born at launch and held until the last distinct consumer finishes; root outputs remain pinned. Registers use the analogous live-output-plus-active-scratch model. Zero-byte outputs still count as live values. All resource units are those supplied by the model.

### Configuration

| Field | Default | Contract |
| --- | --- | --- |
| `num_lanes` | `2` | Supported range `1..8`. |
| `objectives` | `.makespan_scratch` | 2D `(makespan, peak_bytes)` or 3D including `peak_regs`. |
| `memory_budget`, `register_budget`, `max_live_values` | Integer maximum | Exact hard peak ceilings. |
| `makespan_budget` | `+Inf` | Optional ceiling with G34's vertex-scaled rounding allowance. |
| `max_states` | `4096` | Zero requests unbounded exact search; positive caps always disqualify exactness, even if not hit. |
| `max_frontier_points` | `32` | Zero is unbounded; actual eviction is sticky `frontier_truncated`. |
| `max_vertices` | `4096` | Accepted vertex cap, not a polynomial-time guarantee. |
| `enable_dominance_pruning` | `true` | Verified-incumbent Pareto B&B. |
| `homogeneous_lane_groups` | `null` | Optional eight group IDs; no implicit lane merging. |
| `enable_lane_symmetry` | `true` | Used only for supplied, globally certified equivalent groups. |

Selected objectives use exact comparisons. Equal primary tuples retain one witness using `(cost, peak_regs, peak_live_values)` secondary ordering. Points are sorted by `(makespan, cost, peak_bytes, peak_regs, peak_live_values)`; cost is not an additional Pareto objective.

## 2. Exact, permutation-independent cost

G35 accumulates positive binary64 values exactly as integer multiples of `2^-1074`, using a checked **2176-bit superaccumulator** in `src/extract_multilane_model.zig`. A normal value's 53-bit significand is shifted by its encoded exponent minus one; subnormal significands are added without a shift. This width covers 4096 maximum finite binary64 values with headroom. One final **round-to-nearest, ties-to-even** produces the reported cost. Overflow/non-finite input is rejected; negative zero normalizes to zero.

Cost is independent of node-ID permutation, launch order and lane enumeration order. Lane-local choices can change cost, so the scheduler computes the exact selected-lane sum **before any witness tie suppression**, rather than accumulating in launch order.

### Backward-parity decision

Existing fixed-DAG/co-selection G32/G33/G34 entry points retain their previous 1/2-stream limits, duration semantics and node-index-order cost; the older generic hardware extractor retains its eight-stream capacity. Their tests remain unchanged. Our same-model, lane-independent-latency G35 `M=2` fixtures match G34 bit-for-bit on makespan and resources; integer/binary-exact fixture costs match all metrics. Decimal costs deliberately use the superior permutation-independent sum, so their cost bits need not equal G34's order-dependent sum. This explicit compatibility distinction avoids promising two mathematically incompatible cost contracts; no legacy-cost switch is added to G35.

## 3. Shared exact search and admissible bounds

G35 extends the **same G34 Pareto engine**, not a second unverified scheduler. It explores every permitted free lane, launches ready operations and permits intentional idling to the next completion. Critical-path and exclusive-lane work bounds use minimum allowed node latency, Knuth `TwoSum` downward-safe addition/subtraction and

`scaledMkTol(n, scale) = max(64, 4*n) * floatEps(f64) * scale`.

A running node contributes its **actual selected-lane finish** plus its remaining minimum tail. Exclusive-lane work is charged only when the node is forced to one lane. Integer workspace/register bounds retain current peaks, unavoidable distinct-input/output/scratch launch requirements, final pinned roots and pinned-live-plus-non-pinned requirements without double counting. A branch is pruned only for a hard-budget violation or strict dominance by an already verified incumbent point, not simply because it is slower than the fastest schedule.

### IEEE-754 collision safety

- Running nodes are canonicalized by `(lane, finish_time)` with node ID as a final deterministic discriminator. The memo key includes node/lane identity and rounded remaining duration, while labels additionally compare every **exact finish timestamp** and current time. Unused finish slots are exactly zero, different running lengths cannot dominate, and NaN comparisons fail closed. Rounded subtraction collisions cannot recreate G34 B1.
- An injective `(node, selected_lane)` suffix records all started choices. Two states with different completed lane-local costs cannot silently merge through a rounded aggregate or hash-only signature. This conservative history costs up to `O(V)` per state, but avoids G34 B2-style cost/tie collisions.
- Unrepresentable positive launches are skipped with `precision_fallback = true`, making `is_exact = search_complete = false`. A positive duration can never collapse to zero length. Overflowing selected total costs likewise cannot become a verified exact witness.

Default state/frontier caps make this an opt-in bounded compiler pass. Unbounded wide-DAG searches can be exponentially expensive and retain `O(search_states * V)` choice-history storage; additional lanes are not a free runtime optimization.

## 4. Certified homogeneous symmetry

Same group ID alone is **not** proof of interchangeable lanes. Before pruning, the engine checks every node of the fixed DAG: the two lanes must have identical permission membership and, when permitted, identical node latency. Resource requirements are lane-independent. Failed equivalence claims simply do not merge that pair.

For certified equivalent lanes that are currently idle, only the lowest-index permitted idle lane is chosen for a launch. Swapping those two labels in any continuation preserves all future masks, durations, dependencies, resource lifetimes and objective values, while leaving occupied lanes unchanged. Hence every skipped continuation has an equal-metric canonical representative. Checking only the current operation would be unsound when a later operation distinguishes the lanes; this case is explicitly tested.

`pruned_symmetry` reports omitted certified idle-lane permutations. Disabling symmetry leaves dominance bounds, exact-finish memoization and hard budgets enabled. Per-DAG certification is sufficient for E-Graph co-selection because each DAG's complete frontier is solved independently before merging.

## 5. Proof-carrying strict verification

`verifyMultiLaneDagScheduleStrictOrdered` reuses the independent G34 Kahn, three-phase lifetime and root-digest replay with the **chosen lane's** validated model:

1. Root/node bounds, DAG acyclicity, complete order permutation and precedence, including zero-duration dependencies.
2. Strict finite non-negative timestamps and exact `finish == start + chosen_duration`; representability checks reject collapse or excessive time-origin distortion.
3. Lane-mask legality and non-overlap across all `M` lanes.
4. At each timestamp: positive finishes, causal instantaneous operations, then positive starts. Dead instantaneous scratch is not counted with later positive starts.
5. Exact integer workspace/register/live-value replay and permutation-independent total cost.

`verifyMultiLaneDagSchedulePoint` also checks every claimed metric, exact cost/makespan bits, validated flag and root digest. Cost, scratch/register/live-value or digest tampering is rejected rather than trusted. The digest certifies structural/dataflow replay, **not cryptographic proof or arbitrary numerical kernel semantics**; `src/proof_verifier.zig` is unchanged.

## 6. E-Graph × multi-lane co-selection

`HybridHwMultiLaneParetoConfig` contains `scheduling: MultiLaneParetoConfig` plus choice-class (`6`), candidate (`32`) and global-frontier (`32`) caps, and optional incumbent-peak capping (default false). Zero caps request exhaustive exploration on that axis.

`refineHybridHwMultiLanePareto` reuses G33's reachable-class discovery, acyclic feasibility, demand-driven shared-DAG enumeration, injective choice signatures and ownership/arena discipline, and G34's frontier merger. It strictly verifies the supplied multi-lane baseline, seeds its complete frontier, solves every alternative with G35, and verifies every emitted point against the E-Graph and strict schedule replay.

Global exactness requires all reachable acyclic candidates and all per-DAG frontiers to be complete, with no state, candidate, choice, vertex or frontier omission, precision fallback, alias exclusion or peak capping below explicit budgets. Exact hard-budget infeasibility may return an empty fixed-DAG frontier; bounded emptiness is not a certificate.

The returned shape remains `HybridHwCoSelectResult`. In this **new helper only**, compatibility fields named `g32_baseline_metrics`/`improved_over_g32` refer to the raw verified multi-lane baseline, not a G32 8-lane solver (none exists). The best point is never lexicographically worse than that seed; extra slower secondary points do not necessarily change `kept_incumbent`.

## 7. Verification

`src/tests_g35.zig` adds eight standalone tests:

- **72 DAGs**: 36 integer and 36 dense decimal fixtures across `M=1,2,3,4,8`, 2D/3D, heterogeneous masks, lane-local latencies, zero durations and hard budgets. Independent all-lane event enumeration uses no memoization, B&B or lane symmetry; resource replay and 34-limb exact cost/dominance are separate implementations. Symmetry/pruning on and off frontiers match bit-for-bit.
- Explicit heterogeneous and lane-local-zero fixtures across all five lane counts, reversed node numbering, and full metric permutation invariance.
- `M<=2` backward primary/resource frontier parity and full integer-metric equality with G34.
- **20 four-choice E-Graphs**, integer/decimal, all five lane counts, both objective modes; explicit enumeration of every DAG × schedule matches global frontiers, and every emitted point is independently replayed.
- Certified symmetry equality/speedup and the adversarial future-affinity distinction.
- Three-lane B1/B2 decimal race/tie traps, an eight-lane binade-collapse fallback, state/frontier caps, and multi-lane candidate/choice/per-DAG/global caps, peak capping and alias-skipping honesty.
- Illegal lanes/masks, overlap, zero-duration precedence, cycles, NaN latency, and cost/resource/digest/validated-flag tampering.
- Exhaustive `checkAllAllocationFailures` across fixed-DAG and co-selection APIs, heap-owned language payloads and frontier eviction: zero leaks.

A separate Python `Fraction` replay verified **4096/4096 exact cost sums**, including **118 overflow controls**, subnormal and near-binade inputs; the Zig probe also checks reverse-order invariance. Full fresh-cache qualification passed **254/254 Debug and ReleaseSafe tests**, including all unchanged G32/G33/G34 suites. Debug wall was `164.313 s` (Zig compile/test MaxRSS `5G/202M`); ReleaseSafe `622.680 s` (`10G/209M`). The fresh static ReleaseSafe CLI passed **20/20 DSL scripts + 4/4 JSON success/error controls**, with `ldd` confirming no dynamic linkage. G31's synced seven-source manifest passed **22 negative gates + one positive sentinel**, and its immutable consumer passed **2/2 Debug + 2/2 ReleaseSafe** plus ReleaseFast execution.

## 8. Paired ReleaseFast CPU benchmarks

`bench/run_g35.sh`: CPU 6, Zig 0.16.0, five alternating fresh-process `wait4` trials per mode, **50 process measurements**. G34 denotes the preserved dual-lane API in the same build; G35 uses four/eight lanes. Shared-host build contention and timing tails are retained. Latencies are modeled; `time_us` measures CPU scheduling/verification work.

### Heterogeneous engines and co-selection

| Workload / mode | Frontier | Fastest modeled mk / workspace / regs | Fastest retained mk ≤228 KiB | Minimum workspace | CPU time median µs (min–max) | States | Wall median / RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8-node four-engine, G34 M=2 | 6 | `19 / 264 KiB / 116` | `26` | `192 KiB` | `237.7 (218.0–294.8)` | 231 | `0.706 ms / 1280 KiB` |
| Same, G35 M=4 | 8 | **`8.5 / 336 KiB / 136`** | **`14`** | `192 KiB` | `1750.1 (1720.4–4973.4)` | 1609 | `2.224 ms / 1920 KiB` |
| Same, G35 M=8 | 9 | **`7 / 360 KiB / 148`** | **`14`** | `192 KiB` | `19463.7 (19270.3–22024.9)` | 12414 | `20.033 ms / 7424 KiB` |
| 3-choice E-Graph, G34 M=2 | 2 | `14 / 80 KiB / 64` | `14` | `48 KiB` | `132.4 (119.6–166.2)` | 26 | `0.653 ms / 1280 KiB` |
| Same, G35 M=4 | 4 | **`9 / 192 KiB / 88`** | **`9`** | `48 KiB` | `176.3 (168.8–192.9)` | 93 | `0.661 ms / 1280 KiB` |
| Same, G35 M=8 | 4 | **`9 / 192 KiB / 88`** | **`9`** | `48 KiB` | `240.2 (236.2–245.5)` | 155 | `0.738 ms / 1280 KiB` |

All rows report exact complete frontiers. The four-engine fixture cuts unconstrained makespan **55.3%/63.2%** with four/eight lanes, but its fastest points exceed 228 KiB and increase register peaks. Filtering retained feasible points improves `26→14` (**46.2%**) in both modes. More lanes cost **7.36×/81.88×** CPU work relative to G34; eight lanes add no ≤228 KiB gain over four. The E-Graph improves `14→9` (**35.7%**) at **1.33×/1.81×** CPU cost, preserving the 48 KiB slow point. Four and eight lanes tie on its entire frontier, with eight paying extra overhead.

The ≤228 KiB figures filter unconstrained frontiers, **not** a claim that re-solving G34 with a new hard budget cannot recover a slower secondary schedule. Independent minimum workspace/register extrema need not be the same witness. Co-selection symmetry cuts are printed as `na` because that result shape does not aggregate this counter.

### Certified symmetry versus the same engine without lane symmetry

| Lanes | Frontier equality / mk range | Symmetry on→off states | Cuts | Median time µs on→off | Speedup | Median RSS on→off |
| --- | --- | --- | --- | --- | --- | --- |
| M=4 | `2=2`, `4..5` | `263→1689` | 175 | `255.2→1186.8` | **4.65×** | `1280→1920 KiB` |
| M=8 | `2=2`, `4..5` | `263→42065` | 707 | `282.5→38871.3` | **137.60×** | `1280→22144 KiB` |

Both preserve the exact `(4,72 KiB)` and `(5,64 KiB)` frontier. M=8 time ranges are `255.8–298.3` versus `38436.5–40705.8 µs`; M=4 `247.7–264.4` versus `1173.6–1269.5 µs`. These compare only certified lane symmetry, not disabled memo/bounds or an independent brute-force implementation.

## 9. Reproduction and scope limits

```bash
set -euo pipefail
cd /home/passchaos/project-z/egraph
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
N=$(mktemp -d /nav_env/Temp/egraph-g35-reproduce.XXXXXX)
mkdir -p "$N/debug/local" "$N/debug/global" "$N/safe/local" "$N/safe/global"
"$ZIG" fmt --check src/ bench/ build.zig build.zig.zon
git diff --check
"$ZIG" build test --cache-dir "$N/debug/local" --global-cache-dir "$N/debug/global" --summary all
"$ZIG" build test -Doptimize=ReleaseSafe --cache-dir "$N/safe/local" --global-cache-dir "$N/safe/global" --summary all
python3 bench/check_g31_manifest.py
sh bench/run_g31.sh
G35_CPU=6 G35_TRIALS=5 G35_BENCH_DIR="$N/bench" sh bench/run_g35.sh 2>&1 | tee "$N/paired.log"
```

Certification is for shared acyclic out-of-place DAGs, deterministic supplied models and 1–8 non-preemptive lanes. Preemption, destructive aliasing, real GPU execution/occupancy, separate per-lane energy costs and unrepresentable finite-cost totals are outside the accepted model. No commit or push is performed. The read-only handoff contains `repo/`, `SOURCE_MANIFEST.sha256` and `G35_CHANGED_FILES.sha256`, preserving the G34 v2 snapshot unchanged.
