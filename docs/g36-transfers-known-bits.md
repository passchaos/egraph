# G36: Inter-Lane Barrier Transfers and Reduced-Product E-Class Analysis

G36 adds two CPU-only compiler capabilities: exact multi-lane scheduling with independent cross-lane transfer barriers, and a built-in, allocation-free known-bits × signed/unsigned interval analysis. Existing G32/G33/G34/G35 entry points remain available. The zero-transfer configuration preserves G35 exactly, including its cost and zero event count.

No GPU execution, occupancy or bandwidth measurements are claimed. Core dependencies remain empty and the existing proof verifier is untouched.

## 1. Transfer model and public API

`MultiLaneSpec` is exported by `src/root.zig`; `MultiLaneParetoConfig` now includes:

```zig
transfers: MultiLaneSpec = .{}
```

The lane count remains `config.num_lanes` (`1..8`). `MultiLaneSpec` contains:

| Field | Default | Meaning |
| --- | --- | --- |
| `inter_lane_latency: [8][8]f64` | All zero | Directed fixed overhead from producer lane to consumer lane. |
| `bytes_per_byte: f64` | `0.0` | Uniform latency coefficient per producer output byte. |
| `max_sync_events: ?u32` | `null` | Optional hard budget on distinct cross-lane producer/consumer edges. |

For a distinct DAG dependency `u → v`,

`delay(u,v) = 0` when `lane(u) == lane(v)`, otherwise

`T[lane(u)][lane(v)] + bytes_per_byte * f64(outputBytes(u))`.

The conversion, multiplication and addition define the supplied binary64 model; they are not an exact-real bandwidth equation. All matrix entries, including unused entries, must be finite and non-negative; diagonals must be zero. The coefficient must be finite and non-negative. Overflowing configured lane/payload combinations are rejected. Repeated occurrences of the same producer in one consumer's operands represent **one** dependency/event, not multiple transfers.

The consumer must satisfy `start[v] >= finish[u] + delay(u,v)` for every producer. These edge barriers can overlap each other and computation: they do **not** occupy a lane, allocate extra scratch, serialize a shared link or model event-record/wait API calls separately. A value retains the existing live-output lifetime until its last distinct consumer finishes, including any transfer wait.

### Cost, events and budgets

The new `HwScheduleMetrics.sync_events: u32 = 0` is carried by fixed-DAG and co-selection points. An active spec (a non-zero matrix/coefficient or a non-null event cap) records one event per distinct cross-lane edge, including zero-latency edges. The all-zero/null default records zero events for full backward parity.

Cost is the **exact positive-f64 sum of chosen node latencies plus each distinct edge's modeled transfer delay**, using G35's checked 2176-bit accumulator and one final ties-to-even rounding. Thus a delay cannot be omitted from cost while passing the certificate. Sync count is a hard-budget metric and final deterministic tie-breaker, **not** an added Pareto objective. Primary objectives remain `(makespan, peak_workspace [, peak_regs])`.

Example: a producer takes `2`, produces `8 B` on lane 0, and a dependent consumer takes `1` on lane 1. With `T[0][1]=3` and `bytes_per_byte=0.5`, delay is `7`, consumer starts at `9`, makespan/cost are both `10`, and the event count is `1`. The scheduler must advance to the arrival at `9` even though there is no running operation between `2` and `9`.

### Verifier compatibility

The last argument of `verifyMultiLaneDagScheduleStrictOrdered` and `verifyMultiLaneDagSchedulePoint` now accepts either:

- the original lane count (`u8` or integer literal), selecting the exact zero-transfer G35 model; or
- a typed `MultiLaneParetoConfig`, selecting its transfer spec and hard budgets.

Pass the full config to verify a G36 certificate. Replay independently validates topology, causal instantaneous phases, lane masks/non-overlap, selected latencies, each distinct arrival deadline, workspace/register/live-value peaks, exact cost, event cap, carried metrics and structural/dataflow digest. Positive transfers that collapse at a large binary64 time origin fail closed. Solver encounters set sticky `precision_fallback` and disqualify exactness rather than certifying an unrepresentable schedule.

`refineHybridHwMultiLanePareto` passes the complete spec through raw-baseline verification, every candidate fixed-DAG solve and every emitted point replay. Existing global completeness disqualifiers still apply. Raw baselines must themselves satisfy the requested transfers/event cap.

## 2. Sound search, bounds and symmetry

### Event calendar

G34/G35's launch/finish search is extended with **transfer-arrival events** for ready nodes on every permitted lane. The next simulation time is the earliest running finish or future arrival, even if no lane is currently running. Waiting to a later arrival remains a legitimate branch. Zero-duration consumers at arrivals still obey the original three-phase lifetime order.

Old transfer-unaware greedy warm starts are skipped for active specs; exact DFS or a supplied strictly verified baseline seeds the frontier. The zero-transfer path keeps G35's original warm starts.

### Lane-conditioned suffix lower bounds

For a producer completing on lane `l`, the tail excludes its own duration and is computed in reverse topological order:

`tail[u,l] = max_{v successor(u)} min_{k allowed(v)} addDown(delay(l,k,bytes(u)), addDown(duration(v,k), tail[v,k]))`.

Unstarted nodes use the minimum over their allowed lanes of `addDown(duration(u,l), tail[u,l])`; running nodes use their **actual chosen lane and exact finish** plus that lane's suffix. Minimum relaxed choices may differ across branches, so this is a lower bound, not a feasible schedule claim. Event caps and lane occupation are relaxed in this bound. Exclusive-lane work retains downward-safe minimum-duration accumulation without charging transfers as lane occupation.

All additions use Knuth `TwoSum` downward-safe `paretoF64AddDown`, with G34's vertex-scaled makespan tolerance. Integer resource bounds, verified-incumbent strict dominance and budget pruning remain unchanged.

### Memo safety for live producer origins

The G35 injective selected-lane history is retained. For active transfers, memo keys additionally carry:

- the exact current event timestamp, preventing an earlier state from pruning **its own transfer-wait successor** when no operation completes;
- `(producer ID, selected lane, exact finish bits)` for each completed producer with an unscheduled consumer.

Different live-value origins or rounded-arrival histories cannot conflate. Running labels still compare all canonical exact finishes, not merely rounded remaining durations. Exact event timestamps deliberately sacrifice some cross-time dominance opportunities for correctness.

### Certified symmetry

**G36 v2 disables local idle-lane symmetry for every active transfer spec, not only capped specs.** Even uncapped specs count `sync_events` as the last tie-breaker: matrix rows/columns and payload delays can be identical while a same-lane versus cross-lane zero-delay edge changes the event count. Local permutations cannot rename fixed completed producers, so matrix equivalence alone does not preserve this secondary objective.

The exact zero-transfer/null-cap G35 path retains its globally certified complete-DAG affinity/latency symmetry. Active specs enumerate all permitted lanes. This deliberately trades pruning performance for correctness rather than certifying a suffix permutation without a producer-origin proof. The cc08 six-node counterexample now returns **2 rather than 4 events**, and its E-Graph embedding selects **tag90 / 4 events rather than tag91 / 5 events**. A further **150-DAG symmetry on/off fuzz** matches complete metric frontiers bit-for-bit.

An adversarial five-node diamond explicitly checks both hazards. Two globally equivalent compute lanes have completed values on different lanes while a third lane gates a later consumer. The true point is `(makespan=13,cost=20,events=1)`; local idle-lane canonicalization can otherwise miss it. The independent oracle and pruning/symmetry on/off agree.

## 3. KnownBits64 × IntRange64 reduced product

`src/root.zig` exports:

- `KnownBits64` (`zeros`, `ones`, invariant `zeros & ones == 0`);
- `IntRange64` (`smin..smax`, `umin..umax`);
- `KnownBitsRange64`, with `bits`, `range`, `is_bottom`;
- `KnownBitsAnalysis(Language, Adapter)` and `KnownBitsOp`;
- the `known_bits_analysis` namespace, including the width-generic oracle implementation.

`KnownBitsRange64` provides `top`, `bottom`, `constant`, `reduce`, `meet`, `join`, exact `mergeInto`, bounded `mergeBoundedInto`, `transfer`, `contains`, `constantValue`, `knownNonZero` and `isAligned`. **Manually constructed facts must call `reduce` before querying guards**; normal E-Class make/merge results are already canonical. Both bottom-identity paths of `join` also reduce their other operand. Unused operands cannot poison constants/unary operations, and malformed adapter arities conservatively return top. Bottom facts never enable constant, non-zero or alignment guards.

### Exact mutual tightening

A fact denotes values simultaneously satisfying a bit cube, an unsigned interval and a signed interval. A signed interval maps to at most two unsigned segments around the sign bit. A fixed-size digit DP over four lower/upper-prefix-tightness states finds feasible suffixes, exact attainable extrema, and every possible zero/one bit across those segments.

Forward reachable prefixes are combined with feasible suffixes to obtain common bits. **Examining only minimum/maximum values would be unsound for non-contiguous known-bit sets.** Pure `reduce` is exactly `alpha(gamma(fact))`: tightened bits and both interval hulls denote the same represented concrete set. Conflicting bits, empty bounds or empty intersections produce canonical bottom. Pure reduction uses no heap allocation or enumeration of 64-bit values.

Exact `meet`/`mergeInto` intersect knowledge (OR known masks, intersect both intervals, reduce). `join` forms a conservative branch hull (AND known masks, hull intervals, reduce); it is used for selects/variable shifts. The exact domain operations remain available for standalone reasoning, but **exact interval meet alone has exponential chain height and must not be used as an unrestricted cyclic E-Graph fixpoint policy**.

### Bounded cyclic E-Class refinement (v2)

`KnownBitsAnalysis.merge` instead calls `mergeBoundedInto`. Each inline fact carries a saturating `interval_refinements: u8` and `intervals_frozen` flag, still occupying at most 64 bytes. Known masks only strengthen. An immediately contradictory meet still returns bottom. A newly learned bit resets the interval phase; otherwise only **K=8** pure-interval inward refinements are accepted. At the cap, the analysis keeps all learned bits, re-derives canonical bounds from their full bit envelope, and freezes further interval-only creep until another bit is learned.

This is sound widening: replacing intervals by the retained-mask envelope only adds possibilities; it cannot invent an unsound bit/bound claim. Each class has at most 65 bit phases and at most K+1 changes per phase, including history/freeze transitions: **at most 585 changes**, rather than up to `2^64` waves. History remains local to the class; exact transfer/domain operations reset it. `DidMerge` drives the existing incremental dirty-parent rebuild, including bounded epoch logs.

The cc08 cyclic `x = umin(x+1, MAX_U64-1)` now needs **20 make calls**; the cyclic masked-add counterexample with `C=0x7fff_ffff_ffff_ffff` needs **13**. Separate ReleaseSafe replay measured **194/108 µs**, including graph construction, with epoch logs **21/14 entries**. These are regression observations, not a universal timing promise. Widening may leave a contradictory cycle unknown and may lose a unique cyclic constant; **non-bottom is not a satisfiability certificate**. Soundness and termination take priority over exact cyclic interval closure.

### Transfers and integer semantics

Supported operations are `bit_and`, `bit_or`, `bit_xor`, `bit_not`, `add`, `sub`, `shl`, `lshr`, `ashr`, unsigned/signed `min` and `max`, `select`, constants and unknown operations.

- All arithmetic wraps at 64 bits. Addition/subtraction use possible carry/borrow states for known bits, `u128`/`i128` endpoint calculations and only provably non-crossing wrapped interval bounds.
- Logical/left shifts by amounts ≥64 yield zero; arithmetic shifts yield sign fill. These are explicit total-bitvector/PTX-style semantics, **not masked C/CPU shift-count semantics**. Variable shifts conservatively join every represented small amount and the possible saturating case.
- Bitwise operations combine known masks and safe unsigned bounds. Min/max/select form sound branch hulls and objective-specific bounds, then mutually reduce.
- Native `i64` endpoints are calculated in `i128` where negation/addition could overflow.
- Unsupported operators produce top, not invented facts. The reduced product is sound but not a relational domain: identical-operand correlations and arbitrary numerical/kernel semantics are not assumed.

### E-Graph adapter

The adapter supplies static `op(*const Language) KnownBitsOp` and `constantValue(*const Language) u64`. The language supplies normal `children()` methods. The analysis's make and merge routines allocate **zero bytes**; graph storage/rebuild allocations remain the E-Graph's responsibility. Existing rebuild propagation tightens parent classes after a child union without a whole-graph analysis pass.

Constant and guard queries enable client-side literal folding and guarded rewrite pruning. The analysis does **not** synthesize language-specific constant e-nodes or mutate the graph itself; this keeps its core allocation-free and independent of a language constructor.

A 4096-node aligned-address chain proves incremental integration: all nodes retain alignment 16, then uniting the symbolic base with 32 propagates the final exact constant `65568`. Each fact occupies at most 64 bytes.

## 4. Qualification and scope

Standalone G36 coverage includes:

- **60 five-node DAGs** (30 integer,30 dense decimal), all `M=1..8`, directed fixed/per-byte transfers, heterogeneous masks/latencies, zero operations, hard memory/register/event caps, both Pareto modes and pruning/symmetry on/off. Wide random DAGs use sparse masks to keep true exhaustive enumeration tractable; a separate full-affinity eight-lane fixture is also exhaustively checked.
- No-memo/no-bound independent event/resource/cost oracle, using a separate 34-limb exact accumulator; all carried metrics, including sync tie metrics, match.
- **12 E-Graph model/event-cap combinations**, every explicit candidate DAG × schedule frontier merged independently, with equivalence and full point certificates replayed.
- Arrival-only waits, repeated operands, producer-origin diamonds, cost/event tampering, premature consumer launches, malformed unused matrix entries/diagonals and binade collapse.
- All **81×81 four-bit cube pairs**, all **64×64 six-bit concrete pairs**, additional six-bit nonconstant joint facts, all 14 transfers, native 64-bit boundary/wrap cases and semilattice controls: zero unsound bit/bound claims.
- **1,498,176** exhaustive four-bit cube × unsigned-interval × signed-interval reductions, checked against the complete truth set for exact extrema/common bits and bottom.
- 4096 aligned E-Class nodes, child-union constant propagation and contradictory/bottom propagation.
- Exhaustive allocation-failure checks for inline analysis/rebuild and both transfer fixed-DAG/co-selection APIs, including frontier eviction.

V2 fresh-cache full suites passed **270/270 Debug + 270/270 ReleaseSafe**. Debug wall was `195.874 s` (compile/test MaxRSS `5G/231M`), ReleaseSafe `662.458 s` (`11G/175M`); direct ReleaseSafe binary replay also passed 270/270. The adapted immutable cc08 suite passed **9/9 Debug + 9/9 ReleaseSafe**, including its independent **185-DAG / 345-solve + 40-EGraph** oracle and **140,000+** bit/bound checks; original audit inputs remain untouched. In-tree v2 coverage adds the **150-DAG symmetry comparison**, all concrete repair cases and bounded-widening soundness tests.

The fresh static ReleaseSafe CLI passed **20/20 DSL + 4/4 JSON**; G31 passed **22 negative gates + one positive sentinel**, **2/2 Debug + 2/2 ReleaseSafe immutable consumer tests** and ReleaseFast execution. Default G35 benchmark quality passed **10/10 one-trial controls** with unchanged frontiers/states, not new timing claims. Formatting/whitespace and standing invariants passed; there is no workspace `.zig-cache`. V1 remains read-only and byte-identical. V2 results are retained in `/nav_env/Temp/egraph-g36-v2-qualification/REPORT.md`; targeted logs/caches are under `/nav_env/Temp/egraph-g36-v2-work/`. The read-only seal contains `repo/`, `SOURCE_MANIFEST.sha256` and `G36_CHANGED_FILES.sha256`.

Transfer modeling assumes deterministic supplied tables, shared acyclic out-of-place DAGs, independent non-preemptive lanes/barriers and finite representable costs/timestamps. It does not model destructive aliasing, preemption, shared interconnect contention, GPU occupancy or measured event APIs. Active-transfer exact search can be more expensive because of event expansion, stronger memo histories, disabled active-spec symmetry and skipped old warm starts. Known-bits analysis is fixed-width, allocation-free and conservative, not arbitrary symbolic/numerical equivalence proof.
