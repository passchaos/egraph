/*
 * egraph.h — Zero-Dependency C99 ABI for the Zig `egraph` library (`libegraph`).
 *
 * Exposes opaque-handle E-Graph construction, congruence closure, optimal /
 * multi-budget / Treewidth DP DAG extraction, SHA-256 `EGRPH01`/`EGRPH02`
 * binary snapshot persistence & verification, and S-expression DSL evaluation
 * with zero runtime dependencies.
 */
#ifndef EGRAPH_H
#define EGRAPH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EGraphHandle EGraphHandle;
typedef uint32_t EGraphId;

#define EGRAPH_INVALID_ID ((EGraphId)0xFFFFFFFFu)

#define EGRAPH_OK 0
#define EGRAPH_ERR_INVALID_ARGS (-1)
#define EGRAPH_ERR_INTERNAL (-2)
#define EGRAPH_ERR_INFEASIBLE_BUDGET (-3)
#define EGRAPH_ERR_TREEWIDTH_EXCEEDED (-4)
#define EGRAPH_ERR_INVALID_SNAPSHOT (-5)
#define EGRAPH_ERR_OUT_OF_MEMORY (-6)
#define EGRAPH_ERR_SEARCH_LIMIT (-7)
#define EGRAPH_ERR_INVALID_PROOF (-8)

typedef struct EGraphNode {
    uint16_t op;
    uint8_t arity;
    uint8_t _pad;
    int64_t payload;
    EGraphId children[4];
} EGraphNode;

typedef struct EGraphExtractResult {
    EGraphNode *nodes;
    size_t num_nodes;
    EGraphId *roots;
    size_t num_roots;
    double total_cost;
    int is_exact;
} EGraphExtractResult;

typedef struct EGraphMultiBudgetResult {
    EGraphNode *nodes;
    size_t num_nodes;
    EGraphId *roots;
    size_t num_roots;
    double total_cost;
    double resources_used[4];
    double peak_node_resources[4];
    double optimality_gap_pct;
    uint8_t num_dims;
    int is_exact;
} EGraphMultiBudgetResult;

typedef struct EGraphTreewidthResult {
    EGraphNode *nodes;
    size_t num_nodes;
    EGraphId *roots;
    size_t num_roots;
    double total_cost;
    size_t treewidth;
    size_t bags_processed;
    size_t max_bag_states;
    size_t shared_classes;
    int is_exact;
} EGraphTreewidthResult;

/* G14 native guided saturation. Patterns are topological (root is last),
 * children refer to earlier pattern nodes, and variables are numbered 0..63.
 * Descriptor limits: 4096 nodes, depth 512, 65536 expanded tree nodes.
 * RHS variables must be bound in the reachable LHS. Guided fixpoints are
 * heuristic, not completeness proofs; inspect search_limited. */
#define EGRAPH_PATTERN_VARIABLE 0
#define EGRAPH_PATTERN_ENODE 1
#define EGRAPH_GUIDED_SATURATED 0
#define EGRAPH_GUIDED_ITERATION_LIMIT 1
#define EGRAPH_GUIDED_NODE_LIMIT 2
typedef struct EGraphPatternNode {
    uint8_t kind;
    uint8_t arity;
    uint16_t variable;
    uint16_t op;
    uint16_t _pad;
    int64_t payload;
    uint32_t children[4];
} EGraphPatternNode;
typedef struct EGraphRewrite {
    const EGraphPatternNode *lhs;
    size_t num_lhs;
    const EGraphPatternNode *rhs;
    size_t num_rhs;
    const char *name;
    size_t name_len;
    int priority; /* must fit int16_t */
    size_t max_matches_per_iter; /* 0 uses config default; both 0 means unlimited */
} EGraphRewrite;
typedef struct EGraphGuidedConfig {
    size_t iter_limit;
    size_t node_limit;
    size_t beam_width; /* 0 = all classes */
    size_t keep_top_k_per_class;
    double prune_cost_factor;
    size_t default_max_matches_per_iter;
    double max_cost_ratio;
} EGraphGuidedConfig;
typedef struct EGraphGuidedReport {
    uint32_t stop_reason;
    int search_limited;
    size_t iterations;
    size_t total_matches;
    size_t total_merges;
    size_t nodes_pruned;
    size_t compacted_bytes;
    size_t peak_nodes;
    size_t final_nodes;
    size_t final_classes;
} EGraphGuidedReport;
void egraph_guided_config_default(EGraphGuidedConfig *out_config);
int egraph_guided_saturate(EGraphHandle *handle,
    const EGraphRewrite *rules, size_t num_rules,
    const double *op_costs, size_t num_op_costs,
    const EGraphId *roots, size_t num_roots,
    const EGraphGuidedConfig *config, EGraphGuidedReport *out_report);

/* Slot-mapped opaque graphs. Named slots must be < 0x80000000; binder names
 * are unique. Input applied IDs borrow their slot arrays. Native add/find
 * results own their slot arrays: free them with the producing handle BEFORE
 * freeing that handle. Out records must not alias input records. */
typedef struct EGraphSlottedHandle EGraphSlottedHandle;
typedef struct EGraphSlotPair { uint32_t key; uint32_t value; } EGraphSlotPair;
typedef struct EGraphSlottedApplied {
    EGraphId id;
    const EGraphSlotPair *slots;
    size_t num_slots;
} EGraphSlottedApplied;
EGraphSlottedHandle *egraph_slotted_new(void);
void egraph_slotted_free(EGraphSlottedHandle *handle);
void egraph_slotted_applied_free(EGraphSlottedHandle *handle, EGraphSlottedApplied *applied);
int egraph_slotted_add(EGraphSlottedHandle *handle, uint32_t op, int64_t payload,
    const uint32_t *binders, size_t num_binders,
    const uint32_t *slots, size_t num_slots,
    const EGraphSlottedApplied *children, size_t num_children,
    EGraphSlottedApplied *out_applied);
int egraph_slotted_find(const EGraphSlottedHandle *handle,
    const EGraphSlottedApplied *input, EGraphSlottedApplied *out_applied);
int egraph_slotted_union(EGraphSlottedHandle *handle,
    const EGraphSlottedApplied *a, const EGraphSlottedApplied *b, int *out_changed);
int egraph_slotted_equiv(const EGraphSlottedHandle *handle,
    const EGraphSlottedApplied *a, const EGraphSlottedApplied *b, int *out_equivalent);
int egraph_slotted_rebuild(EGraphSlottedHandle *handle, size_t *out_merges);
size_t egraph_slotted_node_count(const EGraphSlottedHandle *handle);
/* EGRPH02 snapshots preserve IDs, UF slot maps, and symmetry groups. Bytes
 * returned by the default C handle are released with egraph_bytes_free. */
int egraph_slotted_save_snapshot(const EGraphSlottedHandle *handle,
    uint8_t **out_bytes, size_t *out_len);
int egraph_slotted_load_snapshot(const uint8_t *bytes, size_t len,
    EGraphSlottedHandle **out_handle);

/* Lifecycle */
EGraphHandle *egraph_new(void);
void egraph_free(EGraphHandle *handle);

/* Core E-Graph operations */
EGraphId egraph_add_node(
    EGraphHandle *handle,
    uint16_t op,
    int64_t payload,
    const EGraphId *children,
    uint8_t arity);
int egraph_union(EGraphHandle *handle, EGraphId a, EGraphId b);
EGraphId egraph_find(const EGraphHandle *handle, EGraphId id);
size_t egraph_rebuild(EGraphHandle *handle);
size_t egraph_node_count(const EGraphHandle *handle);
size_t egraph_class_count(const EGraphHandle *handle);

/* Exact Multi-Root Optimal DAG Extraction (BnB / Auto Treewidth+BnB / Multi-Budget / Treewidth DP) */
int egraph_extract_dag(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_op_costs,
    EGraphExtractResult *out_result);
int egraph_extract_optimal(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_op_costs,
    uint8_t max_treewidth,
    EGraphExtractResult *out_result);
void egraph_extract_result_free(EGraphExtractResult *result);

/* K-Dimensional (K=1..4) Resource-Constrained Optimal DAG Extraction */
int egraph_extract_multi_budget(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_op_costs,
    const double *op_resources, /* row-major [num_op_costs * num_dims] */
    uint8_t num_dims,           /* 1..4 */
    const double *max_total,    /* length num_dims */
    const double *max_node,     /* optional (NULL = unbounded), length num_dims */
    EGraphMultiBudgetResult *out_result);
void egraph_multi_budget_result_free(EGraphMultiBudgetResult *result);

/* Polynomial-Time Min-Fill Treewidth DP Exact Multi-Root DAG Extraction */
int egraph_extract_treewidth(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_op_costs,
    uint8_t max_treewidth,
    EGraphTreewidthResult *out_result);
void egraph_treewidth_result_free(EGraphTreewidthResult *result);

/* G15 Peak-Live-Memory + In-Place Aliasing + Multi-Stream Concurrent Extraction.
 * op_alias_inputs is optional (NULL = no in-place aliasing); when non-NULL,
 * each entry is -1 (out-of-place) or 0..3 (destructively overwritten child index).
 * EGRAPH_ERR_SEARCH_LIMIT indicates a state/branch cap hit without a witness and
 * never implies budget infeasibility. */
typedef struct EGraphPeakMemoryConfig {
    uint64_t memory_budget;
    size_t num_streams;         /* 1..8 (default 1) */
    size_t max_vertices;
    size_t max_states;          /* 0 = unlimited */
    size_t max_choice_branches; /* 0 = unlimited */
    int allow_in_place;         /* 0 or 1 (default 1) */
    size_t num_threads;         /* 0/1 = single-threaded; >1 = ParallelPool workers */
} EGraphPeakMemoryConfig;

typedef struct EGraphPeakMemoryResult {
    EGraphNode *nodes;
    size_t num_nodes;
    EGraphId *roots;
    size_t num_roots;
    EGraphId *schedule;    /* length num_nodes, topological DAG node IDs */
    double *starts;        /* length num_nodes, start timestamp per DAG node */
    double *finishes;      /* length num_nodes, finish timestamp per DAG node */
    uint8_t *streams;      /* length num_nodes, assigned stream 0..(num_streams-1) */
    int32_t *alias_inputs; /* length num_nodes, -1 or aliased child index 0..3 */
    double total_cost;
    double makespan;
    uint64_t peak_bytes;
    size_t treewidth;
    size_t search_states;
    int is_exact;
} EGraphPeakMemoryResult;

void egraph_peak_memory_config_default(EGraphPeakMemoryConfig *out_config);
int egraph_extract_peak_memory(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    const uint64_t *op_output_bytes,
    const uint64_t *op_scratch_bytes, /* optional (NULL = 0 scratch) */
    const int32_t *op_alias_inputs,   /* optional (NULL = no aliasing; -1 or 0..3) */
    size_t num_ops,
    const EGraphPeakMemoryConfig *config,
    EGraphPeakMemoryResult *out_result);
void egraph_peak_memory_result_free(EGraphPeakMemoryResult *result);

/* G21: Exact Multi-Objective (latency, peak_memory) Pareto Frontier Extractor */
typedef struct EGraphParetoConfig {
    uint64_t max_memory_budget;       /* default UINT64_MAX (unlimited) */
    uint64_t min_memory_budget;       /* default 0 */
    size_t max_points;                /* 0 = unlimited (default 64) */
    size_t max_vertices;              /* default 4096 */
    size_t max_states_per_solve;      /* 0 = unlimited (default 100000) */
    size_t max_choice_branches;       /* 0 = unlimited (default 100000) */
    int allow_in_place;               /* 0 or 1 (default 1) */
} EGraphParetoConfig;

typedef struct EGraphParetoPoint {
    EGraphNode *nodes;
    size_t num_nodes;
    EGraphId *roots;
    size_t num_roots;
    EGraphId *schedule;               /* length num_nodes */
    int32_t *alias_inputs;            /* length num_nodes, -1 or child index 0..3 */
    double latency;
    uint64_t peak_bytes;
    size_t search_states;
    int is_exact;
} EGraphParetoPoint;

typedef struct EGraphParetoResult {
    EGraphParetoPoint *points;        /* strictly sorted: latency asc, peak_bytes desc */
    size_t num_points;
    size_t solves;
    size_t total_search_states;
    size_t treewidth;
    int is_complete;
} EGraphParetoResult;

void egraph_pareto_config_default(EGraphParetoConfig *out_config);
int egraph_extract_pareto(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    const uint64_t *op_output_bytes,
    const uint64_t *op_scratch_bytes, /* optional (NULL = 0 scratch) */
    const int32_t *op_alias_inputs,   /* optional (NULL = no aliasing; -1 or 0..3) */
    size_t num_ops,
    const EGraphParetoConfig *config,
    EGraphParetoResult *out_result);
void egraph_pareto_result_free(EGraphParetoResult *result);

/* Deterministic SHA-256 `EGRPH01`/`EGRPH02` Binary Snapshot Persistence & Verification */
int egraph_save_snapshot(
    const EGraphHandle *handle,
    uint8_t **out_bytes,
    size_t *out_len);
void egraph_bytes_free(uint8_t *ptr, size_t len);
EGraphHandle *egraph_load_snapshot(const uint8_t *bytes, size_t len);
int egraph_verify_snapshot(const uint8_t *bytes, size_t len);

/* Generalized Associative-Commutative (AC) E-Graph + Exact Fused/Binary Extraction (G17) */
typedef struct EGraphAcHandle EGraphAcHandle;

typedef struct EGraphAcNode {
    uint16_t op;
    uint8_t is_fused_ac;
    uint8_t _pad;
    uint32_t child_start;
    uint32_t child_len;
    uint32_t _pad2;
    int64_t payload;
} EGraphAcNode;

typedef struct EGraphAcExtractResult {
    EGraphAcNode *nodes;
    size_t num_nodes;
    EGraphId *child_pool;
    size_t num_child_pool;
    EGraphId *roots;
    size_t num_roots;
    double total_cost;
    uint32_t max_depth;
    uint32_t _pad;
    size_t fused_ac_nodes;
    size_t binary_ac_nodes;
    int is_exact;
} EGraphAcExtractResult;

EGraphAcHandle *egraph_ac_new(void);
void egraph_ac_free(EGraphAcHandle *handle);
int egraph_ac_register_op(
    EGraphAcHandle *handle,
    uint16_t op,
    EGraphId identity_id, /* EGRAPH_INVALID_ID if none */
    EGraphId absorber_id, /* EGRAPH_INVALID_ID if none */
    int idempotent);
EGraphId egraph_ac_add(
    EGraphAcHandle *handle,
    uint16_t op,
    int64_t payload,
    const EGraphId *children,
    size_t num_children);
EGraphId egraph_ac_add_ac(
    EGraphAcHandle *handle,
    uint16_t op,
    const EGraphId *args,
    size_t num_args);
int egraph_ac_union(EGraphAcHandle *handle, EGraphId a, EGraphId b);
EGraphId egraph_ac_find(const EGraphAcHandle *handle, EGraphId id);
int egraph_ac_rebuild(EGraphAcHandle *handle);
size_t egraph_ac_node_count(const EGraphAcHandle *handle);
size_t egraph_ac_class_count(const EGraphAcHandle *handle);
int egraph_ac_extract_optimal(
    const EGraphAcHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    const double *fused_op_costs, /* optional (NULL = balanced binary only) */
    uint32_t max_fused_arity,
    size_t num_ops,
    EGraphAcExtractResult *out_result);
void egraph_ac_extract_result_free(EGraphAcExtractResult *result);
int egraph_ac_checkpoint(EGraphAcHandle *handle, size_t *out_depth);
int egraph_ac_commit_checkpoint(EGraphAcHandle *handle, size_t depth);
int egraph_ac_rollback(EGraphAcHandle *handle, size_t depth);

/* Zero-Trust EGPRF01/EGPRF02 Proof Certificate Verification (G18) */
typedef struct EGraphProofVerifyReport {
    uint32_t version;
    uint32_t lhs_term;
    uint32_t rhs_term;
    uint32_t _pad;
    size_t terms_checked;
    size_t steps_checked;
    size_t cong_steps;
    size_t rule_steps;
    size_t ac_steps;
    size_t alpha_steps;
} EGraphProofVerifyReport;

int egraph_verify_proof_cert(
    const uint8_t *bytes,
    size_t len,
    EGraphProofVerifyReport *out_report);

/* Relational Database, Adaptive FreeJoin & Semilattice C99 ABI (G19) */
typedef struct EGraphRelDb EGraphRelDb;

#define EGRAPH_REL_MERGE_OVERWRITE 0u
#define EGRAPH_REL_MERGE_KEEP_OLD 1u
#define EGRAPH_REL_MERGE_MIN 2u
#define EGRAPH_REL_MERGE_MAX 3u
#define EGRAPH_REL_MERGE_SUM_SAT 4u
#define EGRAPH_REL_MERGE_BIT_OR 5u
#define EGRAPH_REL_MERGE_BIT_AND 6u
#define EGRAPH_REL_MERGE_UNION_VAL 7u
#define EGRAPH_REL_MERGE_INTERVAL_MEET 8u
#define EGRAPH_REL_MERGE_INTERVAL_JOIN 9u
#define EGRAPH_REL_MERGE_CUSTOM 10u

#define EGRAPH_REL_FILTER_EQ 0u
#define EGRAPH_REL_FILTER_NEQ 1u
#define EGRAPH_REL_FILTER_LT 2u
#define EGRAPH_REL_FILTER_LE 3u

#define EGRAPH_REL_ATERM_VAR 0u
#define EGRAPH_REL_ATERM_CONST 1u
#define EGRAPH_REL_ATERM_ADD_VARS 2u
#define EGRAPH_REL_ATERM_ADD_VAR_CONST 3u
#define EGRAPH_REL_ATERM_MIN_VARS 4u
#define EGRAPH_REL_ATERM_MAX_VARS 5u
#define EGRAPH_REL_ATERM_BIT_OR_VARS 6u
#define EGRAPH_REL_ATERM_BIT_AND_VARS 7u
#define EGRAPH_REL_ATERM_INTERVAL_JOIN_VARS 8u
#define EGRAPH_REL_ATERM_INTERVAL_MEET_VARS 9u
#define EGRAPH_REL_ATERM_INTERVAL_ADD_VARS 10u

typedef uint32_t (*EGraphRelMergeFn)(void *user_ctx, uint32_t old_val, uint32_t new_val);
typedef void (*EGraphRelRowCallback)(void *user_ctx, const uint32_t *bindings, size_t num_vars);

typedef struct EGraphRelTerm {
    uint8_t is_const;
    uint8_t var_idx;
    uint16_t _pad;
    uint32_t const_val;
} EGraphRelTerm;

typedef struct EGraphRelAtom {
    uint32_t table_id;
    uint32_t num_terms;
    const EGraphRelTerm *terms;
} EGraphRelAtom;

typedef struct EGraphRelFilter {
    uint8_t op;
    uint8_t lhs_var;
    uint8_t rhs_var;
    uint8_t _pad;
} EGraphRelFilter;

typedef struct EGraphRelActionTerm {
    uint8_t kind;
    uint8_t v0;
    uint8_t v1;
    uint8_t _pad;
    uint32_t const_val;
} EGraphRelActionTerm;

typedef struct EGraphRelRule {
    uint32_t num_atoms;
    const EGraphRelAtom *atoms;
    uint32_t num_filters;
    const EGraphRelFilter *filters;
    uint32_t num_not_in;
    const EGraphRelAtom *not_in;
    uint32_t target_table;
    uint32_t num_args;
    const EGraphRelActionTerm *args;
} EGraphRelRule;

static inline uint32_t egraph_pack_interval(int16_t lo, int16_t hi) {
    return (((uint32_t)(uint16_t)lo) << 16) | (uint32_t)(uint16_t)hi;
}
static inline int16_t egraph_unpack_interval_lo(uint32_t v) {
    return (int16_t)(uint16_t)(v >> 16);
}
static inline int16_t egraph_unpack_interval_hi(uint32_t v) {
    return (int16_t)(uint16_t)(v & 0xFFFFu);
}

EGraphRelDb *egraph_rel_new(void);
void egraph_rel_free(EGraphRelDb *db);
int egraph_rel_add_table(
    EGraphRelDb *db,
    const char *name,
    uint8_t arity,
    uint8_t n_keys,
    uint16_t eq_sort_mask,
    uint8_t merge_policy,
    EGraphRelMergeFn custom_merge,
    void *custom_ctx,
    uint32_t *out_table_id);
int egraph_rel_insert(
    EGraphRelDb *db,
    uint32_t table_id,
    const uint32_t *row,
    size_t arity,
    int *out_changed);
int egraph_rel_lookup(
    const EGraphRelDb *db,
    uint32_t table_id,
    const uint32_t *keys,
    size_t n_keys,
    uint32_t *out_row,
    size_t arity,
    int *out_found);
int egraph_rel_delete_key(
    EGraphRelDb *db,
    uint32_t table_id,
    const uint32_t *keys,
    size_t n_keys,
    int *out_deleted);
int egraph_rel_subsume_key(
    EGraphRelDb *db,
    uint32_t table_id,
    const uint32_t *keys,
    size_t n_keys,
    int *out_subsumed);
size_t egraph_rel_row_count(const EGraphRelDb *db, uint32_t table_id);
uint32_t egraph_rel_make_id(EGraphRelDb *db);
int egraph_rel_union(EGraphRelDb *db, uint32_t a, uint32_t b, int *out_merged);
uint32_t egraph_rel_find(const EGraphRelDb *db, uint32_t id);
int egraph_rel_rebuild(EGraphRelDb *db, int *out_changed);
int egraph_rel_query_free_join(
    EGraphRelDb *db,
    const EGraphRelAtom *atoms,
    size_t num_atoms,
    const EGraphRelFilter *filters,
    size_t num_filters,
    const EGraphRelAtom *not_in,
    size_t num_not_in,
    EGraphRelRowCallback callback,
    void *user_ctx,
    size_t *out_match_count);
int egraph_rel_run_rules(
    EGraphRelDb *db,
    const EGraphRelRule *rules,
    size_t num_rules,
    size_t max_iters,
    int *out_saturated,
    size_t *out_iters);

/* G20: Zero-Copy Streaming EGRPH03 Database Snapshots & Relational Term-Table Exact Extractor */
int egraph_rel_save_snapshot(
    const EGraphRelDb *db,
    uint8_t **out_bytes,
    size_t *out_len);
int egraph_rel_load_snapshot(
    const uint8_t *bytes,
    size_t len,
    EGraphRelDb **out_db);

typedef struct EGraphRelTermSpec {
    uint32_t table_id;
    uint8_t output_col;     /* 255 => default (arity - 1) */
    uint8_t cost_col;       /* 255 => none */
    uint16_t child_col_mask; /* 0 => derive from eq_sort_mask */
    double base_cost;
} EGraphRelTermSpec;

typedef struct EGraphRelExtractReport {
    double total_cost;
    double dag_cost;
    size_t num_nodes;
    int is_exact;
} EGraphRelExtractReport;

int egraph_rel_extract_dag(
    const EGraphRelDb *db,
    const EGraphRelTermSpec *specs,
    size_t num_specs,
    const uint32_t *roots,
    size_t num_roots,
    int optimal_dag, /* 0 => bottom-up tree extractor, 1 => exact shared-DAG Treewidth/BnB */
    uint32_t lattice_cost_table, /* EGRAPH_INVALID_ID => none */
    EGraphRelExtractReport *out_report);

/* G21: Relational O(delta) Checkpoint/Rollback & Rule-Indexed EGPRF02 Proof Export */
int egraph_rel_checkpoint(EGraphRelDb *db, size_t *out_depth);
int egraph_rel_commit_checkpoint(EGraphRelDb *db, size_t depth);
int egraph_rel_rollback(EGraphRelDb *db, size_t depth);
int egraph_rel_enable_proofs(EGraphRelDb *db);
int egraph_rel_register_proof_table(
    EGraphRelDb *db,
    uint32_t table_id,
    uint16_t op,
    uint8_t output_col,       /* 255 => default (arity - 1) */
    uint8_t payload_col,      /* 255 => none */
    uint16_t child_col_mask); /* 0 => derive from eq_sort_mask */
int egraph_rel_union_rule(
    EGraphRelDb *db,
    uint32_t a,
    uint32_t b,
    const char *rule_name,
    int *out_merged);
int egraph_rel_export_proof(
    const EGraphRelDb *db,
    uint32_t lhs,
    uint32_t rhs,
    uint8_t **out_bytes,
    size_t *out_len);

/* G22: Exact Hardware-Aware Multi-Stream & Register-Pressure Schedule Extractor */
typedef struct {
    size_t num_streams;       /* 1..8 concurrent non-preemptive streams */
    uint64_t memory_budget;   /* UINT64_MAX => unbounded */
    uint32_t register_budget; /* UINT32_MAX => unbounded */
    uint32_t max_live_values; /* UINT32_MAX => unbounded */
    int allow_in_place;       /* 1 => honor op_alias_inputs hints */
    size_t max_states;
    size_t max_choice_branches;
    size_t max_vertices;
} EGraphHwScheduleConfig;

typedef struct {
    EGraphNode *nodes;
    size_t num_nodes;
    EGraphId *roots;
    size_t num_roots;
    EGraphId *schedule;
    double *starts;
    double *finishes;
    uint8_t *streams;
    int32_t *alias_inputs; /* -1 => out-of-place, >=0 => child arg index */
    double makespan;
    double cost;
    uint64_t peak_bytes;
    uint32_t peak_regs;
    uint32_t peak_live_values;
    size_t treewidth;
    size_t search_states;
    size_t choice_branches;
    int is_exact;
} EGraphHwScheduleResult;

void egraph_hw_schedule_config_default(EGraphHwScheduleConfig *out_config);

int egraph_extract_hw_schedule(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    const uint64_t *op_output_bytes,
    const uint64_t *op_scratch_bytes, /* NULL => all zero */
    const uint32_t *op_output_regs,   /* NULL => all zero */
    const uint32_t *op_scratch_regs,  /* NULL => all zero */
    const uint8_t *op_stream_masks,   /* NULL => all streams permitted */
    const int32_t *op_alias_inputs,   /* NULL => no in-place hints */
    size_t num_ops,
    const EGraphHwScheduleConfig *config, /* NULL => default */
    EGraphHwScheduleResult *out_result);

void egraph_hw_schedule_result_free(EGraphHwScheduleResult *result);

/* G22: Adaptive Shared-Index Multi-Query Free-Join Batch Runner */
int egraph_rel_run_batch_adaptive(
    EGraphRelDb *db,
    const EGraphRelRule *rules,
    size_t num_rules,
    size_t max_iters,
    int *out_saturated,
    size_t *out_iters,
    size_t *out_total_matches,
    size_t *out_cache_hits);

/* G22: Cross-Boundary Bidirectional EGraph <-> Database Sync */
int egraph_hybrid_sync_to_db(
    EGraphHandle *egraph,
    EGraphRelDb *db,
    uint32_t *out_node_table_id, /* receives (op, payload_lo, arity, c0, c1, class_id) table id */
    size_t *out_nodes_projected);

int egraph_hybrid_sync_from_db(
    EGraphHandle *egraph,
    EGraphRelDb *db,
    uint32_t equiv_table_id, /* 2-col table of (class_a, class_b) pairs to merge into EGraph */
    size_t *out_unions_imported);

/* G23: Guard-Certified EGPRF02 Verification, EGRPH04 Delta-Snapshots, & Incremental Re-Extraction */
int egraph_verify_guard_proof_cert(
    const uint8_t *bytes,
    size_t len,
    size_t *out_steps_checked,
    size_t *out_guard_steps_checked);

int egraph_rel_save_delta_snapshot(
    const EGraphRelDb *db,
    const uint8_t *base_egrph03_bytes,
    size_t base_len,
    int omit_subsumed_rows,
    uint8_t **out_delta_bytes,
    size_t *out_delta_len);

int egraph_rel_apply_delta_snapshot(
    EGraphRelDb *db,
    const uint8_t *base_egrph03_bytes,
    size_t base_len,
    const uint8_t *delta_bytes,
    size_t delta_len,
    size_t *out_rows_added,
    size_t *out_mutations_applied);

typedef struct EGraphIncrCache EGraphIncrCache;

EGraphIncrCache *egraph_incr_create(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_ops,
    double *out_total_cost,
    size_t *out_num_segments);

void egraph_incr_destroy(EGraphIncrCache *cache);

int egraph_incr_update_op_costs(
    EGraphIncrCache *cache,
    const EGraphHandle *handle,
    const double *op_costs,
    size_t num_ops,
    const uint32_t *dirty_ops,
    size_t num_dirty_ops,
    double *out_total_cost,
    size_t *out_dirty_segments,
    size_t *out_clean_segments_reused);

/* G24: Zero-Copy Read-Only EGRPH01/03 Query Index & Exact Global ILP Branch-and-Cut Extractor */
typedef struct EGraphRoView EGraphRoView;

int egraph_ro_open(
    const uint8_t *bytes,
    size_t len,
    int verify_sha256,
    EGraphRoView **out_view);

uint32_t egraph_ro_node_count(const EGraphRoView *view);
uint32_t egraph_ro_class_count(const EGraphRoView *view);
size_t egraph_ro_table_count(const EGraphRoView *view);
uint32_t egraph_ro_total_rows(const EGraphRoView *view);

int egraph_ro_lookup_class(
    const EGraphRoView *view,
    uint32_t id,
    uint32_t *out_canonical_class);

int egraph_ro_lookup_node(
    const EGraphRoView *view,
    uint32_t id,
    EGraphNode *out_node);

int egraph_ro_find_table(
    const EGraphRoView *view,
    const char *name,
    size_t *out_table_idx,
    uint32_t *out_live_rows);

int egraph_ro_read_cell(
    const EGraphRoView *view,
    size_t table_idx,
    size_t col,
    uint32_t row,
    uint32_t *out_val);

void egraph_ro_close(EGraphRoView *view);

typedef struct {
    double cost;
    double lp_root_bound;
    size_t num_nodes;
    size_t bb_nodes_explored;
    size_t cycle_cuts_added;
    size_t gomory_cuts_added;
    int is_exact;
} EGraphBranchCutReport;

int egraph_extract_branch_cut(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_ops,
    size_t max_bb_nodes,
    EGraphBranchCutReport *out_report);

/* G25: Unified Exact Auto-Portfolio, Dominator-Scoped E-Graph, Zero-Copy RO Equi-Join, & Parallel EGRPH03 Writer */
#define EGRAPH_SOLVER_TREEWIDTH 0
#define EGRAPH_SOLVER_BRANCH_CUT 1
#define EGRAPH_SOLVER_BNB 2
#define EGRAPH_SOLVER_INCREMENTAL 3
#define EGRAPH_SOLVER_HW_SCHEDULE 4
#define EGRAPH_SOLVER_HYBRID 5

typedef struct {
    double cost;
    size_t num_nodes;
    size_t treewidth_bound;
    size_t articulation_cuts;
    uint64_t profile_ns;
    uint64_t solve_ns;
    uint8_t chosen_solver;
    uint8_t has_cycles;
    uint8_t is_exact;
    uint8_t _pad;
} EGraphAutoExtractReport;

int egraph_extract_exact_auto(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_ops,
    int force_solver, /* -1 => auto-select, else EGRAPH_SOLVER_* */
    EGraphAutoExtractReport *out_report);

int egraph_scope_push(EGraphHandle *handle, size_t *out_depth);
int egraph_scope_assume_eq(EGraphHandle *handle, EGraphId a, EGraphId b, int *out_merged);
int egraph_scope_pop(EGraphHandle *handle);
size_t egraph_scope_depth(const EGraphHandle *handle);

int egraph_ro_scan_eq_count(
    const EGraphRoView *view,
    size_t table_idx,
    size_t col,
    uint32_t needle,
    uint64_t *out_hits);

int egraph_ro_join2_count(
    const EGraphRoView *view,
    size_t left_table_idx,
    size_t left_col,
    size_t right_table_idx,
    size_t right_col,
    uint64_t *out_hits);

int egraph_ro_join3_count(
    const EGraphRoView *view,
    size_t t0_idx,
    size_t c0,
    size_t t1_idx,
    size_t c1_left,
    size_t c1_right,
    size_t t2_idx,
    size_t c2,
    uint64_t *out_hits);

int egraph_rel_save_snapshot_parallel(
    const EGraphRelDb *db,
    size_t num_threads,
    uint8_t **out_bytes,
    size_t *out_len);

/* G26 (v2.0.0): Hybrid Treewidth+ILP Extractor, Scoped Relational DB, & Parallel Merkle-SHA-256 EGRPH03 */
typedef struct {
    double cost;
    size_t num_nodes;
    size_t total_classes;
    size_t active_separators;
    size_t num_regions;
    size_t corridor_regions_tw;
    size_t pocket_regions_bc;
    size_t fallback_regions_bnb;
    uint64_t decompose_ns;
    uint64_t solve_ns;
    uint8_t is_exact;
    uint8_t _pad[7];
} EGraphHybridExtractReport;

int egraph_extract_hybrid(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_ops,
    size_t num_threads,
    EGraphHybridExtractReport *out_report);

int egraph_rel_scope_push(EGraphRelDb *db, size_t *out_depth);
int egraph_rel_scope_pop(EGraphRelDb *db);
size_t egraph_rel_scope_depth(const EGraphRelDb *db);

int egraph_rel_save_snapshot_merkle_parallel(
    const EGraphRelDb *db,
    size_t num_threads,
    uint8_t **out_bytes,
    size_t *out_len);

int egraph_rel_verify_snapshot_parallel(
    const uint8_t *bytes,
    size_t len,
    size_t num_threads,
    int *out_is_merkle,
    uint32_t *out_total_rows);

/* G27 (v2.1.0): 2-Vertex Cut (k<=2) Hybrid Extractor & Zero-Alloc SIMD RO Range / Semi-Join / Group-By */
typedef struct {
    double cost;
    size_t num_nodes;
    size_t total_classes;
    size_t active_separators;
    size_t two_vertex_cuts;
    size_t two_cut_dp_states;
    size_t num_regions;
    size_t corridor_regions_tw;
    size_t pocket_regions_bc;
    size_t fallback_regions_bnb;
    uint64_t decompose_ns;
    uint64_t solve_ns;
    uint8_t is_exact;
    uint8_t _pad[7];
} EGraphHybridK2Report;

int egraph_extract_hybrid_k2(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_ops,
    size_t num_threads,
    EGraphHybridK2Report *out_report);

int egraph_ro_scan_range_count(
    const EGraphRoView *view,
    size_t table_idx,
    size_t col,
    uint32_t lo,
    uint32_t hi,
    uint64_t *out_hits);

int egraph_ro_semi_join_count(
    const EGraphRoView *view,
    size_t left_table_idx,
    size_t left_col,
    size_t right_table_idx,
    size_t right_col,
    uint64_t *out_hits);

int egraph_ro_anti_join_count(
    const EGraphRoView *view,
    size_t left_table_idx,
    size_t left_col,
    size_t right_table_idx,
    size_t right_col,
    uint64_t *out_hits);

typedef struct {
    uint64_t num_groups;
    uint64_t total_rows;
    uint32_t global_min;
    uint32_t global_max;
    uint64_t total_sum;
} EGraphRoGroupBySummary;

int egraph_ro_group_by_sorted(
    const EGraphRoView *view,
    size_t table_idx,
    size_t key_col,
    size_t val_col,
    EGraphRoGroupBySummary *out_summary);

/* ============================================================================
 * G28 (v2.2.0): ScopedHybridEngine, IncrementalHybridExtractor & EGRPH05 ABI
 * ============================================================================ */

typedef struct EGraphScopedHybrid EGraphScopedHybrid;
typedef struct EGraphIncrHybrid EGraphIncrHybrid;

typedef struct {
    double cost;
    size_t total_classes;
    size_t active_separators;
    size_t two_vertex_cuts;
    size_t three_vertex_cuts;
    size_t num_regions;
    size_t dirty_tasks_solved;
    size_t clean_tasks_reused;
    size_t total_tasks;
    uint64_t solve_ns;
    uint8_t max_cut_width;
    uint8_t is_exact;
    uint8_t _pad[6];
} EGraphIncrHybridReport;

/* Unified CFG Dominator-Scoped Hybrid Engine (EGraph + Relational Database + EGPRF02) */
EGraphScopedHybrid *egraph_hybrid_scope_new(void);
void egraph_hybrid_scope_free(EGraphScopedHybrid *eng);

int egraph_hybrid_scope_add_node(
    EGraphScopedHybrid *eng,
    uint16_t op,
    int64_t payload,
    const EGraphId *children,
    size_t num_children,
    EGraphId *out_id);

int egraph_hybrid_scope_find(
    const EGraphScopedHybrid *eng,
    EGraphId id,
    EGraphId *out_canon);

int egraph_hybrid_scope_add_table(
    EGraphScopedHybrid *eng,
    const char *name,
    size_t name_len,
    uint8_t arity,
    uint8_t n_keys,
    uint16_t eq_sort_mask,
    uint8_t merge_policy,
    uint32_t *out_tid);

int egraph_hybrid_scope_insert_fact(
    EGraphScopedHybrid *eng,
    uint32_t tid,
    const uint32_t *row,
    size_t len);

int egraph_hybrid_scope_table_live_rows(
    const EGraphScopedHybrid *eng,
    uint32_t tid,
    uint32_t *out_live);

int egraph_hybrid_scope_push(
    EGraphScopedHybrid *eng,
    uint32_t block_id,
    size_t *out_depth);

int egraph_hybrid_scope_pop(EGraphScopedHybrid *eng);

int egraph_hybrid_scope_assume(
    EGraphScopedHybrid *eng,
    EGraphId lhs,
    EGraphId rhs,
    const char *reason,
    size_t reason_len);

int egraph_hybrid_scope_sync_bidirectional(EGraphScopedHybrid *eng);

int egraph_hybrid_scope_extract_auto(
    const EGraphScopedHybrid *eng,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_ops,
    EGraphAutoExtractReport *out_report);

int egraph_hybrid_scope_export_proof(
    EGraphScopedHybrid *eng,
    EGraphId lhs,
    EGraphId rhs,
    uint8_t **out_bytes,
    size_t *out_len);

/* Persistent Incremental k<=3 Hybrid Extractor */
EGraphIncrHybrid *egraph_incr_hybrid_new(void);
void egraph_incr_hybrid_free(EGraphIncrHybrid *ext);

int egraph_incr_hybrid_build(
    EGraphIncrHybrid *ext,
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_ops,
    size_t num_threads,
    EGraphIncrHybridReport *out_report);

int egraph_incr_hybrid_update_costs(
    EGraphIncrHybrid *ext,
    const EGraphHandle *handle,
    const double *op_costs,
    size_t num_ops,
    size_t num_threads,
    EGraphIncrHybridReport *out_report);

/* Compressed Columnar Bit-Packed / Dictionary / RLE EGRPH05 Persistence */
int egraph_rel_save_snapshot_v5(
    const EGraphRelDb *db,
    int merkle_sha256,
    size_t num_threads,
    uint8_t **out_bytes,
    size_t *out_len);

/* Returns column encoding tag (0=raw_u32, 1=bitpacked, 2=dict_bitpacked, 3=rle_sorted) */
int egraph_ro_col_encoding(
    const EGraphRoView *view,
    size_t table_idx,
    size_t col,
    uint8_t *out_encoding);

/* ============================================================================
 * G29 (v2.3.0): Multi-Root Pareto Hybrid k<=3, Parallel ReadOnlyView Queries,
 * & Zero-Copy EGRPH05 Multi-Delta Append Log (`ReadOnlyDeltaChain`)
 * ============================================================================ */

typedef struct EGraphDeltaChain EGraphDeltaChain;

typedef struct EGraphHybridParetoPoint {
    double cost;
    uint64_t resource;
    size_t num_nodes;
} EGraphHybridParetoPoint;

typedef struct EGraphGroupBySummary {
    uint64_t num_groups;
    uint64_t total_rows;
    uint32_t global_min;
    uint32_t global_max;
    uint64_t total_sum;
} EGraphGroupBySummary;

int egraph_extract_hybrid_pareto(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    const uint64_t *op_resources,
    size_t num_ops,
    uint64_t max_resource_budget,
    size_t num_threads,
    EGraphHybridParetoPoint *out_points,
    size_t max_points,
    size_t *out_num_points,
    int *out_is_exact);

int egraph_ro_scan_range_parallel(
    const EGraphRoView *view,
    size_t table_idx,
    size_t col,
    uint32_t lo,
    uint32_t hi,
    size_t num_threads,
    uint64_t *out_count);

int egraph_ro_semi_join_parallel(
    const EGraphRoView *view,
    size_t left_table,
    size_t left_col,
    size_t right_table,
    size_t right_col,
    size_t num_threads,
    uint64_t *out_count);

int egraph_ro_group_by_summary_parallel(
    const EGraphRoView *view,
    size_t table_idx,
    size_t key_col,
    size_t val_col,
    size_t num_threads,
    EGraphGroupBySummary *out_summary);

int egraph_rel_save_delta_chained(
    const EGraphRelDb *db,
    const uint8_t *base_bytes,
    size_t base_len,
    const uint8_t *const *prior_delta_ptrs,
    const size_t *prior_delta_lens,
    size_t num_prior_deltas,
    int omit_subsumed_rows,
    uint8_t **out_delta_bytes,
    size_t *out_delta_len);

EGraphDeltaChain *egraph_delta_chain_open(
    const uint8_t *base_bytes,
    size_t base_len,
    const uint8_t *const *delta_ptrs,
    const size_t *delta_lens,
    size_t num_deltas,
    int verify_sha256);

void egraph_delta_chain_free(EGraphDeltaChain *chain);

size_t egraph_delta_chain_len(const EGraphDeltaChain *chain);

uint32_t egraph_delta_chain_live_rows(const EGraphDeltaChain *chain, size_t table_idx);

int egraph_delta_chain_scan_range(
    const EGraphDeltaChain *chain,
    size_t table_idx,
    size_t col,
    uint32_t lo,
    uint32_t hi,
    size_t num_threads,
    uint64_t *out_count);

int egraph_delta_chain_group_by_key(
    const EGraphDeltaChain *chain,
    size_t table_idx,
    size_t key_col,
    size_t val_col,
    uint32_t key,
    int *out_found,
    uint64_t *out_count,
    uint32_t *out_min,
    uint32_t *out_max,
    uint64_t *out_sum);

int egraph_rel_compact_delta_chain_v5(
    const uint8_t *base_bytes,
    size_t base_len,
    const uint8_t *const *delta_ptrs,
    const size_t *delta_lens,
    size_t num_deltas,
    int merkle_sha256,
    size_t num_threads,
    uint8_t **out_bytes,
    size_t *out_len);

/* Standalone S-Expression DSL Evaluator (returns 0 on success, non-zero on error) */
int egraph_dsl_eval(
    const char *src,
    size_t src_len,
    char **out_buf,
    size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* EGRAPH_H */
