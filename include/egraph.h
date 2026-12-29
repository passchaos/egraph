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
