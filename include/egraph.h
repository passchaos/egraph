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

/* Deterministic SHA-256 `EGRPH01`/`EGRPH02` Binary Snapshot Persistence & Verification */
int egraph_save_snapshot(
    const EGraphHandle *handle,
    uint8_t **out_bytes,
    size_t *out_len);
void egraph_bytes_free(uint8_t *ptr, size_t len);
EGraphHandle *egraph_load_snapshot(const uint8_t *bytes, size_t len);
int egraph_verify_snapshot(const uint8_t *bytes, size_t len);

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
