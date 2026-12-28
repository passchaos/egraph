/*
 * egraph.h — Zero-Dependency C99 ABI for the Zig `egraph` library (`libegraph`).
 *
 * Exposes opaque-handle E-Graph construction, congruence closure, optimal DAG
 * extraction, SHA-256 `EGRPH01` binary snapshot persistence, and S-expression
 * DSL evaluation with zero runtime dependencies.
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

/* Exact Multi-Root Optimal DAG Extraction (returns 0 on success, non-zero on error) */
int egraph_extract_dag(
    const EGraphHandle *handle,
    const EGraphId *roots,
    size_t num_roots,
    const double *op_costs,
    size_t num_op_costs,
    EGraphExtractResult *out_result);
void egraph_extract_result_free(EGraphExtractResult *result);

/* Deterministic SHA-256 `EGRPH01` Binary Snapshot Persistence */
int egraph_save_snapshot(
    const EGraphHandle *handle,
    uint8_t **out_bytes,
    size_t *out_len);
void egraph_bytes_free(uint8_t *ptr, size_t len);
EGraphHandle *egraph_load_snapshot(const uint8_t *bytes, size_t len);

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
