/* Strict C99 dynamic-link smoke for G14 native patterns and EGRPH02 handles. */
#include "egraph.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void slotted_terms(EGraphSlottedHandle *h, EGraphSlottedApplied apps[8]) {
    const uint32_t a[] = {10, 11}, b[] = {11, 12}, bind[] = {10, 11};
    const uint32_t p[] = {20, 21}, q[] = {21, 12}, renamed[] = {20, 21};
    assert(egraph_slotted_add(h, 1, 1, NULL, 0, a, 2, NULL, 0, &apps[0]) == EGRAPH_OK);
    assert(egraph_slotted_add(h, 1, 2, NULL, 0, b, 2, NULL, 0, &apps[1]) == EGRAPH_OK);
    assert(egraph_slotted_add(h, 2, 0, NULL, 0, NULL, 0, apps, 2, &apps[2]) == EGRAPH_OK);
    assert(egraph_slotted_add(h, 3, 0, bind, 2, NULL, 0, &apps[2], 1, &apps[3]) == EGRAPH_OK);
    assert(egraph_slotted_add(h, 1, 1, NULL, 0, p, 2, NULL, 0, &apps[4]) == EGRAPH_OK);
    assert(egraph_slotted_add(h, 1, 2, NULL, 0, q, 2, NULL, 0, &apps[5]) == EGRAPH_OK);
    assert(egraph_slotted_add(h, 2, 0, NULL, 0, NULL, 0, &apps[4], 2, &apps[6]) == EGRAPH_OK);
    assert(egraph_slotted_add(h, 3, 0, renamed, 2, NULL, 0, &apps[6], 1, &apps[7]) == EGRAPH_OK);
}
int main(void) {
    EGraphHandle *h = egraph_new();
    assert(h != NULL);
    const EGraphId symbol = egraph_add_node(h, 1, 42, NULL, 0);
    const EGraphId zero = egraph_add_node(h, 0, 0, NULL, 0);
    const EGraphId children[] = {symbol, zero};
    const EGraphId root = egraph_add_node(h, 3, 0, children, 2);
    assert(root != EGRAPH_INVALID_ID);
    const EGraphPatternNode lhs[] = {
        {.kind = EGRAPH_PATTERN_VARIABLE, .variable = 0},
        {.kind = EGRAPH_PATTERN_ENODE, .op = 0},
        {.kind = EGRAPH_PATTERN_ENODE, .arity = 2, .op = 3, .children = {0, 1, 0, 0}}
    };
    const EGraphPatternNode rhs[] = {{.kind = EGRAPH_PATTERN_VARIABLE, .variable = 0}};
    const EGraphRewrite rule = {.lhs = lhs, .num_lhs = 3, .rhs = rhs, .num_rhs = 1, .priority = 10};
    const double costs[] = {1, 1, 1, 1};
    EGraphGuidedConfig config;
    EGraphGuidedReport report = {0};
    egraph_guided_config_default(&config);
    config.iter_limit = 4;
    config.keep_top_k_per_class = 1;
    config.prune_cost_factor = 1.5;
    assert(egraph_guided_saturate(h, &rule, 1, costs, 4, &root, 1, &config, &report) == EGRAPH_OK);
    assert(report.total_merges > 0 && report.nodes_pruned > 0 && report.final_nodes == 2);
    assert(egraph_find(h, symbol) == egraph_find(h, root));
    const EGraphPatternNode unbound[] = {{.kind = EGRAPH_PATTERN_VARIABLE, .variable = 1}};
    const EGraphRewrite bad_rule = {.lhs = lhs, .num_lhs = 3, .rhs = unbound, .num_rhs = 1};
    assert(egraph_guided_saturate(h, &bad_rule, 1, costs, 4, &root, 1, &config, &report) == EGRAPH_ERR_INVALID_ARGS);
    egraph_free(h);

    EGraphSlottedHandle *sg = egraph_slotted_new();
    assert(sg != NULL);
    EGraphSlottedApplied apps[8] = {{0}};
    slotted_terms(sg, apps);
    int equivalent = 0, changed = 0;
    size_t merges = 0;
    assert(egraph_slotted_equiv(sg, &apps[3], &apps[7], &equivalent) == EGRAPH_OK && equivalent == 1);
    assert(egraph_slotted_union(sg, &apps[3], &apps[7], &changed) == EGRAPH_OK && changed == 0);
    assert(egraph_slotted_rebuild(sg, &merges) == EGRAPH_OK);
    uint8_t *bytes = NULL;
    size_t len = 0;
    assert(egraph_slotted_save_snapshot(sg, &bytes, &len) == EGRAPH_OK);
    assert(len > 7 && memcmp(bytes, "EGRPH02", 7) == 0);
    assert(egraph_verify_snapshot(bytes, len) == EGRAPH_OK);
    EGraphSlottedHandle *loaded = NULL;
    assert(egraph_slotted_load_snapshot(bytes, len, &loaded) == EGRAPH_OK && loaded != NULL);
    assert(egraph_slotted_node_count(sg) == egraph_slotted_node_count(loaded));
    assert(egraph_slotted_equiv(loaded, &apps[3], &apps[7], &equivalent) == EGRAPH_OK && equivalent == 1);
    EGraphSlottedApplied canonical = {0};
    assert(egraph_slotted_find(loaded, &apps[3], &canonical) == EGRAPH_OK);
    assert(egraph_slotted_equiv(loaded, &apps[3], &canonical, &equivalent) == EGRAPH_OK && equivalent == 1);
    egraph_slotted_applied_free(loaded, &canonical);
    bytes[len - 1] ^= 1;
    EGraphSlottedHandle *rejected = NULL;
    assert(egraph_slotted_load_snapshot(bytes, len, &rejected) == EGRAPH_ERR_INVALID_SNAPSHOT && rejected == NULL);
    egraph_bytes_free(bytes, len);
    egraph_slotted_free(loaded);
    for (size_t i = 0; i < 8; ++i) egraph_slotted_applied_free(sg, &apps[i]);
    egraph_slotted_free(sg);
    puts("C99_G14_NATIVE_OK");
    return 0;
}
