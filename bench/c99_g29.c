/* Strict C99 -Wall -Wextra -Werror smoke test for egraph v2.3.0 (G29) ABI:
 *   1) Multi-Root Pareto Hybrid k<=3 extraction (`egraph_extract_hybrid_pareto`, 1T == 4T)
 *   2) Parallel ReadOnlyView EGRPH05 queries (`scan_range_parallel`, `semi_join_parallel`, `group_by_summary_parallel`)
 *   3) Zero-copy 3-delta SHA-256-chained `EGraphDeltaChain` + `egraph_rel_compact_delta_chain_v5`
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "egraph.h"

int main(void) {
    /* 1. Multi-Root Pareto Hybrid extraction (cost vs hardware resource) */
    EGraphHandle *eg = egraph_new();
    assert(eg != NULL);

    /* op 0 = leaf (cost 1.0, res 1), op 1 = fast_expensive (cost 2.0, res 10),
       op 2 = slow_cheap (cost 8.0, res 2), op 3 = head (cost 1.0, res 1) */
    double op_costs[4] = {1.0, 2.0, 8.0, 1.0};
    uint64_t op_res[4] = {1, 10, 2, 1};

    EGraphId x = egraph_add_node(eg, 0, 1, NULL, 0);
    EGraphId cur = x;
    EGraphId mid_root = x;
    for (int i = 0; i < 6; ++i) {
        EGraphId ch[1] = {cur};
        EGraphId a = egraph_add_node(eg, 1, (int64_t)i, ch, 1);
        EGraphId b = egraph_add_node(eg, 2, (int64_t)i, ch, 1);
        egraph_union(eg, a, b);
        cur = a;
        if (i == 2) mid_root = cur;
    }
    EGraphId h1_ch[1] = {cur};
    EGraphId h2_ch[1] = {mid_root};
    EGraphId r1 = egraph_add_node(eg, 3, 100, h1_ch, 1);
    EGraphId r2 = egraph_add_node(eg, 3, 200, h2_ch, 1);
    egraph_rebuild(eg);

    EGraphId roots[2] = {r1, r2};
    EGraphHybridParetoPoint pts1[32], pts4[32];
    size_t n1 = 0, n4 = 0;
    int ex1 = 0, ex4 = 0;
    assert(egraph_extract_hybrid_pareto(eg, roots, 2, op_costs, op_res, 4, 50, 1, pts1, 32, &n1, &ex1) == EGRAPH_OK);
    assert(egraph_extract_hybrid_pareto(eg, roots, 2, op_costs, op_res, 4, 50, 4, pts4, 32, &n4, &ex4) == EGRAPH_OK);
    assert(ex1 == 1 && ex4 == 1);
    assert(n1 >= 4 && n1 == n4);
    for (size_t i = 0; i < n1; ++i) {
        assert(pts1[i].resource == pts4[i].resource);
        assert(fabs(pts1[i].cost - pts4[i].cost) < 1e-9);
        assert(pts1[i].resource <= 50);
    }
    egraph_free(eg);

    /* 2. EGRPH05 + Parallel ReadOnlyView queries (1T == 4T) + 3-Delta Chain + Compact */
    EGraphRelDb *db = egraph_rel_new();
    assert(db != NULL);
    uint32_t t_cost = 0, t_hot = 0;
    assert(egraph_rel_add_table(db, "cost", 3, 2, 0, EGRAPH_REL_MERGE_MIN, NULL, NULL, &t_cost) == EGRAPH_OK);
    assert(egraph_rel_add_table(db, "hot", 1, 1, 0, EGRAPH_REL_MERGE_KEEP_OLD, NULL, NULL, &t_hot) == EGRAPH_OK);

    for (uint32_t g = 0; g < 200; ++g) {
        for (uint32_t j = 0; j < 60; ++j) {
            uint32_t row[3] = {g, j, 100 + ((g * 7 + j * 13) % 500)};
            assert(egraph_rel_insert(db, t_cost, row, 3, NULL) == EGRAPH_OK);
        }
        if ((g % 4) == 0) {
            uint32_t hr[1] = {g};
            assert(egraph_rel_insert(db, t_hot, hr, 1, NULL) == EGRAPH_OK);
        }
    }
    assert(egraph_rel_rebuild(db, NULL) == EGRAPH_OK);

    uint8_t *v5_bytes = NULL;
    size_t v5_len = 0;
    assert(egraph_rel_save_snapshot_v5(db, 1, 4, &v5_bytes, &v5_len) == EGRAPH_OK);
    assert(v5_bytes != NULL && v5_len > 64);

    EGraphRoView *ro = NULL;
    assert(egraph_ro_open(v5_bytes, v5_len, 1, &ro) == EGRAPH_OK);
    assert(ro != NULL);

    uint64_t rc1 = 0, rc4 = 0, sj1 = 0, sj4 = 0;
    EGraphGroupBySummary gs1, gs4;
    assert(egraph_ro_scan_range_parallel(ro, (size_t)t_cost, 2, 200, 400, 1, &rc1) == EGRAPH_OK);
    assert(egraph_ro_scan_range_parallel(ro, (size_t)t_cost, 2, 200, 400, 4, &rc4) == EGRAPH_OK);
    assert(rc1 > 0 && rc1 == rc4);

    assert(egraph_ro_semi_join_parallel(ro, (size_t)t_cost, 0, (size_t)t_hot, 0, 1, &sj1) == EGRAPH_OK);
    assert(egraph_ro_semi_join_parallel(ro, (size_t)t_cost, 0, (size_t)t_hot, 0, 4, &sj4) == EGRAPH_OK);
    assert(sj1 == 50 * 60 && sj1 == sj4);

    assert(egraph_ro_group_by_summary_parallel(ro, (size_t)t_cost, 0, 2, 1, &gs1) == EGRAPH_OK);
    assert(egraph_ro_group_by_summary_parallel(ro, (size_t)t_cost, 0, 2, 4, &gs4) == EGRAPH_OK);
    assert(gs1.num_groups == 200 && gs1.total_rows == 12000);
    assert(gs1.num_groups == gs4.num_groups && gs1.total_rows == gs4.total_rows);
    assert(gs1.global_min == gs4.global_min && gs1.global_max == gs4.global_max && gs1.total_sum == gs4.total_sum);
    egraph_ro_close(ro);

    /* 3. Chain 3 SHA-256-linked EGRPH04 deltas over EGRPH05 base */
    uint8_t *deltas[3] = {NULL, NULL, NULL};
    size_t dlens[3] = {0, 0, 0};
    for (int d = 0; d < 3; ++d) {
        uint32_t new_row[3] = {5, (uint32_t)(100 + d), (uint32_t)(250 + d * 10)};
        assert(egraph_rel_insert(db, t_cost, new_row, 3, NULL) == EGRAPH_OK);
        assert(egraph_rel_rebuild(db, NULL) == EGRAPH_OK);
        assert(egraph_rel_save_delta_chained(
                   db, v5_bytes, v5_len,
                   (const uint8_t *const *)deltas, dlens, (size_t)d,
                   0, &deltas[d], &dlens[d]) == EGRAPH_OK);
    }

    EGraphDeltaChain *chain = egraph_delta_chain_open(
        v5_bytes, v5_len, (const uint8_t *const *)deltas, dlens, 3, 1);
    assert(chain != NULL);
    assert(egraph_delta_chain_len(chain) == 3);
    assert(egraph_delta_chain_live_rows(chain, (size_t)t_cost) == 12003);

    uint64_t ch_rc = 0;
    assert(egraph_delta_chain_scan_range(chain, (size_t)t_cost, 2, 200, 400, 4, &ch_rc) == EGRAPH_OK);
    assert(ch_rc == rc1 + 3);

    int found = 0;
    uint64_t gcnt = 0, gsum = 0;
    uint32_t gmin = 0, gmax = 0;
    assert(egraph_delta_chain_group_by_key(chain, (size_t)t_cost, 0, 2, 5, &found, &gcnt, &gmin, &gmax, &gsum) == EGRAPH_OK);
    assert(found == 1 && gcnt == 63);
    egraph_delta_chain_free(chain);

    /* Compact the 3-delta chain directly into a fresh compressed EGRPH05 snapshot! */
    uint8_t *comp_bytes = NULL;
    size_t comp_len = 0;
    assert(egraph_rel_compact_delta_chain_v5(
               v5_bytes, v5_len, (const uint8_t *const *)deltas, dlens, 3,
               1, 4, &comp_bytes, &comp_len) == EGRAPH_OK);
    EGraphRoView *ro_comp = NULL;
    assert(egraph_ro_open(comp_bytes, comp_len, 1, &ro_comp) == EGRAPH_OK);
    assert(ro_comp != NULL);
    uint64_t comp_rc = 0;
    assert(egraph_ro_scan_range_parallel(ro_comp, (size_t)t_cost, 2, 200, 400, 4, &comp_rc) == EGRAPH_OK);
    assert(comp_rc == ch_rc);
    egraph_ro_close(ro_comp);

    egraph_bytes_free(comp_bytes, comp_len);
    for (int d = 0; d < 3; ++d) egraph_bytes_free(deltas[d], dlens[d]);
    egraph_bytes_free(v5_bytes, v5_len);
    egraph_rel_free(db);

    printf("C99_G29_PARETO_PAR_RO_DELTA_CHAIN_OK\n");
    return 0;
}
