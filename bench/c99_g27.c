#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "egraph.h"

/* Strict C99 -Werror verification of G27 (v2.1.0):
 *  1. 2-Vertex Cut (k<=2) Hybrid Treewidth+ILP extraction on a dual-stream graph
 *     with 0 single-vertex articulation points (`egraph_extract_hybrid_k2`) + global BC parity
 *  2. Synchronized EGraph + RelDb atomic CFG scope push/pop (`egraph_scope_push` + `egraph_rel_scope_push`)
 *  3. Zero-Alloc SIMD ReadOnlyView range scan, semi-join, anti-join & hash-free sorted group-by!
 */
int main(void) {
    /* 1. Build a dual-stream graph (Stream A + Stream B parallel highway with an embedded cyclic pocket!)
     *    Zero single-vertex articulation points, clean 2-vertex cut pairs! */
    EGraphHandle *eg = egraph_new();
    if (!eg) return 1;

    /* Shared input x feeds BOTH Stream A (Residual) and Stream B (KV-Cache) => 0 single-vertex articulation cuts! */
    EGraphId input_x = egraph_add_node(eg, 0, 1, NULL, 0);
    EGraphId in_arr[1] = { input_x };
    EGraphId leaf_a = egraph_add_node(eg, 1, 1, in_arr, 1);
    EGraphId leaf_b = egraph_add_node(eg, 1, 2, in_arr, 1);

    /* Lower dual corridor (2 layers) */
    EGraphId a0 = leaf_a, b0 = leaf_b;
    for (int i = 0; i < 2; i++) {
        EGraphId ca[1] = { a0 };
        EGraphId cb[1] = { b0 };
        a0 = egraph_add_node(eg, 1, (uint64_t)(10 + i), ca, 1);
        b0 = egraph_add_node(eg, 1, (uint64_t)(20 + i), cb, 1);
    }

    /* Embedded cyclic pocket connecting {a0, b0} -> {p0, p1} -> {a1, b1} */
    EGraphId p0_in[2] = { a0, b0 };
    EGraphId p0 = egraph_add_node(eg, 2, 100, p0_in, 2);
    EGraphId p1_in[2] = { b0, a0 };
    EGraphId p1 = egraph_add_node(eg, 2, 101, p1_in, 2);
    /* Add cycle between p0 and p1! */
    EGraphId cyc0[2] = { p1, a0 };
    EGraphId p0_alt = egraph_add_node(eg, 3, 102, cyc0, 2);
    EGraphId cyc1[2] = { p0, b0 };
    EGraphId p1_alt = egraph_add_node(eg, 3, 103, cyc1, 2);
    (void)egraph_union(eg, p0, p0_alt);
    (void)egraph_union(eg, p1, p1_alt);

    /* Upper dual corridor (3 layers) -> merged at single root */
    EGraphId a1 = p0, b1 = p1;
    for (int i = 0; i < 3; i++) {
        EGraphId ca[1] = { a1 };
        EGraphId cb[1] = { b1 };
        a1 = egraph_add_node(eg, 1, (uint64_t)(30 + i), ca, 1);
        b1 = egraph_add_node(eg, 1, (uint64_t)(40 + i), cb, 1);
    }
    EGraphId root_in[2] = { a1, b1 };
    EGraphId root = egraph_add_node(eg, 2, 200, root_in, 2);
    (void)egraph_rebuild(eg);

    double op_costs[4] = { 1.0, 1.5, 2.0, 5.0 };
    EGraphHybridK2Report k2rep;
    if (egraph_extract_hybrid_k2(eg, &root, 1, op_costs, 4, 2, &k2rep) != EGRAPH_OK) return 2;
    if (k2rep.is_exact != 1 || k2rep.two_vertex_cuts < 1 || k2rep.num_regions < 2) return 3;

    /* Cross-verify bit-exact parity against global Branch-and-Cut! */
    EGraphAutoExtractReport bcrep;
    if (egraph_extract_exact_auto(eg, &root, 1, op_costs, 4, EGRAPH_SOLVER_BRANCH_CUT, &bcrep) != EGRAPH_OK) return 30;
    if (!bcrep.is_exact || fabs(k2rep.cost - bcrep.cost) > 1e-6) return 31;

    /* 2. Synchronized EGraph + RelDb atomic CFG scope push / pop! */
    EGraphRelDb *db = egraph_rel_new();
    if (!db) return 4;
    uint32_t t_cost = 0, t_allow = 0;
    if (egraph_rel_add_table(db, "Cost", 2, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_cost) != EGRAPH_OK) return 5;
    if (egraph_rel_add_table(db, "Allow", 1, 1, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_allow) != EGRAPH_OK) return 6;

    /* Insert sorted keys: groups 0..9, 4 rows per group (values 10..49) => 40 rows! */
    for (uint32_t g = 0; g < 10; g++) {
        for (uint32_t j = 1; j <= 4; j++) {
            uint32_t row[2] = { g, j * 10 + g };
            if (egraph_rel_insert(db, t_cost, row, 2, NULL) != EGRAPH_OK) return 7;
        }
    }
    /* Allow even keys 0, 2, 4, 6, 8 */
    for (uint32_t g = 0; g < 10; g += 2) {
        uint32_t row[1] = { g };
        if (egraph_rel_insert(db, t_allow, row, 1, NULL) != EGRAPH_OK) return 8;
    }

    size_t eg_d = 0, db_d = 0;
    if (egraph_scope_push(eg, &eg_d) != EGRAPH_OK || eg_d != 1) return 9;
    if (egraph_rel_scope_push(db, &db_d) != EGRAPH_OK || db_d != 1) return 10;
    {
        uint32_t tmp_row[2] = { 99, 999 };
        if (egraph_rel_insert(db, t_cost, tmp_row, 2, NULL) != EGRAPH_OK) return 11;
        if (egraph_rel_row_count(db, t_cost) != 41) return 12;
    }
    if (egraph_scope_pop(eg) != EGRAPH_OK || egraph_scope_depth(eg) != 0) return 13;
    if (egraph_rel_scope_pop(db) != EGRAPH_OK || egraph_rel_scope_depth(db) != 0) return 14;
    if (egraph_rel_row_count(db, t_cost) != 40) return 15;

    /* 3. Save Merkle-SHA-256 EGRPH03 & query via Zero-Alloc SIMD ReadOnlyView cursors! */
    uint8_t *snap_bytes = NULL;
    size_t snap_len = 0;
    if (egraph_rel_save_snapshot_merkle_parallel(db, 2, &snap_bytes, &snap_len) != EGRAPH_OK) return 16;

    EGraphRoView *ro = NULL;
    if (egraph_ro_open(snap_bytes, snap_len, 1, &ro) != EGRAPH_OK) return 17;

    uint64_t range_hits = 0, semi_hits = 0, anti_hits = 0;
    EGraphRoGroupBySummary gsum;
    if (egraph_ro_scan_range_count(ro, 0, 0, 2, 5, &range_hits) != EGRAPH_OK) return 18;
    if (range_hits != 16) return 19; /* keys 2,3,4,5 x 4 rows */
    if (egraph_ro_semi_join_count(ro, 0, 0, 1, 0, &semi_hits) != EGRAPH_OK) return 20;
    if (semi_hits != 20) return 21; /* 5 even keys x 4 rows */
    if (egraph_ro_anti_join_count(ro, 0, 0, 1, 0, &anti_hits) != EGRAPH_OK) return 22;
    if (anti_hits != 20) return 23; /* 5 odd keys x 4 rows */
    if (egraph_ro_group_by_sorted(ro, 0, 0, 1, &gsum) != EGRAPH_OK) return 24;
    if (gsum.num_groups != 10 || gsum.total_rows != 40 || gsum.global_min != 10 || gsum.global_max != 49) return 25;

    printf("C99_G27_K2_HYBRID_RO_AGG_OK cost=%.1f k2_cuts=%zu regs=%zu range=%llu semi=%llu anti=%llu groups=%llu sum=%llu\n",
           k2rep.cost, k2rep.two_vertex_cuts, k2rep.num_regions,
           (unsigned long long)range_hits, (unsigned long long)semi_hits, (unsigned long long)anti_hits,
           (unsigned long long)gsum.num_groups, (unsigned long long)gsum.total_sum);

    egraph_ro_close(ro);
    egraph_bytes_free(snap_bytes, snap_len);
    egraph_rel_free(db);
    egraph_free(eg);
    return 0;
}
