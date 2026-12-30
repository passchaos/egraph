#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "egraph.h"

/* Strict C99 -Werror verification of ALL 3 G28 (v2.2.0) pillars:
 *  1. IncrementalHybridExtractor (k<=3 3-highway graph build + localized O(dirty) updateCosts)
 *  2. Compressed Columnar EGRPH05 snapshot save + zero-copy ReadOnlyView SIMD Range/SemiJoin/GroupBy
 *  3. Full ScopedHybridEngine CFG Dominator Scoping (push/assume/sync/extract_auto/proof/pop)
 */
int main(void) {
    /* ---- Pillar 1: 3-Highway (k=3) IncrementalHybridExtractor ---- */
    EGraphHandle *eg = egraph_new();
    assert(eg != NULL);

    /* Shared 3-way input ring (Residual + KV-Cache + GDN-SSM) -> 0 articulation points & 0 2-cuts! */
    EGraphId in0 = egraph_add_node(eg, 0, 1, NULL, 0);
    EGraphId in1 = egraph_add_node(eg, 0, 2, NULL, 0);
    EGraphId in2 = egraph_add_node(eg, 0, 3, NULL, 0);
    EGraphId r01[2] = {in0, in1};
    EGraphId r12[2] = {in1, in2};
    EGraphId r20[2] = {in2, in0};
    EGraphId a = egraph_add_node(eg, 2, 1, r01, 2);
    EGraphId b = egraph_add_node(eg, 2, 2, r12, 2);
    EGraphId c = egraph_add_node(eg, 2, 3, r20, 2);

    /* Lower 3-highway corridor (3 layers) */
    for (int l = 0; l < 3; l++) {
        EGraphId ca[1] = {a};
        EGraphId cb[1] = {b};
        EGraphId cc[1] = {c};
        a = egraph_add_node(eg, 1, l, ca, 1);
        b = egraph_add_node(eg, 1, l + 100, cb, 1);
        c = egraph_add_node(eg, 1, l + 200, cc, 1);
    }

    /* Dense cyclic 3-highway attention+GDN pocket (pairwise cross-coupling + cycle) */
    EGraphId ab_ch[2] = {a, b};
    EGraphId bc_ch[2] = {b, c};
    EGraphId ca_ch[2] = {c, a};
    EGraphId p0 = egraph_add_node(eg, 2, 10, ab_ch, 2);
    EGraphId p1 = egraph_add_node(eg, 2, 11, bc_ch, 2);
    EGraphId p2 = egraph_add_node(eg, 2, 12, ca_ch, 2);
    /* Add mutual directed cycle inside the 3-highway pocket via union (p0 <-> p1 <-> p2) */
    EGraphId cyc0[2] = {p1, p2};
    EGraphId p0_alt = egraph_add_node(eg, 3, 13, cyc0, 2);
    assert(egraph_union(eg, p0, p0_alt) >= 0);
    EGraphId cyc1[2] = {p0, p2};
    EGraphId p1_alt = egraph_add_node(eg, 3, 14, cyc1, 2);
    assert(egraph_union(eg, p1, p1_alt) >= 0);

    a = p0;
    b = p1;
    c = p2;

    /* Upper 3-highway corridor with swappable op=4 vs op=5 on highway A! */
    for (int l = 0; l < 3; l++) {
        EGraphId ca[1] = {a};
        EGraphId cb[1] = {b};
        EGraphId cc[1] = {c};
        EGraphId na1 = egraph_add_node(eg, 4, l, ca, 1);
        EGraphId na2 = egraph_add_node(eg, 5, l, ca, 1);
        assert(egraph_union(eg, na1, na2) >= 0);
        a = na1;
        b = egraph_add_node(eg, 1, l + 300, cb, 1);
        c = egraph_add_node(eg, 1, l + 400, cc, 1);
    }

    EGraphId top_ab[2] = {a, b};
    EGraphId top_m = egraph_add_node(eg, 2, 99, top_ab, 2);
    EGraphId root_ch[2] = {top_m, c};
    EGraphId root = egraph_add_node(eg, 2, 100, root_ch, 2);
    (void)egraph_rebuild(eg);

    double costs1[6] = {1.0, 2.0, 3.0, 10.0, 1.5, 9.0};
    double costs2[6] = {1.0, 2.0, 3.0, 10.0, 9.0, 0.5};

    EGraphIncrHybrid *ih = egraph_incr_hybrid_new();
    assert(ih != NULL);

    EGraphIncrHybridReport r1, r2;
    assert(egraph_incr_hybrid_build(ih, eg, &root, 1, costs1, 6, 2, &r1) == EGRAPH_OK);
    assert(r1.is_exact == 1);
    assert(r1.three_vertex_cuts >= 1);
    assert(r1.max_cut_width == 3);
    assert(r1.num_regions >= 2);

    /* Localized cost update flips op=4 -> op=5 strictly in upper segment, reusing clean segments! */
    assert(egraph_incr_hybrid_update_costs(ih, eg, costs2, 6, 2, &r2) == EGRAPH_OK);
    assert(r2.is_exact == 1);
    assert(r2.clean_tasks_reused >= 1);
    assert(r2.dirty_tasks_solved >= 1);
    assert(r2.dirty_tasks_solved < r2.total_tasks);
    assert(fabs((r1.cost - r2.cost) - 3.0) < 1e-6);

    egraph_incr_hybrid_free(ih);
    egraph_free(eg);

    /* ---- Pillar 2: Compressed Columnar EGRPH05 + Zero-Copy SIMD ReadOnlyView ---- */
    EGraphRelDb *db = egraph_rel_new();
    assert(db != NULL);
    uint32_t tid_sched = 0, tid_hot = 0;
    assert(egraph_rel_add_table(db, "sched", 3, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &tid_sched) == EGRAPH_OK);
    assert(egraph_rel_add_table(db, "hot", 1, 1, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &tid_hot) == EGRAPH_OK);

    for (uint32_t g = 0; g < 100; g++) {
        for (uint32_t j = 0; j < 20; j++) {
            uint32_t row[3] = {g, 10 + ((g * 7 + j * 3) % 200), (j % 4) * 1024 + 64};
            assert(egraph_rel_insert(db, tid_sched, row, 3, NULL) == EGRAPH_OK);
        }
        if ((g % 4) == 0) {
            uint32_t hrow[1] = {g};
            assert(egraph_rel_insert(db, tid_hot, hrow, 1, NULL) == EGRAPH_OK);
        }
    }
    assert(egraph_rel_rebuild(db, NULL) == EGRAPH_OK);

    uint8_t *v3_bytes = NULL, *v5_bytes = NULL;
    size_t v3_len = 0, v5_len = 0;
    assert(egraph_rel_save_snapshot(db, &v3_bytes, &v3_len) == EGRAPH_OK);
    assert(egraph_rel_save_snapshot_v5(db, 1, 2, &v5_bytes, &v5_len) == EGRAPH_OK);
    assert(v5_len * 3 < v3_len); /* >3x compression on sorted RLE + bitpacked + dict columns! */

    EGraphRoView *ro = NULL;
    assert(egraph_ro_open(v5_bytes, v5_len, 1, &ro) == EGRAPH_OK);
    assert(ro != NULL);

    uint8_t enc0 = 0, enc1 = 0, enc2 = 0;
    assert(egraph_ro_col_encoding(ro, tid_sched, 0, &enc0) == EGRAPH_OK);
    assert(egraph_ro_col_encoding(ro, tid_sched, 1, &enc1) == EGRAPH_OK);
    assert(egraph_ro_col_encoding(ro, tid_sched, 2, &enc2) == EGRAPH_OK);
    assert(enc0 == 3); /* rle_sorted */
    assert(enc1 == 1); /* bitpacked */
    assert(enc2 == 2); /* dict_bitpacked */

    uint64_t range_hits = 0, semi_hits = 0, anti_hits = 0;
    assert(egraph_ro_scan_range_count(ro, tid_sched, 1, 50, 100, &range_hits) == EGRAPH_OK);
    assert(range_hits > 0);
    assert(egraph_ro_semi_join_count(ro, tid_sched, 0, tid_hot, 0, &semi_hits) == EGRAPH_OK);
    assert(semi_hits == 500); /* 25 hot groups * 20 rows */
    assert(egraph_ro_anti_join_count(ro, tid_sched, 0, tid_hot, 0, &anti_hits) == EGRAPH_OK);
    assert(anti_hits == 1500);

    EGraphRoGroupBySummary gsum;
    assert(egraph_ro_group_by_sorted(ro, tid_sched, 0, 1, &gsum) == EGRAPH_OK);
    assert(gsum.num_groups == 100);
    assert(gsum.total_rows == 2000);

    /* Round-trip EGRPH05 via egraph_rel_load_snapshot */
    EGraphRelDb *db_rt = NULL;
    assert(egraph_rel_load_snapshot(v5_bytes, v5_len, &db_rt) == EGRAPH_OK);
    assert(db_rt != NULL);
    assert(egraph_rel_row_count(db_rt, tid_sched) == 2000);
    egraph_rel_free(db_rt);

    egraph_ro_close(ro);
    egraph_bytes_free(v3_bytes, v3_len);
    egraph_bytes_free(v5_bytes, v5_len);
    egraph_rel_free(db);

    /* ---- Pillar 3: Full ScopedHybridEngine C99 ABI ---- */
    EGraphScopedHybrid *sh = egraph_hybrid_scope_new();
    assert(sh != NULL);

    EGraphId x = 0, zero = 0, mul_xz = 0;
    assert(egraph_hybrid_scope_add_node(sh, 0, 42, NULL, 0, &x) == EGRAPH_OK);
    assert(egraph_hybrid_scope_add_node(sh, 0, 0, NULL, 0, &zero) == EGRAPH_OK);
    EGraphId mch[2] = {x, zero};
    assert(egraph_hybrid_scope_add_node(sh, 1, 0, mch, 2, &mul_xz) == EGRAPH_OK);

    uint32_t t_align = 0;
    assert(egraph_hybrid_scope_add_table(sh, "align", 5, 2, 1, 1, EGRAPH_REL_MERGE_MAX, &t_align) == EGRAPH_OK);
    uint32_t base_row[2] = {x, 16};
    assert(egraph_hybrid_scope_insert_fact(sh, t_align, base_row, 2) == EGRAPH_OK);
    assert(egraph_hybrid_scope_sync_bidirectional(sh) == EGRAPH_OK);

    /* Push CFG block 1: assume mul(x, 0) == 0 + stronger alignment fact + export EGPRF02 proof! */
    size_t depth = 0;
    assert(egraph_hybrid_scope_push(sh, 1, &depth) == EGRAPH_OK);
    assert(depth == 1);
    assert(egraph_hybrid_scope_assume(sh, mul_xz, zero, "mul_zero", 8) == EGRAPH_OK);
    uint32_t blk1_row[2] = {zero, 128};
    assert(egraph_hybrid_scope_insert_fact(sh, t_align, blk1_row, 2) == EGRAPH_OK);
    assert(egraph_hybrid_scope_sync_bidirectional(sh) == EGRAPH_OK);

    EGraphId f_mul = 0, f_zero = 0;
    assert(egraph_hybrid_scope_find(sh, mul_xz, &f_mul) == EGRAPH_OK);
    assert(egraph_hybrid_scope_find(sh, zero, &f_zero) == EGRAPH_OK);
    assert(f_mul == f_zero);

    double sh_costs[2] = {1.0, 5.0};
    EGraphAutoExtractReport arep;
    assert(egraph_hybrid_scope_extract_auto(sh, &mul_xz, 1, sh_costs, 2, &arep) == EGRAPH_OK);
    assert(arep.is_exact == 1);
    assert(fabs(arep.cost - 1.0) < 1e-6);

    uint8_t *proof_bytes = NULL;
    size_t proof_len = 0;
    assert(egraph_hybrid_scope_export_proof(sh, mul_xz, zero, &proof_bytes, &proof_len) == EGRAPH_OK);
    assert(proof_bytes != NULL && proof_len >= 64);
    assert(memcmp(proof_bytes, "EGPRF02", 7) == 0);
    assert(egraph_verify_proof_cert(proof_bytes, proof_len, NULL) == EGRAPH_OK);
    egraph_bytes_free(proof_bytes, proof_len);

    /* Pop CFG block 1 -> sibling branch is 100% isolated! */
    assert(egraph_hybrid_scope_pop(sh) == EGRAPH_OK);
    assert(egraph_hybrid_scope_find(sh, mul_xz, &f_mul) == EGRAPH_OK);
    assert(egraph_hybrid_scope_find(sh, zero, &f_zero) == EGRAPH_OK);
    assert(f_mul != f_zero);

    uint32_t live_after = 0;
    assert(egraph_hybrid_scope_table_live_rows(sh, t_align, &live_after) == EGRAPH_OK);
    assert(live_after == 1);

    egraph_hybrid_scope_free(sh);

    printf("C99_G28_K3_INCR_EGRPH05_SCOPED_HYBRID_OK\n");
    return 0;
}
