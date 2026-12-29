#include "egraph.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void fail(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
}

int main(void) {
    /* 1. Pillar 1: Hybrid Treewidth + Local ILP Branch-and-Cut Exact Extractor!
     *    Build Corridor_Low -> art_in -> [Cyclic Dense Pocket] -> art_out -> Corridor_High! */
    EGraphHandle *eg = egraph_new();
    if (!eg) fail("egraph_new");

    /* op 1: Leaf (cost 1.0), op 2: Add (cost 2.0), op 3: Mul (cost 3.0), op 4: Cyc (cost 0.5) */
    EGraphId x = egraph_add_node(eg, 1, 1, NULL, 0);
    EGraphId y = egraph_add_node(eg, 1, 2, NULL, 0);
    EGraphId ch_xy[2] = {x, y};
    EGraphId art_in = egraph_add_node(eg, 2, 0, ch_xy, 2);

    /* Dense cyclic pocket sitting strictly between art_in and art_out */
    EGraphId ch_p1[2] = {art_in, art_in};
    EGraphId p1 = egraph_add_node(eg, 2, 1, ch_p1, 2);
    EGraphId ch_p2[2] = {p1, art_in};
    EGraphId p2 = egraph_add_node(eg, 3, 2, ch_p2, 2);
    EGraphId ch_p3[2] = {p2, p1};
    EGraphId art_out = egraph_add_node(eg, 2, 3, ch_p3, 2);
    /* Inject internal pocket cycle p1 <-> p2 (does NOT cross art_in or art_out!) */
    EGraphId ch_cyc[1] = {p2};
    EGraphId p1_cyc = egraph_add_node(eg, 4, 0, ch_cyc, 1);
    egraph_union(eg, p1, p1_cyc);

    /* Upper sequential corridor above art_out */
    EGraphId z = egraph_add_node(eg, 1, 3, NULL, 0);
    EGraphId ch_u1[2] = {art_out, z};
    EGraphId u1 = egraph_add_node(eg, 2, 4, ch_u1, 2);
    EGraphId ch_top[2] = {u1, z};
    EGraphId top = egraph_add_node(eg, 3, 5, ch_top, 2);
    egraph_rebuild(eg);

    double costs[6] = {1.0, 1.0, 2.0, 3.0, 0.5, 1.0};
    EGraphHybridExtractReport hrep;
    if (egraph_extract_hybrid(eg, &top, 1, costs, 6, 4, &hrep) != EGRAPH_OK) fail("extract_hybrid");
    if (!hrep.is_exact) fail("hybrid not exact");
    if (hrep.active_separators < 2 || hrep.num_regions < 3) fail("expected >=2 separators and >=3 regions");
    if (hrep.corridor_regions_tw < 1 || hrep.pocket_regions_bc < 1) fail("expected both TW corridor and BC pocket");

    /* Verify exact parity against global Branch-and-Cut via extract_exact_auto(force=BRANCH_CUT) */
    EGraphAutoExtractReport arep;
    if (egraph_extract_exact_auto(eg, &top, 1, costs, 6, EGRAPH_SOLVER_BRANCH_CUT, &arep) != EGRAPH_OK) {
        fail("auto bc");
    }
    if (!arep.is_exact || fabs(hrep.cost - arep.cost) > 1e-6) fail("hybrid vs global BC cost mismatch");

    /* Also test force_solver == EGRAPH_SOLVER_HYBRID in extract_exact_auto */
    EGraphAutoExtractReport hauto;
    if (egraph_extract_exact_auto(eg, &top, 1, costs, 6, EGRAPH_SOLVER_HYBRID, &hauto) != EGRAPH_OK) {
        fail("auto force hybrid");
    }
    if (hauto.chosen_solver != EGRAPH_SOLVER_HYBRID || fabs(hauto.cost - arep.cost) > 1e-6) {
        fail("auto force hybrid mismatch");
    }
    egraph_free(eg);

    /* 2. Pillar 2: Scoped Relational DB O(delta) push/pop */
    EGraphRelDb *db = egraph_rel_new();
    if (!db) fail("rel_new");
    uint32_t t0 = 0;
    if (egraph_rel_add_table(db, "Fact", 2, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t0) != EGRAPH_OK) {
        fail("add_table");
    }
    for (uint32_t i = 0; i < 64; i++) {
        uint32_t row[2] = {i, i * 2};
        if (egraph_rel_insert(db, t0, row, 2, NULL) != EGRAPH_OK) fail("base insert");
    }
    if (egraph_rel_scope_depth(db) != 0) fail("initial depth != 0");
    size_t d1 = 0;
    if (egraph_rel_scope_push(db, &d1) != EGRAPH_OK || d1 != 1) fail("scope_push 1");
    for (uint32_t i = 100; i < 120; i++) {
        uint32_t row[2] = {i, i * 3};
        if (egraph_rel_insert(db, t0, row, 2, NULL) != EGRAPH_OK) fail("branch insert");
    }
    if (egraph_rel_row_count(db, t0) != 84) fail("branch live rows != 84");
    if (egraph_rel_scope_pop(db) != EGRAPH_OK || egraph_rel_scope_depth(db) != 0) fail("scope_pop");
    if (egraph_rel_row_count(db, t0) != 64) fail("restored live rows != 64");

    /* 3. Pillar 3: Parallel Merkle-SHA-256 EGRPH03 save + parallel verify + tamper rejection + ReadOnlyView! */
    uint8_t *m_bytes = NULL;
    size_t m_len = 0;
    if (egraph_rel_save_snapshot_merkle_parallel(db, 4, &m_bytes, &m_len) != EGRAPH_OK) {
        fail("save_merkle_parallel");
    }
    int is_merkle = 0;
    uint32_t total_rows = 0;
    if (egraph_rel_verify_snapshot_parallel(m_bytes, m_len, 4, &is_merkle, &total_rows) != EGRAPH_OK) {
        fail("verify_merkle_parallel");
    }
    if (!is_merkle || total_rows != 64) fail("merkle header mismatch");

    /* ReadOnlyView must seamlessly open and verify Merkle-SHA-256 snapshots too! */
    EGraphRoView *ro = NULL;
    if (egraph_ro_open(m_bytes, m_len, 1, &ro) != EGRAPH_OK) fail("ro_open merkle");
    uint64_t hits = 0;
    if (egraph_ro_scan_eq_count(ro, 0, 0, 32, &hits) != EGRAPH_OK || hits != 1) fail("ro_scan merkle");
    egraph_ro_close(ro);

    /* Flip 1 bit -> parallel Merkle verifier must reject! */
    m_bytes[m_len / 2] ^= 0x01;
    if (egraph_rel_verify_snapshot_parallel(m_bytes, m_len, 4, &is_merkle, &total_rows) == EGRAPH_OK) {
        fail("tampered merkle accepted!");
    }

    egraph_bytes_free(m_bytes, m_len);
    egraph_rel_free(db);

    printf("C99_G26_HYBRID_SCOPED_MERKLE_OK cost=%.1f regs=%zu seps=%zu tw=%zu bc=%zu merkle=%d rows=%u\n",
           hrep.cost, hrep.num_regions, hrep.active_separators, hrep.corridor_regions_tw,
           hrep.pocket_regions_bc, is_merkle, total_rows);
    return 0;
}
