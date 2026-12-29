#include "egraph.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void fail(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
}

int main(void) {
    /* 1. Auto-portfolio extraction on acyclic low-treewidth DAG -> EGRAPH_SOLVER_TREEWIDTH */
    EGraphHandle *eg = egraph_new();
    if (!eg) fail("egraph_new");

    EGraphId a = egraph_add_node(eg, 1, 10, NULL, 0);
    EGraphId b = egraph_add_node(eg, 1, 20, NULL, 0);
    EGraphId ch_ab[2] = {a, b};
    EGraphId s = egraph_add_node(eg, 2, 0, ch_ab, 2);
    EGraphId ch_sa[2] = {s, a};
    EGraphId top = egraph_add_node(eg, 3, 0, ch_sa, 2);
    egraph_rebuild(eg);

    double costs[6] = {1.0, 4.0, 2.0, 3.0, 0.5, 1.0};
    EGraphAutoExtractReport rep_tw;
    if (egraph_extract_exact_auto(eg, &top, 1, costs, 6, -1, &rep_tw) != EGRAPH_OK) {
        fail("extract_exact_auto acyclic");
    }
    if (rep_tw.chosen_solver != EGRAPH_SOLVER_TREEWIDTH || !rep_tw.is_exact || rep_tw.has_cycles != 0) {
        fail("expected treewidth exact on acyclic DAG");
    }
    if (fabs(rep_tw.cost - 13.0) > 1e-6) fail("wrong acyclic exact cost (4+4+2+3=13)");

    /* 2. Dominator-tree scoping: push branch B1 (assume a == b), verify merged, pop, verify isolated! */
    size_t depth = 0;
    if (egraph_scope_push(eg, &depth) != EGRAPH_OK || depth != 1) fail("scope_push");
    if (egraph_scope_depth(eg) != 1) fail("scope_depth == 1");
    int merged = 0;
    if (egraph_scope_assume_eq(eg, a, b, &merged) != EGRAPH_OK || !merged) fail("scope_assume_eq");
    if (egraph_find(eg, a) != egraph_find(eg, b)) fail("a and b must be equal inside scope");

    /* Inside scope, inject a cheap cycle edge on `s` -> auto-portfolio MUST choose EGRAPH_SOLVER_BRANCH_CUT! */
    EGraphId cyc_ch[1] = {s};
    EGraphId cyc = egraph_add_node(eg, 4, 0, cyc_ch, 1);
    egraph_union(eg, s, cyc);
    egraph_rebuild(eg);

    EGraphAutoExtractReport rep_bc;
    if (egraph_extract_exact_auto(eg, &top, 1, costs, 6, -1, &rep_bc) != EGRAPH_OK) {
        fail("extract_exact_auto cyclic");
    }
    if (rep_bc.chosen_solver != EGRAPH_SOLVER_BRANCH_CUT || !rep_bc.is_exact || rep_bc.has_cycles == 0) {
        fail("expected branch_cut exact on cyclic DAG");
    }
    /* Because a == b in B1, cost = leaf(a:4) + s(2) + top(3) = 9.0 (cycle broken!) */
    if (fabs(rep_bc.cost - 9.0) > 1e-6) fail("wrong cyclic scoped cost (expected 9.0)");

    if (egraph_scope_pop(eg) != EGRAPH_OK || egraph_scope_depth(eg) != 0) fail("scope_pop");
    if (egraph_find(eg, a) == egraph_find(eg, b)) fail("sibling isolation violated after scope_pop");

    egraph_free(eg);

    /* 3. Parallel 4T EGRPH03 Writer + Zero-Copy ReadOnlyView 2-Way & 3-Way Equi-Join! */
    EGraphRelDb *db = egraph_rel_new();
    if (!db) fail("egraph_rel_new");
    uint32_t t0 = 0, t1 = 0, t2 = 0;
    if (egraph_rel_add_table(db, "E0", 2, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t0) != EGRAPH_OK) fail("t0");
    if (egraph_rel_add_table(db, "E1", 2, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t1) != EGRAPH_OK) fail("t1");
    if (egraph_rel_add_table(db, "E2", 2, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t2) != EGRAPH_OK) fail("t2");

    for (uint32_t i = 0; i < 40; i++) {
        uint32_t r0[2] = {i, i + 1};
        egraph_rel_insert(db, t0, r0, 2, NULL);
    }
    for (uint32_t i = 0; i < 25; i++) {
        uint32_t r1[2] = {i + 10, i + 100};
        egraph_rel_insert(db, t1, r1, 2, NULL);
    }
    for (uint32_t i = 0; i < 15; i++) {
        uint32_t r2[2] = {i + 100, i + 1000};
        egraph_rel_insert(db, t2, r2, 2, NULL);
    }

    uint8_t *par_bytes = NULL;
    size_t par_len = 0;
    if (egraph_rel_save_snapshot_parallel(db, 4, &par_bytes, &par_len) != EGRAPH_OK || !par_bytes || par_len == 0) {
        fail("save_snapshot_parallel 4T");
    }

    EGraphRoView *ro = NULL;
    if (egraph_ro_open(par_bytes, par_len, 1, &ro) != EGRAPH_OK || !ro) fail("egraph_ro_open");

    uint64_t scan_hits = 0, j2_hits = 0, j3_hits = 0;
    if (egraph_ro_scan_eq_count(ro, 0, 1, 15, &scan_hits) != EGRAPH_OK || scan_hits != 1) fail("scan_eq");
    if (egraph_ro_join2_count(ro, 0, 1, 1, 0, &j2_hits) != EGRAPH_OK || j2_hits != 25) fail("join2");
    if (egraph_ro_join3_count(ro, 0, 1, 1, 0, 1, 2, 0, &j3_hits) != EGRAPH_OK || j3_hits != 15) fail("join3");

    egraph_ro_close(ro);
    egraph_bytes_free(par_bytes, par_len);
    egraph_rel_free(db);

    printf("C99_G25_AUTO_SCOPED_ROJOIN_OK tw_cost=%.1f bc_cost=%.1f j2=%llu j3=%llu\n",
           rep_tw.cost, rep_bc.cost, (unsigned long long)j2_hits, (unsigned long long)j3_hits);
    return 0;
}
