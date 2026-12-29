#include "egraph.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
}

int main(void) {
    /* 1. Exact Global ILP Branch-and-Cut Cycle-Free DAG Extractor via C99 ABI */
    EGraphHandle *eg = egraph_new();
    if (!eg) die("egraph_new");

    /* Cyclic equivalence clique: A == cheap_ab(B) [0.5] == base_a [10], B == cheap_ba(A) [0.5] == base_b [12], R = join(A,B) [1] */
    EGraphId a = egraph_add_node(eg, 0, 100, NULL, 0);
    EGraphId b = egraph_add_node(eg, 1, 200, NULL, 0);
    EGraphId ab = egraph_add_node(eg, 2, 0, &b, 1);
    EGraphId ba = egraph_add_node(eg, 3, 0, &a, 1);
    (void)egraph_union(eg, a, ab);
    (void)egraph_union(eg, b, ba);
    EGraphId pair[2] = { a, b };
    EGraphId r = egraph_add_node(eg, 4, 0, pair, 2);
    (void)egraph_rebuild(eg);

    const double costs[5] = { 10.0, 12.0, 0.5, 0.5, 1.0 };
    EGraphBranchCutReport bc_rep;
    memset(&bc_rep, 0, sizeof(bc_rep));
    if (egraph_extract_branch_cut(eg, &r, 1, costs, 5, 10000, &bc_rep) != EGRAPH_OK) {
        die("egraph_extract_branch_cut");
    }
    if (!bc_rep.is_exact || bc_rep.cycle_cuts_added < 1 || fabs(bc_rep.cost - 11.5) > 1e-9) {
        die("unexpected branch-and-cut result");
    }

    /* 2. Zero-Copy Read-Only View over EGRPH01 E-Graph Snapshot */
    uint8_t *eg_bytes = NULL;
    size_t eg_len = 0;
    if (egraph_save_snapshot(eg, &eg_bytes, &eg_len) != EGRAPH_OK || !eg_bytes) {
        die("egraph_save_snapshot");
    }

    EGraphRoView *ro_eg = NULL;
    if (egraph_ro_open(eg_bytes, eg_len, 1, &ro_eg) != EGRAPH_OK || !ro_eg) {
        die("egraph_ro_open EGRPH01");
    }
    if (egraph_ro_node_count(ro_eg) == 0 || egraph_ro_class_count(ro_eg) != 3) {
        die("unexpected ro_eg counts");
    }
    uint32_t ca = 0, cab = 0;
    if (egraph_ro_lookup_class(ro_eg, a, &ca) != EGRAPH_OK ||
        egraph_ro_lookup_class(ro_eg, ab, &cab) != EGRAPH_OK || ca != cab) {
        die("ro_lookup_class mismatch");
    }
    EGraphNode node_a;
    memset(&node_a, 0, sizeof(node_a));
    if (egraph_ro_lookup_node(ro_eg, a, &node_a) != EGRAPH_OK || node_a.op != 0 || node_a.payload != 100) {
        die("ro_lookup_node mismatch");
    }
    egraph_ro_close(ro_eg);

    /* 1-bit tamper MUST be rejected when verify_sha256 == 1 */
    eg_bytes[eg_len / 2] ^= 0x01;
    EGraphRoView *ro_bad = NULL;
    if (egraph_ro_open(eg_bytes, eg_len, 1, &ro_bad) != EGRAPH_ERR_INVALID_SNAPSHOT || ro_bad != NULL) {
        die("tampered EGRPH01 not rejected");
    }
    egraph_bytes_free(eg_bytes, eg_len);
    egraph_free(eg);

    /* 3. Zero-Copy Read-Only View over EGRPH03 Relational Snapshot */
    EGraphRelDb *db = egraph_rel_new();
    if (!db) die("egraph_rel_new");
    uint32_t t_cost = 0;
    if (egraph_rel_add_table(db, "cost", 2, 1, 0, EGRAPH_REL_MERGE_MIN, NULL, NULL, &t_cost) != EGRAPH_OK) {
        die("add cost");
    }
    int changed = 0;
    for (uint32_t i = 0; i < 200; ++i) {
        uint32_t row[2] = { i, 1000 + i };
        if (egraph_rel_insert(db, t_cost, row, 2, &changed) != EGRAPH_OK) die("ins cost");
    }
    if (egraph_rel_rebuild(db, &changed) != EGRAPH_OK) die("rebuild db");

    uint8_t *db_bytes = NULL;
    size_t db_len = 0;
    if (egraph_rel_save_snapshot(db, &db_bytes, &db_len) != EGRAPH_OK || !db_bytes) die("save db");

    EGraphRoView *ro_db = NULL;
    if (egraph_ro_open(db_bytes, db_len, 1, &ro_db) != EGRAPH_OK || !ro_db) die("egraph_ro_open EGRPH03");
    if (egraph_ro_table_count(ro_db) != 1 || egraph_ro_total_rows(ro_db) != 200) die("ro_db counts");

    size_t tidx = 999;
    uint32_t live = 0, cell = 0;
    if (egraph_ro_find_table(ro_db, "cost", &tidx, &live) != EGRAPH_OK || tidx != 0 || live != 200) {
        die("ro_find_table failed");
    }
    if (egraph_ro_read_cell(ro_db, tidx, 1, 42, &cell) != EGRAPH_OK || cell != 1042) {
        die("ro_read_cell failed");
    }
    egraph_ro_close(ro_db);
    egraph_bytes_free(db_bytes, db_len);
    egraph_rel_free(db);

    printf("C99_G24_RO_VIEW_BRANCH_CUT_OK cost=%.1f cuts=%zu ro_rows=%u cell=%u\n",
           bc_rep.cost, bc_rep.cycle_cuts_added, live, cell);
    return 0;
}
