#include "egraph.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void die(const char *msg) {
    fprintf(stderr, "C99_G20_FAIL: %s\n", msg);
    exit(1);
}

int main(void) {
    EGraphRelDb *db = egraph_rel_new();
    if (!db) die("egraph_rel_new");

    uint32_t t_leaf = 0, t_heavy = 0, t_cheap = 0, t_join = 0, t_cost = 0;
    if (egraph_rel_add_table(db, "Leaf", 2, 1, 0x2u, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_leaf) != EGRAPH_OK) die("t_leaf");
    if (egraph_rel_add_table(db, "Heavy", 2, 1, 0x3u, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_heavy) != EGRAPH_OK) die("t_heavy");
    if (egraph_rel_add_table(db, "Cheap", 2, 1, 0x3u, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_cheap) != EGRAPH_OK) die("t_cheap");
    if (egraph_rel_add_table(db, "Join", 3, 2, 0x7u, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_join) != EGRAPH_OK) die("t_join");
    if (egraph_rel_add_table(db, "LatCost", 2, 1, 0x0u, EGRAPH_REL_MERGE_MIN, NULL, NULL, &t_cost) != EGRAPH_OK) die("t_cost");

    uint32_t x = egraph_rel_make_id(db);
    uint32_t s = egraph_rel_make_id(db);
    uint32_t s2 = egraph_rel_make_id(db);
    uint32_t root = egraph_rel_make_id(db);
    uint32_t r_leaf[2] = {1u, x};
    uint32_t r_heavy[2] = {x, s};
    uint32_t r_cheap[2] = {x, s2};
    uint32_t r_join[3] = {s, s, root};
    uint32_t r_cost[2] = {x, 2u};
    if (egraph_rel_insert(db, t_leaf, r_leaf, 2, NULL) != EGRAPH_OK) die("ins leaf");
    if (egraph_rel_insert(db, t_heavy, r_heavy, 2, NULL) != EGRAPH_OK) die("ins heavy");
    if (egraph_rel_insert(db, t_cheap, r_cheap, 2, NULL) != EGRAPH_OK) die("ins cheap");
    if (egraph_rel_insert(db, t_join, r_join, 3, NULL) != EGRAPH_OK) die("ins join");
    if (egraph_rel_insert(db, t_cost, r_cost, 2, NULL) != EGRAPH_OK) die("ins cost");
    if (egraph_rel_union(db, root, s2, NULL) != EGRAPH_OK) die("union");
    if (egraph_rel_rebuild(db, NULL) != EGRAPH_OK) die("rebuild");

    /* 1. Streaming EGRPH03 save + verify + 1-bit tamper rejection + zero-spike load */
    uint8_t *bytes = NULL;
    size_t len = 0;
    if (egraph_rel_save_snapshot(db, &bytes, &len) != EGRAPH_OK || !bytes || len == 0) die("save EGRPH03");
    if (egraph_verify_snapshot(bytes, len) != EGRAPH_OK) die("verify EGRPH03");

    bytes[len / 2] ^= 0x01u;
    if (egraph_verify_snapshot(bytes, len) != EGRAPH_ERR_INVALID_SNAPSHOT) die("tamper not rejected");
    bytes[len / 2] ^= 0x01u;

    EGraphRelDb *loaded = NULL;
    if (egraph_rel_load_snapshot(bytes, len, &loaded) != EGRAPH_OK || !loaded) die("load EGRPH03");
    egraph_bytes_free(bytes, len);

    /* 2. Extract Tree (cost 13) vs Exact Shared-DAG (cost 8, or 10 with lattice cost table) */
    uint32_t canon_root = egraph_rel_find(loaded, root);
    EGraphRelTermSpec specs[4] = {
        {t_leaf, 255, 255, 0, 1.0},
        {t_heavy, 255, 255, 0, 6.0},
        {t_cheap, 255, 255, 0, 12.0},
        {t_join, 255, 255, 0, 1.0},
    };
    EGraphRelExtractReport tree_rep = {0, 0, 0, 0};
    EGraphRelExtractReport dag_rep = {0, 0, 0, 0};
    EGraphRelExtractReport lat_rep = {0, 0, 0, 0};
    if (egraph_rel_extract_dag(loaded, specs, 4, &canon_root, 1, 0, EGRAPH_INVALID_ID, &tree_rep) != EGRAPH_OK) die("tree extract");
    if (egraph_rel_extract_dag(loaded, specs, 4, &canon_root, 1, 1, EGRAPH_INVALID_ID, &dag_rep) != EGRAPH_OK) die("dag extract");
    if (egraph_rel_extract_dag(loaded, specs, 4, &canon_root, 1, 1, t_cost, &lat_rep) != EGRAPH_OK) die("lattice extract");

    if (fabs(tree_rep.total_cost - 13.0) > 1e-9 || fabs(dag_rep.total_cost - 8.0) > 1e-9 ||
        fabs(lat_rep.total_cost - 10.0) > 1e-9 || !dag_rep.is_exact) {
        die("unexpected extraction costs");
    }

    egraph_rel_free(loaded);
    egraph_rel_free(db);
    printf("C99_G20_EGRPH03_EXTRACT_OK (bytes=%zu tree=%.0f dag=%.0f lat_dag=%.0f)\n",
           len, tree_rep.total_cost, dag_rep.total_cost, lat_rep.total_cost);
    return 0;
}
