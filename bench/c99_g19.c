#include "egraph.h"
#include <stdio.h>
#include <stdlib.h>

static void die(const char *msg) {
    fprintf(stderr, "C99_G19_FAIL: %s\n", msg);
    exit(1);
}

static uint32_t gcd_merge(void *ctx, uint32_t a, uint32_t b) {
    size_t *calls = (size_t *)ctx;
    if (calls) (*calls)++;
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

typedef struct QueryAcc {
    size_t count;
    uint64_t checksum;
} QueryAcc;

static void on_row(void *ctx, const uint32_t *bindings, size_t num_vars) {
    QueryAcc *acc = (QueryAcc *)ctx;
    acc->count++;
    for (size_t i = 0; i < num_vars; ++i) {
        acc->checksum += bindings[i];
    }
}

int main(void) {
    EGraphRelDb *db = egraph_rel_new();
    if (!db) die("egraph_rel_new");

    /* 1. Custom C semilattice callback (GCD alignment propagation) */
    size_t merge_calls = 0;
    uint32_t t_align = 0;
    if (egraph_rel_add_table(db, "Align", 2, 1, 0, EGRAPH_REL_MERGE_CUSTOM, gcd_merge, &merge_calls, &t_align) != EGRAPH_OK) {
        die("add Align");
    }
    int changed = 0;
    uint32_t r1[2] = {7u, 128u};
    uint32_t r2[2] = {7u, 96u};
    if (egraph_rel_insert(db, t_align, r1, 2, &changed) != EGRAPH_OK || !changed) die("insert r1");
    if (egraph_rel_insert(db, t_align, r2, 2, &changed) != EGRAPH_OK || !changed) die("insert r2");
    uint32_t out_row[2] = {0, 0};
    int found = 0;
    uint32_t key7[1] = {7u};
    if (egraph_rel_lookup(db, t_align, key7, 1, out_row, 2, &found) != EGRAPH_OK || !found || out_row[1] != 32u || merge_calls == 0) {
        die("custom gcd merge check");
    }

    /* 2. Packed interval lattice fixpoint via C99 declarative rules */
    uint32_t t_shift = 0, t_range = 0;
    if (egraph_rel_add_table(db, "Shift", 3, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_shift) != EGRAPH_OK) die("add Shift");
    if (egraph_rel_add_table(db, "Range", 2, 1, 0, EGRAPH_REL_MERGE_INTERVAL_JOIN, NULL, NULL, &t_range) != EGRAPH_OK) die("add Range");
    uint32_t s0[3] = {0u, 1u, egraph_pack_interval(1, 2)};
    uint32_t s1[3] = {2u, 1u, egraph_pack_interval(0, 8)};
    uint32_t rg0[2] = {0u, egraph_pack_interval(1, 3)};
    uint32_t rg2[2] = {2u, egraph_pack_interval(10, 12)};
    if (egraph_rel_insert(db, t_shift, s0, 3, NULL) != EGRAPH_OK) die("ins s0");
    if (egraph_rel_insert(db, t_shift, s1, 3, NULL) != EGRAPH_OK) die("ins s1");
    if (egraph_rel_insert(db, t_range, rg0, 2, NULL) != EGRAPH_OK) die("ins rg0");
    if (egraph_rel_insert(db, t_range, rg2, 2, NULL) != EGRAPH_OK) die("ins rg2");

    EGraphRelTerm rt_range[2] = {{0, 0, 0, 0}, {0, 1, 0, 0}};
    EGraphRelTerm rt_shift[3] = {{0, 0, 0, 0}, {0, 2, 0, 0}, {0, 3, 0, 0}};
    EGraphRelAtom rule_atoms[2] = {
        {t_range, 2, rt_range},
        {t_shift, 3, rt_shift},
    };
    EGraphRelActionTerm rule_args[2] = {
        {EGRAPH_REL_ATERM_VAR, 2, 0, 0, 0},
        {EGRAPH_REL_ATERM_INTERVAL_ADD_VARS, 1, 3, 0, 0},
    };
    EGraphRelRule rule = {2, rule_atoms, 0, NULL, 0, NULL, t_range, 2, rule_args};
    int sat = 0;
    size_t iters = 0;
    if (egraph_rel_run_rules(db, &rule, 1, 16, &sat, &iters) != EGRAPH_OK || !sat) die("run interval rule");
    uint32_t k1[1] = {1u};
    if (egraph_rel_lookup(db, t_range, k1, 1, out_row, 2, &found) != EGRAPH_OK || !found ||
        egraph_unpack_interval_lo(out_row[1]) != 2 || egraph_unpack_interval_hi(out_row[1]) != 20) {
        die("interval join fixpoint mismatch");
    }

    /* 3. Adaptive 5-Way Skewed FreeJoin (70k rows -> 64 exact matches!) directly from C99 */
    uint32_t t_tensor = 0, t_layout = 0, t_dim = 0, t_func = 0, t_hot = 0;
    if (egraph_rel_add_table(db, "Tensor", 2, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_tensor) != EGRAPH_OK) die("t_tensor");
    if (egraph_rel_add_table(db, "Layout", 2, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_layout) != EGRAPH_OK) die("t_layout");
    if (egraph_rel_add_table(db, "Dim", 2, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_dim) != EGRAPH_OK) die("t_dim");
    if (egraph_rel_add_table(db, "FuncTarget", 2, 1, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_func) != EGRAPH_OK) die("t_func");
    if (egraph_rel_add_table(db, "HotKernel", 2, 2, 0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_hot) != EGRAPH_OK) die("t_hot");
    for (uint32_t i = 0; i < 20000u; ++i) {
        uint32_t tr[2] = {i, (i * 3u) % 5000u};
        uint32_t lr[2] = {i % 5000u, (i * 7u) % 2500u};
        if (egraph_rel_insert(db, t_tensor, tr, 2, NULL) != EGRAPH_OK) die("ins tensor");
        if (egraph_rel_insert(db, t_layout, lr, 2, NULL) != EGRAPH_OK) die("ins layout");
    }
    for (uint32_t i = 0; i < 10000u; ++i) {
        uint32_t dr[2] = {i % 2500u, i};
        uint32_t fr[2] = {i + 100u, i};
        uint32_t hr[2] = {i < 8u ? 999u : (1u + (i % 500u)), i + 100u};
        if (egraph_rel_insert(db, t_dim, dr, 2, NULL) != EGRAPH_OK) die("ins dim");
        if (egraph_rel_insert(db, t_func, fr, 2, NULL) != EGRAPH_OK) die("ins func");
        if (egraph_rel_insert(db, t_hot, hr, 2, NULL) != EGRAPH_OK) die("ins hot");
    }
    EGraphRelTerm qt0[2] = {{0, 4, 0, 0}, {0, 3, 0, 0}};
    EGraphRelTerm qt1[2] = {{0, 3, 0, 0}, {0, 2, 0, 0}};
    EGraphRelTerm qt2[2] = {{0, 2, 0, 0}, {0, 1, 0, 0}};
    EGraphRelTerm qt3[2] = {{0, 0, 0, 0}, {0, 1, 0, 0}};
    EGraphRelTerm qt4[2] = {{1, 0, 0, 999u}, {0, 0, 0, 0}};
    EGraphRelAtom qatoms[5] = {
        {t_tensor, 2, qt0},
        {t_layout, 2, qt1},
        {t_dim, 2, qt2},
        {t_func, 2, qt3},
        {t_hot, 2, qt4},
    };
    QueryAcc acc = {0, 0};
    size_t match_cnt = 0;
    if (egraph_rel_query_free_join(db, qatoms, 5, NULL, 0, NULL, 0, on_row, &acc, &match_cnt) != EGRAPH_OK) die("free_join");
    if (match_cnt != 64u || acc.count != 64u || acc.checksum == 0u) die("skewed 5-way count mismatch");

    /* 4. Deletion, subsumption & invalid args checks */
    int deleted = 0;
    if (egraph_rel_delete_key(db, t_align, key7, 1, &deleted) != EGRAPH_OK || !deleted) die("delete_key");
    if (egraph_rel_row_count(db, t_align) != 0u) die("row_count after delete");
    if (egraph_rel_query_free_join(NULL, qatoms, 5, NULL, 0, NULL, 0, NULL, NULL, NULL) != EGRAPH_ERR_INVALID_ARGS) die("null db rejected");

    egraph_rel_free(db);
    printf("C99_G19_REL_FREEJOIN_OK (gcd=32 interval=[2,20] skew5_matches=%zu)\n", match_cnt);
    return 0;
}
