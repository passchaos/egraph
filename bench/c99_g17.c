#include "egraph.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void die(const char *msg) {
    fprintf(stderr, "C99_G17_FAIL: %s\n", msg);
    exit(1);
}

int main(void) {
    EGraphAcHandle *ac = egraph_ac_new();
    if (!ac) die("egraph_ac_new");

    /* op 0 = Const, op 1 = Sym, op 2 = Add (AC with identity 0) */
    EGraphId zero = egraph_ac_add(ac, 0, 0, NULL, 0);
    if (zero == EGRAPH_INVALID_ID) die("add zero");
    if (egraph_ac_register_op(ac, 2, zero, EGRAPH_INVALID_ID, 0) != EGRAPH_OK) {
        die("register_op");
    }

    EGraphId leaves[8];
    for (int i = 0; i < 8; i++) {
        leaves[i] = egraph_ac_add(ac, 1, i + 1, NULL, 0);
        if (leaves[i] == EGRAPH_INVALID_ID) die("add leaf");
    }

    /* Flattening + identity stripping + permutation canonicalization! */
    EGraphId left4[5] = {leaves[3], zero, leaves[1], leaves[0], leaves[2]};
    EGraphId right4[4] = {leaves[7], leaves[5], leaves[6], leaves[4]};
    EGraphId s_l = egraph_ac_add_ac(ac, 2, left4, 5);
    EGraphId s_r = egraph_ac_add_ac(ac, 2, right4, 4);
    EGraphId pair[2] = {s_r, s_l};
    EGraphId nested = egraph_ac_add_ac(ac, 2, pair, 2);
    EGraphId direct = egraph_ac_add_ac(ac, 2, leaves, 8);
    if (nested == EGRAPH_INVALID_ID || direct == EGRAPH_INVALID_ID) die("add_ac");
    if (egraph_ac_rebuild(ac) < 0) die("rebuild");
    if (egraph_ac_find(ac, nested) != egraph_ac_find(ac, direct)) {
        die("ac canonical mismatch");
    }
    if (egraph_ac_node_count(ac) == 0 || egraph_ac_class_count(ac) == 0) {
        die("counts");
    }

    /* Extract 1: Balanced binary tree (`max_fused_arity = 1`, cost = 7 * 10 = 70, depth = 4). */
    double op_costs[3] = {0.0, 0.0, 10.0};
    double fused_costs[3] = {INFINITY, INFINITY, 16.0};
    EGraphAcExtractResult bin_res;
    if (egraph_ac_extract_optimal(ac, &direct, 1, op_costs, NULL, 1, 3, &bin_res) != EGRAPH_OK) {
        die("extract binary");
    }
    if (!bin_res.is_exact || fabs(bin_res.total_cost - 70.0) > 1e-9 ||
        bin_res.binary_ac_nodes != 7 || bin_res.fused_ac_nodes != 0 || bin_res.max_depth != 4) {
        die("binary result mismatch");
    }
    egraph_ac_extract_result_free(&bin_res);

    /* Extract 2: Fused 8-way AC kernel (`max_fused_arity = 8`, cost = 16, depth = 2). */
    EGraphAcExtractResult fused_res;
    if (egraph_ac_extract_optimal(ac, &direct, 1, op_costs, fused_costs, 8, 3, &fused_res) != EGRAPH_OK) {
        die("extract fused");
    }
    if (!fused_res.is_exact || fabs(fused_res.total_cost - 16.0) > 1e-9 ||
        fused_res.fused_ac_nodes != 1 || fused_res.binary_ac_nodes != 0 || fused_res.max_depth != 2) {
        die("fused result mismatch");
    }
    egraph_ac_extract_result_free(&fused_res);

    /* Negative invalid-args check. */
    EGraphAcExtractResult bad_res;
    if (egraph_ac_extract_optimal(ac, NULL, 0, op_costs, NULL, 1, 3, &bad_res) != EGRAPH_ERR_INVALID_ARGS) {
        die("invalid args check");
    }

    egraph_ac_free(ac);
    printf("C99_G17_AC_OK\n");
    return 0;
}
