#include "egraph.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void die(const char *msg) {
    fprintf(stderr, "C99_G22_FAIL: %s\n", msg);
    exit(1);
}

int main(void) {
    /* 1. Exact Hardware-Aware Dual-Stream TMA + TensorCore + 0-Spill Register Schedule */
    EGraphHandle *h = egraph_new();
    if (!h) die("egraph_new");

    /* ops: 0=Input, 1=TMA(S0), 2=TC_Fast(S1, high regs), 3=TC_Bal(S1, 0-spill), 4=Epilogue(in-place) */
    EGraphId inp = egraph_add_node(h, 0, 0, NULL, 0);
    EGraphId tma0 = egraph_add_node(h, 1, 0, &inp, 1);
    EGraphId tma1 = egraph_add_node(h, 1, 0, &tma0, 1);
    EGraphId c0_ch[2] = { tma0, inp };
    EGraphId tc0_f = egraph_add_node(h, 2, 0, c0_ch, 2);
    EGraphId tc0_b = egraph_add_node(h, 3, 0, c0_ch, 2);
    egraph_union(h, tc0_f, tc0_b);
    EGraphId c1_ch[2] = { tma1, tc0_f };
    EGraphId tc1_f = egraph_add_node(h, 2, 0, c1_ch, 2);
    EGraphId tc1_b = egraph_add_node(h, 3, 0, c1_ch, 2);
    egraph_union(h, tc1_f, tc1_b);
    EGraphId epi = egraph_add_node(h, 4, 0, &tc1_f, 1);
    egraph_rebuild(h);

    EGraphId root = egraph_find(h, epi);
    const double op_costs[5] = { 0.0, 6.0, 8.0, 10.0, 2.0 };
    const uint64_t op_outs[5] = { 64, 64, 64, 64, 64 };
    const uint64_t op_scrs[5] = { 0, 0, 128, 64, 0 };
    const uint32_t op_oregs[5] = { 16, 8, 32, 32, 32 };
    const uint32_t op_sregs[5] = { 0, 8, 128, 40, 16 };
    const uint8_t op_masks[5] = { 0x3, 0x1, 0x2, 0x2, 0x3 };
    const int32_t op_alias[5] = { -1, -1, -1, -1, 0 };

    EGraphHwScheduleConfig cfg;
    egraph_hw_schedule_config_default(&cfg);
    cfg.num_streams = 2;
    cfg.memory_budget = 384;
    cfg.register_budget = 128;

    EGraphHwScheduleResult res;
    if (egraph_extract_hw_schedule(
            h, &root, 1, op_costs, op_outs, op_scrs, op_oregs, op_sregs, op_masks, op_alias, 5, &cfg, &res) != EGRAPH_OK) {
        die("egraph_extract_hw_schedule");
    }
    if (!res.is_exact || res.peak_regs > 128 || fabs(res.makespan - 28.0) > 1e-6) {
        die("unexpected hw schedule metrics");
    }
    double ms = res.makespan;
    uint32_t pregs = res.peak_regs;
    egraph_hw_schedule_result_free(&res);

    /* 2. Cross-Boundary EGraph <-> Database Bidirectional Sync */
    EGraphRelDb *db = egraph_rel_new();
    if (!db) die("egraph_rel_new");

    uint32_t t_enode = 0;
    size_t projected = 0;
    if (egraph_hybrid_sync_to_db(h, db, &t_enode, &projected) != EGRAPH_OK || projected < 6) {
        die("egraph_hybrid_sync_to_db");
    }
    uint32_t t_eq = 0;
    if (egraph_rel_add_table(db, "DerivedEq", 2, 2, 0, EGRAPH_REL_MERGE_KEEP_OLD, NULL, NULL, &t_eq) != EGRAPH_OK) {
        die("add DerivedEq");
    }
    uint32_t eq_pair[2] = { egraph_find(h, tma0), egraph_find(h, tma1) };
    if (egraph_rel_insert(db, t_eq, eq_pair, 2, NULL) != EGRAPH_OK) die("ins eq");
    size_t imported = 0;
    if (egraph_hybrid_sync_from_db(h, db, t_eq, &imported) != EGRAPH_OK || imported != 1) {
        die("egraph_hybrid_sync_from_db");
    }
    if (egraph_find(h, tma0) != egraph_find(h, tma1)) die("hybrid union not applied");
    egraph_free(h);

    /* 3. Adaptive Shared-Index Batch Free-Join Runner via C99 ABI */
    uint32_t t_e = 0, t_p0 = 0, t_p1 = 0, t_out = 0;
    if (egraph_rel_add_table(db, "Edge", 2, 2, 0, EGRAPH_REL_MERGE_KEEP_OLD, NULL, NULL, &t_e) != EGRAPH_OK) die("t_e");
    if (egraph_rel_add_table(db, "P0", 2, 2, 0, EGRAPH_REL_MERGE_KEEP_OLD, NULL, NULL, &t_p0) != EGRAPH_OK) die("t_p0");
    if (egraph_rel_add_table(db, "P1", 2, 2, 0, EGRAPH_REL_MERGE_KEEP_OLD, NULL, NULL, &t_p1) != EGRAPH_OK) die("t_p1");
    if (egraph_rel_add_table(db, "Out", 3, 3, 0, EGRAPH_REL_MERGE_KEEP_OLD, NULL, NULL, &t_out) != EGRAPH_OK) die("t_out");

    for (uint32_t i = 0; i < 64; i++) {
        uint32_t er[2] = { i, i + 1 };
        if (egraph_rel_insert(db, t_e, er, 2, NULL) != EGRAPH_OK) die("ins e");
    }
    uint32_t p0r[2] = { 10, 100 };
    uint32_t p1r[2] = { 20, 200 };
    if (egraph_rel_insert(db, t_p0, p0r, 2, NULL) != EGRAPH_OK) die("ins p0");
    if (egraph_rel_insert(db, t_p1, p1r, 2, NULL) != EGRAPH_OK) die("ins p1");

    EGraphRelTerm at_e_terms[2] = { { 0, 0, 0, 0 }, { 0, 1, 0, 0 } };
    EGraphRelTerm at_p_terms[2] = { { 0, 0, 0, 0 }, { 0, 2, 0, 0 } };
    EGraphRelAtom r0_atoms[2] = { { t_e, 2, at_e_terms }, { t_p0, 2, at_p_terms } };
    EGraphRelAtom r1_atoms[2] = { { t_e, 2, at_e_terms }, { t_p1, 2, at_p_terms } };
    EGraphRelActionTerm out_args[3] = { { 0, 0, 0, 0, 0 }, { 0, 1, 0, 0, 0 }, { 0, 2, 0, 0, 0 } };
    EGraphRelRule rules[2] = {
        { 2, r0_atoms, 0, NULL, 0, NULL, t_out, 3, out_args },
        { 2, r1_atoms, 0, NULL, 0, NULL, t_out, 3, out_args },
    };

    int sat = 0;
    size_t iters = 0, matches = 0, hits = 0;
    if (egraph_rel_run_batch_adaptive(db, rules, 2, 4, &sat, &iters, &matches, &hits) != EGRAPH_OK) {
        die("egraph_rel_run_batch_adaptive");
    }
    if (!sat || egraph_rel_row_count(db, t_out) != 2) die("adaptive batch output count");
    egraph_rel_free(db);

    printf("C99_G22_HYBRID_HWSCHED_BATCH_OK (makespan=%.1f peak_regs=%u projected=%zu batch_rows=2)\n",
           ms, pregs, projected);
    return 0;
}
