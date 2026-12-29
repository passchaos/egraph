#include "egraph.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "C99_G21_FAIL: %s\n", msg);
    exit(1);
}

int main(void) {
    /* 1. Exact Multi-Objective Pareto Frontier via egraph_extract_pareto (non-convex 3-point frontier!) */
    EGraphHandle *h = egraph_new();
    if (!h) die("egraph_new");

    /* ops: 0=Input(0,64,0), 1=Fast(10,64,160), 2=MidNonConvex(17,64,96), 3=Slow(20,64,32) */
    EGraphId x = egraph_add_node(h, 0, 0, NULL, 0);
    EGraphId f1 = egraph_add_node(h, 1, 0, &x, 1);
    EGraphId m1 = egraph_add_node(h, 2, 0, &x, 1);
    EGraphId s1 = egraph_add_node(h, 3, 0, &x, 1);
    egraph_union(h, f1, m1);
    egraph_union(h, f1, s1);

    EGraphId f2 = egraph_add_node(h, 1, 0, &f1, 1);
    EGraphId m2 = egraph_add_node(h, 2, 0, &f1, 1);
    EGraphId s2 = egraph_add_node(h, 3, 0, &f1, 1);
    egraph_union(h, f2, m2);
    egraph_union(h, f2, s2);
    egraph_rebuild(h);

    EGraphId root = egraph_find(h, f2);
    const double op_costs[4] = { 0.0, 10.0, 17.0, 20.0 };
    const uint64_t op_outs[4] = { 64, 64, 64, 64 };
    const uint64_t op_scrs[4] = { 0, 160, 96, 32 };
    EGraphParetoConfig pcfg;
    egraph_pareto_config_default(&pcfg);
    EGraphParetoResult pres;
    if (egraph_extract_pareto(h, &root, 1, op_costs, op_outs, op_scrs, NULL, 4, &pcfg, &pres) != EGRAPH_OK) {
        die("egraph_extract_pareto");
    }
    if (!pres.is_complete || pres.num_points != 3) die("expected 3 complete Pareto points");
    if (fabs(pres.points[0].latency - 20.0) > 1e-6 || pres.points[0].peak_bytes != 288) die("pt0");
    if (fabs(pres.points[1].latency - 34.0) > 1e-6 || pres.points[1].peak_bytes != 224) die("pt1 non-convex");
    if (fabs(pres.points[2].latency - 40.0) > 1e-6 || pres.points[2].peak_bytes != 160) die("pt2");
    size_t n_pareto = pres.num_points;
    egraph_pareto_result_free(&pres);
    egraph_free(h);

    /* 2. AcEGraph O(delta) checkpoint / rollback */
    EGraphAcHandle *ac = egraph_ac_new();
    if (!ac) die("egraph_ac_new");
    EGraphId z = egraph_ac_add(ac, 2, 0, NULL, 0);
    if (egraph_ac_register_op(ac, 0, z, EGRAPH_INVALID_ID, 0) != EGRAPH_OK) die("egraph_ac_register_op");
    EGraphId a = egraph_ac_add(ac, 1, 10, NULL, 0);
    EGraphId b = egraph_ac_add(ac, 1, 20, NULL, 0);
    EGraphId pair[2] = { a, b };
    EGraphId ab = egraph_ac_add_ac(ac, 0, pair, 2);
    size_t ac_base = egraph_ac_class_count(ac);
    size_t ac_depth = 0;
    if (egraph_ac_checkpoint(ac, &ac_depth) != EGRAPH_OK || ac_depth != 1) die("ac checkpoint");
    egraph_ac_union(ac, b, z);
    egraph_ac_rebuild(ac);
    if (egraph_ac_find(ac, ab) != egraph_ac_find(ac, a)) die("ac collapse");
    if (egraph_ac_rollback(ac, ac_depth) != EGRAPH_OK) die("ac rollback");
    if (egraph_ac_class_count(ac) != ac_base || egraph_ac_find(ac, ab) == egraph_ac_find(ac, a)) die("ac restored");
    egraph_ac_free(ac);

    /* 3. Relational Database O(delta) checkpoint/rollback + Rule-Indexed EGPRF02 Proof Export */
    EGraphRelDb *db = egraph_rel_new();
    if (!db) die("egraph_rel_new");
    if (egraph_rel_enable_proofs(db) != EGRAPH_OK) die("enable_proofs");

    uint32_t t_num = 0, t_neg = 0, t_cost = 0;
    if (egraph_rel_add_table(db, "Num", 2, 1, 0x2, EGRAPH_REL_MERGE_UNION_VAL, NULL, NULL, &t_num) != EGRAPH_OK) die("t_num");
    if (egraph_rel_add_table(db, "Neg", 2, 1, 0x3, EGRAPH_REL_MERGE_UNION_VAL, NULL, NULL, &t_neg) != EGRAPH_OK) die("t_neg");
    if (egraph_rel_add_table(db, "Cost", 2, 1, 0x0, EGRAPH_REL_MERGE_MIN, NULL, NULL, &t_cost) != EGRAPH_OK) die("t_cost");
    if (egraph_rel_register_proof_table(db, t_num, 0, 1, 0, 0) != EGRAPH_OK) die("reg num");
    if (egraph_rel_register_proof_table(db, t_neg, 2, 1, 255, 0x1) != EGRAPH_OK) die("reg neg");

    uint32_t i1 = egraph_rel_make_id(db);
    uint32_t i2 = egraph_rel_make_id(db);
    uint32_t n1 = egraph_rel_make_id(db);
    uint32_t n2 = egraph_rel_make_id(db);
    uint32_t r0[2] = { 10, i1 }, r1[2] = { 20, i2 }, r2[2] = { i1, n1 }, r3[2] = { i2, n2 }, rc0[2] = { 1, 50 };
    if (egraph_rel_insert(db, t_num, r0, 2, NULL) != EGRAPH_OK) die("ins r0");
    if (egraph_rel_insert(db, t_num, r1, 2, NULL) != EGRAPH_OK) die("ins r1");
    if (egraph_rel_insert(db, t_neg, r2, 2, NULL) != EGRAPH_OK) die("ins r2");
    if (egraph_rel_insert(db, t_neg, r3, 2, NULL) != EGRAPH_OK) die("ins r3");
    if (egraph_rel_insert(db, t_cost, rc0, 2, NULL) != EGRAPH_OK) die("ins rc0");

    /* Speculative checkpoint + rollback test on Database */
    size_t db_depth = 0;
    if (egraph_rel_checkpoint(db, &db_depth) != EGRAPH_OK || db_depth != 1) die("rel checkpoint");
    uint32_t rc_low[2] = { 1, 7 };
    if (egraph_rel_insert(db, t_cost, rc_low, 2, NULL) != EGRAPH_OK) die("ins rc_low");
    if (egraph_rel_union_rule(db, i1, i2, "spec-eq", NULL) != EGRAPH_OK) die("union spec");
    if (egraph_rel_rebuild(db, NULL) != EGRAPH_OK) die("rebuild spec");
    if (egraph_rel_find(db, n1) != egraph_rel_find(db, n2)) die("spec congruence");
    if (egraph_rel_rollback(db, db_depth) != EGRAPH_OK) die("rel rollback");
    if (egraph_rel_find(db, n1) == egraph_rel_find(db, n2)) die("rollback uf");
    uint32_t k1[1] = { 1 }, got[2] = { 0, 0 };
    int found = 0;
    if (egraph_rel_lookup(db, t_cost, k1, 1, got, 2, &found) != EGRAPH_OK || !found || got[1] != 50) die("rollback min");

    /* Committed rule union -> congruence -> EGPRF02 export -> zero-trust verify + tamper reject! */
    if (egraph_rel_union_rule(db, i1, i2, "eq-10-20", NULL) != EGRAPH_OK) die("union rule");
    if (egraph_rel_rebuild(db, NULL) != EGRAPH_OK) die("rebuild");
    uint8_t *pbytes = NULL;
    size_t plen = 0;
    if (egraph_rel_export_proof(db, n1, n2, &pbytes, &plen) != EGRAPH_OK || !pbytes || plen == 0) die("export proof");

    EGraphProofVerifyReport vrep;
    if (egraph_verify_proof_cert(pbytes, plen, &vrep) != EGRAPH_OK) die("verify proof");
    if (vrep.version != 2 || vrep.cong_steps < 1 || vrep.rule_steps < 1) die("proof fields");
    EGraphProofVerifyReport ok_rep = vrep;

    pbytes[plen / 2] ^= 0x01;
    if (egraph_verify_proof_cert(pbytes, plen, &vrep) != EGRAPH_ERR_INVALID_PROOF) die("tamper must fail");
    egraph_bytes_free(pbytes, plen);
    egraph_rel_free(db);

    printf("C99_G21_PARETO_CHECKPOINT_PROOF_OK (pareto=%zu proof_bytes=%zu cong=%zu rules=%zu)\n",
           n_pareto, plen, ok_rep.cong_steps, ok_rep.rule_steps);
    return 0;
}
