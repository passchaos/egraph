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
    /* 1. Guard-Certified EGPRF02 Proof Export + Zero-Trust Verification via C99 ABI */
    EGraphRelDb *pdb = egraph_rel_new();
    if (!pdb) die("egraph_rel_new");
    if (egraph_rel_enable_proofs(pdb) != EGRAPH_OK) die("egraph_rel_enable_proofs");

    uint32_t t_num = 0;
    if (egraph_rel_add_table(pdb, "Num", 2, 1, 0x2, EGRAPH_REL_MERGE_UNION_VAL, NULL, NULL, &t_num) != EGRAPH_OK) {
        die("add Num");
    }
    if (egraph_rel_register_proof_table(pdb, t_num, 0, 1, 0, 0) != EGRAPH_OK) {
        die("register proof table");
    }

    uint32_t a = egraph_rel_make_id(pdb);
    uint32_t b = egraph_rel_make_id(pdb);
    int changed = 0;
    uint32_t r1[2] = { 16, a };
    uint32_t r2[2] = { 1, b };
    if (egraph_rel_insert(pdb, t_num, r1, 2, &changed) != EGRAPH_OK) die("insert r1");
    if (egraph_rel_insert(pdb, t_num, r2, 2, &changed) != EGRAPH_OK) die("insert r2");
    if (egraph_rel_rebuild(pdb, &changed) != EGRAPH_OK) die("rebuild");

    int merged = 0;
    if (egraph_rel_union_rule(pdb, a, b, "div-self@guard:0123456789abcdef", &merged) != EGRAPH_OK || !merged) {
        die("union_rule guard");
    }
    if (egraph_rel_rebuild(pdb, &changed) != EGRAPH_OK) die("rebuild after union");

    uint8_t *proof_bytes = NULL;
    size_t proof_len = 0;
    if (egraph_rel_export_proof(pdb, a, b, &proof_bytes, &proof_len) != EGRAPH_OK || !proof_bytes || proof_len == 0) {
        die("export_proof");
    }
    size_t steps = 0, guard_steps = 0;
    if (egraph_verify_guard_proof_cert(proof_bytes, proof_len, &steps, &guard_steps) != EGRAPH_OK) {
        die("verify_guard_proof_cert");
    }
    if (steps == 0 || guard_steps != 1) die("expected 1 guard step");
    egraph_bytes_free(proof_bytes, proof_len);
    egraph_rel_free(pdb);

    /* 2. Subsumption-Aware EGRPH04 Delta-Snapshot Save & Apply via C99 ABI */
    EGraphRelDb *db = egraph_rel_new();
    if (!db) die("rel_new db");
    uint32_t t_edge = 0, t_cost = 0;
    if (egraph_rel_add_table(db, "edge", 2, 2, 0x0, EGRAPH_REL_MERGE_OVERWRITE, NULL, NULL, &t_edge) != EGRAPH_OK) die("add edge");
    if (egraph_rel_add_table(db, "cost", 2, 1, 0x0, EGRAPH_REL_MERGE_MIN, NULL, NULL, &t_cost) != EGRAPH_OK) die("add cost");

    for (uint32_t i = 0; i < 600; ++i) {
        uint32_t er[2] = { i, i + 1 };
        uint32_t cr[2] = { i, 500 + (i % 50) };
        if (egraph_rel_insert(db, t_edge, er, 2, &changed) != EGRAPH_OK) die("ins edge");
        if (egraph_rel_insert(db, t_cost, cr, 2, &changed) != EGRAPH_OK) die("ins cost");
    }
    if (egraph_rel_rebuild(db, &changed) != EGRAPH_OK) die("rebuild base");

    uint8_t *base_bytes = NULL;
    size_t base_len = 0;
    if (egraph_rel_save_snapshot(db, &base_bytes, &base_len) != EGRAPH_OK || !base_bytes) die("save base");

    /* Mutate 10 rows (4 subsumed) + 3 lattice tightenings */
    for (uint32_t k = 0; k < 10; ++k) {
        uint32_t er[2] = { 1000 + k, 2000 + k };
        if (egraph_rel_insert(db, t_edge, er, 2, &changed) != EGRAPH_OK) die("ins delta edge");
        if (k < 4) {
            int sub = 0;
            if (egraph_rel_subsume_key(db, t_edge, er, 2, &sub) != EGRAPH_OK) die("subsume");
        }
    }
    for (uint32_t k = 0; k < 3; ++k) {
        uint32_t cr[2] = { k, 7 };
        if (egraph_rel_insert(db, t_cost, cr, 2, &changed) != EGRAPH_OK) die("tighten cost");
    }
    if (egraph_rel_rebuild(db, &changed) != EGRAPH_OK) die("rebuild mutated");

    uint8_t *delta_bytes = NULL;
    size_t delta_len = 0;
    if (egraph_rel_save_delta_snapshot(db, base_bytes, base_len, 1, &delta_bytes, &delta_len) != EGRAPH_OK || !delta_bytes) {
        die("save delta");
    }
    if (delta_len * 5 >= base_len) die("delta not compact");

    EGraphRelDb *restored = NULL;
    if (egraph_rel_load_snapshot(base_bytes, base_len, &restored) != EGRAPH_OK || !restored) die("load base");
    size_t added = 0, muts = 0;
    if (egraph_rel_apply_delta_snapshot(restored, base_bytes, base_len, delta_bytes, delta_len, &added, &muts) != EGRAPH_OK) {
        die("apply delta");
    }
    if (added != 9 || muts != 3) die("unexpected delta apply counts");
    if (egraph_rel_row_count(restored, t_edge) != 606) die("unexpected restored edge row count");
    if (egraph_rel_row_count(restored, t_cost) != 600) die("unexpected restored cost row count");
    egraph_rel_free(restored);
    egraph_bytes_free(delta_bytes, delta_len);
    egraph_bytes_free(base_bytes, base_len);
    egraph_rel_free(db);

    /* 3. Incremental Cost-Delta Re-Extraction via C99 ABI (32L ML Diamond DAG) */
    EGraphHandle *eg = egraph_new();
    if (!eg) die("egraph_new");
    const size_t layers = 32;
    const size_t num_ops = 1 + layers * 4;
    double *costs = (double *)calloc(num_ops, sizeof(double));
    if (!costs) die("calloc costs");
    costs[0] = 1.0;

    EGraphId prev = egraph_add_node(eg, 0, 0, NULL, 0);
    for (size_t l = 0; l < layers; ++l) {
        uint16_t base = (uint16_t)(1 + l * 4);
        costs[base] = 3.0;
        costs[base + 1] = 4.0;
        costs[base + 2] = 2.0;
        costs[base + 3] = 7.5;
        EGraphId left = egraph_add_node(eg, base, 0, &prev, 1);
        EGraphId right = egraph_add_node(eg, (uint16_t)(base + 1), 0, &prev, 1);
        EGraphId pair[2] = { left, right };
        EGraphId unfused = egraph_add_node(eg, (uint16_t)(base + 2), 0, pair, 2);
        EGraphId fused = egraph_add_node(eg, (uint16_t)(base + 3), 0, &prev, 1);
        (void)egraph_union(eg, unfused, fused);
        prev = unfused;
    }
    (void)egraph_rebuild(eg);

    double total_cost = 0.0;
    size_t num_segs = 0;
    EGraphIncrCache *cache = egraph_incr_create(eg, &prev, 1, costs, num_ops, &total_cost, &num_segs);
    if (!cache || num_segs != layers + 1) die("egraph_incr_create");

    /* Flip layer 16 fused kernel from 7.5 -> 12.0 (unfused 9.0 wins! +1.5 delta) */
    uint32_t dirty_op = (uint32_t)(1 + 16 * 4 + 3);
    costs[dirty_op] = 12.0;
    double updated_cost = 0.0;
    size_t dirty_segs = 0, clean_segs = 0;
    if (egraph_incr_update_op_costs(cache, eg, costs, num_ops, &dirty_op, 1, &updated_cost, &dirty_segs, &clean_segs) != EGRAPH_OK) {
        die("egraph_incr_update_op_costs");
    }
    if (dirty_segs != 1 || clean_segs != layers) die("expected 1 dirty / 32 clean segs");
    if (fabs(updated_cost - (total_cost + 1.5)) > 1e-9) die("cost mismatch after incremental delta");

    egraph_incr_destroy(cache);
    free(costs);
    egraph_free(eg);

    printf("C99_G23_GUARD_INCR_DELTA_OK guard_steps=%zu delta_bytes=%zu segs=%zu dirty=%zu clean=%zu\n",
           guard_steps, delta_len, num_segs, dirty_segs, clean_segs);
    return 0;
}
