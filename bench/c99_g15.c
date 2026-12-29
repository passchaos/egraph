/* Strict C99 dynamic-link smoke for G15 peak-memory in-place & multi-stream ABI. */
#include "egraph.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    EGraphHandle *h = egraph_new();
    assert(h != NULL);
    const EGraphId input = egraph_add_node(h, 0, 0, NULL, 0);
    const EGraphId c_in[] = {input};
    const EGraphId a = egraph_add_node(h, 1, 0, c_in, 1);
    const EGraphId b = egraph_add_node(h, 2, 0, c_in, 1);
    const EGraphId c_ab[] = {a, b};
    const EGraphId root = egraph_add_node(h, 3, 0, c_ab, 2);
    assert(root != EGRAPH_INVALID_ID);
    (void)egraph_rebuild(h);

    const double costs[] = {0.0, 3.0, 4.0, 2.0};
    const uint64_t outputs[] = {64, 64, 64, 64};
    const uint64_t scratches[] = {0, 0, 32, 0};
    const int32_t aliases[] = {-1, 0, 0, 0};

    EGraphPeakMemoryConfig cfg;
    egraph_peak_memory_config_default(&cfg);
    cfg.memory_budget = 256;
    cfg.num_streams = 1;
    cfg.allow_in_place = 1;

    EGraphPeakMemoryResult serial = {0};
    assert(egraph_extract_peak_memory(h, &root, 1, costs, outputs, scratches, aliases, 4, &cfg, &serial) == EGRAPH_OK);
    assert(serial.is_exact == 1 && serial.num_nodes == 4 && serial.num_roots == 1);
    assert(serial.makespan == 9.0 && serial.total_cost == 9.0 && serial.peak_bytes == 160);
    assert(serial.schedule != NULL && serial.starts != NULL && serial.finishes != NULL && serial.streams != NULL && serial.alias_inputs != NULL);
    egraph_peak_memory_result_free(&serial);

    cfg.num_streams = 2;
    EGraphPeakMemoryResult conc = {0};
    assert(egraph_extract_peak_memory(h, &root, 1, costs, outputs, scratches, aliases, 4, &cfg, &conc) == EGRAPH_OK);
    assert(conc.is_exact == 1 && conc.num_nodes == 4);
    assert(conc.makespan == 6.0 && conc.total_cost == 9.0 && conc.peak_bytes == 224);
    egraph_peak_memory_result_free(&conc);

    /* Tight memory budget returns EGRAPH_ERR_INFEASIBLE_BUDGET */
    cfg.memory_budget = 64;
    EGraphPeakMemoryResult infeas = {0};
    assert(egraph_extract_peak_memory(h, &root, 1, costs, outputs, scratches, aliases, 4, &cfg, &infeas) == EGRAPH_ERR_INFEASIBLE_BUDGET);
    assert(infeas.nodes == NULL && infeas.num_nodes == 0);

    /* Tight state cap returns EGRAPH_ERR_SEARCH_LIMIT (never false infeasibility) */
    cfg.memory_budget = 256;
    cfg.max_states = 1;
    EGraphPeakMemoryResult capped = {0};
    assert(egraph_extract_peak_memory(h, &root, 1, costs, outputs, scratches, aliases, 4, &cfg, &capped) == EGRAPH_ERR_SEARCH_LIMIT);

    /* Invalid stream count returns EGRAPH_ERR_INVALID_ARGS */
    cfg.num_streams = 0;
    assert(egraph_extract_peak_memory(h, &root, 1, costs, outputs, scratches, aliases, 4, &cfg, &capped) == EGRAPH_ERR_INVALID_ARGS);

    egraph_free(h);
    puts("C99_G15_PEAK_STREAM_OK");
    return 0;
}
