#include "egraph.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "C99_G18_FAIL: %s\n", msg);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 2) die("usage: c99_g18 <egprf02_file>");

    FILE *f = fopen(argv[1], "rb");
    if (!f) die("fopen");
    if (fseek(f, 0, SEEK_END) != 0) die("fseek");
    long sz = ftell(f);
    if (sz <= 0) die("ftell");
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) die("malloc");
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) die("fread");
    fclose(f);

    EGraphProofVerifyReport rep;
    int rc = egraph_verify_proof_cert(buf, (size_t)sz, &rep);
    if (rc != EGRAPH_OK) die("egraph_verify_proof_cert failed on valid cert");
    if (rep.version != 2 || rep.terms_checked == 0 || rep.steps_checked == 0 ||
        (rep.ac_steps == 0 && rep.alpha_steps == 0)) {
        die("unexpected report fields");
    }
    EGraphProofVerifyReport ok_rep = rep;

    /* 1-bit tamper MUST fail with EGRAPH_ERR_INVALID_PROOF! */
    buf[sz / 2] ^= 0x01;
    if (egraph_verify_proof_cert(buf, (size_t)sz, &rep) != EGRAPH_ERR_INVALID_PROOF) {
        die("tampered proof was not rejected");
    }

    /* Truncated buffer MUST fail! */
    if (egraph_verify_proof_cert(buf, 12, &rep) != EGRAPH_ERR_INVALID_PROOF) {
        die("truncated proof was not rejected");
    }

    /* Invalid NULL args MUST fail! */
    if (egraph_verify_proof_cert(NULL, 0, &rep) != EGRAPH_ERR_INVALID_ARGS) {
        die("null args not rejected");
    }

    free(buf);
    printf("C99_G18_PROOF_V2_OK (v%u terms=%zu steps=%zu ac=%zu alpha=%zu)\n",
           ok_rep.version, ok_rep.terms_checked, ok_rep.steps_checked, ok_rep.ac_steps, ok_rep.alpha_steps);
    return 0;
}
