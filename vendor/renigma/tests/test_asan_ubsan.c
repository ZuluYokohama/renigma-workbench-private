#include "renigma_adaptive_v4.h"
#include "orbitlock_cislunar_v6.h"
#include "veriseam_gate_v3.h"
#include <math.h>
#include <assert.h>

int main(void) {
    /* 1. Exercise Renigma v4.0 Adaptive Core under ASan/UBSan */
    renigma_engine_ctx_t ctx;
    int32_t sectors[12] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5};
    double  roles[12]   = {1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1};
    renigma_objective_cfg_t cfg;
    renigma_default_objective(RENIGMA_VALUE_SHARPE_CALMAR, &cfg);

    int rc = renigma_engine_init(&ctx, 12, 6, sectors, roles, &cfg);
    assert(rc == 0);

    double mat[40 * 12];
    for (int t = 0; t < 40; ++t) {
        for (int i = 0; i < 12; ++i) {
            mat[t * 12 + i] = 0.012 * sin(0.35 * (double)t + 0.5 * (double)i) + 0.004 * roles[i];
        }
    }
    double eq[41];
    double ph[40];
    renigma_walkforward_summary_t sum;
    rc = renigma_run_walkforward(&ctx, mat, 40, eq, ph, &sum);
    assert(rc == 0);
    assert(sum.final_index > 50.0 && sum.final_index < 500.0);

    /* 2. Exercise OrbitLock v6.0 under ASan/UBSan */
    orbitlock_env_t env;
    orbitlock_default_env(&env);
    double s0[6] = {380000.0, 12000.0, 4000.0, -0.25, 0.85, 0.12};
    double s1[6] = {0};
    uint32_t flags = 0, steps = 0;
    rc = orbitlock_propagate_ks(&env, 0.0, 600.0, s0, s1, &flags, &steps);
    assert(rc == 0);

    /* 3. Exercise VeriSeam v3.0 under ASan/UBSan */
    veriseam_ctx_t vctx;
    veriseam_cfg_t vcfg;
    veriseam_default_cfg(&vcfg);
    veriseam_ctx_init(&vctx, &vcfg);

    veriseam_model_pkt_t pkts[4];
    for (int m = 0; m < 4; ++m) {
        for (int d = 0; d < VERISEAM_STALK_DIM; ++d) {
            pkts[m].stalk[d] = 0.5 + 0.001 * (double)m;
            pkts[m].s_uu_diag[d] = 1.0;
        }
        for (int e = 0; e < VERISEAM_EVID_DIM; ++e) {
            pkts[m].evid_sig[e] = (e == (m % VERISEAM_EVID_DIM)) ? 1.0 : 0.1;
        }
        pkts[m].doc_lineage_mask = (1ULL << m);
        pkts[m].authority_tier = 2;
        pkts[m].model_id = (uint32_t)m;
    }
    veriseam_receipt_t vrec;
    rc = veriseam_solve_v3(&vctx, pkts, 4, &vrec);
    assert(rc == 0);
    assert(vrec.held_for_human == 0);

    return 0;
}
