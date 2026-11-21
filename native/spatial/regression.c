/* Independent checks for physical landing and chart projection. */
#define NODAL_RUNNER_NO_MAIN
#include "runner.c"

static bool check(bool ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
    }
    return ok;
}

static const fixture_t SMOKE = {
    .G = 1.0,
    .mass = {1.125, 0.75, 1.875},
    .q = {{1.25, -0.625, 0.25}, {0.625, -0.375, 0.5}, {1.875, 0.625, -0.5}},
    .p = {{-0.125, 0.1875, 0.125}, {0.25, 0.0625, -0.125}, {0.0625, 0.25, -0.1875}},
    .end_time = 0.004
};

static double vector_error(vec3_t a, vec3_t b) {
    return v3_norm(v3_sub(a, b));
}

static bool chart_landing(nodal_atlas_chart_t chart) {
    nodal_symplectic_sram_t eng = {0};
    nodal_work_t work = {0};
    nodal_3body_tick_t tick;
    if (!check(init_fixture(&eng, &SMOKE), "landing init failed")) {
        return false;
    }
    const double target = 0.00004;
    const nodal_step_status_t status = nodal_symplectic_step_forced_3d(
        &eng, target, chart, 0U, 1U, &tick, &work, &NODAL_DEFAULT_STEP_LIMITS);
    fprintf(stderr, "landing chart %d status %d time %.17g overshoots %" PRIu64 "\n",
            chart, status, eng.sim_time, work.capped_overshoots[chart]);
    return check(status == NODAL_STEP_OK && eng.requested_sim_time == target &&
                 eng.sim_time > 0.0 && acceptable_clock(&eng, target),
                 "capped chart step missed the physical target") &&
           check(work.capped_overshoots[chart] >= 1U && work.rejected_steps[chart] >= 1U &&
                 work.trial_steps[chart] == work.accepted_steps[chart] + work.rejected_steps[chart],
                 "capped overshoot or root-search work missing");
}

static bool chart_rollback(nodal_atlas_chart_t chart) {
    nodal_symplectic_sram_t eng = {0};
    nodal_work_t work = {0};
    nodal_3body_tick_t tick;
    nodal_step_limits_t limits = NODAL_DEFAULT_STEP_LIMITS;
    limits.ks_cap = 0.00025;
    limits.logh_cap = 0.00025;
    limits.ks_max_steps = 1U;
    limits.logh_max_steps = 1U;
    if (!check(init_fixture(&eng, &SMOKE), "rollback init failed")) {
        return false;
    }
    unsigned char before[sizeof eng];
    memcpy(before, &eng, sizeof eng);
    const nodal_step_status_t status = nodal_symplectic_step_forced_3d(
        &eng, 0.01, chart, 0U, 1U, &tick, &work, &limits);
    fprintf(stderr, "rollback chart %d status %d scratch advances %" PRIu64 "\n",
            chart, status, work.accepted_steps[chart]);
    return check(status != NODAL_STEP_OK && memcmp(before, &eng, sizeof eng) == 0,
                 "failed macrostep leaked scratch state") &&
           check(work.macro_attempts == 1U && work.macro_failures == 1U &&
                 work.accepted_steps[chart] >= 1U && work.force_evaluations[chart] > 0U &&
                 work.pair_interactions[chart] > 0U && work.macro_steps[chart] == 0U,
                 "partial failed macrostep was not counted correctly");
}

static bool ks_roundtrip(void) {
    double max_state_error = 0.0;
    double max_gauge_error = 0.0;
    for (unsigned sign = 0; sign < 2; ++sign) {
        fixture_t state = SMOKE;
        if (sign != 0U) {
            for (unsigned i = 0; i < 3; ++i) {
                state.q[i].x = -state.q[i].x;
                state.p[i].x = -state.p[i].x;
            }
        }
        for (uint8_t i = 0U; i < 3U; ++i) {
            for (uint8_t j = i + 1U; j < 3U; ++j) {
                ks_spinor_chart_sram_t chart = {0};
                vec3_t q[3], p[3];
                ks_spinor_enter_chart(&chart, (uint16_t)NODAL_PERMANENT_SLOTS, i, j,
                                      (uint8_t)(3U - i - j), state.G, state.mass, state.q, state.p);
                ks_spinor_project_to_cartesian(&chart, q, p);
                for (unsigned b = 0; b < 3; ++b) {
                    max_state_error = fmax(max_state_error, vector_error(q[b], state.q[b]));
                    max_state_error = fmax(max_state_error, vector_error(p[b], state.p[b]));
                }
                max_gauge_error = fmax(max_gauge_error, fabs(nodal_ks_bilinear_invariant(chart.u, chart.w)));
            }
        }
    }
    fprintf(stderr, "KS roundtrip %.17g gauge %.17g\n", max_state_error, max_gauge_error);
    return check(max_state_error <= 1e-11 && max_gauge_error <= 1e-11, "KS projection or gauge error");
}

static bool fixed_point(void) {
    const int64_t N = NODAL_Q24_ONE;
    const int64_t samples_q24[] = {-2 * N, -N - 1, -N / 2, -1, 0, 1, N / 3, N - 1, 2 * N};
    for (size_t i = 0; i < sizeof samples_q24 / sizeof samples_q24[0]; ++i) {
        for (size_t j = 0; j < sizeof samples_q24 / sizeof samples_q24[0]; ++j) {
            int64_t product = samples_q24[i] * samples_q24[j];
            int64_t reference = product >= 0 ? product / N : -((-product + N - 1) / N);
            if (!check(nodal_q24_mul(samples_q24[i], samples_q24[j]) == reference, "Q24 multiply rounding")) {
                return false;
            }
        }
    }
    const uint16_t mixed = nodal_julia_escape_q24(N / 2, -N / 3, -N / 2, N / 4);
    const uint16_t reflected = nodal_julia_escape_q24(N / 2, N / 3, -N / 2, -N / 4);
    return check(mixed == NODAL_JULIA_MAX_ITER && reflected == NODAL_JULIA_MAX_ITER &&
                 nodal_julia_escape_q24(2 * N, 0, N / 2, 0) == 1U, "Q24 escape or domain result");
}

/* Smoke-test the branch independently from the frozen Kozai sample. */
static bool selector_ambiguity(void) {
    const fixture_t probe = {
        .G = 1.0,
        .mass = {1.0, 1.0, 2.0},
        .q = {{-0.03, 0.0, 0.0}, {0.03, 0.0, 0.0}, {0.0, 0.14, 0.0}},
        .p = {{0.0, -2.8, 0.0}, {0.0, 2.8, 0.0}, {0.0, 0.0, 0.0}},
        .end_time = 0.0001
    };
    nodal_symplectic_sram_t geometry = {0}, conditional = {0};
    nodal_work_t plain_work = {0}, julia_work = {0};
    if (!check(init_fixture(&geometry, &probe) && init_fixture(&conditional, &probe), "selector init failed")) {
        return false;
    }
    const nodal_step_status_t plain = nodal_symplectic_step_3d(
        &geometry, probe.end_time, NODAL_SELECTOR_GEOMETRY, NULL, &plain_work);
    const nodal_step_status_t julia = nodal_symplectic_step_3d(
        &conditional, probe.end_time, NODAL_SELECTOR_CONDITIONAL, NULL, &julia_work);
    return check(plain == NODAL_STEP_OK && julia == NODAL_STEP_OK &&
                 acceptable_clock(&geometry, probe.end_time) && acceptable_clock(&conditional, probe.end_time),
                 "selector smoke clock") &&
           check(geometry.active_chart == ATLAS_CHART_KS_SPINOR_4D_N2 &&
                 plain_work.geometry_eta_evaluations > 0U && plain_work.julia_probes == 0U &&
                 julia_work.julia_probes == 1U && julia_work.julia_iterations > 0U,
                 "ambiguous geometry did not trigger exactly one conditional raster");
}

int main(void) {
    const bool ks_landed = chart_landing(ATLAS_CHART_KS_SPINOR_4D_N2);
    const bool logh_landed = chart_landing(ATLAS_CHART_LOGH_TRIAD_3D_N3);
    const bool ks_rolled_back = chart_rollback(ATLAS_CHART_KS_SPINOR_4D_N2);
    const bool logh_rolled_back = chart_rollback(ATLAS_CHART_LOGH_TRIAD_3D_N3);
    const bool roundtrip_pass = ks_roundtrip();
    const bool q24_pass = fixed_point();
    const bool selector_pass = selector_ambiguity();
    const bool passed = ks_landed && logh_landed && ks_rolled_back && logh_rolled_back && roundtrip_pass && q24_pass && selector_pass;
    printf("{\"passed\":%s,\"ks_landing\":%s,\"logh_landing\":%s,\"ks_rollback\":%s,"
           "\"logh_rollback\":%s,\"ks_roundtrip\":%s,\"q24\":%s,\"selector_ambiguity\":%s}\n",
           passed ? "true" : "false", ks_landed ? "true" : "false", logh_landed ? "true" : "false",
           ks_rolled_back ? "true" : "false", logh_rolled_back ? "true" : "false",
           roundtrip_pass ? "true" : "false", q24_pass ? "true" : "false", selector_pass ? "true" : "false");
    return passed ? 0 : 1;
}
