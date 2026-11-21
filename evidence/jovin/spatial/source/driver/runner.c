/* Private reproducibility driver. The engine translation unit supplies the
 * integration kernels and static chart test entry points. */
#define NODAL_NO_MAIN
#include "nodal_symplectic_3body.c"

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <inttypes.h>
#include <stdlib.h>

static const bool ALL_PRESENT[3] = {true, true, true};

typedef struct {
    double requested;
    double achieved;
    nodal_atlas_chart_t chart;
    vec3_t q[3];
    vec3_t p[3];
} sample_t;

static sample_t samples[4501];

static void print_number(double value, bool decimal) {
    if (!isfinite(value)) {
        fputs("null", stdout);
    } else if (decimal) {
        printf("%.17g", value);
    } else {
        printf("\"%a\"", value);
    }
}

static void print_vectors(const vec3_t v[3], bool decimal) {
    fputs("[", stdout);
    for (size_t i = 0; i < 3; ++i) {
        fputs(i ? ",[" : "[", stdout);
        print_number(v[i].x, decimal);
        putchar(',');
        print_number(v[i].y, decimal);
        putchar(',');
        print_number(v[i].z, decimal);
        putchar(']');
    }
    putchar(']');
}

static void print_sample(const sample_t *sample, bool decimal) {
    fputs("{\"requested\":", stdout);
    print_number(sample->requested, decimal);
    fputs(",\"achieved\":", stdout);
    print_number(sample->achieved, decimal);
    printf(",\"chart\":%d,\"q\":", sample->chart);
    print_vectors(sample->q, decimal);
    fputs(",\"p\":", stdout);
    print_vectors(sample->p, decimal);
    putchar('}');
}

static sample_t sample_engine(const nodal_symplectic_sram_t *eng) {
    sample_t sample = { .requested = eng->requested_sim_time, .achieved = eng->sim_time, .chart = eng->active_chart };
    memcpy(sample.q, eng->q, sizeof sample.q);
    memcpy(sample.p, eng->p, sizeof sample.p);
    return sample;
}

static void print_counts(const uint64_t counts[4]) {
    printf("[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]",
           counts[0], counts[1], counts[2], counts[3]);
}

static void print_work(const nodal_work_t *work) {
    printf("{");
#define SCALAR(name) printf("\"" #name "\":%" PRIu64 ",", work->name)
#define PER_CHART(name) do { printf("\"" #name "\":"); print_counts(work->name); printf(","); } while (0)
    SCALAR(macro_attempts);
    SCALAR(macro_failures);
    SCALAR(obstruction_pair_checks);
    SCALAR(geometry_eta_evaluations);
    SCALAR(julia_probes);
    SCALAR(julia_iterations);
    SCALAR(energy_evaluations);
    SCALAR(pair_distance_evaluations);
    PER_CHART(trial_steps);
    PER_CHART(accepted_steps);
    PER_CHART(rolled_back_accepted_steps);
    PER_CHART(rejected_steps);
    PER_CHART(capped_overshoots);
    PER_CHART(force_evaluations);
    PER_CHART(pair_interactions);
    PER_CHART(chart_entries);
    printf("\"macro_steps\":");
    print_counts(work->macro_steps);
    printf("}");
#undef SCALAR
#undef PER_CHART
}

static double clock_tolerance(double requested) {
    return fmax(1e-14, 8.0 * DBL_EPSILON * fmax(1.0, fabs(requested)));
}

static bool acceptable_clock(const nodal_symplectic_sram_t *eng, double requested) {
    return fabs(eng->sim_time - requested) <= clock_tolerance(requested);
}

static bool parse_selector(const char *name, nodal_selector_t *selector) {
    if (strcmp(name, "full") == 0) {
        *selector = NODAL_SELECTOR_FULL;
    } else if (strcmp(name, "radius") == 0) {
        *selector = NODAL_SELECTOR_RADIUS;
    } else if (strcmp(name, "geometry") == 0) {
        *selector = NODAL_SELECTOR_GEOMETRY;
    } else if (strcmp(name, "conditional") == 0) {
        *selector = NODAL_SELECTOR_CONDITIONAL;
    } else if (strcmp(name, "cartesian") == 0) {
        *selector = NODAL_SELECTOR_CARTESIAN;
    } else {
        return false;
    }
    return true;
}

static int run_orbit(const char *name, unsigned per_unit, bool checkpoints) {
    nodal_selector_t selector;
    if (!parse_selector(name, &selector)) {
        return 2;
    }
    if (per_unit != 100 && per_unit != 200 && per_unit != 400) {
        return 2;
    }

    nodal_symplectic_sram_t eng = {0};
    nodal_work_t work = {0};
    double mass[3];
    vec3_t q[3], v[3];
    build_kozai_lidov_3d_initial_state(mass, q, v);
    if (!nodal_symplectic_init_3d(&eng, 1.0, mass, q, v, ALL_PRESENT, 0.85, 0.20, 14U)) {
        return 2;
    }
    size_t stored = 0;
    if (checkpoints) {
        samples[stored++] = sample_engine(&eng);
    }
    unsigned failed_at = 0;
    nodal_step_status_t status = NODAL_STEP_OK;
    double max_clock_error = 0.0;
    nodal_timestamp_t start, end;
    if (!nodal_clock_now(&start)) {
        return 2;
    }
    for (unsigned n = 1; n <= 45 * per_unit; ++n) {
        const double target = (double)n / (double)per_unit;
        const double old_time = eng.sim_time;
        status = nodal_symplectic_step_3d(&eng, target - eng.requested_sim_time, selector, NULL, &work);
        if (status != NODAL_STEP_OK || !acceptable_clock(&eng, target) || !(eng.sim_time > old_time)) {
            failed_at = n;
            break;
        }
        max_clock_error = fmax(max_clock_error, fabs(eng.sim_time - target));
        if (checkpoints && n % (per_unit / 100) == 0) {
            samples[stored++] = sample_engine(&eng);
        }
    }
    if (!nodal_clock_now(&end)) {
        return 2;
    }
    printf("{\"per_unit\":%u,\"selector\":\"%s\",\"ok\":%s,\"status\":%d,\"failed_at\":%u,",
           per_unit, name, failed_at ? "false" : "true", (int)status, failed_at);
    printf("\"max_clock_error\":%.17g,\"seconds\":%.17g,\"min_endpoint_pair_distance\":%.17g,",
           max_clock_error, nodal_clock_elapsed(start, end), eng.min_pair_dist_seen);
    printf("\"max_clock_residual_ulps\":%.17g,\"min_stage_pair_distance\":", eng.max_clock_residual_ulps);
    if (isfinite(eng.min_stage_pair_dist_seen)) {
        printf("%.17g,", eng.min_stage_pair_dist_seen);
    } else {
        printf("null,");
    }
    printf("\"max_relative_energy_drift\":%.17g,\"max_angular_momentum_drift\":%.17g,\"work\":",
           eng.max_rel_energy_err, eng.max_abs_L_vec_err);
    print_work(&work);
    printf(",\"final\":");
    sample_t final = sample_engine(&eng);
    print_sample(&final, false);
    if (checkpoints) {
        printf(",\"checkpoints\":[");
        for (size_t n = 0; n < stored; ++n) {
            printf("%s", n ? "," : "");
            print_sample(&samples[n], false);
        }
        printf("]");
    }
    printf("}\n");
    return 0;
}

typedef struct {
    double G;
    double mass[3];
    vec3_t q[3];
    vec3_t p[3];
    double end_time;
} fixture_t;

static bool read_fixture(fixture_t *fixture) {
    if (scanf("%la %la %la %la %la", &fixture->G, &fixture->mass[0], &fixture->mass[1],
              &fixture->mass[2], &fixture->end_time) != 5) {
        return false;
    }
    vec3_t *const matrices[] = { fixture->q, fixture->p };
    for (unsigned a = 0; a < 2; ++a) {
        for (unsigned b = 0; b < 3; ++b) {
            vec3_t *row = &matrices[a][b];
            if (scanf("%la %la %la", &row->x, &row->y, &row->z) != 3) {
                return false;
            }
        }
    }
    return true;
}

static bool init_fixture(nodal_symplectic_sram_t *eng, const fixture_t *fixture) {
    if (!isfinite(fixture->end_time) || fixture->end_time <= 0.0) {
        return false;
    }
    vec3_t v[3];
    for (unsigned i = 0; i < 3; ++i) {
        const double m = fixture->mass[i];
        const vec3_t p = fixture->p[i];
        if (!isfinite(m) || m <= 0.0) {
            return false;
        }
        v[i] = (vec3_t){p.x / m, p.y / m, p.z / m};
    }
    if (!nodal_symplectic_init_3d(eng, fixture->G, fixture->mass, fixture->q, v, ALL_PRESENT, 0.85, 0.20, 14U)) {
        return false;
    }
    /* The comparison starts at the frozen binary positions and momenta. */
    memcpy(eng->p, fixture->p, sizeof eng->p);
    eng->initial_energy = compute_total_energy_3d(eng->grav_G, eng->mass, eng->q, eng->p);
    eng->initial_L = compute_angular_momentum_3d(eng->q, eng->p);
    sync_cartesian_to_permanent_sram(eng);
    return isfinite(eng->initial_energy);
}

static int run_fixture(nodal_atlas_chart_t chart, uint8_t i, uint8_t j, unsigned steps) {
    nodal_symplectic_sram_t eng = {0};
    nodal_work_t work = {0};
    fixture_t fixture;
    if (!steps || i >= j || j >= 3 || (chart != ATLAS_CHART_DEMOCRATIC_3D_Y6 &&
        chart != ATLAS_CHART_KS_SPINOR_4D_N2 && chart != ATLAS_CHART_LOGH_TRIAD_3D_N3) ||
        !read_fixture(&fixture) || !init_fixture(&eng, &fixture)) {
        return 2;
    }
    nodal_step_status_t status = NODAL_STEP_OK;
    unsigned failed_at = 0;
    double max_clock_error = 0.0;
    for (unsigned index = 0; index < steps; ++index) {
        const unsigned n = index + 1;
        const double target = n == steps ? fixture.end_time : fixture.end_time * n / steps;
        const double old_time = eng.sim_time;
        status = nodal_symplectic_step_forced_3d(&eng, target - eng.requested_sim_time, chart, i, j,
                                               NULL, &work, &NODAL_DEFAULT_STEP_LIMITS);
        if (status != NODAL_STEP_OK || !acceptable_clock(&eng, target) || !(eng.sim_time > old_time)) {
            failed_at = n;
            break;
        }
        max_clock_error = fmax(max_clock_error, fabs(eng.sim_time - target));
    }
    printf("{\"ok\":%s,\"status\":%d,\"failed_at\":%u,\"max_clock_error\":%.17g,\"final\":",
           failed_at ? "false" : "true", (int)status, failed_at, max_clock_error);
    sample_t last = sample_engine(&eng);
    print_sample(&last, false);
    printf(",\"work\":");
    print_work(&work);
    printf("}\n");
    return 0;
}


static bool parse_unsigned(const char *text, unsigned *value) {
    if (text[0] < '0' || text[0] > '9') {
        return false;
    }
    char *end = NULL;
    errno = 0;
    const unsigned long parsed = strtoul(text, &end, 10);
    if (errno != 0 || *end != '\0' || parsed > UINT_MAX) {
        return false;
    }
    *value = (unsigned)parsed;
    return true;
}

static int run_workspace_orbit(const char *name, unsigned steps, bool trace) {
    nodal_selector_t selector;
    nodal_symplectic_sram_t eng = {0};
    nodal_work_t work = {0};
    fixture_t fixture;
    char extra;
    if (!steps || !parse_selector(name, &selector) || !read_fixture(&fixture) ||
        scanf(" %c", &extra) != EOF || ferror(stdin) || !init_fixture(&eng, &fixture)) {
        fputs("Invalid spatial parameters or initial state.\n", stderr);
        return 2;
    }

    size_t stored = 0;
    const unsigned stride = 1 + (steps - 1) / 300;
    if (trace) {
        samples[stored++] = sample_engine(&eng);
    }
    unsigned failed_at = 0;
    double max_clock_error = 0.0;
    nodal_step_status_t status = NODAL_STEP_OK;
    nodal_timestamp_t start, end;
    if (!nodal_clock_now(&start)) {
        return 2;
    }
    for (unsigned index = 0; index < steps; ++index) {
        const unsigned n = index + 1;
        const double target = fixture.end_time * ((double)n / (double)steps);
        const double old_time = eng.sim_time;
        status = nodal_symplectic_step_3d(&eng, target - eng.requested_sim_time, selector, NULL, &work);
        if (status != NODAL_STEP_OK || !acceptable_clock(&eng, target) || !(eng.sim_time > old_time)) {
            failed_at = n;
            break;
        }
        max_clock_error = fmax(max_clock_error, fabs(eng.sim_time - target));
        if (trace && (n % stride == 0 || n == steps)) {
            samples[stored++] = sample_engine(&eng);
        }
    }
    if (!nodal_clock_now(&end)) {
        return 2;
    }
    printf("{\"ok\":%s,\"status\":%d,\"failed_at\":%u,\"max_clock_error\":%.17g,",
           failed_at ? "false" : "true", (int)status, failed_at, max_clock_error);
    printf("\"seconds\":%.17g,\"max_clock_residual_ulps\":%.17g,\"min_endpoint_pair_distance\":",
           nodal_clock_elapsed(start, end), eng.max_clock_residual_ulps);
    print_number(eng.min_pair_dist_seen, true);
    fputs(",\"min_stage_pair_distance\":", stdout);
    print_number(eng.min_stage_pair_dist_seen, true);
    fputs(",\"max_relative_energy_drift\":", stdout);
    print_number(eng.max_rel_energy_err, true);
    fputs(",\"max_angular_momentum_drift\":", stdout);
    print_number(eng.max_abs_L_vec_err, true);
    fputs(",\"work\":", stdout);
    print_work(&work);
    fputs(",\"final\":", stdout);
    const sample_t last = sample_engine(&eng);
    print_sample(&last, true);
    if (trace) {
        fputs(",\"checkpoints\":[", stdout);
        for (size_t n = 0; n < stored; ++n) {
            if (n > 0) { putchar(','); }
            print_sample(&samples[n], true);
        }
        putchar(']');
    }
    puts("}");
    return 0;
}

#ifndef NODAL_RUNNER_NO_MAIN
int main(int argc, char **argv) {
    unsigned steps, chart, i, j;
    if ((argc == 4 || argc == 5) && strcmp(argv[1], "orbit") == 0 &&
        parse_unsigned(argv[3], &steps)) {
        if (argc == 4 || strcmp(argv[4], "summary") == 0) {
            return run_workspace_orbit(argv[2], steps, false);
        }
        if (strcmp(argv[4], "trace") == 0) {
            return run_workspace_orbit(argv[2], steps, true);
        }
    }
    if (argc == 5 && strcmp(argv[1], "kozai") == 0 && parse_unsigned(argv[3], &steps) &&
        (strcmp(argv[4], "trace") == 0 || strcmp(argv[4], "timing") == 0)) {
        return run_orbit(argv[2], steps, strcmp(argv[4], "trace") == 0);
    }
    if (argc == 6 && strcmp(argv[1], "forced") == 0 && parse_unsigned(argv[2], &chart) &&
        chart <= ATLAS_CHART_LOGH_TRIAD_3D_N3 && parse_unsigned(argv[3], &i) && i < 3 &&
        parse_unsigned(argv[4], &j) && j < 3 && parse_unsigned(argv[5], &steps)) {
        return run_fixture((nodal_atlas_chart_t)chart, (uint8_t)i, (uint8_t)j, steps);
    }
    fputs("usage: spatial-runner orbit SELECTOR STEPS [trace|summary] | "
          "kozai SELECTOR PER_UNIT trace|timing | forced CHART PAIR_I PAIR_J STEPS\n", stderr);
    return 2;
}
#endif
