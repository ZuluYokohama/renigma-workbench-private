/*
 * nodal_symplectic_3body.c
 * ============================================================================
 * Zero-Heap C11 Sheaf-Gated Spatial 3D Symplectic 3-Body Integrator (v3.0)
 * with 4D Kustaanheimo-Stiefel (KS) Spinor `N2` & 3D `LogH` `N3` Slots.
 *
 * Upgrades planar 2D Levi-Civita (`R^2 -> R^2`) to the full 4D Kustaanheimo-
 * Stiefel Hopf-fibration spinor chart (`R^4 -> R^3`, Kustaanheimo & Stiefel
 * 1965; Stiefel & Scheifele 1971) over 18-dimensional spatial phase space:
 *
 *   L(u) = [ u1  -u2  -u3   u4 ]      r_x = u1^2 - u2^2 - u3^2 + u4^2
 *          [ u2   u1  -u4  -u3 ]  =>  r_y = 2 (u1 u2 - u3 u4)
 *          [ u3   u4   u1   u2 ]      r_z = 2 (u1 u3 + u2 u4)
 *          [ u4  -u3   u2  -u1 ]      0   = u4 u1 - u3 u2 + u2 u3 - u1 u4
 *
 *   w = 2 L_{1..3}(u)^T p_r,   B(u, w) = u4 w1 - u3 w2 + u2 w3 - u1 w4 == 0
 *   Gamma = ||w||^2 / (8 mu_ij) + ||u||^2 ||pi||^2 / (2 mu_k)
 *           - G m_i m_j + ||u||^2 (p_{0,eff} + V_3B(r(u), rho)) == 0
 *
 * Every splitting flow (Gamma_A, Gamma_B, Gamma_C) commutes identically with
 * the Hopf generator B(u, w), preserving B(u, w) == 0 to machine precision
 * without artificial projection while specializing to planar Levi-Civita
 * (`u3 = u4 = 0`) whenever z == 0 and p_z == 0.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <inttypes.h>
#include <math.h>
#include <time.h>
#include <float.h>
#include <string.h>

#include "nodal_symplectic_abi.h"
#include "nodal_platform_clock.h"

#define NODAL_PI 3.1415926535897932384626433832795

/* Yoshida (1990) 6th-Order Symmetric Explicit Symplectic Composition (Solution A) */
static const double YOSHIDA6_W[7] = {
     0.78451361047755990,
     0.23557321335935699,
    -1.17767998417887001,
     1.31518632068390624,
    -1.17767998417887001,
     0.23557321335935699,
     0.78451361047755990
};

typedef struct {
    double x;
    double y;
    double z;
} vec3_t;

/* Persistent 4D Kustaanheimo-Stiefel Spinor + 3D Jacobi Chart State in Static SRAM */
typedef struct {
    bool     latched;
    uint16_t slot_id;
    uint8_t  body_i;
    uint8_t  body_j;
    uint8_t  body_k;         /* Disjoint 3rd-body spectator: ((mask_i | mask_j) & mask_k) == 0 */
    double   m_i;
    double   m_j;
    double   m_k;
    double   M_ij;           /* m_i + m_j */
    double   M_tot;          /* m_i + m_j + m_k */
    double   mu_ij;          /* m_i * m_j / M_ij */
    double   mu_k;           /* M_ij * m_k / M_tot */
    double   grav_G;
    double   p0_neg_E;       /* Exact zero-shell extended momentum p_0 = -H(entry) */
    vec3_t   R_cm;           /* 3D barycenter position at chart entry */
    vec3_t   P_cm;           /* 3D total conserved linear momentum */
    double   t_in_chart;     /* Physical time elapsed inside current chart */
    double   u[4];           /* 4D KS spinor position: r = L(u) u in R^3 */
    double   w[4];           /* 4D KS conjugate spinor momentum: w = 2 L_{1..3}(u)^T p_r */
    vec3_t   rho;            /* 3D outer Jacobi vector: q_k - R_ij */
    vec3_t   pi;             /* 3D conjugate outer Jacobi momentum */
    double   min_r_sub;      /* Sub-step minimum 3D binary separation observed */
    double   max_abs_bilin;  /* Max |B(u, w)| Hopf bilinear gauge drift observed */
    double   max_spinor_u34; /* Peak |(u_3, u_4)| confirming non-planar 4D spinor activation */
} ks_spinor_chart_sram_t;

/* Persistent 3D Mikkola-Tanikawa Logarithmic-Hamiltonian Triad State in Static SRAM */
typedef struct {
    bool     latched;
    uint16_t slot_id;
    double   p0_neg_E;       /* Exact zero-shell extended momentum p_0 = -H(entry) */
} logh_triad_3d_sram_t;

/* Complete Zero-Heap Static SRAM Footprint of the 3D Symplectic KS Engine */
typedef struct {
    nodal_slot_sram_t      slots[NODAL_MAX_SLOTS];
    char                   names[NODAL_MAX_SLOTS][40];
    int16_t                pair_lut[NODAL_MAX_SLOTS][NODAL_MAX_SLOTS];

    double                 grav_G;
    double                 mass[3];
    vec3_t                 q[3];
    vec3_t                 p[3];
    double                 sim_time;
    double                 requested_sim_time;
    double                 requested_clock_compensation;
    bool                   initialized;
    vec3_t                 initial_com;
    vec3_t                 com_velocity;
    double                 initial_energy;
    vec3_t                 initial_L;

    /* Gate & hysteresis thresholds */
    double                 r_promote_n2;
    double                 r_evict_n2;
    double                 r_promote_n3;
    double                 r_evict_n3;
    double                 coboundary_thresh;
    double                 julia_density_min;
    uint16_t               fatou_lease_ticks;

    nodal_atlas_chart_t    active_chart;
    ks_spinor_chart_sram_t ks_chart;
    logh_triad_3d_sram_t   logh_chart;

    uint32_t               tick_count;
    uint32_t               n2_promotions_total;
    uint32_t               n3_promotions_total;
    uint32_t               evictions_total;
    uint32_t               ancestry_blocks_total;
    uint32_t               tautology_violations_ever;
    uint16_t               peak_active_slots;
    double                 min_pair_dist_seen;
    double                 min_stage_pair_dist_seen;
    double                 max_abs_clock_residual;
    double                 max_clock_residual_ulps;
    double                 max_rel_energy_err;
    double                 max_abs_L_vec_err;
    double                 max_com_drift;
    double                 max_ks_bilinear_err;
    double                 max_spinor_u34_norm;
} nodal_symplectic_sram_t;

typedef struct {
    uint32_t            tick;
    double              sim_time;
    double              requested_sim_time;
    double              clock_residual;
    nodal_atlas_chart_t active_chart;
    nodal_atlas_chart_t attempted_chart;
    uint16_t            total_active_slots;
    uint16_t            active_by_order[4];
    double              min_r;
    double              sheaf_coboundary;
    double              tidal_schur_ratio;
    double              julia_density_q24;
    double              geometry_eta;
    bool                julia_probed;
    double              rel_energy_err;
    double              ks_bilinear_err;
} nodal_3body_tick_t;

typedef enum {
    NODAL_SELECTOR_FULL,
    NODAL_SELECTOR_RADIUS,
    NODAL_SELECTOR_GEOMETRY,
    NODAL_SELECTOR_CONDITIONAL,
    NODAL_SELECTOR_CARTESIAN
} nodal_selector_t;

typedef enum {
    NODAL_STEP_OK,
    NODAL_STEP_BAD_INPUT,
    NODAL_STEP_BAD_STATE,
    NODAL_STEP_CLOCK_LIMIT
} nodal_step_status_t;

typedef struct {
    double ks_cap;
    double logh_cap;
    uint32_t ks_max_steps;
    uint32_t logh_max_steps;
    uint32_t max_root_trials;
    uint32_t max_cap_halvings;
} nodal_step_limits_t;

static const nodal_step_limits_t NODAL_DEFAULT_STEP_LIMITS = {
    .ks_cap = 0.004, .logh_cap = 0.012,
    .ks_max_steps = 40000U, .logh_max_steps = 50000U,
    .max_root_trials = 80U, .max_cap_halvings = 24U,
};

typedef struct {
    uint64_t macro_attempts;
    uint64_t macro_failures;
    uint64_t obstruction_pair_checks;
    uint64_t geometry_eta_evaluations;
    uint64_t julia_probes;
    uint64_t julia_iterations;
    uint64_t energy_evaluations;
    uint64_t pair_distance_evaluations;
    uint64_t trial_steps[4];
    uint64_t accepted_steps[4];
    uint64_t rejected_steps[4];
    uint64_t force_evaluations[4];
    uint64_t pair_interactions[4];
    uint64_t chart_entries[4];
    uint64_t macro_steps[4];
    uint64_t capped_overshoots[4];
    uint64_t rolled_back_accepted_steps[4];
} nodal_work_t;

/* ============================================================================
 * 3D VECTOR, CONSERVATION & OSCULATING KOZAI-LIDOV DIAGNOSTIC HELPERS
 * ============================================================================ */

static inline vec3_t v3_sub(vec3_t a, vec3_t b) {
    return (vec3_t){ a.x - b.x, a.y - b.y, a.z - b.z };
}

static inline vec3_t v3_cross(vec3_t a, vec3_t b) {
    return (vec3_t){
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

static inline double v3_norm2(vec3_t a) {
    return a.x * a.x + a.y * a.y + a.z * a.z;
}

static inline double v3_norm(vec3_t a) {
    return sqrt(v3_norm2(a));
}

static void copy_label(char dst[40], const char *src) {
    uint32_t i = 0U;
    while (i < 39U && src[i] != '\0') {
        dst[i] = src[i];
        ++i;
    }
    dst[i] = '\0';
}

static void format_slot_label(
    char dst[40], const char *prefix, char sep, const char u[40], const char v[40]
) {
    char tmp[40];
    uint32_t p = 0U;
    for (uint32_t i = 0U; prefix[i] != '\0' && p < 38U; ++i) { tmp[p++] = prefix[i]; }
    if (p < 38U) { tmp[p++] = '['; }
    for (uint32_t i = 0U; u[i] != '\0' && p < 38U; ++i) { tmp[p++] = u[i]; }
    if (p < 38U) { tmp[p++] = sep; }
    for (uint32_t i = 0U; v[i] != '\0' && p < 38U; ++i) { tmp[p++] = v[i]; }
    if (p < 39U) { tmp[p++] = ']'; }
    tmp[p] = '\0';
    copy_label(dst, tmp);
}

static bool finite_vec3(vec3_t v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

static bool finite_phase_3d(const vec3_t q[3], const vec3_t p[3]) {
    for (uint8_t i = 0U; i < 3U; ++i) {
        if (!finite_vec3(q[i]) || !finite_vec3(p[i])) {
            return false;
        }
    }
    return true;
}

static double endpoint_min_distance_3d(const vec3_t q[3], nodal_work_t *work) {
    double minimum = INFINITY;
    for (uint8_t i = 0U; i < 3U; ++i) {
        for (uint8_t j = (uint8_t)(i + 1U); j < 3U; ++j) {
            ++work->pair_distance_evaluations;
            double r = v3_norm(v3_sub(q[i], q[j]));
            if (!isfinite(r) || r <= 1e-30) {
                return NAN;
            }
            minimum = fmin(minimum, r);
        }
    }
    return minimum;
}

static inline int64_t double_to_q48_clamped(double x) {
    double scaled = x * (double)NODAL_Q48_ONE;
    if (scaled >= 9.223372036854774e18)  { return INT64_MAX; }
    if (scaled <= -9.223372036854774e18) { return INT64_MIN + 1LL; }
    return (int64_t)llround(scaled);
}

static double compute_total_energy_3d(
    double G, const double m[3], const vec3_t q[3], const vec3_t p[3]
) {
    double T = 0.0;
    for (uint8_t i = 0U; i < 3U; ++i) {
        T += v3_norm2(p[i]) / (2.0 * m[i]);
    }
    double U = 0.0;
    for (uint8_t i = 0U; i < 3U; ++i) {
        for (uint8_t j = (uint8_t)(i + 1U); j < 3U; ++j) {
            double r = v3_norm(v3_sub(q[i], q[j]));
            U += (G * m[i] * m[j]) / fmax(r, 1e-30);
        }
    }
    return T - U;
}

static vec3_t compute_angular_momentum_3d(const vec3_t q[3], const vec3_t p[3]) {
    vec3_t L = { 0.0, 0.0, 0.0 };
    for (uint8_t i = 0U; i < 3U; ++i) {
        vec3_t c = v3_cross(q[i], p[i]);
        L.x += c.x;
        L.y += c.y;
        L.z += c.z;
    }
    return L;
}

static vec3_t compute_barycenter_3d(const double m[3], const vec3_t q[3]) {
    double mtot = m[0] + m[1] + m[2];
    vec3_t rcm = {
        (m[0] * q[0].x + m[1] * q[1].x + m[2] * q[2].x) / mtot,
        (m[0] * q[0].y + m[1] * q[1].y + m[2] * q[2].y) / mtot,
        (m[0] * q[0].z + m[1] * q[1].z + m[2] * q[2].z) / mtot
    };
    return rcm;
}

/* Osculating 3D eccentricity & mutual inclination (deg) of inner binary (0, 1) vs outer k=2 */
static inline void compute_inner_kozai_elements(
    double G, const double m[3], const vec3_t q[3], const vec3_t p[3],
    double *out_ecc, double *out_mutual_inc_deg
) {
    double M01 = m[0] + m[1];
    vec3_t r_in = v3_sub(q[0], q[1]);
    vec3_t v_in = {
        p[0].x / m[0] - p[1].x / m[1],
        p[0].y / m[0] - p[1].y / m[1],
        p[0].z / m[0] - p[1].z / m[1]
    };
    double r_mag = fmax(v3_norm(r_in), 1e-30);
    vec3_t h_in  = v3_cross(r_in, v_in);
    double gm01  = G * M01;
    vec3_t vxh   = v3_cross(v_in, h_in);
    vec3_t e_vec = {
        vxh.x / gm01 - r_in.x / r_mag,
        vxh.y / gm01 - r_in.y / r_mag,
        vxh.z / gm01 - r_in.z / r_mag
    };
    *out_ecc = v3_norm(e_vec);

    vec3_t R01 = {
        (m[0] * q[0].x + m[1] * q[1].x) / M01,
        (m[0] * q[0].y + m[1] * q[1].y) / M01,
        (m[0] * q[0].z + m[1] * q[1].z) / M01
    };
    vec3_t V01 = {
        (p[0].x + p[1].x) / M01,
        (p[0].y + p[1].y) / M01,
        (p[0].z + p[1].z) / M01
    };
    vec3_t rho   = v3_sub(q[2], R01);
    vec3_t v_out = { p[2].x / m[2] - V01.x, p[2].y / m[2] - V01.y, p[2].z / m[2] - V01.z };
    vec3_t h_out = v3_cross(rho, v_out);

    double hin_m  = v3_norm(h_in);
    double hout_m = v3_norm(h_out);
    if (hin_m > 1e-20 && hout_m > 1e-20) {
        double cos_i = (h_in.x * h_out.x + h_in.y * h_out.y + h_in.z * h_out.z) / (hin_m * hout_m);
        if (cos_i > 1.0)  { cos_i = 1.0; }
        if (cos_i < -1.0) { cos_i = -1.0; }
        *out_mutual_inc_deg = acos(cos_i) * (180.0 / NODAL_PI);
    } else {
        *out_mutual_inc_deg = 0.0;
    }
}

static void sync_cartesian_to_permanent_sram(nodal_symplectic_sram_t *eng) {
    for (uint8_t i = 0U; i < 3U; ++i) {
        eng->slots[i].lane_q48[0] = double_to_q48_clamped(eng->q[i].x);
        eng->slots[i].lane_q48[1] = double_to_q48_clamped(eng->q[i].y);
        eng->slots[i].lane_q48[2] = double_to_q48_clamped(eng->q[i].z);
        eng->slots[i].lane_q48[3] = double_to_q48_clamped(v3_norm(eng->q[i]));

        double lz_i = eng->q[i].x * eng->p[i].y - eng->q[i].y * eng->p[i].x;
        eng->slots[3U + i].lane_q48[0] = double_to_q48_clamped(eng->p[i].x);
        eng->slots[3U + i].lane_q48[1] = double_to_q48_clamped(eng->p[i].y);
        eng->slots[3U + i].lane_q48[2] = double_to_q48_clamped(eng->p[i].z);
        eng->slots[3U + i].lane_q48[3] = double_to_q48_clamped(lz_i);
    }
}

/* ============================================================================
 * CHART 0: DEMOCRATIC 3D CARTESIAN YOSHIDA 6TH-ORDER SYMPLECTIC FLOW
 * ============================================================================ */

static bool compute_newtonian_forces_3d(
    double G, const double m[3], const vec3_t q[3], vec3_t F_out[3],
    nodal_work_t *work
) {
    const nodal_atlas_chart_t chart = ATLAS_CHART_DEMOCRATIC_3D_Y6;
    ++work->force_evaluations[chart];
    for (uint8_t i = 0U; i < 3U; ++i) {
        F_out[i] = (vec3_t){ 0.0, 0.0, 0.0 };
    }
    for (uint8_t i = 0U; i < 3U; ++i) {
        for (uint8_t j = (uint8_t)(i + 1U); j < 3U; ++j) {
            vec3_t d   = v3_sub(q[i], q[j]);
            double r2  = v3_norm2(d);
            double r   = sqrt(r2);
            double r3  = r2 * r;
            ++work->pair_interactions[chart];
            if (!isfinite(r3) || r3 < 1e-45) {
                return false;
            }
            double c   = (G * m[i] * m[j]) / r3;
            vec3_t fij = { -c * d.x, -c * d.y, -c * d.z };
            F_out[i].x += fij.x; F_out[i].y += fij.y; F_out[i].z += fij.z;
            F_out[j].x -= fij.x; F_out[j].y -= fij.y; F_out[j].z -= fij.z;
        }
    }
    return true;
}

static bool cartesian_verlet_3d_substep(
    double G, const double m[3], vec3_t q[3], vec3_t p[3], double h,
    nodal_work_t *work
) {
    vec3_t F[3];
    const double half_h = 0.5 * h;
    if (!compute_newtonian_forces_3d(G, m, q, F, work)) {
        return false;
    }
    for (uint8_t i = 0U; i < 3U; ++i) {
        p[i].x += half_h * F[i].x;
        p[i].y += half_h * F[i].y;
        p[i].z += half_h * F[i].z;
        q[i].x += h * (p[i].x / m[i]);
        q[i].y += h * (p[i].y / m[i]);
        q[i].z += h * (p[i].z / m[i]);
    }
    if (!compute_newtonian_forces_3d(G, m, q, F, work)) {
        return false;
    }
    for (uint8_t i = 0U; i < 3U; ++i) {
        p[i].x += half_h * F[i].x;
        p[i].y += half_h * F[i].y;
        p[i].z += half_h * F[i].z;
    }
    return true;
}

static bool cartesian_yoshida6_3d_step(
    double G, const double m[3], vec3_t q[3], vec3_t p[3], double dt,
    nodal_work_t *work
) {
    const nodal_atlas_chart_t chart = ATLAS_CHART_DEMOCRATIC_3D_Y6;
    ++work->trial_steps[chart];
    for (uint8_t s = 0U; s < 7U; ++s) {
        if (!cartesian_verlet_3d_substep(G, m, q, p, YOSHIDA6_W[s] * dt, work)) {
            ++work->rejected_steps[chart];
            return false;
        }
    }
    if (!finite_phase_3d(q, p)) {
        ++work->rejected_steps[chart];
        return false;
    }
    ++work->accepted_steps[chart];
    return true;
}

/* ============================================================================
 * CHART 2 (`N2[Bi~Bj]`): 4D KUSTAANHEIMO-STIEFEL SPINOR + 3D JACOBI FLOW
 *   Hopf map r(u) = L(u) u in R^3:
 *     r_x = u_0^2 - u_1^2 - u_2^2 + u_3^2
 *     r_y = 2 (u_0 u_1 - u_2 u_3)
 *     r_z = 2 (u_0 u_2 + u_1 u_3)
 *   Cotangent lift: w = 2 L_{1..3}(u)^T p_r, satisfying B(u, w) == 0.
 * ============================================================================ */

static inline double ks_u_norm2(const double u[4]) {
    return u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3];
}

static inline vec3_t ks_hopf_position(const double u[4]) {
    return (vec3_t){
        u[0] * u[0] - u[1] * u[1] - u[2] * u[2] + u[3] * u[3],
        2.0 * (u[0] * u[1] - u[2] * u[3]),
        2.0 * (u[0] * u[2] + u[1] * u[3])
    };
}

/* Multiplies 2 * L_{1..3}(u)^T * v3 -> out4 */
static inline void ks_two_LT_mul_vec3(const double u[4], vec3_t v, double out4[4]) {
    out4[0] = 2.0 * ( u[0] * v.x + u[1] * v.y + u[2] * v.z);
    out4[1] = 2.0 * (-u[1] * v.x + u[0] * v.y + u[3] * v.z);
    out4[2] = 2.0 * (-u[2] * v.x - u[3] * v.y + u[0] * v.z);
    out4[3] = 2.0 * ( u[3] * v.x - u[2] * v.y + u[1] * v.z);
}

static bool ks_spinor_enter_chart(
    ks_spinor_chart_sram_t *ks,
    uint16_t slot_id,
    uint8_t bi, uint8_t bj, uint8_t bk,
    double G, const double m[3],
    const vec3_t q[3], const vec3_t p[3]
) {
    double E_entry = compute_total_energy_3d(G, m, q, p);

    ks->latched        = true;
    ks->slot_id        = slot_id;
    ks->body_i         = bi;
    ks->body_j         = bj;
    ks->body_k         = bk;
    ks->m_i            = m[bi];
    ks->m_j            = m[bj];
    ks->m_k            = m[bk];
    ks->M_ij           = m[bi] + m[bj];
    ks->M_tot          = ks->M_ij + m[bk];
    ks->mu_ij          = (m[bi] * m[bj]) / ks->M_ij;
    ks->mu_k           = (ks->M_ij * m[bk]) / ks->M_tot;
    ks->grav_G         = G;
    ks->p0_neg_E       = -E_entry;
    ks->t_in_chart     = 0.0;
    ks->max_abs_bilin  = 0.0;
    ks->max_spinor_u34 = 0.0;

    ks->R_cm = (vec3_t){
        (m[0] * q[0].x + m[1] * q[1].x + m[2] * q[2].x) / ks->M_tot,
        (m[0] * q[0].y + m[1] * q[1].y + m[2] * q[2].y) / ks->M_tot,
        (m[0] * q[0].z + m[1] * q[1].z + m[2] * q[2].z) / ks->M_tot
    };
    ks->P_cm = (vec3_t){
        p[0].x + p[1].x + p[2].x,
        p[0].y + p[1].y + p[2].y,
        p[0].z + p[1].z + p[2].z
    };

    vec3_t r_rel = v3_sub(q[bi], q[bj]);
    vec3_t R_ij  = {
        (ks->m_i * q[bi].x + ks->m_j * q[bj].x) / ks->M_ij,
        (ks->m_i * q[bi].y + ks->m_j * q[bj].y) / ks->M_ij,
        (ks->m_i * q[bi].z + ks->m_j * q[bj].z) / ks->M_ij
    };
    ks->rho = v3_sub(q[bk], R_ij);

    vec3_t p_rel = {
        (ks->m_j * p[bi].x - ks->m_i * p[bj].x) / ks->M_ij,
        (ks->m_j * p[bi].y - ks->m_i * p[bj].y) / ks->M_ij,
        (ks->m_j * p[bi].z - ks->m_i * p[bj].z) / ks->M_ij
    };
    ks->pi = (vec3_t){
        (ks->M_ij * p[bk].x - ks->m_k * (p[bi].x + p[bj].x)) / ks->M_tot,
        (ks->M_ij * p[bk].y - ks->m_k * (p[bi].y + p[bj].y)) / ks->M_tot,
        (ks->M_ij * p[bk].z - ks->m_k * (p[bi].z + p[bj].z)) / ks->M_tot
    };

    /* Numerically stable Hopf section R^3 -> R^4 (reduces to 2D Levi-Civita when z == 0) */
    double r_norm = v3_norm(r_rel);
    ks->min_r_sub = r_norm;
    if (!isfinite(E_entry) || !isfinite(r_norm) || r_norm <= 1e-30) {
        return false;
    }
    if (r_rel.x >= 0.0) {
        ks->u[0] = sqrt(0.5 * (r_norm + r_rel.x));
        ks->u[1] = (0.5 * r_rel.y) / ks->u[0];
        ks->u[2] = (0.5 * r_rel.z) / ks->u[0];
        ks->u[3] = 0.0;
    } else {
        ks->u[1] = sqrt(0.5 * (r_norm - r_rel.x));
        ks->u[0] = (0.5 * r_rel.y) / ks->u[1];
        ks->u[2] = 0.0;
        ks->u[3] = (0.5 * r_rel.z) / ks->u[1];
    }

    /* Canonical spinor momentum w = 2 L_{1..3}(u)^T p_rel -> B(u, w) == 0 identically */
    ks_two_LT_mul_vec3(ks->u, p_rel, ks->w);

    double u34 = sqrt(ks->u[2] * ks->u[2] + ks->u[3] * ks->u[3]);
    ks->max_spinor_u34 = u34;
    ks->max_abs_bilin  = fabs(nodal_ks_bilinear_invariant(ks->u, ks->w));
    return isfinite(ks->max_abs_bilin);
}

static bool ks_spinor_project_to_cartesian(
    const ks_spinor_chart_sram_t *ks, vec3_t q_out[3], vec3_t p_out[3]
) {
    const uint8_t bi = ks->body_i;
    const uint8_t bj = ks->body_j;
    const uint8_t bk = ks->body_k;

    vec3_t R_now = {
        ks->R_cm.x + (ks->P_cm.x / ks->M_tot) * ks->t_in_chart,
        ks->R_cm.y + (ks->P_cm.y / ks->M_tot) * ks->t_in_chart,
        ks->R_cm.z + (ks->P_cm.z / ks->M_tot) * ks->t_in_chart
    };
    vec3_t r_rel  = ks_hopf_position(ks->u);
    double r_norm = ks_u_norm2(ks->u);

    if (!isfinite(r_norm) || r_norm <= 1e-30) {
        return false;
    }
    double inv_2r = 1.0 / (2.0 * r_norm);
    vec3_t p_rel = {
        inv_2r * (ks->u[0] * ks->w[0] - ks->u[1] * ks->w[1] - ks->u[2] * ks->w[2] + ks->u[3] * ks->w[3]),
        inv_2r * (ks->u[1] * ks->w[0] + ks->u[0] * ks->w[1] - ks->u[3] * ks->w[2] - ks->u[2] * ks->w[3]),
        inv_2r * (ks->u[2] * ks->w[0] + ks->u[3] * ks->w[1] + ks->u[0] * ks->w[2] + ks->u[1] * ks->w[3]),
    };

    q_out[bi].x = R_now.x - (ks->m_k / ks->M_tot) * ks->rho.x + (ks->m_j / ks->M_ij) * r_rel.x;
    q_out[bi].y = R_now.y - (ks->m_k / ks->M_tot) * ks->rho.y + (ks->m_j / ks->M_ij) * r_rel.y;
    q_out[bi].z = R_now.z - (ks->m_k / ks->M_tot) * ks->rho.z + (ks->m_j / ks->M_ij) * r_rel.z;

    q_out[bj].x = R_now.x - (ks->m_k / ks->M_tot) * ks->rho.x - (ks->m_i / ks->M_ij) * r_rel.x;
    q_out[bj].y = R_now.y - (ks->m_k / ks->M_tot) * ks->rho.y - (ks->m_i / ks->M_ij) * r_rel.y;
    q_out[bj].z = R_now.z - (ks->m_k / ks->M_tot) * ks->rho.z - (ks->m_i / ks->M_ij) * r_rel.z;

    q_out[bk].x = R_now.x + (ks->M_ij / ks->M_tot) * ks->rho.x;
    q_out[bk].y = R_now.y + (ks->M_ij / ks->M_tot) * ks->rho.y;
    q_out[bk].z = R_now.z + (ks->M_ij / ks->M_tot) * ks->rho.z;

    p_out[bi].x = (ks->m_i / ks->M_tot) * ks->P_cm.x - (ks->m_i / ks->M_ij) * ks->pi.x + p_rel.x;
    p_out[bi].y = (ks->m_i / ks->M_tot) * ks->P_cm.y - (ks->m_i / ks->M_ij) * ks->pi.y + p_rel.y;
    p_out[bi].z = (ks->m_i / ks->M_tot) * ks->P_cm.z - (ks->m_i / ks->M_ij) * ks->pi.z + p_rel.z;

    p_out[bj].x = (ks->m_j / ks->M_tot) * ks->P_cm.x - (ks->m_j / ks->M_ij) * ks->pi.x - p_rel.x;
    p_out[bj].y = (ks->m_j / ks->M_tot) * ks->P_cm.y - (ks->m_j / ks->M_ij) * ks->pi.y - p_rel.y;
    p_out[bj].z = (ks->m_j / ks->M_tot) * ks->P_cm.z - (ks->m_j / ks->M_ij) * ks->pi.z - p_rel.z;

    p_out[bk].x = (ks->m_k / ks->M_tot) * ks->P_cm.x + ks->pi.x;
    p_out[bk].y = (ks->m_k / ks->M_tot) * ks->P_cm.y + ks->pi.y;
    p_out[bk].z = (ks->m_k / ks->M_tot) * ks->P_cm.z + ks->pi.z;
    return finite_phase_3d(q_out, p_out);
}

static bool ks_gamma_C_kick_and_clock(
    ks_spinor_chart_sram_t *ks, double hs, nodal_work_t *work
) {
    const nodal_atlas_chart_t chart = ATLAS_CHART_KS_SPINOR_4D_N2;
    ++work->force_evaluations[chart];
    double r_norm = ks_u_norm2(ks->u);
    if (r_norm < ks->min_r_sub) {
        ks->min_r_sub = r_norm;
    }
    vec3_t r_rel = ks_hopf_position(ks->u);

    double alpha_j = ks->m_j / ks->M_ij;
    double alpha_i = ks->m_i / ks->M_ij;

    vec3_t d_ik = {
        ks->rho.x - alpha_j * r_rel.x,
        ks->rho.y - alpha_j * r_rel.y,
        ks->rho.z - alpha_j * r_rel.z
    };
    vec3_t d_jk = {
        ks->rho.x + alpha_i * r_rel.x,
        ks->rho.y + alpha_i * r_rel.y,
        ks->rho.z + alpha_i * r_rel.z
    };

    double rik2 = v3_norm2(d_ik);
    double rjk2 = v3_norm2(d_jk);
    double rik  = sqrt(rik2);
    double rjk  = sqrt(rjk2);
    double rik3 = rik2 * rik;
    double rjk3 = rjk2 * rjk;
    work->pair_interactions[chart] += 2U;
    if (!isfinite(r_norm) || !isfinite(rik3) || !isfinite(rjk3) ||
        rik3 < 1e-45 || rjk3 < 1e-45) {
        return false;
    }

    double V_3B = -(ks->grav_G * ks->m_i * ks->m_k) / rik
                  -(ks->grav_G * ks->m_j * ks->m_k) / rjk;

    double c_ik = (ks->grav_G * ks->m_i * ks->m_k) / rik3;
    double c_jk = (ks->grav_G * ks->m_j * ks->m_k) / rjk3;

    vec3_t g_ik = { c_ik * d_ik.x, c_ik * d_ik.y, c_ik * d_ik.z };
    vec3_t g_jk = { c_jk * d_jk.x, c_jk * d_jk.y, c_jk * d_jk.z };

    vec3_t dV_drho = { g_ik.x + g_jk.x, g_ik.y + g_jk.y, g_ik.z + g_jk.z };
    vec3_t dV_dr   = {
        -alpha_j * g_ik.x + alpha_i * g_jk.x,
        -alpha_j * g_ik.y + alpha_i * g_jk.y,
        -alpha_j * g_ik.z + alpha_i * g_jk.z
    };

    double dV_du[4];
    ks_two_LT_mul_vec3(ks->u, dV_dr, dV_du);

    double p0_eff = ks->p0_neg_E + v3_norm2(ks->P_cm) / (2.0 * ks->M_tot);
    double scale  = -2.0 * (p0_eff + V_3B);

    for (uint8_t a = 0U; a < 4U; ++a) {
        ks->w[a] += hs * (scale * ks->u[a] - r_norm * dV_du[a]);
    }
    ks->pi.x -= hs * r_norm * dV_drho.x;
    ks->pi.y -= hs * r_norm * dV_drho.y;
    ks->pi.z -= hs * r_norm * dV_drho.z;
    ks->t_in_chart += hs * r_norm;
    return true;
}

/* Exact nilpotent canonical flow of Gamma_B = ||u||^2 ||pi||^2 / (2 mu_k) */
static void ks_gamma_B_exact(ks_spinor_chart_sram_t *ks, double hs) {
    double r_norm = ks_u_norm2(ks->u);
    double pi_sq_over_muk = v3_norm2(ks->pi) / ks->mu_k;

    for (uint8_t a = 0U; a < 4U; ++a) {
        ks->w[a] -= hs * pi_sq_over_muk * ks->u[a];
    }
    ks->rho.x += hs * r_norm * (ks->pi.x / ks->mu_k);
    ks->rho.y += hs * r_norm * (ks->pi.y / ks->mu_k);
    ks->rho.z += hs * r_norm * (ks->pi.z / ks->mu_k);
}

/* Exact canonical flow of Gamma_A = ||w||^2 / (8 mu_ij) */
static void ks_gamma_A_exact(ks_spinor_chart_sram_t *ks, double hs) {
    double inv_4mu = 1.0 / (4.0 * ks->mu_ij);
    for (uint8_t a = 0U; a < 4U; ++a) {
        ks->u[a] += hs * inv_4mu * ks->w[a];
    }
}

static bool ks_strang_substep(ks_spinor_chart_sram_t *ks, double hs, nodal_work_t *work) {
    const double half = 0.5 * hs;
    if (!ks_gamma_C_kick_and_clock(ks, half, work)) {
        return false;
    }
    ks_gamma_B_exact(ks, half);
    ks_gamma_A_exact(ks, hs);
    ks_gamma_B_exact(ks, half);
    return ks_gamma_C_kick_and_clock(ks, half, work);
}

static bool ks_yoshida6_step(ks_spinor_chart_sram_t *ks, double hs, nodal_work_t *work) {
    for (uint8_t s = 0U; s < 7U; ++s) {
        if (!ks_strang_substep(ks, YOSHIDA6_W[s] * hs, work)) {
            return false;
        }
    }
    double b_err = fabs(nodal_ks_bilinear_invariant(ks->u, ks->w));
    double u34 = hypot(ks->u[2], ks->u[3]);
    if (!isfinite(b_err) || !isfinite(u34) ||
        !finite_vec3(ks->rho) || !finite_vec3(ks->pi)) {
        return false;
    }
    ks->max_abs_bilin = fmax(ks->max_abs_bilin, b_err);
    ks->max_spinor_u34 = fmax(ks->max_spinor_u34, u34);
    return true;
}

/* ============================================================================
 * CHART 3 (`N3[N2*Bk]`): 3D MIKKOLA-TANIKAWA SEPARABLE LOGARITHMIC HAMILTONIAN
 * ============================================================================ */

static bool logh_3d_strang_substep(
    double G, const double m[3], double p0_neg_E,
    vec3_t q[3], vec3_t p[3], double *t_phys, double *min_r_seen, double h_tau,
    nodal_work_t *work
) {
    const double half = 0.5 * h_tau;
    const nodal_atlas_chart_t chart = ATLAS_CHART_LOGH_TRIAD_3D_N3;

    double T = 0.0;
    for (uint8_t i = 0U; i < 3U; ++i) {
        T += v3_norm2(p[i]) / (2.0 * m[i]);
    }
    if (!isfinite(T + p0_neg_E) || T + p0_neg_E <= 0.0) {
        return false;
    }
    double gT = 1.0 / (T + p0_neg_E);
    for (uint8_t i = 0U; i < 3U; ++i) {
        q[i].x += half * gT * (p[i].x / m[i]);
        q[i].y += half * gT * (p[i].y / m[i]);
        q[i].z += half * gT * (p[i].z / m[i]);
    }
    *t_phys += half * gT;

    ++work->force_evaluations[chart];
    double U = 0.0;
    vec3_t F[3] = { {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0} };
    for (uint8_t i = 0U; i < 3U; ++i) {
        for (uint8_t j = (uint8_t)(i + 1U); j < 3U; ++j) {
            vec3_t d   = v3_sub(q[i], q[j]);
            double r2  = v3_norm2(d);
            double r   = sqrt(r2);
            double r3  = r2 * r;
            ++work->pair_interactions[chart];
            if (!isfinite(r3) || r3 < 1e-45) {
                return false;
            }
            if (r < *min_r_seen) { *min_r_seen = r; }
            double gm  = G * m[i] * m[j];
            U += gm / r;
            double c   = gm / r3;
            F[i].x -= c * d.x; F[i].y -= c * d.y; F[i].z -= c * d.z;
            F[j].x += c * d.x; F[j].y += c * d.y; F[j].z += c * d.z;
        }
    }
    if (!isfinite(U) || U <= 0.0) {
        return false;
    }
    double inv_U = 1.0 / U;
    for (uint8_t i = 0U; i < 3U; ++i) {
        p[i].x += h_tau * inv_U * F[i].x;
        p[i].y += h_tau * inv_U * F[i].y;
        p[i].z += h_tau * inv_U * F[i].z;
    }

    T = 0.0;
    for (uint8_t i = 0U; i < 3U; ++i) {
        T += v3_norm2(p[i]) / (2.0 * m[i]);
    }
    if (!isfinite(T + p0_neg_E) || T + p0_neg_E <= 0.0) {
        return false;
    }
    gT = 1.0 / (T + p0_neg_E);
    for (uint8_t i = 0U; i < 3U; ++i) {
        q[i].x += half * gT * (p[i].x / m[i]);
        q[i].y += half * gT * (p[i].y / m[i]);
        q[i].z += half * gT * (p[i].z / m[i]);
    }
    *t_phys += half * gT;
    return true;
}

static bool logh_3d_yoshida6_step(
    double G, const double m[3], double p0_neg_E,
    vec3_t q[3], vec3_t p[3], double *t_phys, double *min_r_seen, double h_tau,
    nodal_work_t *work
) {
    for (uint8_t s = 0U; s < 7U; ++s) {
        if (!logh_3d_strang_substep(
                G, m, p0_neg_E, q, p, t_phys, min_r_seen, YOSHIDA6_W[s] * h_tau, work)) {
            return false;
        }
    }
    return finite_phase_3d(q, p);
}

/*
 * A candidate is a fixed fictitious-time Yoshida step from the same accepted
 * state. Measure its physical interval from zero to avoid cancellation in
 * the root search. Only an accepted candidate can replace the chart state.
 */
typedef union {
    ks_spinor_chart_sram_t ks;
    struct {
        vec3_t q[3];
        vec3_t p[3];
        double stage_min;
    } logh;
} nodal_regularized_state_t;

typedef struct {
    nodal_atlas_chart_t chart;
    double G;
    const double *mass;
    double p0_neg_E;
    nodal_work_t *work;
} nodal_regularized_context_t;

static double regularized_trial(
    const nodal_regularized_context_t *ctx,
    const nodal_regularized_state_t *base,
    double h, nodal_regularized_state_t *candidate
) {
    ++ctx->work->trial_steps[ctx->chart];
    *candidate = *base;
    double elapsed = 0.0;
    bool success;
    if (ctx->chart == ATLAS_CHART_KS_SPINOR_4D_N2) {
        candidate->ks.t_in_chart = 0.0;
        success = ks_yoshida6_step(&candidate->ks, h, ctx->work);
        elapsed = candidate->ks.t_in_chart;
    } else {
        success = logh_3d_yoshida6_step(
            ctx->G, ctx->mass, ctx->p0_neg_E, candidate->logh.q, candidate->logh.p,
            &elapsed, &candidate->logh.stage_min, h, ctx->work
        );
    }
    return success && isfinite(elapsed) && elapsed > 0.0 ? elapsed : NAN;
}

static double regularized_endpoint_distance(
    const nodal_regularized_context_t *ctx,
    const nodal_regularized_state_t *state
) {
    if (ctx->chart == ATLAS_CHART_LOGH_TRIAD_3D_N3) {
        return endpoint_min_distance_3d(state->logh.q, ctx->work);
    }
    const ks_spinor_chart_sram_t *ks = &state->ks;
    vec3_t r = ks_hopf_position(ks->u);
    vec3_t ik = {
        ks->rho.x - (ks->m_j / ks->M_ij) * r.x,
        ks->rho.y - (ks->m_j / ks->M_ij) * r.y,
        ks->rho.z - (ks->m_j / ks->M_ij) * r.z,
    };
    vec3_t jk = {
        ks->rho.x + (ks->m_i / ks->M_ij) * r.x,
        ks->rho.y + (ks->m_i / ks->M_ij) * r.y,
        ks->rho.z + (ks->m_i / ks->M_ij) * r.z,
    };
    double rij = ks_u_norm2(ks->u);
    double rik = v3_norm(ik);
    double rjk = v3_norm(jk);
    ctx->work->pair_distance_evaluations += 3U;
    if (!isfinite(rij) || !isfinite(rik) || !isfinite(rjk) ||
        rij <= 1e-30 || rik <= 1e-30 || rjk <= 1e-30) {
        return NAN;
    }
    return fmin(rij, fmin(rik, rjk));
}

/* The endpoint clock must stay inside its bracket as we shorten the trial. */
static double regularized_land(
    const nodal_regularized_context_t *ctx,
    const nodal_regularized_state_t *base,
    double hi, double time_hi, double goal, double tolerance, uint32_t max_trials,
    nodal_regularized_state_t *candidate
) {
    double lo = 0.0;
    double time_lo = 0.0;
    for (uint32_t i = 0U; i < max_trials; ++i) {
        double fraction = (goal - time_lo) / (time_hi - time_lo);
        double h = lo + (hi - lo) * fraction;
        if (h <= lo || h >= hi || (i % 4U == 3U)) {
            h = lo + 0.5 * (hi - lo);
        }
        if (h <= lo || h >= hi) {
            break;
        }
        double elapsed = regularized_trial(ctx, base, h, candidate);
        if (isfinite(elapsed) && fabs(elapsed - goal) <= tolerance) {
            return elapsed;
        }
        ++ctx->work->rejected_steps[ctx->chart];
        if (!isfinite(elapsed) || elapsed <= time_lo || elapsed >= time_hi) {
            break;
        }
        if (elapsed < goal) {
            lo = h;
            time_lo = elapsed;
        } else {
            hi = h;
            time_hi = elapsed;
        }
    }
    return NAN;
}

static nodal_step_status_t regularized_advance_3d(
    nodal_symplectic_sram_t *eng, nodal_atlas_chart_t chart,
    double dt, const nodal_step_limits_t *limits, nodal_work_t *work
) {
    const bool use_ks = chart == ATLAS_CHART_KS_SPINOR_4D_N2;
    const nodal_regularized_context_t ctx = {
        chart, eng->grav_G, eng->mass, eng->logh_chart.p0_neg_E, work
    };
    const double cap = use_ks ? limits->ks_cap : limits->logh_cap;
    const uint32_t max_steps = use_ks ? limits->ks_max_steps : limits->logh_max_steps;
    const double tolerance = fmax(16.0 * DBL_EPSILON * dt, DBL_TRUE_MIN);
    const double chart_time = eng->ks_chart.t_in_chart;
    double advanced = 0.0;
    nodal_regularized_state_t state;
    if (use_ks) {
        state.ks = eng->ks_chart;
    } else {
        memcpy(state.logh.q, eng->q, sizeof(eng->q));
        memcpy(state.logh.p, eng->p, sizeof(eng->p));
        state.logh.stage_min = eng->min_stage_pair_dist_seen;
    }

    for (uint32_t i = 0U; i < max_steps; ++i) {
        nodal_regularized_state_t candidate;
        double remaining = dt - advanced;
        double h = cap;
        double elapsed = NAN;
        for (uint32_t reduction = 0U; ; ++reduction) {
            elapsed = regularized_trial(&ctx, &state, h, &candidate);
            if (isfinite(elapsed)) {
                if (elapsed <= remaining || fabs(elapsed - remaining) <= tolerance) {
                    break;
                }
                ++work->capped_overshoots[chart];
                ++work->rejected_steps[chart];
                elapsed = regularized_land(
                    &ctx, &state, h, elapsed, remaining, tolerance,
                    limits->max_root_trials, &candidate
                );
                if (isfinite(elapsed)) {
                    break;
                }
            } else {
                ++work->rejected_steps[chart];
            }
            h *= 0.5;
            if (reduction >= limits->max_cap_halvings || h <= 0.0) {
                return NODAL_STEP_CLOCK_LIMIT;
            }
        }

        double next = advanced + elapsed;
        double minimum = regularized_endpoint_distance(&ctx, &candidate);
        if (!isfinite(minimum) || next <= advanced) {
            ++work->rejected_steps[chart];
            return NODAL_STEP_BAD_STATE;
        }
        state = candidate;
        advanced = next;
        ++work->accepted_steps[chart];
        eng->min_pair_dist_seen = fmin(eng->min_pair_dist_seen, minimum);
        if (fabs(advanced - dt) <= tolerance) {
            eng->sim_time += advanced;
            if (use_ks) {
                state.ks.t_in_chart = chart_time + advanced;
                if (!(state.ks.t_in_chart > chart_time)) {
                    return NODAL_STEP_CLOCK_LIMIT;
                }
                eng->ks_chart = state.ks;
                eng->min_stage_pair_dist_seen = fmin(eng->min_stage_pair_dist_seen, state.ks.min_r_sub);
            } else {
                memcpy(eng->q, state.logh.q, sizeof(eng->q));
                memcpy(eng->p, state.logh.p, sizeof(eng->p));
                eng->min_stage_pair_dist_seen = state.logh.stage_min;
            }
            return NODAL_STEP_OK;
        }
    }
    return NODAL_STEP_CLOCK_LIMIT;
}

/* ============================================================================
 * 3D SHEAF 1-COBOUNDARY, SCHUR TIDAL DEFECT & Q40.24 JULIA BOUNDARY PROBE
 * ============================================================================ */

static double evaluate_julia_density_q24(double c_re_f, double c_im_f, nodal_work_t *work) {
    ++work->julia_probes;
    const int64_t cr_q = (int64_t)llround(c_re_f * (double)NODAL_Q24_ONE);
    const int64_t ci_q = (int64_t)llround(c_im_f * (double)NODAL_Q24_ONE);
    uint16_t esc[NODAL_JULIA_GRID][NODAL_JULIA_GRID];

    for (uint16_t r = 0U; r < NODAL_JULIA_GRID; ++r) {
        double zi_f = -1.5 + 3.0 * ((double)r / (double)(NODAL_JULIA_GRID - 1U));
        int64_t zi_q = (int64_t)llround(zi_f * (double)NODAL_Q24_ONE);
        for (uint16_t col = 0U; col < NODAL_JULIA_GRID; ++col) {
            double zr_f = -1.5 + 3.0 * ((double)col / (double)(NODAL_JULIA_GRID - 1U));
            int64_t zr_q = (int64_t)llround(zr_f * (double)NODAL_Q24_ONE);
            esc[r][col] = nodal_julia_escape_q24(zr_q, zi_q, cr_q, ci_q);
            work->julia_iterations += esc[r][col];
        }
    }

    uint32_t boundary_hits = 0U;
    for (uint16_t r = 0U; r < NODAL_JULIA_GRID; ++r) {
        uint16_t r_next = (r + 1U < NODAL_JULIA_GRID) ? (r + 1U) : r;
        for (uint16_t col = 0U; col < NODAL_JULIA_GRID; ++col) {
            uint16_t c_next = (col + 1U < NODAL_JULIA_GRID) ? (col + 1U) : col;
            int dx = (int)esc[r][c_next] - (int)esc[r][col];
            int dy = (int)esc[r_next][col] - (int)esc[r][col];
            int l1 = ((dx < 0) ? -dx : dx) + ((dy < 0) ? -dy : dy);
            if (l1 >= 2) {
                ++boundary_hits;
            }
        }
    }
    return (double)boundary_hits / (double)(NODAL_JULIA_GRID * NODAL_JULIA_GRID);
}

static double tidal_acceleration_ratio_3d(
    const nodal_symplectic_sram_t *eng, uint8_t i, uint8_t j, double r_ij
) {
    uint8_t k   = (uint8_t)(3U - i - j);
    vec3_t d_ik = v3_sub(eng->q[k], eng->q[i]);
    vec3_t d_jk = v3_sub(eng->q[k], eng->q[j]);
    double rik2 = v3_norm2(d_ik);
    double rjk2 = v3_norm2(d_jk);
    double rik3 = fmax(rik2 * sqrt(rik2), 1e-45);
    double rjk3 = fmax(rjk2 * sqrt(rjk2), 1e-45);
    vec3_t a_tid_v = {
        eng->grav_G * eng->mass[k] * (d_ik.x / rik3 - d_jk.x / rjk3),
        eng->grav_G * eng->mass[k] * (d_ik.y / rik3 - d_jk.y / rjk3),
        eng->grav_G * eng->mass[k] * (d_ik.z / rik3 - d_jk.z / rjk3)
    };
    double a_bin = (eng->grav_G * (eng->mass[i] + eng->mass[j])) / fmax(r_ij * r_ij, 1e-30);
    return v3_norm(a_tid_v) / fmax(a_bin, 1e-30);
}

static void evaluate_pair_geometry_3d(
    const nodal_symplectic_sram_t *eng, double pair_r[3][3], nodal_work_t *work
) {
    for (uint8_t i = 0U; i < 3U; ++i) {
        pair_r[i][i] = INFINITY;
        for (uint8_t j = (uint8_t)(i + 1U); j < 3U; ++j) {
            double r = v3_norm(v3_sub(eng->q[i], eng->q[j]));
            pair_r[i][j] = pair_r[j][i] = r;
            ++work->pair_distance_evaluations;
        }
    }
}

static void evaluate_obstruction_3d(
    const nodal_symplectic_sram_t *eng, double pair_r[3][3],
    double pair_cob[3][3], nodal_3body_tick_t *rec, nodal_work_t *work
) {
    for (uint8_t i = 0U; i < 3U; ++i) {
        for (uint8_t j = (uint8_t)(i + 1U); j < 3U; ++j) {
            double r = pair_r[i][j];
            double tidal = tidal_acceleration_ratio_3d(eng, i, j, r);
            double enc = eng->coboundary_thresh * (eng->r_promote_n2 / fmax(r, 1e-12));
            pair_cob[i][j] = pair_cob[j][i] = enc;
            rec->sheaf_coboundary = fmax(rec->sheaf_coboundary, enc);
            rec->tidal_schur_ratio = fmax(rec->tidal_schur_ratio, tidal);
            ++work->obstruction_pair_checks;
        }
    }
}

static void probe_julia_3d(nodal_3body_tick_t *rec, nodal_work_t *work) {
    double excess_e  = fmax(0.0, rec->sheaf_coboundary - 0.85);
    double excess_tw = fmax(0.0, rec->tidal_schur_ratio - 0.08);
    double c_re      = -0.14 - 0.62 * tanh(0.95 * excess_e);
    double c_im      =  0.10 + 0.56 * tanh(1.25 * excess_tw);
    rec->julia_density_q24 = evaluate_julia_density_q24(c_re, c_im, work);
    rec->julia_probed = true;
}

/* ============================================================================
 * STATIC SRAM SLOT ALLOCATION, CASCADE EVICTION & 3D ENGINE STEP
 * ============================================================================ */

static void evict_dynamic_slot(nodal_symplectic_sram_t *eng, uint16_t sid) {
    nodal_slot_sram_t *s = &eng->slots[sid];
    if (s->state == CH_STATE_ABSENT || s->order < 2U) {
        return;
    }
    if (s->order == 2U) {
        for (uint16_t ch = NODAL_PERMANENT_SLOTS; ch < NODAL_MAX_SLOTS; ++ch) {
            nodal_slot_sram_t *cs = &eng->slots[ch];
            if (cs->state != CH_STATE_ABSENT && cs->order == 3U &&
                (cs->parent_u == (int16_t)sid || cs->parent_v == (int16_t)sid)) {
                if (cs->parent_u >= 0 && cs->parent_v >= 0) {
                    eng->pair_lut[cs->parent_u][cs->parent_v] = -1;
                    eng->pair_lut[cs->parent_v][cs->parent_u] = -1;
                }
                if (eng->logh_chart.latched && eng->logh_chart.slot_id == ch) {
                    eng->logh_chart.latched = false;
                }
                cs->state = CH_STATE_ABSENT;
                cs->order = 0U;
                cs->lease_ttl = 0U;
                cs->ancestry_mask = 0ULL;
                cs->parent_u = -1;
                cs->parent_v = -1;
                eng->evictions_total += 1U;
            }
        }
        if (eng->ks_chart.latched && eng->ks_chart.slot_id == sid) {
            eng->ks_chart.latched = false;
        }
    } else if (s->order == 3U) {
        if (eng->logh_chart.latched && eng->logh_chart.slot_id == sid) {
            eng->logh_chart.latched = false;
        }
    }

    if (s->parent_u >= 0 && s->parent_v >= 0) {
        eng->pair_lut[s->parent_u][s->parent_v] = -1;
        eng->pair_lut[s->parent_v][s->parent_u] = -1;
    }
    s->state = CH_STATE_ABSENT;
    s->order = 0U;
    s->lease_ttl = 0U;
    s->ancestry_mask = 0ULL;
    s->parent_u = -1;
    s->parent_v = -1;
    eng->evictions_total += 1U;
}

static int16_t alloc_dynamic_slot(nodal_symplectic_sram_t *eng) {
    for (uint16_t i = NODAL_PERMANENT_SLOTS; i < NODAL_MAX_SLOTS; ++i) {
        if (eng->slots[i].state == CH_STATE_ABSENT) {
            return (int16_t)i;
        }
    }
    int16_t victim = -1;
    for (uint16_t i = NODAL_PERMANENT_SLOTS; i < NODAL_MAX_SLOTS; ++i) {
        if (eng->slots[i].order >= 2U) {
            if (victim < 0 || eng->slots[i].lease_ttl < eng->slots[victim].lease_ttl) {
                victim = (int16_t)i;
            }
        }
    }
    if (victim >= 0) {
        evict_dynamic_slot(eng, (uint16_t)victim);
    }
    return victim;
}

static bool nodal_symplectic_init_3d(
    nodal_symplectic_sram_t *eng,
    double G,
    const double mass[3],
    const vec3_t q_init[3],
    const vec3_t v_init[3],
    const bool   body_present[3],
    double r_promote_n2,
    double r_promote_n3,
    uint16_t lease_ticks
) {
    memset(eng, 0, sizeof(*eng));
    for (uint16_t i = 0U; i < NODAL_MAX_SLOTS; ++i) {
        eng->slots[i].slot_id       = i;
        eng->slots[i].order         = 0U;
        eng->slots[i].weight_kind   = WEIGHT_BASE_BODY_POS_3D;
        eng->slots[i].state         = CH_STATE_ABSENT;
        eng->slots[i].body_or_spec  = 0U;
        eng->slots[i].lease_ttl     = 0U;
        eng->slots[i].ancestry_mask = 0ULL;
        eng->slots[i].parent_u      = -1;
        eng->slots[i].parent_v      = -1;
        eng->slots[i].si_dims       = (si_dim_vec_t){{0, 0, 0, 0, 0, 0, 0}, 1};
        eng->slots[i].promoted_tick = 0U;
        for (uint8_t d = 0U; d < 4U; ++d) {
            eng->slots[i].lane_q48[d] = 0LL;
        }
        eng->names[i][0] = '\0';
        for (uint16_t j = 0U; j < NODAL_MAX_SLOTS; ++j) {
            eng->pair_lut[i][j] = -1;
        }
    }

    static const char * const POS_NAMES[3] = { "B0", "B1", "B2" };
    static const char * const MOM_NAMES[3] = { "P0", "P1", "P2" };

    eng->grav_G = G;
    bool all_ok = isfinite(G) && G > 0.0 &&
                  isfinite(r_promote_n2) && r_promote_n2 > 0.0 &&
                  r_promote_n2 <= DBL_MAX / 1.25 &&
                  isfinite(r_promote_n3) && r_promote_n3 > 0.0 &&
                  r_promote_n3 <= DBL_MAX / 1.25 && lease_ticks > 0U;

    for (uint8_t b = 0U; b < 3U; ++b) {
        nodal_slot_sram_t *sq = &eng->slots[b];
        nodal_slot_sram_t *sp = &eng->slots[3U + b];
        copy_label(eng->names[b], POS_NAMES[b]);
        copy_label(eng->names[3U + b], MOM_NAMES[b]);

        sq->order         = 0U;
        sq->weight_kind   = WEIGHT_BASE_BODY_POS_3D;
        sq->body_or_spec  = b;
        sq->lease_ttl     = 65535U;
        sq->ancestry_mask = (1ULL << b);
        sq->si_dims       = (si_dim_vec_t){{ 1, 0, 0, 0, 0, 0, 0 }, 1};

        sp->order         = 1U;
        sp->weight_kind   = WEIGHT_CANONICAL_MOM_3D;
        sp->body_or_spec  = b;
        sp->lease_ttl     = 65535U;
        sp->ancestry_mask = (1ULL << b);
        sp->parent_u      = (int16_t)b;
        sp->si_dims       = (si_dim_vec_t){{ 1, 1, -1, 0, 0, 0, 0 }, 1};

        if (!body_present[b]) {
            sq->state = CH_STATE_ABSENT;
            sp->state = CH_STATE_ABSENT;
            all_ok = false;
        } else if (!isfinite(mass[b]) || mass[b] <= 0.0 ||
                   !isfinite(q_init[b].x) || !isfinite(q_init[b].y) || !isfinite(q_init[b].z) ||
                   !isfinite(v_init[b].x) || !isfinite(v_init[b].y) || !isfinite(v_init[b].z)) {
            sq->state = CH_STATE_REFUSED;
            sp->state = CH_STATE_REFUSED;
            all_ok = false;
        } else {
            sq->state = CH_STATE_ACTIVE;
            sp->state = CH_STATE_ACTIVE;
            eng->mass[b] = mass[b];
            eng->q[b]    = q_init[b];
            eng->p[b]    = (vec3_t){
                mass[b] * v_init[b].x,
                mass[b] * v_init[b].y,
                mass[b] * v_init[b].z
            };
        }
    }

    eng->sim_time                  = 0.0;
    eng->r_promote_n2              = r_promote_n2;
    eng->r_evict_n2                = 1.25 * r_promote_n2;
    eng->r_promote_n3              = r_promote_n3;
    eng->r_evict_n3                = 1.25 * r_promote_n3;
    eng->coboundary_thresh         = 1.45;
    eng->julia_density_min         = 0.182;
    eng->fatou_lease_ticks         = lease_ticks;
    eng->active_chart              = ATLAS_CHART_DEMOCRATIC_3D_Y6;
    eng->ks_chart.latched          = false;
    eng->logh_chart.latched        = false;
    eng->tick_count                = 0U;
    eng->n2_promotions_total       = 0U;
    eng->n3_promotions_total       = 0U;
    eng->evictions_total           = 0U;
    eng->ancestry_blocks_total     = 0U;
    eng->tautology_violations_ever = 0U;
    eng->peak_active_slots         = 0U;
    eng->min_pair_dist_seen        = INFINITY;
    eng->min_stage_pair_dist_seen  = INFINITY;
    eng->max_rel_energy_err        = 0.0;
    eng->max_abs_L_vec_err         = 0.0;
    eng->max_com_drift             = 0.0;
    eng->max_ks_bilinear_err       = 0.0;
    eng->max_spinor_u34_norm       = 0.0;

    if (!all_ok || !finite_phase_3d(eng->q, eng->p)) {
        return false;
    }
    nodal_work_t init_work = {0};
    eng->min_pair_dist_seen = endpoint_min_distance_3d(eng->q, &init_work);
    eng->initial_energy = compute_total_energy_3d(G, eng->mass, eng->q, eng->p);
    eng->initial_L = compute_angular_momentum_3d(eng->q, eng->p);
    eng->initial_com = compute_barycenter_3d(eng->mass, eng->q);
    double total_mass = eng->mass[0] + eng->mass[1] + eng->mass[2];
    eng->com_velocity = (vec3_t){
        (eng->p[0].x + eng->p[1].x + eng->p[2].x) / total_mass,
        (eng->p[0].y + eng->p[1].y + eng->p[2].y) / total_mass,
        (eng->p[0].z + eng->p[1].z + eng->p[2].z) / total_mass,
    };
    if (!isfinite(total_mass) || !isfinite(eng->min_pair_dist_seen) ||
        !isfinite(eng->initial_energy) || !finite_vec3(eng->initial_L) ||
        !finite_vec3(eng->initial_com) || !finite_vec3(eng->com_velocity)) {
        return false;
    }
    sync_cartesian_to_permanent_sram(eng);
    eng->initialized = true;
    return true;
}

typedef struct {
    nodal_atlas_chart_t chart;
    uint16_t slot_id;
    uint8_t pair_i;
    uint8_t pair_j;
} nodal_chart_choice_t;

static nodal_chart_choice_t select_chart_3d(
    nodal_symplectic_sram_t *eng, nodal_selector_t selector,
    nodal_3body_tick_t *rec, nodal_work_t *work
) {
    const nodal_chart_choice_t cartesian = { ATLAS_CHART_DEMOCRATIC_3D_Y6, 0U, 0U, 0U };
    if (selector == NODAL_SELECTOR_CARTESIAN) {
        return cartesian;
    }

    double pair_r[3][3], pair_cob[3][3];
    evaluate_pair_geometry_3d(eng, pair_r, work);
    bool legacy = selector == NODAL_SELECTOR_FULL || selector == NODAL_SELECTOR_RADIUS;
    if (legacy) {
        evaluate_obstruction_3d(eng, pair_r, pair_cob, rec, work);
    }
    if (selector == NODAL_SELECTOR_FULL) {
        probe_julia_3d(rec, work);
    }
    bool gate_open = selector != NODAL_SELECTOR_FULL ||
                     rec->julia_density_q24 >= eng->julia_density_min;

    {
        for (uint16_t su = 0U; su < NODAL_PERMANENT_SLOTS; ++su) {
            for (uint16_t sv = (uint16_t)(su + 1U); sv < NODAL_PERMANENT_SLOTS; ++sv) {
                if (!nodal_ancestry_disjoint(eng->slots[su].ancestry_mask,
                                             eng->slots[sv].ancestry_mask)) {
                    eng->ancestry_blocks_total += 1U;
                    continue;
                }
                if (eng->slots[su].order != 0U || eng->slots[sv].order != 0U) {
                    continue;
                }
                uint8_t bi = eng->slots[su].body_or_spec;
                uint8_t bj = eng->slots[sv].body_or_spec;
                uint8_t bk = (uint8_t)(3U - bi - bj);

                bool close_binary = legacy ? pair_cob[bi][bj] >= eng->coboundary_thresh :
                                             pair_r[bi][bj] <= eng->r_promote_n2;
                bool trig_n2 = close_binary && gate_open;
                int16_t ex_n2 = eng->pair_lut[su][sv];

                if (ex_n2 >= 0) {
                    if (trig_n2 || pair_r[bi][bj] < eng->r_evict_n2) {
                        eng->slots[ex_n2].lease_ttl = eng->fatou_lease_ticks;
                    } else if (eng->slots[ex_n2].lease_ttl > 0U) {
                        eng->slots[ex_n2].lease_ttl -= 1U;
                    }
                } else if (trig_n2) {
                    int16_t nsid = alloc_dynamic_slot(eng);
                    if (nsid >= 0) {
                        nodal_slot_sram_t *ns = &eng->slots[nsid];
                        ns->order         = 2U;
                        ns->weight_kind   = WEIGHT_KS_SPINOR_PAIR_4D;
                        ns->state         = CH_STATE_ACTIVE;
                        ns->body_or_spec  = bk;
                        ns->lease_ttl     = eng->fatou_lease_ticks;
                        ns->ancestry_mask = eng->slots[su].ancestry_mask | eng->slots[sv].ancestry_mask;
                        ns->parent_u      = (int16_t)su;
                        ns->parent_v      = (int16_t)sv;
                        ns->si_dims       = (si_dim_vec_t){{ 1, 0, 0, 0, 0, 0, 0 }, 1};
                        ns->promoted_tick = eng->tick_count;
                        format_slot_label(eng->names[nsid], "KS2", '~', eng->names[su], eng->names[sv]);
                        eng->pair_lut[su][sv] = nsid;
                        eng->pair_lut[sv][su] = nsid;
                        eng->n2_promotions_total += 1U;
                    }
                }
            }
        }

        for (uint16_t s2 = NODAL_PERMANENT_SLOTS; s2 < NODAL_MAX_SLOTS; ++s2) {
            if (eng->slots[s2].state != CH_STATE_ACTIVE || eng->slots[s2].order != 2U) {
                continue;
            }
            for (uint16_t sk = 0U; sk < 3U; ++sk) {
                if (!nodal_ancestry_disjoint(eng->slots[s2].ancestry_mask,
                                             eng->slots[sk].ancestry_mask)) {
                    eng->ancestry_blocks_total += 1U;
                    continue;
                }
                uint8_t bi = (uint8_t)eng->slots[s2].parent_u;
                uint8_t bj = (uint8_t)eng->slots[s2].parent_v;
                uint8_t bk = eng->slots[sk].body_or_spec;
                double r_spec_min = fmin(pair_r[bi][bk], pair_r[bj][bk]);

                bool trig_n3 = (pair_r[bi][bj] < eng->r_evict_n2) &&
                               (r_spec_min < eng->r_promote_n3) &&
                               gate_open;
                int16_t ex_n3 = eng->pair_lut[s2][sk];

                if (ex_n3 >= 0) {
                    if (trig_n3 || r_spec_min < eng->r_evict_n3) {
                        eng->slots[ex_n3].lease_ttl = eng->fatou_lease_ticks;
                    } else if (eng->slots[ex_n3].lease_ttl > 0U) {
                        eng->slots[ex_n3].lease_ttl -= 1U;
                    }
                } else if (trig_n3) {
                    int16_t nsid3 = alloc_dynamic_slot(eng);
                    if (nsid3 >= 0) {
                        nodal_slot_sram_t *ns3 = &eng->slots[nsid3];
                        ns3->order         = 3U;
                        ns3->weight_kind   = WEIGHT_LOGH_SYMPLECTIC_3D;
                        ns3->state         = CH_STATE_ACTIVE;
                        ns3->body_or_spec  = bk;
                        ns3->lease_ttl     = eng->fatou_lease_ticks;
                        ns3->ancestry_mask = eng->slots[s2].ancestry_mask | eng->slots[sk].ancestry_mask;
                        ns3->parent_u      = (int16_t)s2;
                        ns3->parent_v      = (int16_t)sk;
                        ns3->si_dims       = (si_dim_vec_t){{ 0, 0, 0, 0, 0, 0, 0 }, 1};
                        ns3->promoted_tick = eng->tick_count;
                        format_slot_label(eng->names[nsid3], "N3", '*', eng->names[s2], eng->names[sk]);
                        eng->pair_lut[s2][sk] = nsid3;
                        eng->pair_lut[sk][s2] = nsid3;
                        eng->n3_promotions_total += 1U;
                    }
                }
            }
        }

        for (uint16_t sid = NODAL_PERMANENT_SLOTS; sid < NODAL_MAX_SLOTS; ++sid) {
            if (eng->slots[sid].state == CH_STATE_ACTIVE &&
                eng->slots[sid].order >= 2U &&
                eng->slots[sid].lease_ttl == 0U) {
                evict_dynamic_slot(eng, sid);
            }
        }
    }

    int16_t best_n3 = -1;
    int16_t best_n2 = -1;
    double  tightest_r = INFINITY;
    uint8_t pair_i = 0U;
    uint8_t pair_j = 0U;

    for (uint16_t sid = NODAL_PERMANENT_SLOTS; sid < NODAL_MAX_SLOTS; ++sid) {
        const nodal_slot_sram_t *s = &eng->slots[sid];
        if (s->state != CH_STATE_ACTIVE) {
            continue;
        }
        if (s->order == 3U && best_n3 < 0) {
            best_n3 = (int16_t)sid;
        } else if (s->order == 2U) {
            uint8_t bi = (uint8_t)s->parent_u;
            uint8_t bj = (uint8_t)s->parent_v;
            bool tie = !legacy && pair_r[bi][bj] == tightest_r &&
                       (bi < pair_i || (bi == pair_i && bj < pair_j));
            if (pair_r[bi][bj] < tightest_r || tie) {
                tightest_r = pair_r[bi][bj];
                best_n2 = (int16_t)sid;
                pair_i = bi;
                pair_j = bj;
            }
        }
    }

    bool choose_logh = best_n3 >= 0;
    if (!legacy && best_n2 >= 0 && best_n3 >= 0) {
        ++work->geometry_eta_evaluations;
        rec->geometry_eta = tidal_acceleration_ratio_3d(eng, pair_i, pair_j, tightest_r);
        choose_logh = rec->geometry_eta >= 0.08;
        if (selector == NODAL_SELECTOR_CONDITIONAL &&
            rec->geometry_eta >= 0.06 && rec->geometry_eta <= 0.10) {
            evaluate_obstruction_3d(eng, pair_r, pair_cob, rec, work);
            probe_julia_3d(rec, work);
            choose_logh = rec->julia_density_q24 >= eng->julia_density_min;
        }
    }
    if (choose_logh) {
        return (nodal_chart_choice_t){ ATLAS_CHART_LOGH_TRIAD_3D_N3, (uint16_t)best_n3, 0U, 0U };
    }
    if (best_n2 >= 0) {
        return (nodal_chart_choice_t){
            ATLAS_CHART_KS_SPINOR_4D_N2, (uint16_t)best_n2, pair_i, pair_j
        };
    }
    return cartesian;
}

static nodal_step_status_t advance_chart_3d(
    nodal_symplectic_sram_t *eng, nodal_chart_choice_t choice, double dt,
    const nodal_step_limits_t *limits, nodal_work_t *work
) {
    nodal_atlas_chart_t previous_chart = eng->active_chart;
    eng->active_chart = choice.chart;
    if (choice.chart == ATLAS_CHART_DEMOCRATIC_3D_Y6) {
        eng->ks_chart.latched = false;
        eng->logh_chart.latched = false;
        if (previous_chart != choice.chart) {
            ++work->chart_entries[choice.chart];
        }
        if (!cartesian_yoshida6_3d_step(eng->grav_G, eng->mass, eng->q, eng->p, dt, work)) {
            return NODAL_STEP_BAD_STATE;
        }
        eng->sim_time += dt;
        return NODAL_STEP_OK;
    }

    if (choice.chart == ATLAS_CHART_KS_SPINOR_4D_N2) {
        ks_spinor_chart_sram_t *ks = &eng->ks_chart;
        eng->logh_chart.latched = false;
        if (!ks->latched || ks->slot_id != choice.slot_id ||
            ks->body_i != choice.pair_i || ks->body_j != choice.pair_j) {
            uint8_t k = (uint8_t)(3U - choice.pair_i - choice.pair_j);
            ++work->chart_entries[choice.chart];
            ++work->energy_evaluations;
            if (!ks_spinor_enter_chart(ks, choice.slot_id, choice.pair_i, choice.pair_j, k,
                                       eng->grav_G, eng->mass, eng->q, eng->p)) {
                return NODAL_STEP_BAD_STATE;
            }
        }
    } else {
        eng->ks_chart.latched = false;
        if (!eng->logh_chart.latched || eng->logh_chart.slot_id != choice.slot_id) {
            eng->logh_chart.latched = true;
            eng->logh_chart.slot_id = choice.slot_id;
            ++work->chart_entries[choice.chart];
            ++work->energy_evaluations;
            eng->logh_chart.p0_neg_E = -compute_total_energy_3d(eng->grav_G, eng->mass, eng->q, eng->p);
            if (!isfinite(eng->logh_chart.p0_neg_E)) {
                return NODAL_STEP_BAD_STATE;
            }
        }
    }

    nodal_step_status_t status = regularized_advance_3d(eng, choice.chart, dt, limits, work);
    if (status != NODAL_STEP_OK || choice.chart != ATLAS_CHART_KS_SPINOR_4D_N2) {
        return status;
    }

    const ks_spinor_chart_sram_t *ks = &eng->ks_chart;
    if (!ks_spinor_project_to_cartesian(ks, eng->q, eng->p)) {
        return NODAL_STEP_BAD_STATE;
    }
    eng->max_ks_bilinear_err = fmax(eng->max_ks_bilinear_err, ks->max_abs_bilin);
    eng->max_spinor_u34_norm = fmax(eng->max_spinor_u34_norm, ks->max_spinor_u34);
    if (choice.slot_id != UINT16_MAX) {
        for (uint8_t a = 0U; a < 4U; ++a) {
            eng->slots[choice.slot_id].lane_q48[a] = double_to_q48_clamped(ks->u[a]);
        }
    }
    return NODAL_STEP_OK;
}

static nodal_step_status_t finish_macro_3d(
    nodal_symplectic_sram_t *eng, nodal_3body_tick_t *rec, nodal_work_t *work
) {
    double min_r = endpoint_min_distance_3d(eng->q, work);
    ++work->energy_evaluations;
    double E_now   = compute_total_energy_3d(eng->grav_G, eng->mass, eng->q, eng->p);
    vec3_t L_now   = compute_angular_momentum_3d(eng->q, eng->p);
    vec3_t com_expected = {
        eng->initial_com.x + eng->com_velocity.x * eng->sim_time,
        eng->initial_com.y + eng->com_velocity.y * eng->sim_time,
        eng->initial_com.z + eng->com_velocity.z * eng->sim_time,
    };
    vec3_t com_actual = compute_barycenter_3d(eng->mass, eng->q);
    double com_drift = v3_norm(v3_sub(com_actual, com_expected));
    double rel_E   = fabs(E_now - eng->initial_energy) / fmax(fabs(eng->initial_energy), 1e-12);
    double err_L   = v3_norm(v3_sub(L_now, eng->initial_L));
    if (!isfinite(min_r) || !isfinite(rel_E) || !isfinite(err_L) || !isfinite(com_drift)) {
        return NODAL_STEP_BAD_STATE;
    }

    eng->min_pair_dist_seen = fmin(eng->min_pair_dist_seen, min_r);
    eng->max_rel_energy_err = fmax(eng->max_rel_energy_err, rel_E);
    eng->max_abs_L_vec_err = fmax(eng->max_abs_L_vec_err, err_L);
    eng->max_com_drift = fmax(eng->max_com_drift, com_drift);
    rec->sim_time = eng->sim_time;
    rec->requested_sim_time = eng->requested_sim_time;
    rec->clock_residual = eng->sim_time - eng->requested_sim_time;
    double ulp = eng->requested_sim_time - nextafter(eng->requested_sim_time, -INFINITY);
    eng->max_abs_clock_residual = fmax(eng->max_abs_clock_residual, fabs(rec->clock_residual));
    eng->max_clock_residual_ulps = fmax(eng->max_clock_residual_ulps, fabs(rec->clock_residual) / ulp);

    sync_cartesian_to_permanent_sram(eng);
    for (uint16_t sid = 0U; sid < NODAL_MAX_SLOTS; ++sid) {
        const nodal_slot_sram_t *slot = &eng->slots[sid];
        if (slot->state != CH_STATE_ACTIVE || slot->order >= 4U) {
            continue;
        }
        ++rec->active_by_order[slot->order];
        ++rec->total_active_slots;
        if (slot->order >= 2U && slot->parent_u >= 0 && slot->parent_v >= 0 &&
            !nodal_ancestry_disjoint(eng->slots[slot->parent_u].ancestry_mask,
                                     eng->slots[slot->parent_v].ancestry_mask)) {
            ++eng->tautology_violations_ever;
        }
    }
    if (rec->total_active_slots > eng->peak_active_slots) {
        eng->peak_active_slots = rec->total_active_slots;
    }
    rec->tick = eng->tick_count;
    rec->active_chart = eng->active_chart;
    rec->attempted_chart = eng->active_chart;
    rec->min_r = min_r;
    rec->rel_energy_err = rel_E;
    if (eng->ks_chart.latched) {
        rec->ks_bilinear_err = eng->ks_chart.max_abs_bilin;
    }
    return NODAL_STEP_OK;
}

static bool landed_clock_3d(double before, double actual, double requested) {
    double tolerance = fmax(1e-14, 8.0 * DBL_EPSILON * fmax(1.0, fabs(requested)));
    return isfinite(actual) && actual > before && fabs(actual - requested) <= tolerance;
}

static void report_failed_macro_3d(
    const nodal_symplectic_sram_t *eng, double requested,
    nodal_atlas_chart_t attempted_chart, nodal_3body_tick_t *tick
) {
    if (tick) {
        *tick = (nodal_3body_tick_t){
            .tick = eng->tick_count,
            .sim_time = eng->sim_time,
            .requested_sim_time = requested,
            .clock_residual = eng->sim_time - requested,
            .active_chart = eng->active_chart,
            .attempted_chart = attempted_chart,
            .min_r = NAN,
            .geometry_eta = NAN,
        };
    }
}

static nodal_step_status_t run_macro_3d(
    nodal_symplectic_sram_t *eng, double dt, nodal_selector_t selector,
    const nodal_chart_choice_t *forced, nodal_3body_tick_t *tick,
    nodal_work_t *work, const nodal_step_limits_t *limits
) {
    nodal_work_t local_work = {0};
    if (!work) {
        work = &local_work;
    }
    ++work->macro_attempts;
    if (!limits) {
        limits = &NODAL_DEFAULT_STEP_LIMITS;
    }
    /* Compensate repeated binary64 requests so checkpoints follow the calendar. */
    double increment = dt - eng->requested_clock_compensation;
    double goal = eng->requested_sim_time + increment;
    if (!eng->initialized || !isfinite(dt) || dt <= 0.0 || !isfinite(goal) ||
        !(goal > eng->requested_sim_time) || !(goal > eng->sim_time) ||
        selector < NODAL_SELECTOR_FULL || selector > NODAL_SELECTOR_CARTESIAN ||
        !isfinite(limits->ks_cap) || limits->ks_cap <= 0.0 ||
        !isfinite(limits->logh_cap) || limits->logh_cap <= 0.0 ||
        eng->tick_count == UINT32_MAX) {
        ++work->macro_failures;
        report_failed_macro_3d(eng, NAN, eng->active_chart, tick);
        return NODAL_STEP_BAD_INPUT;
    }
    if (forced &&
        (forced->chart != ATLAS_CHART_DEMOCRATIC_3D_Y6 &&
         forced->chart != ATLAS_CHART_KS_SPINOR_4D_N2 &&
         forced->chart != ATLAS_CHART_LOGH_TRIAD_3D_N3)) {
        ++work->macro_failures;
        report_failed_macro_3d(eng, NAN, eng->active_chart, tick);
        return NODAL_STEP_BAD_INPUT;
    }
    if (forced && forced->chart == ATLAS_CHART_KS_SPINOR_4D_N2 &&
        (forced->pair_i >= 3U || forced->pair_j >= 3U || forced->pair_i == forced->pair_j)) {
        ++work->macro_failures;
        report_failed_macro_3d(eng, NAN, eng->active_chart, tick);
        return NODAL_STEP_BAD_INPUT;
    }

    /* All mutable trajectory, scheduler and measurement state shares one commit. */
    nodal_symplectic_sram_t scratch = *eng;
    ++scratch.tick_count;
    scratch.requested_sim_time = goal;
    scratch.requested_clock_compensation = (goal - eng->requested_sim_time) - increment;
    nodal_3body_tick_t rec = { .geometry_eta = NAN };
    nodal_chart_choice_t choice = forced ? *forced : select_chart_3d(&scratch, selector, &rec, work);
    uint64_t accepted_before = work->accepted_steps[choice.chart];
    nodal_step_status_t status = advance_chart_3d(&scratch, choice, goal - eng->sim_time, limits, work);
    if (status == NODAL_STEP_OK) {
        status = landed_clock_3d(eng->sim_time, scratch.sim_time, goal)
                 ? finish_macro_3d(&scratch, &rec, work) : NODAL_STEP_CLOCK_LIMIT;
    }
    if (status != NODAL_STEP_OK) {
        ++work->macro_failures;
        work->rolled_back_accepted_steps[choice.chart] +=
            work->accepted_steps[choice.chart] - accepted_before;
        report_failed_macro_3d(eng, goal, choice.chart, tick);
        return status;
    }

    *eng = scratch;
    ++work->macro_steps[choice.chart];
    if (tick) {
        *tick = rec;
    }
    return NODAL_STEP_OK;
}

static inline nodal_step_status_t nodal_symplectic_step_3d_with_limits(
    nodal_symplectic_sram_t *eng, double dt, nodal_selector_t selector,
    nodal_3body_tick_t *tick, nodal_work_t *work, const nodal_step_limits_t *limits
) {
    return run_macro_3d(eng, dt, selector, NULL, tick, work, limits);
}

static inline nodal_step_status_t nodal_symplectic_step_3d(
    nodal_symplectic_sram_t *eng, double dt, nodal_selector_t selector,
    nodal_3body_tick_t *tick, nodal_work_t *work
) {
    return nodal_symplectic_step_3d_with_limits(eng, dt, selector, tick, work, NULL);
}

static inline nodal_step_status_t nodal_symplectic_step_forced_3d(
    nodal_symplectic_sram_t *eng, double dt, nodal_atlas_chart_t chart,
    uint8_t pair_i, uint8_t pair_j, nodal_3body_tick_t *tick,
    nodal_work_t *work, const nodal_step_limits_t *limits
) {
    const nodal_chart_choice_t choice = { chart, UINT16_MAX, pair_i, pair_j };
    return run_macro_3d(eng, dt, NODAL_SELECTOR_CARTESIAN, &choice, tick, work, limits);
}

/* ============================================================================
 * PURE 3D Q16.48 (`__int128`) BIT-EXACT TIME-REVERSIBLE SYMPLECTIC LATTICE
 * ============================================================================ */

#ifndef NODAL_NO_MAIN
static void q48_lattice_forces_3d(int64_t q_q48[3][3], int64_t F_q48[3][3]) {
    for (uint8_t i = 0U; i < 3U; ++i) {
        F_q48[i][0] = 0LL; F_q48[i][1] = 0LL; F_q48[i][2] = 0LL;
    }
    for (uint8_t i = 0U; i < 3U; ++i) {
        for (uint8_t j = (uint8_t)(i + 1U); j < 3U; ++j) {
            double dx = (double)(q_q48[i][0] - q_q48[j][0]) / (double)NODAL_Q48_ONE;
            double dy = (double)(q_q48[i][1] - q_q48[j][1]) / (double)NODAL_Q48_ONE;
            double dz = (double)(q_q48[i][2] - q_q48[j][2]) / (double)NODAL_Q48_ONE;
            double r2 = dx * dx + dy * dy + dz * dz;
            double inv_r3 = 1.0 / fmax(r2 * sqrt(r2), 1e-12);
            int64_t fx = double_to_q48_clamped(-dx * inv_r3);
            int64_t fy = double_to_q48_clamped(-dy * inv_r3);
            int64_t fz = double_to_q48_clamped(-dz * inv_r3);
            F_q48[i][0] += fx; F_q48[i][1] += fy; F_q48[i][2] += fz;
            F_q48[j][0] -= fx; F_q48[j][1] -= fy; F_q48[j][2] -= fz;
        }
    }
}

static void q48_lattice_verlet_3d_step(
    int64_t q_q48[3][3], int64_t p_q48[3][3], int64_t dt_q48
) {
    int64_t F_q48[3][3];
    const int64_t half_dt_q48 = dt_q48 / 2LL;

    q48_lattice_forces_3d(q_q48, F_q48);
    for (uint8_t i = 0U; i < 3U; ++i) {
        for (uint8_t d = 0U; d < 3U; ++d) {
            p_q48[i][d] += nodal_q48_sym_mul(half_dt_q48, F_q48[i][d]);
            q_q48[i][d] += nodal_q48_sym_mul(dt_q48, p_q48[i][d]);
        }
    }
    q48_lattice_forces_3d(q_q48, F_q48);
    for (uint8_t i = 0U; i < 3U; ++i) {
        for (uint8_t d = 0U; d < 3U; ++d) {
            p_q48[i][d] += nodal_q48_sym_mul(half_dt_q48, F_q48[i][d]);
        }
    }
}

#endif

/* Construct exact 3D barycentric initial state for Kozai-Lidov inclined triple */
static inline void build_kozai_lidov_3d_initial_state(
    double m_out[3], vec3_t q_out[3], vec3_t v_out[3]
) {
    m_out[0] = 1.0;
    m_out[1] = 1.0;
    m_out[2] = 2.0;
    const double M01  = 2.0;
    const double Mtot = 4.0;
    const double a_in = 1.0;
    const double e0   = 0.75;
    const double inc  = 88.5 * (NODAL_PI / 180.0);
    const double om   = 55.0 * (NODAL_PI / 180.0);

    const double r_apo = a_in * (1.0 + e0);
    const double v_apo = sqrt(M01 * (1.0 - e0) / (a_in * (1.0 + e0)));

    vec3_t P_hat = {  cos(om), sin(om) * cos(inc), sin(om) * sin(inc) };
    vec3_t Q_hat = { -sin(om), cos(om) * cos(inc), cos(om) * sin(inc) };

    vec3_t r_rel0 = { -r_apo * P_hat.x, -r_apo * P_hat.y, -r_apo * P_hat.z };
    vec3_t v_rel0 = { -v_apo * Q_hat.x, -v_apo * Q_hat.y, -v_apo * Q_hat.z };

    const double a_outer = 5.2;
    const double v_outer = sqrt(Mtot / a_outer);
    vec3_t rho0   = { a_outer, 0.0, 0.0 };
    vec3_t v_rho0 = { 0.0, v_outer, 0.0 };

    q_out[0] = (vec3_t){ -0.5 * rho0.x + 0.5 * r_rel0.x, -0.5 * rho0.y + 0.5 * r_rel0.y, -0.5 * rho0.z + 0.5 * r_rel0.z };
    q_out[1] = (vec3_t){ -0.5 * rho0.x - 0.5 * r_rel0.x, -0.5 * rho0.y - 0.5 * r_rel0.y, -0.5 * rho0.z - 0.5 * r_rel0.z };
    q_out[2] = (vec3_t){  0.5 * rho0.x,                   0.5 * rho0.y,                   0.5 * rho0.z };

    v_out[0] = (vec3_t){ -0.5 * v_rho0.x + 0.5 * v_rel0.x, -0.5 * v_rho0.y + 0.5 * v_rel0.y, -0.5 * v_rho0.z + 0.5 * v_rel0.z };
    v_out[1] = (vec3_t){ -0.5 * v_rho0.x - 0.5 * v_rel0.x, -0.5 * v_rho0.y - 0.5 * v_rel0.y, -0.5 * v_rho0.z - 0.5 * v_rel0.z };
    v_out[2] = (vec3_t){  0.5 * v_rho0.x,                   0.5 * v_rho0.y,                   0.5 * v_rho0.z };
}

/* ============================================================================
 * STATIC ENGINE INSTANCES & FIVE-ORBIT 3D VERIFICATION SUITE
 * ============================================================================ */

#ifndef NODAL_NO_MAIN
static nodal_symplectic_sram_t G_ENGINE_A;
static nodal_symplectic_sram_t G_ENGINE_B;

static bool smoke_step(
    const char *fixture, nodal_symplectic_sram_t *eng, double dt,
    nodal_selector_t selector, nodal_3body_tick_t *tick
) {
    nodal_step_status_t status = nodal_symplectic_step_3d(eng, dt, selector, tick, NULL);
    if (status != NODAL_STEP_OK) {
        fprintf(stderr, "%s step %" PRIu32 " failed with status %d at t=%.17g\n",
                fixture, eng->tick_count + 1U, (int)status, eng->sim_time);
        return false;
    }
    return true;
}

int main(void) {
    /* 0. Hardware Contract & Negative Invariant Guards */
    {
        const double bad_m[3] = { 1.0, 1.0, 1.0 };
        const vec3_t bad_q[3] = { {NAN, 0.0, 0.0}, {1.0, 0.0, INFINITY}, {0.0, 0.0, 0.0} };
        const vec3_t bad_v[3] = { {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0} };
        const bool   pres[3]  = { true, true, false };
        bool ok = nodal_symplectic_init_3d(&G_ENGINE_A, 1.0, bad_m, bad_q, bad_v, pres, 0.15, 0.25, 16U);
        if (ok ||
            G_ENGINE_A.slots[0].state != CH_STATE_REFUSED ||
            G_ENGINE_A.slots[1].state != CH_STATE_REFUSED ||
            G_ENGINE_A.slots[2].state != CH_STATE_ABSENT  ||
            nodal_ancestry_disjoint(0x03ULL, 0x01ULL)) {
            fprintf(stderr, "FATAL: 5-state contract or ancestry guard failed!\n");
            return 1;
        }
    }

    nodal_timestamp_t ts0, ts1;
    if (!nodal_clock_now(&ts0)) { return 2; }
    const bool all_present[3] = { true, true, true };

    /* ========================================================================
     * BENCHMARK 1: Chenciner & Montgomery (2000) Figure-8 (Planar z=0 Slice)
     * ======================================================================== */
    const double fig8_m[3] = { 1.0, 1.0, 1.0 };
    const vec3_t fig8_q[3] = {
        {  0.97000436, -0.24308753, 0.0 },
        { -0.97000436,  0.24308753, 0.0 },
        {  0.0,         0.0,        0.0 }
    };
    const vec3_t fig8_v[3] = {
        {  0.4662036850,  0.4323657300, 0.0 },
        {  0.4662036850,  0.4323657300, 0.0 },
        { -0.9324073700, -0.8647314600, 0.0 }
    };
    const double fig8_T = 6.32591398;
    const uint32_t steps_per_period = 2000U;
    const double dt_fig8 = fig8_T / (double)steps_per_period;

    if (!nodal_symplectic_init_3d(&G_ENGINE_A, 1.0, fig8_m, fig8_q, fig8_v, all_present, 0.25, 0.25, 16U)) {
        return 1;
    }

    double fig8_1T_pos_err = 0.0;
    for (uint32_t k = 1U; k <= 10U * steps_per_period; ++k) {
        if (!smoke_step("figure-eight", &G_ENGINE_A, dt_fig8, NODAL_SELECTOR_FULL, NULL)) {
            return 1;
        }
        if (k == steps_per_period) {
            for (uint8_t b = 0U; b < 3U; ++b) {
                double perr = v3_norm(v3_sub(G_ENGINE_A.q[b], fig8_q[b]));
                if (perr > fig8_1T_pos_err) { fig8_1T_pos_err = perr; }
            }
        }
    }
    const double fig8_10T_rel_E = G_ENGINE_A.max_rel_energy_err;
    const double fig8_10T_L_err = G_ENGINE_A.max_abs_L_vec_err;
    const uint32_t fig8_n2_prom = G_ENGINE_A.n2_promotions_total;

    /* ========================================================================
     * BENCHMARK 2: Spatial 3D Kozai-Lidov High-Inclination Close Encounter
     *   Inner binary (B0, B1): a = 1.0, e0 = 0.75, mutual inclination I0 = 88.5 deg,
     *   omega0 = 55 deg; outer perturber B2 (m2 = 2.0) on circular orbit at a_out = 5.2.
     *   Secular 3D torque pumps e_in -> 0.9973 (r_min ~= 0.00604) while tilting I -> 48.8 deg!
     * ======================================================================== */
    double kl_m[3];
    vec3_t kl_q[3], kl_v[3];
    build_kozai_lidov_3d_initial_state(kl_m, kl_q, kl_v);

    (void)nodal_symplectic_init_3d(&G_ENGINE_A, 1.0, kl_m, kl_q, kl_v, all_present, 0.85, 0.20, 14U);
    (void)nodal_symplectic_init_3d(&G_ENGINE_B, 1.0, kl_m, kl_q, kl_v, all_present, 0.85, 0.20, 14U);

    double kl_max_ecc = 0.0;
    double kl_min_inc = 180.0;
    double kl_max_inc = 0.0;
    uint16_t kl_final_slots = 6U;

    /* 4,500 ticks x 0.01 s = 45.0 s (covers full Kozai eccentricity spike at t ~= 41.9s & apocenter recovery) */
    for (uint32_t k = 0U; k < 4500U; ++k) {
        nodal_3body_tick_t rec_kl;
        if (!smoke_step("Kozai", &G_ENGINE_A, 0.01, NODAL_SELECTOR_FULL, &rec_kl) ||
            !smoke_step("Kozai Cartesian", &G_ENGINE_B, 0.01, NODAL_SELECTOR_CARTESIAN, NULL)) {
            return 1;
        }
        kl_final_slots = rec_kl.total_active_slots;

        double e_now = 0.0, inc_now = 0.0;
        compute_inner_kozai_elements(1.0, G_ENGINE_A.mass, G_ENGINE_A.q, G_ENGINE_A.p, &e_now, &inc_now);
        if (e_now > kl_max_ecc && rec_kl.min_r > 0.05) { kl_max_ecc = e_now; }
        if (inc_now < kl_min_inc) { kl_min_inc = inc_now; }
        if (inc_now > kl_max_inc) { kl_max_inc = inc_now; }
    }
    const double   kl_ks_rel_E      = G_ENGINE_A.max_rel_energy_err;
    const double   kl_ungated_rel_E = G_ENGINE_B.max_rel_energy_err;
    const double   kl_L_vec_err     = G_ENGINE_A.max_abs_L_vec_err;
    const double   kl_bilin_err     = G_ENGINE_A.max_ks_bilinear_err;
    const double   kl_spinor_u34    = G_ENGINE_A.max_spinor_u34_norm;
    const double   kl_min_r         = G_ENGINE_A.min_pair_dist_seen;
    const uint32_t kl_n2_prom       = G_ENGINE_A.n2_promotions_total;
    const uint32_t kl_evictions     = G_ENGINE_A.evictions_total;
    const uint16_t kl_peak_slots    = G_ENGINE_A.peak_active_slots;

    /* ========================================================================
     * BENCHMARK 3: Coplanar Hierarchical High-Eccentricity Close Encounter (e = 0.996)
     * ======================================================================== */
    const double hier_m[3] = { 1.0, 1.0, 0.5 };
    const double r_apo = 1.996;
    const double v_rel_apo = sqrt(2.0 * 0.004 / 1.996);
    const double R_out = 14.0, M_tot_h = 2.5;
    const double v_rel_out = sqrt(M_tot_h / R_out);
    vec3_t hier_q[3] = {
        { -0.5 * r_apo - (0.5 / M_tot_h) * R_out, 0.0, 0.0 },
        {  0.5 * r_apo - (0.5 / M_tot_h) * R_out, 0.0, 0.0 },
        {  (2.0 / M_tot_h) * R_out,               0.0, 0.0 }
    };
    vec3_t hier_v[3] = {
        { 0.0, -0.5 * v_rel_apo - (0.5 / M_tot_h) * v_rel_out, 0.0 },
        { 0.0,  0.5 * v_rel_apo - (0.5 / M_tot_h) * v_rel_out, 0.0 },
        { 0.0,  (2.0 / M_tot_h) * v_rel_out,                   0.0 }
    };
    (void)nodal_symplectic_init_3d(&G_ENGINE_A, 1.0, hier_m, hier_q, hier_v, all_present, 0.85, 0.20, 14U);
    (void)nodal_symplectic_init_3d(&G_ENGINE_B, 1.0, hier_m, hier_q, hier_v, all_present, 0.85, 0.20, 14U);
    for (uint32_t k = 0U; k < 1350U; ++k) {
        if (!smoke_step("hierarchical", &G_ENGINE_A, 0.01, NODAL_SELECTOR_FULL, NULL) ||
            !smoke_step("hierarchical Cartesian", &G_ENGINE_B, 0.01, NODAL_SELECTOR_CARTESIAN, NULL)) {
            return 1;
        }
    }
    const double hier_ks_rel_E      = G_ENGINE_A.max_rel_energy_err;
    const double hier_ungated_rel_E = G_ENGINE_B.max_rel_energy_err;

    /* ========================================================================
     * BENCHMARK 4: Pythagorean (3, 4, 5) Chaotic Scattering (N2 + N3 Triad)
     * ======================================================================== */
    const double pyth_m[3] = { 3.0, 4.0, 5.0 };
    const vec3_t pyth_q[3] = { { 1.0,  3.0, 0.0 }, { -2.0, -1.0, 0.0 }, { 1.0, -1.0, 0.0 } };
    const vec3_t pyth_v[3] = { { 0.0,  0.0, 0.0 }, {  0.0,  0.0, 0.0 }, { 0.0,  0.0, 0.0 } };

    (void)nodal_symplectic_init_3d(&G_ENGINE_A, 1.0, pyth_m, pyth_q, pyth_v, all_present, 0.95, 2.15, 12U);
    for (uint32_t k = 0U; k < 2000U; ++k) {
        if (!smoke_step("Pythagorean", &G_ENGINE_A, 0.01, NODAL_SELECTOR_FULL, NULL)) {
            return 1;
        }
    }
    const double   pyth_rel_E = G_ENGINE_A.max_rel_energy_err;
    const double   pyth_min_r = G_ENGINE_A.min_pair_dist_seen;
    const uint32_t pyth_n2    = G_ENGINE_A.n2_promotions_total;
    const uint32_t pyth_n3    = G_ENGINE_A.n3_promotions_total;
    const uint32_t pyth_taut  = G_ENGINE_A.tautology_violations_ever;

    /* ========================================================================
     * BENCHMARK 5: 3D Q16.48 (`__int128`) Exact Time-Reversible Lattice (18D)
     * ======================================================================== */
    int64_t q0_q48[3][3], p0_q48[3][3], q_lat[3][3], p_lat[3][3];
    vec3_t  qf64[3], pf64[3];
    const double rev_m[3] = { 1.0, 1.0, 1.0 };
    const vec3_t rev_q0[3] = {
        {  0.85, -0.31,  0.42 },
        { -0.72,  0.44, -0.19 },
        { -0.13, -0.13, -0.23 }
    };
    const vec3_t rev_p0[3] = {
        {  0.34,  0.51, -0.28 },
        {  0.29, -0.62,  0.41 },
        { -0.63,  0.11, -0.13 }
    };
    for (uint8_t i = 0U; i < 3U; ++i) {
        double qi[3] = { rev_q0[i].x, rev_q0[i].y, rev_q0[i].z };
        double pi[3] = { rev_p0[i].x, rev_p0[i].y, rev_p0[i].z };
        for (uint8_t d = 0U; d < 3U; ++d) {
            q0_q48[i][d] = double_to_q48_clamped(qi[d]);
            p0_q48[i][d] = double_to_q48_clamped(pi[d]);
            q_lat[i][d]  = q0_q48[i][d];
            p_lat[i][d]  = p0_q48[i][d];
        }
        qf64[i] = rev_q0[i];
        pf64[i] = rev_p0[i];
    }
    const double  dt_rev_f64 = 0.0025;
    nodal_work_t reversal_work = {0};
    const int64_t dt_rev_q48 = double_to_q48_clamped(dt_rev_f64);
    for (uint32_t k = 0U; k < 4000U; ++k) {
        q48_lattice_verlet_3d_step(q_lat, p_lat, +dt_rev_q48);
        if (!cartesian_verlet_3d_substep(1.0, rev_m, qf64, pf64, +dt_rev_f64, &reversal_work)) {
            return 1;
        }
    }
    for (uint32_t k = 0U; k < 4000U; ++k) {
        q48_lattice_verlet_3d_step(q_lat, p_lat, -dt_rev_q48);
        if (!cartesian_verlet_3d_substep(1.0, rev_m, qf64, pf64, -dt_rev_f64, &reversal_work)) {
            return 1;
        }
    }

    uint64_t q48_max_ulp_err = 0ULL;
    double   f64_rev_pos_err = 0.0;
    for (uint8_t i = 0U; i < 3U; ++i) {
        for (uint8_t d = 0U; d < 3U; ++d) {
            int64_t dq = q_lat[i][d] - q0_q48[i][d];
            int64_t dp = p_lat[i][d] - p0_q48[i][d];
            uint64_t uq = (uint64_t)((dq < 0) ? -dq : dq);
            uint64_t up = (uint64_t)((dp < 0) ? -dp : dp);
            if (uq > q48_max_ulp_err) { q48_max_ulp_err = uq; }
            if (up > q48_max_ulp_err) { q48_max_ulp_err = up; }
        }
        double e = v3_norm(v3_sub(qf64[i], rev_q0[i]));
        if (e > f64_rev_pos_err) { f64_rev_pos_err = e; }
    }

    if (!nodal_clock_now(&ts1)) { return 2; }
    const double elapsed_ms = 1e3 * nodal_clock_elapsed(ts0, ts1);
    if (elapsed_ms < 0.0) { return 2; }

    printf("{\n");
    printf("  \"engine\": \"RWP-BGN Spatial 3D Symplectic 3-Body C11 Engine (4D KS Spinors v3.0)\",\n");
    printf("  \"sram_footprint_bytes\": %zu,\n", sizeof(nodal_symplectic_sram_t));
    printf("  \"slot_descriptor_bytes\": %zu,\n", sizeof(nodal_slot_sram_t));
    printf("  \"wall_time_ms\": %.2f,\n", elapsed_ms);
    printf("  \"figure8_planar_slice\": {\n");
    printf("    \"one_period_closure_pos_err\": %.3e,\n", fig8_1T_pos_err);
    printf("    \"ten_period_max_rel_energy_err\": %.3e,\n", fig8_10T_rel_E);
    printf("    \"ten_period_max_L_vec_err\": %.3e,\n", fig8_10T_L_err);
    printf("    \"spurious_n2_promotions\": %u\n", (unsigned)fig8_n2_prom);
    printf("  },\n");
    printf("  \"kozai_lidov_3d_close_encounter\": {\n");
    printf("    \"initial_inclination_deg\": 88.50,\n");
    printf("    \"min_inclination_deg\": %.2f,\n", kl_min_inc);
    printf("    \"max_inclination_deg\": %.2f,\n", kl_max_inc);
    printf("    \"max_excited_eccentricity\": %.6f,\n", kl_max_ecc);
    printf("    \"min_3d_pericenter_r\": %.6f,\n", kl_min_r);
    printf("    \"ks_4d_l2g_max_rel_energy_err\": %.3e,\n", kl_ks_rel_E);
    printf("    \"ungated_3d_yoshida6_max_rel_energy_err\": %.3e,\n", kl_ungated_rel_E);
    printf("    \"energy_accuracy_gain_factor\": %.3e,\n", kl_ungated_rel_E / fmax(kl_ks_rel_E, 1e-16));
    printf("    \"max_3d_angular_momentum_err\": %.3e,\n", kl_L_vec_err);
    printf("    \"max_ks_bilinear_hopf_err\": %.3e,\n", kl_bilin_err);
    printf("    \"peak_out_of_plane_spinor_u34_norm\": %.6f,\n", kl_spinor_u34);
    printf("    \"ks_n2_promotions\": %u,\n", (unsigned)kl_n2_prom);
    printf("    \"fatou_lease_evictions\": %u,\n", (unsigned)kl_evictions);
    printf("    \"peak_active_slots\": %u,\n", (unsigned)kl_peak_slots);
    printf("    \"recovered_final_slots\": %u\n", (unsigned)kl_final_slots);
    printf("  },\n");
    printf("  \"hierarchical_coplanar_e0996\": {\n");
    printf("    \"ks_l2g_max_rel_energy_err\": %.3e,\n", hier_ks_rel_E);
    printf("    \"ungated_yoshida6_max_rel_energy_err\": %.3e\n", hier_ungated_rel_E);
    printf("  },\n");
    printf("  \"pythagorean_345_chaotic_scattering\": {\n");
    printf("    \"min_encounter_r\": %.6f,\n", pyth_min_r);
    printf("    \"max_rel_energy_err\": %.3e,\n", pyth_rel_E);
    printf("    \"ks_n2_promotions\": %u,\n", (unsigned)pyth_n2);
    printf("    \"n3_logh_triad_promotions\": %u,\n", (unsigned)pyth_n3);
    printf("    \"tautology_violations\": %u\n", (unsigned)pyth_taut);
    printf("  },\n");
    printf("  \"q48_3d_integer_lattice_reversibility\": {\n");
    printf("    \"steps_forward_plus_backward\": 8000,\n");
    printf("    \"q16_48_max_ulp_error_18d\": %" PRIu64 ",\n", q48_max_ulp_err);
    printf("    \"ieee754_f64_verlet_3d_pos_drift\": %.3e\n", f64_rev_pos_err);
    printf("  }\n");
    printf("}\n");

    bool pass = (fig8_1T_pos_err < 1e-6) &&
                (fig8_10T_rel_E < 1e-12) &&
                (fig8_n2_prom == 0U) &&
                (kl_min_r < 0.008) &&
                (kl_max_ecc > 0.995) &&
                (kl_min_inc < 55.0) &&
                (kl_ks_rel_E < 1e-11) &&
                (kl_ungated_rel_E > 1e-2) &&
                (kl_bilin_err < 1e-14) &&
                (kl_spinor_u34 > 0.10) &&
                (kl_n2_prom >= 2U) &&
                (kl_evictions >= 2U) &&
                (kl_final_slots == 6U) &&
                (hier_ks_rel_E < 1e-11) &&
                (pyth_rel_E < 1e-10) &&
                (pyth_n2 >= 1U) &&
                (pyth_n3 >= 1U) &&
                (pyth_taut == 0U) &&
                (q48_max_ulp_err == 0ULL);

    return pass ? 0 : 1;
}
#endif
