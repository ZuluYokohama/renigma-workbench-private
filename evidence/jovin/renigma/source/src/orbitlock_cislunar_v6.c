#include "../include/orbitlock_cislunar_v6.h"
#include <math.h>

#define OL_PI 3.14159265358979323846264338327950288

static uint64_t ol_hash_u64(uint64_t h, uint64_t v) {
    const uint64_t prime = 0x100000001b3ULL;
    for (int i = 0; i < 8; ++i) {
        h ^= (v & 0xffULL);
        h *= prime;
        v >>= 8;
    }
    return h;
}

static uint64_t ol_hash_f64(uint64_t h, double x) {
    int64_t q = (int64_t)llround(x * 1e6);
    return ol_hash_u64(h, (uint64_t)q);
}

static double ol_norm3(const double a[3]) {
    return sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
}

static double ol_wrap_pi(double a) {
    while (a >  OL_PI) a -= 2.0 * OL_PI;
    while (a < -OL_PI) a += 2.0 * OL_PI;
    return a;
}

void orbitlock_default_env(orbitlock_env_t *env) {
    env->mu_earth       = 398600.4418;
    env->mu_moon        = 4902.800066;
    env->mu_sun         = 132712440018.0;
    env->r_earth_eq     = 6378.137;
    env->r_moon_eq      = 1737.4;
    env->j2_earth       = 1.08262668e-3;
    env->cr_area_over_m = 2.4e-8; /* Cr=1.2, A/m=0.02 m^2/kg => 2.4e-8 km^2/kg */
    env->moon_sma_km    = 384400.0;
    env->moon_omega     = sqrt((env->mu_earth + env->mu_moon) /
                               (384400.0 * 384400.0 * 384400.0));
    env->sun_dist_km    = 149597870.7;
    env->sun_omega      = 1.99098659277e-7;
    env->enable_j2      = 1u;
    env->enable_sun     = 1u;
    env->enable_srp     = 1u;
    env->pad0           = 0u;
}

void orbitlock_moon_ephem(const orbitlock_env_t *env, double t_sec,
                          double r_earth_bary[3], double v_earth_bary[3],
                          double r_moon_bary[3],  double v_moon_bary[3]) {
    const double mu_tot = env->mu_earth + env->mu_moon;
    const double mu_rat = env->mu_moon / mu_tot;
    const double D      = env->moon_sma_km;
    const double w      = env->moon_omega;
    const double th     = w * t_sec;
    const double inc    = 5.145 * (OL_PI / 180.0);
    const double ci     = cos(inc);
    const double si     = sin(inc);
    const double ct     = cos(th);
    const double st     = sin(th);

    const double d_em[3] = { D * ct, D * st * ci, D * st * si };
    const double v_em[3] = { -D * w * st, D * w * ct * ci, D * w * ct * si };

    for (int k = 0; k < 3; ++k) {
        r_earth_bary[k] = -mu_rat * d_em[k];
        v_earth_bary[k] = -mu_rat * v_em[k];
        r_moon_bary[k]  = (1.0 - mu_rat) * d_em[k];
        v_moon_bary[k]  = (1.0 - mu_rat) * v_em[k];
    }
}

static void ol_sun_pos_bary(const orbitlock_env_t *env, double t_sec, double r_sun[3]) {
    const double th = env->sun_omega * t_sec + 0.42;
    r_sun[0] = env->sun_dist_km * cos(th);
    r_sun[1] = env->sun_dist_km * sin(th);
    r_sun[2] = 0.0;
}

/* Battin's rationalized third-body tidal acceleration:
 * Computes -mu_p * ( (r_vec - p_vec)/|r_vec - p_vec|^3 + p_vec/|p_vec|^3 )
 * with zero catastrophic cancellation when |r_vec| << |p_vec|.
 */
static void ol_battin_third_body(double mu_p, const double r_vec[3], const double p_vec[3], double acc_out[3]) {
    double d_diff[3] = { r_vec[0] - p_vec[0], r_vec[1] - p_vec[1], r_vec[2] - p_vec[2] };
    double p2 = p_vec[0]*p_vec[0] + p_vec[1]*p_vec[1] + p_vec[2]*p_vec[2];
    double d2 = d_diff[0]*d_diff[0] + d_diff[1]*d_diff[1] + d_diff[2]*d_diff[2];
    if (p2 < 1e-12 || d2 < 1e-12) {
        acc_out[0] = acc_out[1] = acc_out[2] = 0.0;
        return;
    }
    double q = (r_vec[0]*(r_vec[0] - 2.0*p_vec[0]) +
                r_vec[1]*(r_vec[1] - 2.0*p_vec[1]) +
                r_vec[2]*(r_vec[2] - 2.0*p_vec[2])) / p2;
    double one_plus_q = 1.0 + q;
    if (one_plus_q < 1e-15) one_plus_q = 1e-15;
    double f_q = q * (3.0 + 3.0*q + q*q) / (1.0 + pow(one_plus_q, 1.5));
    double inv_d3 = 1.0 / (d2 * sqrt(d2));
    for (int k = 0; k < 3; ++k) {
        acc_out[k] = -mu_p * inv_d3 * (r_vec[k] + f_q * p_vec[k]);
    }
}

static int ol_in_cyl_shadow(const double r_sc_rel_body[3], const double sun_dir_unit[3], double R_body) {
    double proj = r_sc_rel_body[0]*sun_dir_unit[0] +
                  r_sc_rel_body[1]*sun_dir_unit[1] +
                  r_sc_rel_body[2]*sun_dir_unit[2];
    if (proj >= 0.0) return 0;
    double perp2 = (r_sc_rel_body[0]*r_sc_rel_body[0] +
                    r_sc_rel_body[1]*r_sc_rel_body[1] +
                    r_sc_rel_body[2]*r_sc_rel_body[2]) - proj*proj;
    return (perp2 < R_body * R_body) ? 1 : 0;
}

/* Exact perturbing acceleration d^2 r_rel / dt^2 + mu_prim * r_rel / r^3
 * Algebraically identical across Earth-KS (prim=0), Moon-KS (prim=1), and Barycentric Cowell!
 */
static void ol_pert_accel(const orbitlock_env_t *env, int primary_id, double t_sec,
                          const double r_rel[3], double a_pert[3], uint32_t *shadow_flag) {
    double re[3], ve[3], rm[3], vm[3], rsun[3];
    orbitlock_moon_ephem(env, t_sec, re, ve, rm, vm);
    ol_sun_pos_bary(env, t_sec, rsun);

    double r_bary[3], r_sc_earth[3], r_sc_moon[3], p_other[3];
    if (primary_id == 0) {
        for (int k = 0; k < 3; ++k) {
            r_bary[k]     = re[k] + r_rel[k];
            r_sc_earth[k] = r_rel[k];
            r_sc_moon[k]  = r_bary[k] - rm[k];
            p_other[k]    = rm[k] - re[k];
        }
    } else {
        for (int k = 0; k < 3; ++k) {
            r_bary[k]     = rm[k] + r_rel[k];
            r_sc_moon[k]  = r_rel[k];
            r_sc_earth[k] = r_bary[k] - re[k];
            p_other[k]    = re[k] - rm[k];
        }
    }

    double a_3b[3] = {0.0, 0.0, 0.0};
    ol_battin_third_body((primary_id == 0) ? env->mu_moon : env->mu_earth, r_rel, p_other, a_3b);

    double a_sun[3] = {0.0, 0.0, 0.0};
    if (env->enable_sun) {
        ol_battin_third_body(env->mu_sun, r_bary, rsun, a_sun);
    }

    double a_j2[3] = {0.0, 0.0, 0.0};
    if (env->enable_j2) {
        double r2 = r_sc_earth[0]*r_sc_earth[0] + r_sc_earth[1]*r_sc_earth[1] + r_sc_earth[2]*r_sc_earth[2];
        if (r2 > 1.0) {
            double r1 = sqrt(r2);
            double r5 = r2 * r2 * r1;
            double z2_r2 = (r_sc_earth[2]*r_sc_earth[2]) / r2;
            double k_j2 = -1.5 * env->j2_earth * env->mu_earth * (env->r_earth_eq * env->r_earth_eq) / r5;
            a_j2[0] = k_j2 * r_sc_earth[0] * (1.0 - 5.0 * z2_r2);
            a_j2[1] = k_j2 * r_sc_earth[1] * (1.0 - 5.0 * z2_r2);
            a_j2[2] = k_j2 * r_sc_earth[2] * (3.0 - 5.0 * z2_r2);
        }
    }

    double a_srp[3] = {0.0, 0.0, 0.0};
    if (env->enable_srp && env->cr_area_over_m > 0.0) {
        double to_sun[3] = { rsun[0] - r_bary[0], rsun[1] - r_bary[1], rsun[2] - r_bary[2] };
        double ds = ol_norm3(to_sun);
        if (ds > 1.0) {
            double sun_u[3] = { to_sun[0]/ds, to_sun[1]/ds, to_sun[2]/ds };
            int eclipsed = ol_in_cyl_shadow(r_sc_earth, sun_u, env->r_earth_eq) ||
                           ol_in_cyl_shadow(r_sc_moon,  sun_u, env->r_moon_eq);
            if (eclipsed) {
                if (shadow_flag) *shadow_flag |= ORBITLOCK_FLAG_SHADOW_UMBRA;
            } else {
                const double p_srp_km = 4.56e-3;
                const double au_rat2  = (env->sun_dist_km / ds) * (env->sun_dist_km / ds);
                const double mag      = -p_srp_km * au_rat2 * env->cr_area_over_m;
                a_srp[0] = mag * sun_u[0];
                a_srp[1] = mag * sun_u[1];
                a_srp[2] = mag * sun_u[2];
            }
        }
    }

    for (int k = 0; k < 3; ++k) {
        a_pert[k] = a_3b[k] + a_sun[k] + a_j2[k] + a_srp[k];
    }
}

static void ol_ks_lift(const double r[3], const double v[3], double u[4], double w[4]) {
    double r_mag = ol_norm3(r);
    if (r_mag < 1e-15) {
        u[0] = u[1] = u[2] = u[3] = 0.0;
        w[0] = w[1] = w[2] = w[3] = 0.0;
        return;
    }
    if (r[0] >= 0.0) {
        u[0] = sqrt(0.5 * (r_mag + r[0]));
        u[1] = (u[0] > 1e-15) ? (0.5 * r[1] / u[0]) : 0.0;
        u[2] = (u[0] > 1e-15) ? (0.5 * r[2] / u[0]) : 0.0;
        u[3] = 0.0;
    } else {
        u[1] = sqrt(0.5 * (r_mag - r[0]));
        u[0] = (u[1] > 1e-15) ? (0.5 * r[1] / u[1]) : 0.0;
        u[3] = (u[1] > 1e-15) ? (0.5 * r[2] / u[1]) : 0.0;
        u[2] = 0.0;
    }
    w[0] = 2.0 * ( u[0]*v[0] + u[1]*v[1] + u[2]*v[2]);
    w[1] = 2.0 * (-u[1]*v[0] + u[0]*v[1] + u[3]*v[2]);
    w[2] = 2.0 * (-u[2]*v[0] - u[3]*v[1] + u[0]*v[2]);
    w[3] = 2.0 * ( u[3]*v[0] - u[2]*v[1] + u[1]*v[2]);
}

static void ol_ks_project(const double u[4], const double w[4], double r[3], double v[3]) {
    double r_mag = u[0]*u[0] + u[1]*u[1] + u[2]*u[2] + u[3]*u[3];
    r[0] = u[0]*u[0] - u[1]*u[1] - u[2]*u[2] + u[3]*u[3];
    r[1] = 2.0 * (u[0]*u[1] - u[2]*u[3]);
    r[2] = 2.0 * (u[0]*u[2] + u[1]*u[3]);
    if (r_mag < 1e-18) {
        v[0] = v[1] = v[2] = 0.0;
        return;
    }
    double inv_2r = 0.5 / r_mag;
    v[0] = inv_2r * ( u[0]*w[0] - u[1]*w[1] - u[2]*w[2] + u[3]*w[3]);
    v[1] = inv_2r * ( u[1]*w[0] + u[0]*w[1] - u[3]*w[2] - u[2]*w[3]);
    v[2] = inv_2r * ( u[2]*w[0] + u[3]*w[1] + u[0]*w[2] + u[1]*w[3]);
}

static void ol_ks_rhs(const orbitlock_env_t *env, int primary_id,
                      const double y[10], double dyds[10], uint32_t *flags) {
    const double *u = &y[0];
    const double *w = &y[4];
    const double h_bin = y[8];
    const double t_cur = y[9];

    double r_mag = u[0]*u[0] + u[1]*u[1] + u[2]*u[2] + u[3]*u[3];
    double r_rel[3], v_rel[3];
    ol_ks_project(u, w, r_rel, v_rel);

    double a_pert[3];
    ol_pert_accel(env, primary_id, t_cur, r_rel, a_pert, flags);

    double Lt_a[4];
    Lt_a[0] =  u[0]*a_pert[0] + u[1]*a_pert[1] + u[2]*a_pert[2];
    Lt_a[1] = -u[1]*a_pert[0] + u[0]*a_pert[1] + u[3]*a_pert[2];
    Lt_a[2] = -u[2]*a_pert[0] - u[3]*a_pert[1] + u[0]*a_pert[2];
    Lt_a[3] =  u[3]*a_pert[0] - u[2]*a_pert[1] + u[1]*a_pert[2];

    for (int i = 0; i < 4; ++i) {
        dyds[i]     = 0.25 * w[i];
        dyds[4 + i] = -2.0 * h_bin * u[i] + 2.0 * r_mag * Lt_a[i];
    }
    dyds[8] = -0.5 * (w[0]*Lt_a[0] + w[1]*Lt_a[1] + w[2]*Lt_a[2] + w[3]*Lt_a[3]);
    dyds[9] = r_mag;
}

static void ol_ks_rk4_step(const orbitlock_env_t *env, int primary_id,
                           double ds, double y[10], uint32_t *flags) {
    double k1[10], k2[10], k3[10], k4[10], yt[10];
    ol_ks_rhs(env, primary_id, y, k1, flags);
    for (int i = 0; i < 10; ++i) yt[i] = y[i] + 0.5 * ds * k1[i];
    ol_ks_rhs(env, primary_id, yt, k2, flags);
    for (int i = 0; i < 10; ++i) yt[i] = y[i] + 0.5 * ds * k2[i];
    ol_ks_rhs(env, primary_id, yt, k3, flags);
    for (int i = 0; i < 10; ++i) yt[i] = y[i] + ds * k3[i];
    ol_ks_rhs(env, primary_id, yt, k4, flags);
    for (int i = 0; i < 10; ++i) {
        y[i] += (ds / 6.0) * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
    }
}

int orbitlock_propagate_ks(const orbitlock_env_t *env,
                           double t0_sec, double dt_sec,
                           const double state_in[6],
                           double state_out[6],
                           uint32_t *flags_out,
                           uint32_t *steps_out) {
    uint32_t flags = 0u;
    uint32_t steps = 0u;
    double cur_state[6];
    for (int k = 0; k < 6; ++k) cur_state[k] = state_in[k];

    if (fabs(dt_sec) < 1e-12) {
        for (int k = 0; k < 6; ++k) state_out[k] = cur_state[k];
        if (flags_out) *flags_out = 0u;
        if (steps_out) *steps_out = 0u;
        return ORBITLOCK_OK;
    }

    const double t_end  = t0_sec + dt_sec;
    const double sgn    = (dt_sec >= 0.0) ? 1.0 : -1.0;
    double t_cur        = t0_sec;
    const double r_hill = 61500.0;

    while (sgn * (t_end - t_cur) > 1e-9 && steps < 32768u) {
        double re[3], ve[3], rm[3], vm[3];
        orbitlock_moon_ephem(env, t_cur, re, ve, rm, vm);

        double d_moon[3] = { cur_state[0] - rm[0], cur_state[1] - rm[1], cur_state[2] - rm[2] };
        double r_m = ol_norm3(d_moon);
        int prim = (r_m < r_hill) ? 1 : 0;
        flags |= (prim == 1) ? ORBITLOCK_FLAG_LUNAR_KS_MODE : ORBITLOCK_FLAG_EARTH_KS_MODE;

        double r_rel[3], v_rel[3];
        double mu_prim = (prim == 1) ? env->mu_moon : env->mu_earth;
        for (int k = 0; k < 3; ++k) {
            r_rel[k] = cur_state[k]     - ((prim == 1) ? rm[k] : re[k]);
            v_rel[k] = cur_state[3 + k] - ((prim == 1) ? vm[k] : ve[k]);
        }

        double u[4], w[4];
        ol_ks_lift(r_rel, v_rel, u, w);
        double r_mag = u[0]*u[0] + u[1]*u[1] + u[2]*u[2] + u[3]*u[3];
        double w2    = w[0]*w[0] + w[1]*w[1] + w[2]*w[2] + w[3]*w[3];
        double h_bin = (mu_prim / r_mag) - (w2 / (8.0 * r_mag));

        double y[10] = { u[0], u[1], u[2], u[3], w[0], w[1], w[2], w[3], h_bin, t_cur };

        double v_mag = ol_norm3(v_rel);
        double t_char = r_mag / fmax(v_mag, sqrt(mu_prim / r_mag));
        double dt_want = fmin(fabs(t_end - t_cur), fmax(1.0, 0.012 * t_char));
        if (dt_want > 300.0) dt_want = 300.0;
        double ds = sgn * (dt_want / r_mag);

        ol_ks_rk4_step(env, prim, ds, y, &flags);
        steps++;

        if (sgn * (y[9] - t_end) > 0.0 || fabs(t_end - y[9]) < 1e-6) {
            double y_land[10] = { u[0], u[1], u[2], u[3], w[0], w[1], w[2], w[3], h_bin, t_cur };
            double ds_land = ds * ((t_end - t_cur) / (y[9] - t_cur));
            for (int nr = 0; nr < 4; ++nr) {
                double y_try[10];
                for (int i = 0; i < 10; ++i) y_try[i] = y_land[i];
                ol_ks_rk4_step(env, prim, ds_land, y_try, &flags);
                double err_t = y_try[9] - t_end;
                double r_end = y_try[0]*y_try[0] + y_try[1]*y_try[1] + y_try[2]*y_try[2] + y_try[3]*y_try[3];
                for (int i = 0; i < 10; ++i) y[i] = y_try[i];
                if (fabs(err_t) < 1e-11) break;
                ds_land -= err_t / fmax(r_end, 1e-6);
            }
        }

        t_cur = y[9];
        orbitlock_moon_ephem(env, t_cur, re, ve, rm, vm);
        ol_ks_project(&y[0], &y[4], r_rel, v_rel);
        for (int k = 0; k < 3; ++k) {
            cur_state[k]     = r_rel[k] + ((prim == 1) ? rm[k] : re[k]);
            cur_state[3 + k] = v_rel[k] + ((prim == 1) ? vm[k] : ve[k]);
        }
    }

    for (int k = 0; k < 6; ++k) state_out[k] = cur_state[k];
    if (flags_out) *flags_out = flags;
    if (steps_out) *steps_out = steps;
    return ORBITLOCK_OK;
}

static void ol_bary_cowell_rhs(const orbitlock_env_t *env, double t_sec,
                               const double s[6], double dsdt[6]) {
    double re[3], ve[3], rm[3], vm[3], rsun[3];
    orbitlock_moon_ephem(env, t_sec, re, ve, rm, vm);
    ol_sun_pos_bary(env, t_sec, rsun);

    double de[3] = { s[0] - re[0], s[1] - re[1], s[2] - re[2] };
    double dm[3] = { s[0] - rm[0], s[1] - rm[1], s[2] - rm[2] };
    double re2 = de[0]*de[0] + de[1]*de[1] + de[2]*de[2];
    double rm2 = dm[0]*dm[0] + dm[1]*dm[1] + dm[2]*dm[2];
    double inv_e3 = 1.0 / (re2 * sqrt(re2));
    double inv_m3 = 1.0 / (rm2 * sqrt(rm2));

    double acc[3];
    for (int k = 0; k < 3; ++k) {
        acc[k] = -env->mu_earth * de[k] * inv_e3 - env->mu_moon * dm[k] * inv_m3;
    }

    if (env->enable_sun) {
        double a_sun[3];
        ol_battin_third_body(env->mu_sun, s, rsun, a_sun);
        for (int k = 0; k < 3; ++k) acc[k] += a_sun[k];
    }
    if (env->enable_j2 && re2 > 1.0) {
        double r1 = sqrt(re2);
        double r5 = re2 * re2 * r1;
        double z2 = (de[2]*de[2]) / re2;
        double kj = -1.5 * env->j2_earth * env->mu_earth * (env->r_earth_eq * env->r_earth_eq) / r5;
        acc[0] += kj * de[0] * (1.0 - 5.0 * z2);
        acc[1] += kj * de[1] * (1.0 - 5.0 * z2);
        acc[2] += kj * de[2] * (3.0 - 5.0 * z2);
    }
    if (env->enable_srp && env->cr_area_over_m > 0.0) {
        double to_sun[3] = { rsun[0] - s[0], rsun[1] - s[1], rsun[2] - s[2] };
        double ds = ol_norm3(to_sun);
        double su[3] = { to_sun[0]/ds, to_sun[1]/ds, to_sun[2]/ds };
        int ecl = ol_in_cyl_shadow(de, su, env->r_earth_eq) || ol_in_cyl_shadow(dm, su, env->r_moon_eq);
        if (!ecl) {
            double mag = -4.56e-3 * ((env->sun_dist_km / ds)*(env->sun_dist_km / ds)) * env->cr_area_over_m;
            for (int k = 0; k < 3; ++k) acc[k] += mag * su[k];
        }
    }

    dsdt[0] = s[3]; dsdt[1] = s[4]; dsdt[2] = s[5];
    dsdt[3] = acc[0]; dsdt[4] = acc[1]; dsdt[5] = acc[2];
}

int orbitlock_propagate_cowell_rk4(const orbitlock_env_t *env,
                                   double t0_sec, double dt_sec,
                                   uint32_t n_substeps,
                                   const double state_in[6],
                                   double state_out[6]) {
    if (n_substeps == 0u) n_substeps = 1u;
    double y[6];
    for (int k = 0; k < 6; ++k) y[k] = state_in[k];
    double h = dt_sec / (double)n_substeps;
    double t = t0_sec;
    for (uint32_t step = 0; step < n_substeps; ++step) {
        double k1[6], k2[6], k3[6], k4[6], yt[6];
        ol_bary_cowell_rhs(env, t, y, k1);
        for (int i = 0; i < 6; ++i) yt[i] = y[i] + 0.5*h*k1[i];
        ol_bary_cowell_rhs(env, t + 0.5*h, yt, k2);
        for (int i = 0; i < 6; ++i) yt[i] = y[i] + 0.5*h*k2[i];
        ol_bary_cowell_rhs(env, t + 0.5*h, yt, k3);
        for (int i = 0; i < 6; ++i) yt[i] = y[i] + h*k3[i];
        ol_bary_cowell_rhs(env, t + h, yt, k4);
        for (int i = 0; i < 6; ++i) y[i] += (h/6.0)*(k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
        t += h;
    }
    for (int k = 0; k < 6; ++k) state_out[k] = y[k];
    return ORBITLOCK_OK;
}

static int ol_cholesky6(const double P[6][6], double L[6][6]) {
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) L[i][j] = 0.0;
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = P[i][j];
            for (int k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
            if (i == j) {
                if (sum <= 1e-18) sum = 1e-18;
                L[i][i] = sqrt(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    }
    return 0;
}

static void ol_obs_angles(const double sc_pos[3], const double obs_pos[3], double z[2]) {
    double los[3] = { sc_pos[0] - obs_pos[0], sc_pos[1] - obs_pos[1], sc_pos[2] - obs_pos[2] };
    double r_xy = hypot(los[0], los[1]);
    z[0] = atan2(los[1], los[0]);
    z[1] = atan2(los[2], fmax(r_xy, 1e-12));
}

void orbitlock_ctx_init(orbitlock_ctx_t *ctx,
                        const orbitlock_env_t *env,
                        double t0_sec,
                        const double init_state[6],
                        double sigma_pos_km,
                        double sigma_vel_kms) {
    ctx->env   = *env;
    ctx->t_sec = t0_sec;
    for (int i = 0; i < 6; ++i) {
        ctx->x_est[i] = init_state[i];
        for (int j = 0; j < 6; ++j) ctx->S_chol[i][j] = 0.0;
    }
    ctx->S_chol[0][0] = sigma_pos_km;
    ctx->S_chol[1][1] = sigma_pos_km;
    ctx->S_chol[2][2] = sigma_pos_km;
    ctx->S_chol[3][3] = sigma_vel_kms;
    ctx->S_chol[4][4] = sigma_vel_kms;
    ctx->S_chol[5][5] = sigma_vel_kms;
    ctx->q_pos_km  = 0.015;
    ctx->q_vel_kms = 2.0e-5;
    ctx->chain_hash = 0xcbf29ce484222325ULL;
    ctx->step_counter = 0u;
    ctx->consecutive_maneuver_hits = 0u;
}

int orbitlock_step_angles_od(orbitlock_ctx_t *ctx,
                             double t_target_sec,
                             const orbitlock_optical_obs_t *obs,
                             uint32_t n_obs,
                             orbitlock_od_receipt_t *receipt_out) {
    uint32_t flags = 0u;
    uint32_t total_ks_steps = 0u;
    double dt = t_target_sec - ctx->t_sec;

    const double kappa = 1.0;
    const double gamma = sqrt(6.0 + kappa);
    const double w0    = kappa / (6.0 + kappa);
    const double wi    = 0.5 / (6.0 + kappa);

    double sig_in[ORBITLOCK_SIGMA_PTS][6];
    double sig_prop[ORBITLOCK_SIGMA_PTS][6];

    for (int i = 0; i < 6; ++i) sig_in[0][i] = ctx->x_est[i];
    for (int col = 0; col < 6; ++col) {
        for (int i = 0; i < 6; ++i) {
            sig_in[1 + col][i] = ctx->x_est[i] + gamma * ctx->S_chol[i][col];
            sig_in[7 + col][i] = ctx->x_est[i] - gamma * ctx->S_chol[i][col];
        }
    }

    for (int sp = 0; sp < ORBITLOCK_SIGMA_PTS; ++sp) {
        uint32_t sp_flags = 0u, sp_steps = 0u;
        orbitlock_propagate_ks(&ctx->env, ctx->t_sec, dt, sig_in[sp], sig_prop[sp], &sp_flags, &sp_steps);
        flags |= sp_flags;
        if (sp == 0) total_ks_steps = sp_steps;
    }

    double x_pred[6] = {0};
    for (int sp = 0; sp < ORBITLOCK_SIGMA_PTS; ++sp) {
        double w = (sp == 0) ? w0 : wi;
        for (int i = 0; i < 6; ++i) x_pred[i] += w * sig_prop[sp][i];
    }

    double P_pred[6][6] = {{0}};
    for (int sp = 0; sp < ORBITLOCK_SIGMA_PTS; ++sp) {
        double w = (sp == 0) ? w0 : wi;
        double d[6];
        for (int i = 0; i < 6; ++i) d[i] = sig_prop[sp][i] - x_pred[i];
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) P_pred[i][j] += w * d[i] * d[j];
        }
    }
    double dt_scale = fmax(1.0, fabs(dt) / 600.0);
    for (int i = 0; i < 3; ++i) P_pred[i][i] += (ctx->q_pos_km * ctx->q_pos_km) * dt_scale;
    for (int i = 3; i < 6; ++i) P_pred[i][i] += (ctx->q_vel_kms * ctx->q_vel_kms) * dt_scale;

    ctx->t_sec = t_target_sec;

    if (n_obs > ORBITLOCK_MAX_SENSORS) n_obs = ORBITLOCK_MAX_SENSORS;
    int parent[ORBITLOCK_MAX_SENSORS] = {0, 1, 2, 3};
    for (uint32_t i = 0; i < n_obs; ++i) {
        if (!obs[i].valid) continue;
        for (uint32_t j = i + 1; j < n_obs; ++j) {
            if (!obs[j].valid) continue;
            if ((obs[i].provenance_mask & obs[j].provenance_mask) != 0ULL) {
                int ri = parent[i], rj = parent[j];
                while (parent[ri] != ri) ri = parent[ri];
                while (parent[rj] != rj) rj = parent[rj];
                if (ri != rj) {
                    parent[rj] = ri;
                    flags |= ORBITLOCK_FLAG_CLONE_MERGED;
                }
            }
        }
    }
    int root_cnt[ORBITLOCK_MAX_SENSORS] = {0};
    uint32_t indep_roots = 0u;
    for (uint32_t i = 0; i < n_obs; ++i) {
        if (!obs[i].valid) continue;
        int r = (int)i;
        while (parent[r] != r) r = parent[r];
        parent[i] = r;
        if (root_cnt[r] == 0) indep_roots++;
        root_cnt[r]++;
    }

    double nis_vals[ORBITLOCK_MAX_SENSORS] = {0};
    uint32_t high_nis_indep_roots = 0u;
    int root_flagged[ORBITLOCK_MAX_SENSORS] = {0};
    double max_nis = 0.0;

    double S_cur[6][6];
    ol_cholesky6(P_pred, S_cur);

    for (uint32_t m = 0; m < n_obs; ++m) {
        if (!obs[m].valid) continue;
        double z_pred[2];
        ol_obs_angles(x_pred, obs[m].obs_pos_bary_km, z_pred);
        double nu[2] = {
            ol_wrap_pi(obs[m].ra_rad - z_pred[0]),
            obs[m].dec_rad - z_pred[1]
        };
        double z_sp[ORBITLOCK_SIGMA_PTS][2];
        for (int sp = 0; sp < ORBITLOCK_SIGMA_PTS; ++sp) {
            ol_obs_angles(sig_prop[sp], obs[m].obs_pos_bary_km, z_sp[sp]);
        }
        double r_eff_var = (obs[m].sigma_angle_rad * obs[m].sigma_angle_rad) * (double)root_cnt[parent[m]];
        double Szz[2][2] = {{r_eff_var, 0.0}, {0.0, r_eff_var}};
        for (int sp = 0; sp < ORBITLOCK_SIGMA_PTS; ++sp) {
            double w = (sp == 0) ? w0 : wi;
            double dz0 = ol_wrap_pi(z_sp[sp][0] - z_pred[0]);
            double dz1 = z_sp[sp][1] - z_pred[1];
            Szz[0][0] += w * dz0 * dz0;
            Szz[0][1] += w * dz0 * dz1;
            Szz[1][0] += w * dz1 * dz0;
            Szz[1][1] += w * dz1 * dz1;
        }
        double det = Szz[0][0]*Szz[1][1] - Szz[0][1]*Szz[1][0];
        double nis = 0.0;
        if (det > 1e-30) {
            double inv00 =  Szz[1][1] / det;
            double inv01 = -Szz[0][1] / det;
            double inv11 =  Szz[0][0] / det;
            nis = nu[0]*(inv00*nu[0] + inv01*nu[1]) + nu[1]*(inv01*nu[0] + inv11*nu[1]);
        }
        nis_vals[m] = nis;
        if (nis > max_nis) max_nis = nis;
        if (nis > 16.0 && !root_flagged[parent[m]]) {
            root_flagged[parent[m]] = 1;
            high_nis_indep_roots++;
        }
    }

    int maneuver_now = (indep_roots >= 2u && high_nis_indep_roots >= 2u &&
                        high_nis_indep_roots * 2u >= indep_roots) ? 1 : 0;
    if (maneuver_now) {
        flags |= ORBITLOCK_FLAG_MANEUVER_DET;
        ctx->consecutive_maneuver_hits++;
        for (int i = 0; i < 3; ++i) P_pred[i][i] += 2500.0;
        for (int i = 3; i < 6; ++i) P_pred[i][i] += 0.09;
    } else {
        ctx->consecutive_maneuver_hits = 0u;
    }

    uint32_t glint_rejected = 0u;
    for (uint32_t m = 0; m < n_obs; ++m) {
        if (!obs[m].valid) continue;
        if (!maneuver_now && nis_vals[m] > 20.0) {
            flags |= ORBITLOCK_FLAG_GLINT_REJECTED;
            glint_rejected++;
            continue;
        }

        ol_cholesky6(P_pred, S_cur);
        double sig_u[ORBITLOCK_SIGMA_PTS][6];
        for (int i = 0; i < 6; ++i) sig_u[0][i] = x_pred[i];
        for (int col = 0; col < 6; ++col) {
            for (int i = 0; i < 6; ++i) {
                sig_u[1 + col][i] = x_pred[i] + gamma * S_cur[i][col];
                sig_u[7 + col][i] = x_pred[i] - gamma * S_cur[i][col];
            }
        }

        double z_sp[ORBITLOCK_SIGMA_PTS][2];
        for (int sp = 0; sp < ORBITLOCK_SIGMA_PTS; ++sp) {
            ol_obs_angles(sig_u[sp], obs[m].obs_pos_bary_km, z_sp[sp]);
        }
        double z_hat[2] = { z_sp[0][0], 0.0 };
        double d_ra_sum = 0.0;
        for (int sp = 0; sp < ORBITLOCK_SIGMA_PTS; ++sp) {
            double w = (sp == 0) ? w0 : wi;
            d_ra_sum += w * ol_wrap_pi(z_sp[sp][0] - z_sp[0][0]);
            z_hat[1] += w * z_sp[sp][1];
        }
        z_hat[0] = ol_wrap_pi(z_sp[0][0] + d_ra_sum);

        double r_var = (obs[m].sigma_angle_rad * obs[m].sigma_angle_rad) * (double)root_cnt[parent[m]];
        double Szz[2][2] = {{r_var, 0.0}, {0.0, r_var}};
        double Pxz[6][2] = {{0}};
        for (int sp = 0; sp < ORBITLOCK_SIGMA_PTS; ++sp) {
            double w = (sp == 0) ? w0 : wi;
            double dz[2] = { ol_wrap_pi(z_sp[sp][0] - z_hat[0]), z_sp[sp][1] - z_hat[1] };
            double dx[6];
            for (int i = 0; i < 6; ++i) dx[i] = sig_u[sp][i] - x_pred[i];
            Szz[0][0] += w * dz[0]*dz[0];
            Szz[0][1] += w * dz[0]*dz[1];
            Szz[1][0] += w * dz[1]*dz[0];
            Szz[1][1] += w * dz[1]*dz[1];
            for (int i = 0; i < 6; ++i) {
                Pxz[i][0] += w * dx[i]*dz[0];
                Pxz[i][1] += w * dx[i]*dz[1];
            }
        }

        double det = Szz[0][0]*Szz[1][1] - Szz[0][1]*Szz[1][0];
        if (det <= 1e-30) continue;
        double invS[2][2] = {
            {  Szz[1][1]/det, -Szz[0][1]/det },
            { -Szz[1][0]/det,  Szz[0][0]/det }
        };
        double K[6][2];
        for (int i = 0; i < 6; ++i) {
            K[i][0] = Pxz[i][0]*invS[0][0] + Pxz[i][1]*invS[1][0];
            K[i][1] = Pxz[i][0]*invS[0][1] + Pxz[i][1]*invS[1][1];
        }

        double nu[2] = { ol_wrap_pi(obs[m].ra_rad - z_hat[0]), obs[m].dec_rad - z_hat[1] };
        for (int i = 0; i < 6; ++i) {
            x_pred[i] += K[i][0]*nu[0] + K[i][1]*nu[1];
        }
        double KS[6][2];
        for (int i = 0; i < 6; ++i) {
            KS[i][0] = K[i][0]*Szz[0][0] + K[i][1]*Szz[1][0];
            KS[i][1] = K[i][0]*Szz[0][1] + K[i][1]*Szz[1][1];
        }
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                P_pred[i][j] -= (KS[i][0]*K[j][0] + KS[i][1]*K[j][1]);
            }
        }
        for (int i = 0; i < 6; ++i) {
            for (int j = i + 1; j < 6; ++j) {
                double sym = 0.5 * (P_pred[i][j] + P_pred[j][i]);
                P_pred[i][j] = P_pred[j][i] = sym;
            }
            if (P_pred[i][i] < 1e-16) P_pred[i][i] = 1e-16;
        }
    }

    for (int i = 0; i < 6; ++i) ctx->x_est[i] = x_pred[i];
    ol_cholesky6(P_pred, ctx->S_chol);
    ctx->step_counter++;

    uint64_t prev_h = ctx->chain_hash;
    uint64_t h = ol_hash_u64(prev_h, 0x4f52424c4f434b36ULL);
    h = ol_hash_u64(h, (uint64_t)flags);
    h = ol_hash_u64(h, (uint64_t)indep_roots);
    for (int i = 0; i < 6; ++i) h = ol_hash_f64(h, ctx->x_est[i]);
    ctx->chain_hash = h;

    if (receipt_out) {
        receipt_out->status_flags = flags;
        receipt_out->independent_sensors_used = indep_roots;
        receipt_out->glint_outliers_rejected  = glint_rejected;
        receipt_out->ks_steps_taken           = total_ks_steps;
        for (int k = 0; k < 3; ++k) {
            receipt_out->est_pos_km[k]  = ctx->x_est[k];
            receipt_out->est_vel_kms[k] = ctx->x_est[3 + k];
        }
        receipt_out->pos_3d_sigma_km   = sqrt(P_pred[0][0] + P_pred[1][1] + P_pred[2][2]);
        receipt_out->max_nis           = max_nis;
        receipt_out->prev_receipt_hash = prev_h;
        receipt_out->receipt_hash      = h;
    }
    return ORBITLOCK_OK;
}
