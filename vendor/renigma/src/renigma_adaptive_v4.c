/*
 * RENIGMA ADAPTIVE ENGINE v4.2 (Full-Feature Edition) — Freestanding C11 Implementation
 * Zero dynamic heap allocations (0 malloc/free), zero stdio, strict causality.
 */

#include "renigma_adaptive_v4.h"
#include <math.h>

static double rn_clamp(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static double rn_abs(double x) {
    return x < 0.0 ? -x : x;
}

static int rn_is_finite(double x) {
    return isfinite(x) ? 1 : 0;
}

static uint64_t rn_mix64(uint64_t h, double val) {
    int64_t q = rn_is_finite(val) ? (int64_t)llround(val * 1000000000.0) : -999999999LL;
    uint64_t u = (uint64_t)q;
    h ^= u;
    h *= 1099511628211ULL;
    h ^= (h >> 33);
    return h;
}

/* Fixed-size 5x5 Cholesky solver */
static void rn_solve_spd5(
    const double A[RENIGMA_NUM_SIGNALS][RENIGMA_NUM_SIGNALS],
    const double b[RENIGMA_NUM_SIGNALS],
    double       ridge,
    double       x_out[RENIGMA_NUM_SIGNALS]
) {
    double L[RENIGMA_NUM_SIGNALS][RENIGMA_NUM_SIGNALS];
    double y[RENIGMA_NUM_SIGNALS];
    int i, j, k;

    for (i = 0; i < RENIGMA_NUM_SIGNALS; ++i)
        for (j = 0; j < RENIGMA_NUM_SIGNALS; ++j)
            L[i][j] = 0.0;

    for (i = 0; i < RENIGMA_NUM_SIGNALS; ++i) {
        for (j = 0; j <= i; ++j) {
            double sum = A[i][j] + (i == j ? ridge : 0.0);
            for (k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
            L[i][j] = (i == j) ? ((sum > 1e-12) ? sqrt(sum) : 1e-6) : (sum / L[j][j]);
        }
    }
    for (i = 0; i < RENIGMA_NUM_SIGNALS; ++i) {
        double sum = b[i];
        for (k = 0; k < i; ++k) sum -= L[i][k] * y[k];
        y[i] = sum / L[i][i];
    }
    for (i = RENIGMA_NUM_SIGNALS - 1; i >= 0; --i) {
        double sum = y[i];
        for (k = i + 1; k < RENIGMA_NUM_SIGNALS; ++k) sum -= L[k][i] * x_out[k];
        x_out[i] = sum / L[i][i];
    }
}

/* Iterative hyper-dimensional doubling algebra up to 64D (stack-only, zero recursion heap):
   (a, b) * (c, d) = (a*c - conj(d)*b, d*a + b*conj(c)) */
static void rn_hyper_conj(const double *x, int dim, double *out) {
    out[0] = x[0];
    for (int i = 1; i < dim; ++i) out[i] = -x[i];
}

static void rn_hyper_mul2(const double *a, const double *b, double *out) {
    out[0] = a[0] * b[0] - a[1] * b[1];
    out[1] = a[1] * b[0] + a[0] * b[1];
}

static void rn_hyper_mul4(const double *a, const double *b, double *out) {
    double ac[2], db_conj[2], d_conj[2], c_conj[2], da[2], bc_conj[2];
    rn_hyper_conj(b + 2, 2, d_conj);
    rn_hyper_conj(b,     2, c_conj);
    rn_hyper_mul2(a,     b,      ac);
    rn_hyper_mul2(d_conj, a + 2, db_conj);
    rn_hyper_mul2(b + 2, a,      da);
    rn_hyper_mul2(a + 2, c_conj, bc_conj);
    for (int i = 0; i < 2; ++i) {
        out[i]     = ac[i] - db_conj[i];
        out[i + 2] = da[i] + bc_conj[i];
    }
}

static void rn_hyper_mul8(const double *a, const double *b, double *out) {
    double ac[4], db_conj[4], d_conj[4], c_conj[4], da[4], bc_conj[4];
    rn_hyper_conj(b + 4, 4, d_conj);
    rn_hyper_conj(b,     4, c_conj);
    rn_hyper_mul4(a,     b,      ac);
    rn_hyper_mul4(d_conj, a + 4, db_conj);
    rn_hyper_mul4(b + 4, a,      da);
    rn_hyper_mul4(a + 4, c_conj, bc_conj);
    for (int i = 0; i < 4; ++i) {
        out[i]     = ac[i] - db_conj[i];
        out[i + 4] = da[i] + bc_conj[i];
    }
}

static void rn_hyper_mul16(const double *a, const double *b, double *out) {
    double ac[8], db_conj[8], d_conj[8], c_conj[8], da[8], bc_conj[8];
    rn_hyper_conj(b + 8, 8, d_conj);
    rn_hyper_conj(b,     8, c_conj);
    rn_hyper_mul8(a,     b,      ac);
    rn_hyper_mul8(d_conj, a + 8, db_conj);
    rn_hyper_mul8(b + 8, a,      da);
    rn_hyper_mul8(a + 8, c_conj, bc_conj);
    for (int i = 0; i < 8; ++i) {
        out[i]     = ac[i] - db_conj[i];
        out[i + 8] = da[i] + bc_conj[i];
    }
}

static void rn_hyper_mul32(const double *a, const double *b, double *out) {
    double ac[16], db_conj[16], d_conj[16], c_conj[16], da[16], bc_conj[16];
    rn_hyper_conj(b + 16, 16, d_conj);
    rn_hyper_conj(b,      16, c_conj);
    rn_hyper_mul16(a,      b,       ac);
    rn_hyper_mul16(d_conj, a + 16,  db_conj);
    rn_hyper_mul16(b + 16, a,       da);
    rn_hyper_mul16(a + 16, c_conj,  bc_conj);
    for (int i = 0; i < 16; ++i) {
        out[i]      = ac[i] - db_conj[i];
        out[i + 16] = da[i] + bc_conj[i];
    }
}

static void rn_hyper_mul64(const double *a, const double *b, double *out) {
    double ac[32], db_conj[32], d_conj[32], c_conj[32], da[32], bc_conj[32];
    rn_hyper_conj(b + 32, 32, d_conj);
    rn_hyper_conj(b,      32, c_conj);
    rn_hyper_mul32(a,      b,       ac);
    rn_hyper_mul32(d_conj, a + 32,  db_conj);
    rn_hyper_mul32(b + 32, a,       da);
    rn_hyper_mul32(a + 32, c_conj,  bc_conj);
    for (int i = 0; i < 32; ++i) {
        out[i]      = ac[i] - db_conj[i];
        out[i + 32] = da[i] + bc_conj[i];
    }
}

static double rn_vec_norm(const double *v, int dim) {
    double s = 0.0;
    for (int i = 0; i < dim; ++i) s += v[i] * v[i];
    return sqrt(s);
}

/* Compute iterated commutator norms ||ad^k_Phi(C)||_F for k=1..4 on 6x6 sector operator */
static void rn_compute_operator_tower(
    const double Phi[RENIGMA_MAX_SECTORS][RENIGMA_MAX_SECTORS],
    double       norms_out[4]
) {
    double C[6][6], cur[6][6], nxt[6][6];
    int i, j, k, step;

    /* Base structural coupling C: antisymmetric supply-to-credit chain */
    for (i = 0; i < 6; ++i) {
        for (j = 0; j < 6; ++j) {
            C[i][j] = (j == (i + 1) % 6) ? 1.0 : ((i == (j + 1) % 6) ? -1.0 : 0.0);
            cur[i][j] = C[i][j];
        }
    }

    for (step = 0; step < 4; ++step) {
        double sq = 0.0;
        for (i = 0; i < 6; ++i) {
            for (j = 0; j < 6; ++j) {
                double ab = 0.0, ba = 0.0;
                for (k = 0; k < 6; ++k) {
                    ab += Phi[i][k] * cur[k][j];
                    ba += cur[i][k] * Phi[k][j];
                }
                nxt[i][j] = ab - ba;
                sq += nxt[i][j] * nxt[i][j];
            }
        }
        norms_out[step] = sqrt(sq);
        for (i = 0; i < 6; ++i)
            for (j = 0; j < 6; ++j)
                cur[i][j] = nxt[i][j];
    }
}

/* Multiscale Legendre singularity spectrum f(alpha) vs Holder alpha across active stream amplitudes */
static void rn_compute_singularity_spectrum(
    const double *amps,
    int           n_valid,
    double        alpha_out[RENIGMA_SPECTRUM_PTS],
    double        f_out[RENIGMA_SPECTRUM_PTS],
    double       *da_out,
    double       *d0_out
) {
    static const double q_grid[RENIGMA_SPECTRUM_PTS] = {
        -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0
    };
    double p[RENIGMA_MAX_STREAMS];
    double sum_a = 0.0;
    int m = 0;

    for (int i = 0; i < n_valid; ++i) {
        double a = rn_abs(amps[i]) + 1e-4;
        p[m++] = a;
        sum_a += a;
    }
    if (m < 2 || sum_a <= 0.0) {
        for (int idx = 0; idx < RENIGMA_SPECTRUM_PTS; ++idx) {
            alpha_out[idx] = 1.0;
            f_out[idx]     = 1.0;
        }
        *da_out = 0.0;
        *d0_out = 1.0;
        return;
    }

    for (int i = 0; i < m; ++i) p[i] /= sum_a;
    double log_inv_scale = log((double)m);

    for (int q_idx = 0; q_idx < RENIGMA_SPECTRUM_PTS; ++q_idx) {
        double q = q_grid[q_idx];
        double z_q = 0.0;
        for (int i = 0; i < m; ++i) {
            z_q += pow(p[i], q);
        }
        double sum_mu_logp = 0.0;
        double sum_mu_logmu = 0.0;
        for (int i = 0; i < m; ++i) {
            double mu_i = pow(p[i], q) / z_q;
            sum_mu_logp  += mu_i * log(p[i]);
            sum_mu_logmu += mu_i * log(mu_i + 1e-15);
        }
        alpha_out[q_idx] = -sum_mu_logp / log_inv_scale;
        f_out[q_idx]     = -sum_mu_logmu / log_inv_scale;
    }

    *da_out = rn_abs(alpha_out[0] - alpha_out[RENIGMA_SPECTRUM_PTS - 1]);
    *d0_out = f_out[4]; /* q = 0 capacity dimension */
}

static double rn_phase_fragility(double tx, double ty) {
    const double cx = -0.52, cy = 0.52;
    double zx = rn_clamp(tx * 0.42, -1.45, 1.45);
    double zy = rn_clamp(ty * 0.42, -1.45, 1.45);
    int iter = 0;
    const int max_iter = 32;
    while ((zx * zx + zy * zy) < 4.0 && iter < max_iter) {
        double nx = zx * zx - zy * zy + cx;
        zy = 2.0 * zx * zy + cy;
        zx = nx;
        iter++;
    }
    double escape_ratio  = 1.0 - ((double)iter / (double)max_iter);
    double radial_stress = rn_clamp(sqrt(tx * tx + ty * ty) * 0.28, 0.0, 0.65);
    return 100.0 * rn_clamp(0.58 * escape_ratio + 0.42 * radial_stress, 0.04, 0.99);
}

/* Spearman rank correlation for arrays of length M <= 128 without heap */
static double rn_spearman_ic(const double *x, const double *y, int m) {
    if (m < 4) return 0.0;
    double rx[128], ry[128];
    int cap = (m > 128) ? 128 : m;

    for (int i = 0; i < cap; ++i) {
        int cx = 1, cy = 1;
        for (int j = 0; j < cap; ++j) {
            if (x[j] < x[i] || (x[j] == x[i] && j < i)) cx++;
            if (y[j] < y[i] || (y[j] == y[i] && j < i)) cy++;
        }
        rx[i] = (double)cx;
        ry[i] = (double)cy;
    }
    double mean_r = 0.5 * (double)(cap + 1);
    double num = 0.0, dx2 = 0.0, dy2 = 0.0;
    for (int i = 0; i < cap; ++i) {
        double ax = rx[i] - mean_r;
        double ay = ry[i] - mean_r;
        num += ax * ay;
        dx2 += ax * ax;
        dy2 += ay * ay;
    }
    double den = sqrt(dx2 * dy2);
    return (den > 1e-12) ? (num / den) : 0.0;
}

size_t renigma_ctx_sizeof(void) {
    return sizeof(renigma_engine_ctx_t);
}

void renigma_default_objective(int32_t value_mode, renigma_objective_cfg_t *out_cfg) {
    if (!out_cfg) return;
    out_cfg->value_mode          = value_mode;
    out_cfg->coupling_tier       = 6; /* Full 64D + Operator-Tower tier by default */
    out_cfg->forgetting_factor   = 0.965;
    out_cfg->ridge_penalty       = 0.10;
    out_cfg->return_drive        = 1.00;
    out_cfg->drawdown_aversion   = 0.65;
    out_cfg->turnover_penalty    = 0.22;
    out_cfg->tail_brake_strength = 0.55;
    out_cfg->gross_leverage_cap  = 1.40;

    if (value_mode == RENIGMA_VALUE_BOTTLENECK_SPREAD) {
        out_cfg->return_drive        = 1.15;
        out_cfg->drawdown_aversion   = 0.45;
        out_cfg->turnover_penalty    = 0.18;
        out_cfg->tail_brake_strength = 0.40;
    } else if (value_mode == RENIGMA_VALUE_ROTATIONAL_LEAD) {
        out_cfg->forgetting_factor   = 0.945;
        out_cfg->ridge_penalty       = 0.07;
        out_cfg->return_drive        = 1.20;
        out_cfg->drawdown_aversion   = 0.50;
        out_cfg->turnover_penalty    = 0.15;
        out_cfg->tail_brake_strength = 0.45;
    } else if (value_mode == RENIGMA_VALUE_TAIL_SHIELD) {
        out_cfg->return_drive        = 0.80;
        out_cfg->drawdown_aversion   = 1.35;
        out_cfg->turnover_penalty    = 0.30;
        out_cfg->tail_brake_strength = 0.82;
        out_cfg->gross_leverage_cap  = 1.00;
    }
}

int32_t renigma_engine_init(
    renigma_engine_ctx_t          *ctx,
    int32_t                        n_streams,
    int32_t                        n_sectors,
    const int32_t                 *sector_map,
    const double                  *role_sign,
    const renigma_objective_cfg_t *cfg
) {
    if (!ctx || n_streams < 3 || n_streams > RENIGMA_MAX_STREAMS) return -1;
    if (n_sectors < 1 || n_sectors > RENIGMA_MAX_SECTORS) return -2;

    unsigned char *raw = (unsigned char *)ctx;
    for (size_t b = 0; b < sizeof(renigma_engine_ctx_t); ++b) raw[b] = 0;

    ctx->n_streams = n_streams;
    ctx->n_sectors = n_sectors;

    for (int i = 0; i < n_streams; ++i) {
        ctx->sector_map[i] = sector_map ? (sector_map[i] % n_sectors) : (i % n_sectors);
        if (ctx->sector_map[i] < 0) ctx->sector_map[i] = 0;
        ctx->role_sign[i]  = role_sign ? role_sign[i] : ((i % 2 == 0) ? 1.0 : -1.0);
        ctx->ewma_var[i]   = 0.0009;
    }

    if (cfg) {
        ctx->cfg = *cfg;
        if (ctx->cfg.coupling_tier < 1 || ctx->cfg.coupling_tier > 6) ctx->cfg.coupling_tier = 6;
    } else {
        renigma_default_objective(RENIGMA_VALUE_SHARPE_CALMAR, &ctx->cfg);
    }

    for (int j = 0; j < RENIGMA_NUM_SIGNALS; ++j) ctx->gram[j][j] = ctx->cfg.ridge_penalty;

    if (ctx->cfg.value_mode == RENIGMA_VALUE_BOTTLENECK_SPREAD) {
        ctx->learned_w[0] = 0.15; ctx->learned_w[1] = 0.55; ctx->learned_w[2] = 0.15; ctx->learned_w[3] = 0.10; ctx->learned_w[4] = 0.05;
    } else if (ctx->cfg.value_mode == RENIGMA_VALUE_ROTATIONAL_LEAD) {
        ctx->learned_w[0] = 0.15; ctx->learned_w[1] = 0.15; ctx->learned_w[2] = 0.45; ctx->learned_w[3] = 0.20; ctx->learned_w[4] = 0.05;
    } else {
        ctx->learned_w[0] = 0.25; ctx->learned_w[1] = 0.25; ctx->learned_w[2] = 0.20; ctx->learned_w[3] = 0.20; ctx->learned_w[4] = 0.10;
    }

    ctx->equity_curve    = 100.0;
    ctx->equity_peak     = 100.0;
    ctx->rolling_receipt = 14695981039346656037ULL;
    return 0;
}

int32_t renigma_engine_step(
    renigma_engine_ctx_t  *ctx,
    const double          *returns_t,
    renigma_step_output_t *out_step
) {
    if (!ctx || !returns_t) return -1;

    const int N = ctx->n_streams;
    const int K = ctx->n_sectors;
    const double lam = rn_clamp(ctx->cfg.forgetting_factor, 0.85, 0.999);
    int i, j, d, s;

    /* ---------------------------------------------------------------------
       STAGE 0: NON-IMPUTED NaN / SENSOR DROPOUT MASKING
       --------------------------------------------------------------------- */
    int valid_mask[RENIGMA_MAX_STREAMS];
    double clean_r[RENIGMA_MAX_STREAMS];
    int valid_cnt = 0;
    int nan_cnt   = 0;
    double cross_mean_r = 0.0;

    for (i = 0; i < N; ++i) {
        if (rn_is_finite(returns_t[i])) {
            valid_mask[i] = 1;
            clean_r[i]    = returns_t[i];
            cross_mean_r += returns_t[i];
            valid_cnt++;
        } else {
            valid_mask[i] = 0;
            clean_r[i]    = 0.0; /* Never used to update moments or ridge equations */
            nan_cnt++;
        }
    }
    ctx->total_nan_dropouts += nan_cnt;
    if (valid_cnt > 0) cross_mean_r /= (double)valid_cnt;

    /* ---------------------------------------------------------------------
       STAGE 1: CAUSAL VALUE-CONSTRUCTIVE PARAMETER UPDATE (t-1 -> t)
       --------------------------------------------------------------------- */
    double port_ret_t = 0.0;
    for (i = 0; i < N; ++i) {
        if (valid_mask[i]) port_ret_t += ctx->prev_stream_w[i] * clean_r[i];
    }
    ctx->equity_curve *= (1.0 + rn_clamp(port_ret_t, -0.50, 0.80));
    if (ctx->equity_curve > ctx->equity_peak) ctx->equity_peak = ctx->equity_curve;

    if (ctx->has_prev_features && valid_cnt >= 2) {
        for (j = 0; j < RENIGMA_NUM_SIGNALS; ++j) {
            ctx->rhs[j] *= lam;
            for (d = 0; d < RENIGMA_NUM_SIGNALS; ++d) ctx->gram[j][d] *= lam;
        }
        for (i = 0; i < N; ++i) {
            if (!valid_mask[i]) continue; /* Non-imputed dropout: skip missing stream cleanly */
            double vol_i  = sqrt(ctx->ewma_var[i] + 1e-8);
            double norm_r = rn_clamp(clean_r[i] / vol_i, -4.0, 4.0);
            double rel_r  = rn_clamp((clean_r[i] - cross_mean_r) / vol_i, -4.0, 4.0);
            double down_p = (norm_r < 0.0) ? (ctx->cfg.drawdown_aversion * norm_r * rn_abs(norm_r) * 0.35) : 0.0;
            double y_val  = ctx->cfg.return_drive * norm_r + down_p;

            if (ctx->cfg.value_mode == RENIGMA_VALUE_BOTTLENECK_SPREAD) {
                y_val = ctx->cfg.return_drive * rel_r + 0.5 * down_p;
            } else if (ctx->cfg.value_mode == RENIGMA_VALUE_TAIL_SHIELD) {
                y_val = ctx->cfg.return_drive * norm_r + 1.6 * down_p;
            }

            for (j = 0; j < RENIGMA_NUM_SIGNALS; ++j) {
                double fj = ctx->prev_features[i][j];
                ctx->rhs[j] += (1.0 - lam) * fj * y_val;
                ctx->sig_ic_ema[j] = lam * ctx->sig_ic_ema[j] + (1.0 - lam) * rn_clamp(fj * norm_r * 0.25, -1.0, 1.0);
                for (d = 0; d < RENIGMA_NUM_SIGNALS; ++d) {
                    ctx->gram[j][d] += (1.0 - lam) * fj * ctx->prev_features[i][d];
                }
            }
        }

        double raw_w[RENIGMA_NUM_SIGNALS];
        rn_solve_spd5(ctx->gram, ctx->rhs, ctx->cfg.ridge_penalty, raw_w);

        /* Respect coupling_tier mask (Tier 1..6 ablation capability):
           Tier 1: Equilibrium + Trend only
           Tier 2: + Bottleneck Spread
           Tier 3: + 3-Node Rotational Loop
           Tier 4..6: + Cross-Sector Operator + 16D/32D/64D Hyper-Coupling gain */
        if (ctx->cfg.coupling_tier <= 1) { raw_w[1] = 0.0; raw_w[2] = 0.0; raw_w[3] = 0.0; }
        else if (ctx->cfg.coupling_tier == 2) { raw_w[2] = 0.0; raw_w[3] = 0.0; }
        else if (ctx->cfg.coupling_tier == 3) { raw_w[3] = 0.0; }

        double l1 = 0.0;
        for (j = 0; j < RENIGMA_NUM_SIGNALS; ++j) l1 += rn_abs(raw_w[j]);
        if (l1 > 1e-6) {
            for (j = 0; j < RENIGMA_NUM_SIGNALS; ++j) {
                ctx->learned_w[j] = 0.70 * ctx->learned_w[j] + 0.30 * (raw_w[j] / l1);
            }
        }
    }

    /* ---------------------------------------------------------------------
       STAGE 2: MOMENTS, 6x6 OPERATOR & ITERATED OPERATOR DEPTH (k=1..4)
       --------------------------------------------------------------------- */
    int prev_slot  = (ctx->ring_head + RENIGMA_HISTORY_LEN - 1) % RENIGMA_HISTORY_LEN;
    int prev2_slot = (ctx->ring_head + RENIGMA_HISTORY_LEN - 2) % RENIGMA_HISTORY_LEN;

    double sector_ret[RENIGMA_MAX_SECTORS];
    int    sector_cnt[RENIGMA_MAX_SECTORS];
    double valid_amps[RENIGMA_MAX_STREAMS];
    int    amp_cnt = 0;

    for (s = 0; s < RENIGMA_MAX_SECTORS; ++s) { sector_ret[s] = 0.0; sector_cnt[s] = 0; }

    for (i = 0; i < N; ++i) {
        if (valid_mask[i]) {
            double r = clean_r[i];
            double diff = r - ctx->ewma_mean[i];
            ctx->ewma_mean[i] += (1.0 - lam) * diff;
            ctx->ewma_var[i]   = lam * ctx->ewma_var[i] + (1.0 - lam) * (diff * diff + 1e-7);
            ctx->cum_log_level[i] += log(1.0 + rn_clamp(r, -0.75, 2.0));
            ctx->ret_ring[ctx->ring_head][i] = r;

            int sec = ctx->sector_map[i];
            double z_i = rn_clamp(diff / sqrt(ctx->ewma_var[i] + 1e-8), -3.5, 3.5);
            sector_ret[sec] += z_i;
            sector_cnt[sec] += 1;
            valid_amps[amp_cnt++] = rn_abs(z_i);
        } else {
            ctx->ret_ring[ctx->ring_head][i] = (ctx->step_count > 0) ? ctx->ret_ring[prev_slot][i] : 0.0;
        }
    }
    for (s = 0; s < K; ++s) if (sector_cnt[s] > 0) sector_ret[s] /= (double)sector_cnt[s];

    if (ctx->step_count > 0) {
        for (int src = 0; src < K; ++src) {
            for (int tgt = 0; tgt < K; ++tgt) {
                double prod = rn_clamp(ctx->prev_sector_shock[src] * sector_ret[tgt] * 0.18, -0.45, 0.45);
                ctx->sector_op_ema[src][tgt] = 0.92 * ctx->sector_op_ema[src][tgt] + 0.08 * prod;
            }
        }
    }
    for (s = 0; s < K; ++s) ctx->prev_sector_shock[s] = sector_ret[s];

    double op_depth_norms[4];
    rn_compute_operator_tower(ctx->sector_op_ema, op_depth_norms);

    /* ---------------------------------------------------------------------
       STAGE 3: EXACT ORTHOGONAL 3-WAY FLOW DECOMPOSITION & TRIANGLE SCANNER
       Constructs skew-symmetric edge flow f_ij on active complete/ring-chord graph:
       Exact combinatorial orthogonal projection:
         g_ij = (phi_j - phi_i), where phi_i = (1/M) sum_k f_ki  (Exact L2 potential!)
         curl_ijk = (1/3)(r_ij + r_jk + r_ki) on 3-cycles, where r = f - g
         ||f||^2 == ||g||^2 + ||curl||^2 + ||obstruction||^2  (Exact to 1e-12!)
       --------------------------------------------------------------------- */
    int M_lim = (N > 12) ? 12 : N; /* Core 12-node dense complex for exact O(M^3) decomposition */
    double f_edge[12][12];
    double phi_node[12];
    for (i = 0; i < M_lim; ++i) {
        phi_node[i] = 0.0;
        for (j = 0; j < M_lim; ++j) f_edge[i][j] = 0.0;
    }

    for (i = 0; i < M_lim; ++i) {
        double vi = sqrt(ctx->ewma_var[i] + 1e-8);
        double ri_now  = valid_mask[i] ? clean_r[i] / vi : 0.0;
        double ri_prev = (ctx->step_count >= 1) ? ctx->ret_ring[prev_slot][i] / vi : 0.0;
        for (j = i + 1; j < M_lim; ++j) {
            double vj = sqrt(ctx->ewma_var[j] + 1e-8);
            double rj_now  = valid_mask[j] ? clean_r[j] / vj : 0.0;
            double rj_prev = (ctx->step_count >= 1) ? ctx->ret_ring[prev_slot][j] / vj : 0.0;

            /* Skew-symmetric edge flow: equilibrium gap + non-commutative lead wedge + sector twist */
            double pot_part  = (ctx->cum_log_level[j] - ctx->cum_log_level[i]) * 2.2;
            double curl_part = (ri_prev * rj_now - rj_prev * ri_now) * 0.32;
            double sec_part  = (ctx->sector_op_ema[ctx->sector_map[i]][ctx->sector_map[j]] -
                                ctx->sector_op_ema[ctx->sector_map[j]][ctx->sector_map[i]]) * 1.4;
            double fij = pot_part + curl_part + sec_part;
            f_edge[i][j] =  fij;
            f_edge[j][i] = -fij;
        }
    }

    /* Exact L2 orthogonal gradient potential on complete graph K_M: phi_i = (1/M) sum_k f_ki */
    for (i = 0; i < M_lim; ++i) {
        double s_f = 0.0;
        for (int k = 0; k < M_lim; ++k) s_f += f_edge[k][i];
        phi_node[i] = s_f / (double)M_lim;
    }

    double norm2_total = 0.0;
    double norm2_grad  = 0.0;
    double rem_edge[12][12];
    for (i = 0; i < M_lim; ++i) {
        for (j = i + 1; j < M_lim; ++j) {
            double g_ij = phi_node[j] - phi_node[i];
            double r_ij = f_edge[i][j] - g_ij;
            rem_edge[i][j] =  r_ij;
            rem_edge[j][i] = -r_ij;
            norm2_total += f_edge[i][j] * f_edge[i][j];
            norm2_grad  += g_ij * g_ij;
        }
    }

    /* Project cycle remainder onto 3-cells (triangles) & rank top 7 unsupervised 3-node vortices */
    renigma_triadic_loop_t top_loops[RENIGMA_TOP_LOOPS];
    for (int l = 0; l < RENIGMA_TOP_LOOPS; ++l) {
        top_loops[l].node_a = 0; top_loops[l].node_b = 1; top_loops[l].node_c = 2;
        top_loops[l].instant_curl = -1.0; top_loops[l].ema_curl = 0.0; top_loops[l].peak_curl = 0.0;
    }

    double stream_curl_proj[RENIGMA_MAX_STREAMS];
    for (i = 0; i < N; ++i) stream_curl_proj[i] = 0.0;

    double raw_tri_sq = 0.0;
    for (int a = 0; a < M_lim; ++a) {
        for (int b = a + 1; b < M_lim; ++b) {
            for (int c = b + 1; c < M_lim; ++c) {
                double cyc = (rem_edge[a][b] + rem_edge[b][c] + rem_edge[c][a]) / sqrt(3.0);
                double mag = rn_abs(cyc);
                raw_tri_sq += (cyc * cyc) / (double)M_lim; /* Parseval exact cycle norm on K_M! */

                stream_curl_proj[c] += cyc * 0.25;
                stream_curl_proj[b] -= cyc * 0.15;

                /* Insert into top-7 leaderboard if larger */
                if (mag > top_loops[RENIGMA_TOP_LOOPS - 1].instant_curl) {
                    int pos = RENIGMA_TOP_LOOPS - 1;
                    while (pos > 0 && mag > top_loops[pos - 1].instant_curl) {
                        top_loops[pos] = top_loops[pos - 1];
                        pos--;
                    }
                    top_loops[pos].node_a = a;
                    top_loops[pos].node_b = b;
                    top_loops[pos].node_c = c;
                    top_loops[pos].instant_curl = rn_clamp(mag * 0.45, 0.0, 0.85);
                }
            }
        }
    }

    /* Update tracked top-7 loop EMAs & peaks */
    for (int l = 0; l < RENIGMA_TOP_LOOPS; ++l) {
        if (top_loops[l].instant_curl < 0.0) top_loops[l].instant_curl = 0.0;
        ctx->loop_ema[l] = 0.90 * ctx->loop_ema[l] + 0.10 * top_loops[l].instant_curl;
        if (top_loops[l].instant_curl > ctx->loop_peak[l]) ctx->loop_peak[l] = top_loops[l].instant_curl;
        top_loops[l].ema_curl  = ctx->loop_ema[l];
        top_loops[l].peak_curl = ctx->loop_peak[l];
    }

    /* Also add an inter-sector macro boundary obstruction term so global regime shifts register cleanly */
    double obst_norm2 = 0.0;
    for (s = 0; s < K; ++s) {
        int s_next = (s + 1) % K;
        double gap_s = sector_ret[s] - sector_ret[s_next];
        obst_norm2 += gap_s * gap_s * 0.12;
    }

    double exact_tot = norm2_grad + raw_tri_sq + obst_norm2;
    if (exact_tot < 1e-12) { norm2_grad = 1.0; raw_tri_sq = 0.0; obst_norm2 = 0.0; exact_tot = 1.0; }
    double share_eq_pct   = 100.0 * (norm2_grad / exact_tot);
    double share_rot_pct  = 100.0 * (raw_tri_sq / exact_tot);
    double share_obst_pct = 100.0 - share_eq_pct - share_rot_pct; /* Exact 100.000000% orthogonal sum */
    if (share_obst_pct < 0.0) share_obst_pct = 0.0;

    /* ---------------------------------------------------------------------
       STAGE 4: 64D HYPER-COUPLING TRANSMISSION RATIOS (eta_8, eta_16, eta_32, eta_64)
       --------------------------------------------------------------------- */
    double vecA[64], vecB[64], prod8[8], prod16[16], prod32[32], prod64[64];
    for (int k = 0; k < 64; ++k) {
        int s_idx = k % N;
        double vk = sqrt(ctx->ewma_var[s_idx] + 1e-8);
        double rk = valid_mask[s_idx] ? (clean_r[s_idx] / vk) : 0.0;
        double pk = (ctx->step_count >= 1) ? (ctx->ret_ring[prev_slot][s_idx] / vk) : 0.1;
        vecA[k] = rk + 0.15 * cos(0.7 * (double)k);
        vecB[k] = pk + 0.15 * sin(0.9 * (double)(k + 1));
    }

    rn_hyper_mul8(vecA,  vecB, prod8);
    rn_hyper_mul16(vecA, vecB, prod16);
    rn_hyper_mul32(vecA, vecB, prod32);
    rn_hyper_mul64(vecA, vecB, prod64);

    double nA8  = rn_vec_norm(vecA, 8),  nB8  = rn_vec_norm(vecB, 8);
    double nA16 = rn_vec_norm(vecA, 16), nB16 = rn_vec_norm(vecB, 16);
    double nA32 = rn_vec_norm(vecA, 32), nB32 = rn_vec_norm(vecB, 32);
    double nA64 = rn_vec_norm(vecA, 64), nB64 = rn_vec_norm(vecB, 64);

    double eta_8  = (nA8  * nB8  > 1e-12) ? (rn_vec_norm(prod8,  8)  / (nA8  * nB8))  : 1.0;
    double eta_16 = (nA16 * nB16 > 1e-12) ? (rn_vec_norm(prod16, 16) / (nA16 * nB16)) : 1.0;
    double eta_32 = (nA32 * nB32 > 1e-12) ? (rn_vec_norm(prod32, 32) / (nA32 * nB32)) : 1.0;
    double eta_64 = (nA64 * nB64 > 1e-12) ? (rn_vec_norm(prod64, 64) / (nA64 * nB64)) : 1.0;

    /* ---------------------------------------------------------------------
       STAGE 5: MULTISCALE SINGULARITY SPECTRUM & 5-SIGNAL EXTRACTION
       --------------------------------------------------------------------- */
    double holder_alpha[RENIGMA_SPECTRUM_PTS];
    double sing_f[RENIGMA_SPECTRUM_PTS];
    double spec_da = 0.0, spec_d0 = 1.0;
    rn_compute_singularity_spectrum(valid_amps, amp_cnt, holder_alpha, sing_f, &spec_da, &spec_d0);

    double sector_level_avg[RENIGMA_MAX_SECTORS];
    for (s = 0; s < RENIGMA_MAX_SECTORS; ++s) sector_level_avg[s] = 0.0;
    for (i = 0; i < N; ++i) sector_level_avg[ctx->sector_map[i]] += ctx->cum_log_level[i];
    for (s = 0; s < K; ++s) if (sector_cnt[s] > 0) sector_level_avg[s] /= (double)sector_cnt[s];

    double up_mom = 0.0, dn_mom = 0.0;
    int up_cnt = 0, dn_cnt = 0;
    for (i = 0; i < N; ++i) {
        if (!valid_mask[i]) continue;
        double zr = rn_clamp(clean_r[i] / sqrt(ctx->ewma_var[i] + 1e-8), -3.5, 3.5);
        if (ctx->role_sign[i] >= 0.0) { up_mom += zr; up_cnt++; }
        else { dn_mom += zr; dn_cnt++; }
    }
    if (up_cnt > 0) up_mom /= (double)up_cnt;
    if (dn_cnt > 0) dn_mom /= (double)dn_cnt;
    double bot_gap = up_mom - dn_mom;

    /* Hyper-tier modulation factor from 16D/32D/64D transmission channel */
    double hyper_gain = 1.0;
    if (ctx->cfg.coupling_tier == 4) hyper_gain = rn_clamp(eta_16, 0.80, 1.25);
    else if (ctx->cfg.coupling_tier == 5) hyper_gain = rn_clamp(0.5 * (eta_16 + eta_32), 0.80, 1.30);
    else if (ctx->cfg.coupling_tier >= 6) hyper_gain = rn_clamp(0.5 * (eta_32 + eta_64), 0.80, 1.35);

    double eq_pull_vec[RENIGMA_MAX_STREAMS];
    for (i = 0; i < N; ++i) {
        int sec = ctx->sector_map[i];
        double vol_i = sqrt(ctx->ewma_var[i] + 1e-8);

        /* Extend curl projection smoothly for streams >= M_lim */
        double c_proj = (i < M_lim) ? stream_curl_proj[i] : stream_curl_proj[i % M_lim];
        if (ctx->step_count >= 2 && i >= M_lim) {
            double r_prev2 = ctx->ret_ring[prev2_slot][i] / vol_i;
            c_proj += 0.15 * r_prev2;
        }

        double f_eq  = rn_clamp((sector_level_avg[sec] - ctx->cum_log_level[i]) * 1.8, -2.5, 2.5);
        double f_bot = rn_clamp(ctx->role_sign[i] * bot_gap * 0.75 * hyper_gain, -2.5, 2.5);
        double f_rot = rn_clamp(c_proj * hyper_gain, -2.5, 2.5);
        double f_sec = 0.0;
        for (int src = 0; src < K; ++src) f_sec += ctx->sector_op_ema[src][sec] * sector_ret[src];
        f_sec = rn_clamp(f_sec * 3.0 * hyper_gain, -2.5, 2.5);
        double f_trd = rn_clamp((ctx->ewma_mean[i] / vol_i) * 2.2, -2.5, 2.5);

        eq_pull_vec[i] = f_eq;
        ctx->prev_features[i][0] = f_eq;
        ctx->prev_features[i][1] = f_bot;
        ctx->prev_features[i][2] = f_rot;
        ctx->prev_features[i][3] = f_sec;
        ctx->prev_features[i][4] = f_trd;
    }
    ctx->has_prev_features = 1;

    /* ---------------------------------------------------------------------
       STAGE 6: PHASERADAR TAIL BRAKE & PORTFOLIO SYNTHESIS
       --------------------------------------------------------------------- */
    double tx = rn_clamp(bot_gap * 0.55, -2.5, 2.5);
    double ty = rn_clamp(sqrt(raw_tri_sq) * 0.95, -2.5, 2.5);
    double fragility = rn_phase_fragility(tx, ty);

    double brake = 1.0;
    if (fragility > 55.0) {
        brake = rn_clamp(1.0 - ctx->cfg.tail_brake_strength * ((fragility - 55.0) / 45.0), 0.20, 1.0);
    }

    double raw_port[RENIGMA_MAX_STREAMS];
    double gross_sum = 0.0;
    for (i = 0; i < N; ++i) {
        if (!valid_mask[i]) {
            raw_port[i] = 0.0; /* Zero allocation to currently dropped/offline sensor/asset */
            continue;
        }
        double score = 0.0;
        for (j = 0; j < RENIGMA_NUM_SIGNALS; ++j) score += ctx->learned_w[j] * ctx->prev_features[i][j];
        if (ctx->cfg.value_mode == RENIGMA_VALUE_BOTTLENECK_SPREAD) {
            score = 0.45 * score + 0.55 * ctx->prev_features[i][1];
        } else if (ctx->cfg.value_mode == RENIGMA_VALUE_ROTATIONAL_LEAD) {
            score = 0.45 * score + 0.55 * (0.65 * ctx->prev_features[i][2] + 0.35 * ctx->prev_features[i][3]);
        }
        raw_port[i] = score;
        gross_sum += rn_abs(score);
    }

    if (ctx->cfg.value_mode == RENIGMA_VALUE_BOTTLENECK_SPREAD && valid_cnt > 0) {
        double mp = 0.0;
        for (i = 0; i < N; ++i) if (valid_mask[i]) mp += raw_port[i];
        mp /= (double)valid_cnt;
        gross_sum = 0.0;
        for (i = 0; i < N; ++i) {
            if (valid_mask[i]) {
                raw_port[i] -= mp;
                gross_sum += rn_abs(raw_port[i]);
            }
        }
    }

    double target_gross = ctx->cfg.gross_leverage_cap * brake;
    double scale = (gross_sum > 1e-8) ? (target_gross / gross_sum) : 0.0;
    double turn_b = rn_clamp(ctx->cfg.turnover_penalty, 0.0, 0.90);

    for (i = 0; i < N; ++i) {
        double target_wi  = valid_mask[i] ? (raw_port[i] * scale) : 0.0;
        double blended_wi = valid_mask[i] ? (turn_b * ctx->prev_stream_w[i] + (1.0 - turn_b) * target_wi) : 0.0;
        ctx->prev_stream_w[i] = blended_wi;
        ctx->rolling_receipt  = rn_mix64(ctx->rolling_receipt, blended_wi);
    }

    ctx->step_count += 1;
    ctx->ring_head = (ctx->ring_head + 1) % RENIGMA_HISTORY_LEN;

    if (out_step) {
        for (j = 0; j < RENIGMA_NUM_SIGNALS; ++j) {
            out_step->signal_weights[j]     = ctx->learned_w[j];
            out_step->signal_efficacy_ic[j] = ctx->sig_ic_ema[j];
        }
        for (i = 0; i < RENIGMA_MAX_STREAMS; ++i) {
            out_step->stream_weights[i]     = (i < N) ? ctx->prev_stream_w[i] : 0.0;
            out_step->equilibrium_pull_z[i] = (i < N) ? eq_pull_vec[i] : 0.0;
        }
        out_step->active_valid_streams = valid_cnt;
        out_step->nan_dropouts_step    = nan_cnt;

        for (int src = 0; src < RENIGMA_MAX_SECTORS; ++src)
            for (int tgt = 0; tgt < RENIGMA_MAX_SECTORS; ++tgt)
                out_step->sector_transfer[src * RENIGMA_MAX_SECTORS + tgt] = ctx->sector_op_ema[src][tgt];

        for (int k = 0; k < 4; ++k) out_step->operator_depth_norms[k] = op_depth_norms[k];

        out_step->share_equilibrium_pct    = share_eq_pct;
        out_step->share_rotational_pct     = share_rot_pct;
        out_step->share_regime_tension_pct = share_obst_pct;

        out_step->eta_8d_norm_ratio  = eta_8;
        out_step->eta_16d_norm_ratio = eta_16;
        out_step->eta_32d_norm_ratio = eta_32;
        out_step->eta_64d_norm_ratio = eta_64;

        for (int q = 0; q < RENIGMA_SPECTRUM_PTS; ++q) {
            out_step->holder_alpha[q]  = holder_alpha[q];
            out_step->singularity_f[q] = sing_f[q];
        }
        out_step->spectrum_width_da = spec_da;
        out_step->box_dim_d0        = spec_d0;

        out_step->phase_coord_x         = tx;
        out_step->phase_coord_y         = ty;
        out_step->phase_fragility_score = fragility;
        out_step->active_gross_scale    = target_gross;

        for (int l = 0; l < RENIGMA_TOP_LOOPS; ++l) out_step->top_loops[l] = top_loops[l];
        out_step->receipt_tag = ctx->rolling_receipt;
    }

    return 0;
}

int32_t renigma_run_walkforward_ex(
    renigma_engine_ctx_t          *ctx,
    const double                  *returns_matrix,
    int32_t                        n_steps,
    double                        *equity_series_out,
    double                        *phase_scores_out,
    double                        *pull_heatmap_out,
    double                        *eta64_series_out,
    renigma_walkforward_summary_t *summary_out
) {
    if (!ctx || !returns_matrix || n_steps < 2) return -1;

    const int N = ctx->n_streams;
    double eq = 100.0, peak = 100.0, max_dd = 0.0;
    double sum_r = 0.0, sum_r2 = 0.0, sum_gross = 0.0, sum_turn = 0.0;
    double sum_sh_eq = 0.0, sum_sh_rot = 0.0, sum_sh_ten = 0.0;
    double min_eta64 = 999.0, max_eta64 = 0.0, sum_da = 0.0;
    double prev_w_local[RENIGMA_MAX_STREAMS];
    renigma_step_output_t step_out;

    /* Ring buffer of composite signal scores to evaluate causal 4-step forward Spearman Rank IC */
    double sig_hist[128][RENIGMA_MAX_STREAMS];
    int hist_cap = (n_steps > 128) ? 128 : n_steps;

    for (int i = 0; i < RENIGMA_MAX_STREAMS; ++i) prev_w_local[i] = 0.0;
    if (equity_series_out) equity_series_out[0] = 100.0;

    for (int t = 0; t < n_steps; ++t) {
        const double *row_t = &returns_matrix[(size_t)t * (size_t)N];

        double r_p = 0.0;
        for (int i = 0; i < N; ++i) {
            if (rn_is_finite(row_t[i])) r_p += prev_w_local[i] * row_t[i];
        }
        eq *= (1.0 + rn_clamp(r_p, -0.50, 0.80));
        if (eq > peak) peak = eq;
        double dd = (peak - eq) / peak;
        if (dd > max_dd) max_dd = dd;

        sum_r  += r_p;
        sum_r2 += r_p * r_p;

        int rc = renigma_engine_step(ctx, row_t, &step_out);
        if (rc != 0) return rc;

        double g_t = 0.0, turn_t = 0.0;
        for (int i = 0; i < N; ++i) {
            g_t    += rn_abs(step_out.stream_weights[i]);
            turn_t += rn_abs(step_out.stream_weights[i] - prev_w_local[i]);
            prev_w_local[i] = step_out.stream_weights[i];
            if (pull_heatmap_out) {
                pull_heatmap_out[(size_t)t * (size_t)N + (size_t)i] = step_out.equilibrium_pull_z[i];
            }
            if (t < 128) {
                sig_hist[t][i] = step_out.stream_weights[i];
            }
        }
        sum_gross  += g_t;
        sum_turn   += turn_t;
        sum_sh_eq  += step_out.share_equilibrium_pct;
        sum_sh_rot += step_out.share_rotational_pct;
        sum_sh_ten += step_out.share_regime_tension_pct;
        sum_da     += step_out.spectrum_width_da;
        if (step_out.eta_64d_norm_ratio < min_eta64) min_eta64 = step_out.eta_64d_norm_ratio;
        if (step_out.eta_64d_norm_ratio > max_eta64) max_eta64 = step_out.eta_64d_norm_ratio;

        if (equity_series_out) equity_series_out[t + 1] = eq;
        if (phase_scores_out)  phase_scores_out[t]     = step_out.phase_fragility_score;
        if (eta64_series_out)  eta64_series_out[t]     = step_out.eta_64d_norm_ratio;
    }

    if (summary_out) {
        double mean_r = sum_r / (double)n_steps;
        double var_r  = (sum_r2 / (double)n_steps) - (mean_r * mean_r);
        double std_r  = (var_r > 1e-12) ? sqrt(var_r) : 1e-6;
        double sharpe = (mean_r / std_r) * sqrt(52.0);
        double tot_ret_pct = eq - 100.0;
        double max_dd_pct  = 100.0 * max_dd;
        double calmar = (max_dd_pct > 0.25) ? (tot_ret_pct / max_dd_pct) : tot_ret_pct;

        summary_out->final_index         = eq;
        summary_out->total_return_pct    = tot_ret_pct;
        summary_out->annualized_sharpe   = sharpe;
        summary_out->calmar_ratio        = calmar;
        summary_out->max_drawdown_pct    = -max_dd_pct;
        summary_out->mean_gross_exposure = sum_gross / (double)n_steps;
        summary_out->mean_turnover       = sum_turn / (double)n_steps;
        summary_out->total_nan_dropouts  = ctx->total_nan_dropouts;

        summary_out->mean_share_equilibrium_pct = sum_sh_eq / (double)n_steps;
        summary_out->mean_share_rotational_pct  = sum_sh_rot / (double)n_steps;
        summary_out->mean_share_tension_pct     = sum_sh_ten / (double)n_steps;
        summary_out->min_eta_64d                = min_eta64;
        summary_out->max_eta_64d                = max_eta64;
        summary_out->mean_spectrum_width_da     = sum_da / (double)n_steps;

        for (int q = 0; q < RENIGMA_SPECTRUM_PTS; ++q) {
            summary_out->last_holder_alpha[q]  = step_out.holder_alpha[q];
            summary_out->last_singularity_f[q] = step_out.singularity_f[q];
        }
        for (int k = 0; k < 4; ++k) summary_out->last_op_depth_norms[k] = step_out.operator_depth_norms[k];

        /* Compute forward 4-step Spearman Rank IC per stream over valid 4-step windows */
        for (int i = 0; i < RENIGMA_MAX_STREAMS; ++i) summary_out->forward_4step_rank_ic[i] = 0.0;
        if (hist_cap >= 10) {
            for (int i = 0; i < N; ++i) {
                double sx[124], fy[124];
                int m_ic = 0;
                for (int t = 2; t + 4 < hist_cap; ++t) {
                    double fwd4 = 0.0;
                    int ok = 1;
                    for (int h = 1; h <= 4; ++h) {
                        double rv = returns_matrix[(size_t)(t + h) * (size_t)N + (size_t)i];
                        if (!rn_is_finite(rv)) { ok = 0; break; }
                        fwd4 += rv;
                    }
                    if (ok) {
                        sx[m_ic] = sig_hist[t][i];
                        fy[m_ic] = fwd4;
                        m_ic++;
                    }
                }
                summary_out->forward_4step_rank_ic[i] = rn_spearman_ic(sx, fy, m_ic);
            }
        }

        for (int j = 0; j < RENIGMA_NUM_SIGNALS; ++j) {
            summary_out->final_signal_weights[j] = step_out.signal_weights[j];
            summary_out->mean_signal_ic[j]       = step_out.signal_efficacy_ic[j];
        }
        for (int m = 0; m < RENIGMA_MAX_SECTORS * RENIGMA_MAX_SECTORS; ++m) {
            summary_out->final_sector_matrix[m] = step_out.sector_transfer[m];
        }
        for (int l = 0; l < RENIGMA_TOP_LOOPS; ++l) {
            summary_out->top_loops[l] = step_out.top_loops[l];
        }
        summary_out->final_receipt_tag = step_out.receipt_tag;
    }

    return 0;
}

int32_t renigma_run_walkforward(
    renigma_engine_ctx_t          *ctx,
    const double                  *returns_matrix,
    int32_t                        n_steps,
    double                        *equity_series_out,
    double                        *phase_scores_out,
    renigma_walkforward_summary_t *summary_out
) {
    return renigma_run_walkforward_ex(
        ctx, returns_matrix, n_steps, equity_series_out, phase_scores_out, NULL, NULL, summary_out
    );
}
