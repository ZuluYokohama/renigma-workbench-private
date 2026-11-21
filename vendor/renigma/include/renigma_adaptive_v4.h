#ifndef RENIGMA_ADAPTIVE_V4_H
#define RENIGMA_ADAPTIVE_V4_H

/*
 * RENIGMA ADAPTIVE ENGINE v4.2 (Full-Feature Edition) — Freestanding C11 Header
 * Includes:
 *   1. Causal 5x5 Cholesky Ridge Value-Constructive Adaptive Solver (0 lookahead)
 *   2. Native Non-Imputed NaN / Sensor Dropout Masking (dynamic graph contraction)
 *   3. Exact Orthogonal 3-Part Flow Decomposition (Equilibrium + 3-Cycle Curl + Obstruction = 100.0%)
 *   4. Unsupervised Exhaustive 3-Node Non-Commutative Vortex Scanner
 *   5. 6-Tier Hyper-Dimensional Coupling Tower (2D -> 4D -> 8D -> 16D -> 32D -> 64D) & Norm Ratios (eta_16/32/64)
 *   6. Iterated Cross-Sector Operator-on-Operator Depth (k = 1..4)
 *   7. Multiscale Tail-Singularity Spectrum f(alpha) vs. Holder alpha (q in [-3..+3])
 *   8. Per-Stream Equilibrium-Pull Z-Matrix & Forward 4-Step Spearman Rank IC
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RENIGMA_MAX_STREAMS    32
#define RENIGMA_MAX_SECTORS     6
#define RENIGMA_NUM_SIGNALS     5
#define RENIGMA_HISTORY_LEN    16
#define RENIGMA_TOP_LOOPS       7
#define RENIGMA_SPECTRUM_PTS    9
#define RENIGMA_NUM_TIERS       6

typedef enum {
    RENIGMA_VALUE_SHARPE_CALMAR     = 0,
    RENIGMA_VALUE_BOTTLENECK_SPREAD = 1,
    RENIGMA_VALUE_ROTATIONAL_LEAD   = 2,
    RENIGMA_VALUE_TAIL_SHIELD       = 3,
    RENIGMA_VALUE_CUSTOM_BLEND      = 4
} renigma_value_mode_t;

typedef struct {
    int32_t  value_mode;
    int32_t  coupling_tier;       /* 1..6 corresponding to 2D, 4D, 8D, 16D, 32D, 64D tower */
    double   forgetting_factor;
    double   ridge_penalty;
    double   return_drive;
    double   drawdown_aversion;
    double   turnover_penalty;
    double   tail_brake_strength;
    double   gross_leverage_cap;
} renigma_objective_cfg_t;

typedef struct {
    int32_t  node_a;
    int32_t  node_b;
    int32_t  node_c;
    double   instant_curl;
    double   ema_curl;
    double   peak_curl;
} renigma_triadic_loop_t;

typedef struct {
    double   signal_weights[RENIGMA_NUM_SIGNALS];
    double   signal_efficacy_ic[RENIGMA_NUM_SIGNALS];
    double   stream_weights[RENIGMA_MAX_STREAMS];
    double   equilibrium_pull_z[RENIGMA_MAX_STREAMS];
    int32_t  active_valid_streams;
    int32_t  nan_dropouts_step;

    double   sector_transfer[RENIGMA_MAX_SECTORS * RENIGMA_MAX_SECTORS];
    double   operator_depth_norms[4]; /* Level k=1..4 iterated map-on-map norms */

    /* Exact orthogonal flow decomposition summing to 100.000000% */
    double   share_equilibrium_pct;
    double   share_rotational_pct;
    double   share_regime_tension_pct;

    /* 6-Tier hyper-coupling norm transmission ratios ||A * B|| / (||A|| ||B||) */
    double   eta_8d_norm_ratio;   /* Exact 1.000000 norm preservation check */
    double   eta_16d_norm_ratio;
    double   eta_32d_norm_ratio;
    double   eta_64d_norm_ratio;

    /* Multiscale singularity spectrum f(alpha) for q in {-3,-2,-1,-0.5,0,+0.5,+1,+2,+3} */
    double   holder_alpha[RENIGMA_SPECTRUM_PTS];
    double   singularity_f[RENIGMA_SPECTRUM_PTS];
    double   spectrum_width_da;   /* alpha_max - alpha_min */
    double   box_dim_d0;

    /* Nonlinear PhaseRadar telemetry */
    double   phase_coord_x;
    double   phase_coord_y;
    double   phase_fragility_score;
    double   active_gross_scale;

    renigma_triadic_loop_t top_loops[RENIGMA_TOP_LOOPS];
    uint64_t receipt_tag;
} renigma_step_output_t;

typedef struct {
    int32_t  n_streams;
    int32_t  n_sectors;
    int32_t  step_count;
    int32_t  ring_head;
    int32_t  total_nan_dropouts;

    int32_t  sector_map[RENIGMA_MAX_STREAMS];
    double   role_sign[RENIGMA_MAX_STREAMS];

    double   ret_ring[RENIGMA_HISTORY_LEN][RENIGMA_MAX_STREAMS];
    double   ewma_mean[RENIGMA_MAX_STREAMS];
    double   ewma_var[RENIGMA_MAX_STREAMS];
    double   cum_log_level[RENIGMA_MAX_STREAMS];

    double   prev_features[RENIGMA_MAX_STREAMS][RENIGMA_NUM_SIGNALS];
    int32_t  has_prev_features;

    double   gram[RENIGMA_NUM_SIGNALS][RENIGMA_NUM_SIGNALS];
    double   rhs[RENIGMA_NUM_SIGNALS];
    double   sig_ic_ema[RENIGMA_NUM_SIGNALS];
    double   learned_w[RENIGMA_NUM_SIGNALS];

    double   prev_sector_shock[RENIGMA_MAX_SECTORS];
    double   sector_op_ema[RENIGMA_MAX_SECTORS][RENIGMA_MAX_SECTORS];
    double   prev_stream_w[RENIGMA_MAX_STREAMS];

    double   equity_curve;
    double   equity_peak;

    double   loop_ema[RENIGMA_TOP_LOOPS];
    double   loop_peak[RENIGMA_TOP_LOOPS];

    renigma_objective_cfg_t cfg;
    uint64_t rolling_receipt;
} renigma_engine_ctx_t;

typedef struct {
    double   final_index;
    double   total_return_pct;
    double   annualized_sharpe;
    double   calmar_ratio;
    double   max_drawdown_pct;
    double   mean_gross_exposure;
    double   mean_turnover;
    int32_t  total_nan_dropouts;

    double   mean_share_equilibrium_pct;
    double   mean_share_rotational_pct;
    double   mean_share_tension_pct;

    double   min_eta_64d;
    double   max_eta_64d;
    double   mean_spectrum_width_da;
    double   last_holder_alpha[RENIGMA_SPECTRUM_PTS];
    double   last_singularity_f[RENIGMA_SPECTRUM_PTS];
    double   last_op_depth_norms[4];

    double   forward_4step_rank_ic[RENIGMA_MAX_STREAMS];
    double   final_signal_weights[RENIGMA_NUM_SIGNALS];
    double   mean_signal_ic[RENIGMA_NUM_SIGNALS];
    double   final_sector_matrix[RENIGMA_MAX_SECTORS * RENIGMA_MAX_SECTORS];
    renigma_triadic_loop_t top_loops[RENIGMA_TOP_LOOPS];
    uint64_t final_receipt_tag;
} renigma_walkforward_summary_t;

size_t renigma_ctx_sizeof(void);
void   renigma_default_objective(int32_t value_mode, renigma_objective_cfg_t *out_cfg);

int32_t renigma_engine_init(
    renigma_engine_ctx_t          *ctx,
    int32_t                        n_streams,
    int32_t                        n_sectors,
    const int32_t                 *sector_map,
    const double                  *role_sign,
    const renigma_objective_cfg_t *cfg
);

int32_t renigma_engine_step(
    renigma_engine_ctx_t  *ctx,
    const double          *returns_t,
    renigma_step_output_t *out_step
);

/* Full walk-forward with optional pull_heatmap_out[n_steps * n_streams],
   eta64_series_out[n_steps], equity_series_out[n_steps + 1], phase_scores_out[n_steps] */
int32_t renigma_run_walkforward_ex(
    renigma_engine_ctx_t          *ctx,
    const double                  *returns_matrix,
    int32_t                        n_steps,
    double                        *equity_series_out,
    double                        *phase_scores_out,
    double                        *pull_heatmap_out,
    double                        *eta64_series_out,
    renigma_walkforward_summary_t *summary_out
);

int32_t renigma_run_walkforward(
    renigma_engine_ctx_t          *ctx,
    const double                  *returns_matrix,
    int32_t                        n_steps,
    double                        *equity_series_out,
    double                        *phase_scores_out,
    renigma_walkforward_summary_t *summary_out
);

#ifdef __cplusplus
}
#endif

#endif /* RENIGMA_ADAPTIVE_V4_H */
