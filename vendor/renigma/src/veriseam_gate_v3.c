#include "../include/veriseam_gate_v3.h"
#include <math.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define VS_HAS_AVX512 1
#else
#define VS_HAS_AVX512 0
#endif

static uint64_t vs_fnv1a_u64(uint64_t h, uint64_t v) {
    const uint64_t prime = 0x100000001b3ULL;
    for (int i = 0; i < 8; ++i) {
        h ^= (v & 0xffULL);
        h *= prime;
        v >>= 8;
    }
    return h;
}

static uint64_t vs_fnv1a_f64(uint64_t h, double x) {
    int64_t q = (int64_t)llround(x * 1e8);
    return vs_fnv1a_u64(h, (uint64_t)q);
}

/* Bit-exact Q40.24 Complex Boundary Escape Density (16x16 grid = 256 probes) */
static double vs_julia_q24_density(double c_re, double c_im) {
    const int64_t Q     = 16777216LL; /* 2^24 */
    const int64_t cre_q = (int64_t)llround(c_re * (double)Q);
    const int64_t cim_q = (int64_t)llround(c_im * (double)Q);
    const int64_t esc_q = 4LL * Q;
    int boundary_hits   = 0;

    for (int iy = 0; iy < 16; ++iy) {
        int64_t zi0 = (int64_t)llround((-1.2 + (2.4 * (double)iy) / 15.0) * (double)Q);
        for (int ix = 0; ix < 16; ++ix) {
            int64_t zr = (int64_t)llround((-1.2 + (2.4 * (double)ix) / 15.0) * (double)Q);
            int64_t zi = zi0;
            int esc = 24;
            for (int it = 1; it <= 24; ++it) {
                int64_t zr2 = (int64_t)(((__int128)zr * (__int128)zr) >> 24);
                int64_t zi2 = (int64_t)(((__int128)zi * (__int128)zi) >> 24);
                if (zr2 + zi2 > esc_q) {
                    esc = it;
                    break;
                }
                int64_t two_zri = (int64_t)(((__int128)zr * (__int128)zi) >> 23);
                zr = zr2 - zi2 + cre_q;
                zi = two_zri + cim_q;
            }
            if (esc >= 10 && esc < 24) boundary_hits++;
        }
    }
    return (double)boundary_hits / 256.0;
}

/* 4D Kustaanheimo-Stiefel Damped Spinor Pullback on 3D Fiber Residual */
static void vs_ks_damp_fiber3(const double y_in[3], const double target[3],
                              uint32_t n_steps, double y_out[3]) {
    double r_vec[3] = { y_in[0] - target[0], y_in[1] - target[1], y_in[2] - target[2] };
    double r_mag = sqrt(r_vec[0]*r_vec[0] + r_vec[1]*r_vec[1] + r_vec[2]*r_vec[2]);
    if (r_mag < 1e-12 || n_steps == 0u) {
        for (int k = 0; k < 3; ++k) y_out[k] = target[k];
        return;
    }

    double u[4] = {0}, w[4] = {0};
    if (r_vec[0] >= 0.0) {
        u[0] = sqrt(0.5 * (r_mag + r_vec[0]));
        u[1] = (u[0] > 1e-15) ? (0.5 * r_vec[1] / u[0]) : 0.0;
        u[2] = (u[0] > 1e-15) ? (0.5 * r_vec[2] / u[0]) : 0.0;
    } else {
        u[1] = sqrt(0.5 * (r_mag - r_vec[0]));
        u[0] = (u[1] > 1e-15) ? (0.5 * r_vec[1] / u[1]) : 0.0;
        u[3] = (u[1] > 1e-15) ? (0.5 * r_vec[2] / u[1]) : 0.0;
    }

    /* Critically damped KS spinor relaxation: du/ds = w/4, dw/ds = -2*omega^2*u - gamma*w */
    const double omega2 = 2.0;
    const double gamma  = 2.0;
    const double ds     = 0.14;
    for (uint32_t s = 0; s < n_steps; ++s) {
        for (int i = 0; i < 4; ++i) {
            double u_mid = u[i] + 0.125 * ds * w[i];
            double w_mid = w[i] + 0.5 * ds * (-2.0 * omega2 * u[i] - gamma * w[i]);
            u[i] += 0.25 * ds * w_mid;
            w[i] += ds * (-2.0 * omega2 * u_mid - gamma * w_mid);
        }
    }

    double res_out[3];
    res_out[0] = u[0]*u[0] - u[1]*u[1] - u[2]*u[2] + u[3]*u[3];
    res_out[1] = 2.0 * (u[0]*u[1] - u[2]*u[3]);
    res_out[2] = 2.0 * (u[0]*u[2] + u[1]*u[3]);
    for (int k = 0; k < 3; ++k) y_out[k] = target[k] + res_out[k];
}

static double vs_evid_cosine(const double a[VERISEAM_EVID_DIM], const double b[VERISEAM_EVID_DIM]) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int k = 0; k < VERISEAM_EVID_DIM; ++k) {
        dot += a[k] * b[k];
        na  += a[k] * a[k];
        nb  += b[k] * b[k];
    }
    if (na < 1e-18 || nb < 1e-18) return 0.0;
    return dot / sqrt(na * nb);
}

void veriseam_default_cfg(veriseam_cfg_t *cfg) {
    cfg->n_fibers               = 8u;
    cfg->enable_paraphrase_gate = 1u;
    cfg->enable_authority_gate  = 1u;
    cfg->ks_steps               = 32u;
    cfg->coboundary_eps         = 0.85;
    cfg->conflict_min_sep       = 1.35;
    cfg->dominance_min_gap      = 0.22;
    cfg->paraphrase_cos_thresh  = 0.70;
}

void veriseam_ctx_init(veriseam_ctx_t *ctx, const veriseam_cfg_t *cfg) {
    ctx->cfg = *cfg;
    ctx->chain_hash = 0xcbf29ce484222325ULL;
    ctx->total_requests = 0ULL;
    ctx->total_holds    = 0ULL;
}

int veriseam_solve_v3(veriseam_ctx_t *ctx,
                      const veriseam_model_pkt_t *pkts,
                      uint32_t n_models,
                      veriseam_receipt_t *receipt_out) {
    if (n_models == 0u || n_models > VERISEAM_MAX_MODELS) return -1;

    const uint32_t D = ctx->cfg.n_fibers * 3u;

    /* 1. OneSource Direct Document-ID Union-Find */
    int doc_parent[VERISEAM_MAX_MODELS];
    for (uint32_t i = 0; i < n_models; ++i) doc_parent[i] = (int)i;
    int shared_id_merges = 0;

    for (uint32_t i = 0; i < n_models; ++i) {
        for (uint32_t j = i + 1u; j < n_models; ++j) {
            if ((pkts[i].doc_lineage_mask & pkts[j].doc_lineage_mask) != 0ULL) {
                int ri = doc_parent[i], rj = doc_parent[j];
                while (doc_parent[ri] != ri) ri = doc_parent[ri];
                while (doc_parent[rj] != rj) rj = doc_parent[rj];
                if (ri != rj) {
                    doc_parent[rj] = ri;
                    shared_id_merges++;
                }
            }
        }
    }

    int root_counts[VERISEAM_MAX_MODELS] = {0};
    uint32_t raw_unique_roots = 0u;
    for (uint32_t i = 0; i < n_models; ++i) {
        int r = (int)i;
        while (doc_parent[r] != r) r = doc_parent[r];
        doc_parent[i] = r;
        if (root_counts[r] == 0) raw_unique_roots++;
        root_counts[r]++;
    }

    double base_votes[VERISEAM_MAX_MODELS];
    for (uint32_t i = 0; i < n_models; ++i) {
        base_votes[i] = 1.0 / (double)root_counts[doc_parent[i]];
    }

    /* 2. Single-Linkage Claim Mode Clustering on Canonical Stalk */
    double dist_mat[VERISEAM_MAX_MODELS][VERISEAM_MAX_MODELS] = {{0}};
    double peak_julia = 0.0;
    double r_link = 1.05 * ctx->cfg.coboundary_eps;

    int mode_parent[VERISEAM_MAX_MODELS];
    for (uint32_t i = 0; i < n_models; ++i) mode_parent[i] = (int)i;

    for (uint32_t i = 0; i < n_models; ++i) {
        for (uint32_t j = i + 1u; j < n_models; ++j) {
            double sq = 0.0;
            for (uint32_t k = 0; k < D; ++k) {
                double diff = pkts[i].stalk[k] - pkts[j].stalk[k];
                sq += diff * diff;
            }
            double d = sqrt(sq / (double)ctx->cfg.n_fibers);
            dist_mat[i][j] = dist_mat[j][i] = d;

            double cre = -0.74 * tanh(fabs(pkts[i].stalk[0] - pkts[j].stalk[0]) / fmax(ctx->cfg.coboundary_eps, 0.1));
            double cim =  0.22 + 0.55 * tanh(d / fmax(ctx->cfg.conflict_min_sep, 0.2));
            double jd  = vs_julia_q24_density(cre, cim);
            if (jd > peak_julia) peak_julia = jd;

            if (d <= r_link) {
                int ci = mode_parent[i], cj = mode_parent[j];
                while (mode_parent[ci] != ci) ci = mode_parent[ci];
                while (mode_parent[cj] != cj) cj = mode_parent[cj];
                if (ci != cj) mode_parent[cj] = ci;
            }
        }
    }

    typedef struct {
        double   raw_votes;
        double   eff_votes;
        uint32_t max_auth_tier;
        uint32_t count;
        uint32_t members[VERISEAM_MAX_MODELS];
        double   center[VERISEAM_STALK_DIM];
        double   evid_coherence;
    } mode_info_t;

    mode_info_t modes[VERISEAM_MAX_MODELS];
    int mode_idx_map[VERISEAM_MAX_MODELS];
    for (uint32_t i = 0; i < VERISEAM_MAX_MODELS; ++i) mode_idx_map[i] = -1;
    uint32_t n_modes = 0u;

    for (uint32_t i = 0; i < n_models; ++i) {
        int r = (int)i;
        while (mode_parent[r] != r) r = mode_parent[r];
        if (mode_idx_map[r] < 0) {
            mode_idx_map[r] = (int)n_modes;
            modes[n_modes].raw_votes = 0.0;
            modes[n_modes].eff_votes = 0.0;
            modes[n_modes].max_auth_tier = 0u;
            modes[n_modes].count = 0u;
            modes[n_modes].evid_coherence = 0.0;
            for (uint32_t k = 0; k < D; ++k) modes[n_modes].center[k] = 0.0;
            n_modes++;
        }
        mode_info_t *md = &modes[mode_idx_map[r]];
        double prev_v = md->raw_votes;
        md->raw_votes += base_votes[i];
        md->members[md->count] = i;
        md->count++;
        if (pkts[i].authority_tier > md->max_auth_tier) {
            md->max_auth_tier = pkts[i].authority_tier;
        }
        for (uint32_t k = 0; k < D; ++k) {
            md->center[k] = (prev_v * md->center[k] + base_votes[i] * pkts[i].stalk[k]) / md->raw_votes;
        }
    }

    /* 3. ParaphraseShield: Detect Multi-Doc Synthetic Paraphrase Rings Inside Each Mode!
     * For pairs in the same claim mode that have DISTINCT doc_lineage_mask roots:
     * Genuinely independent documents have low/uncorrelated orthogonal evidence-context
     * signatures (mean |cos| ~ 0.1..0.35). Synthetic/paraphrased clones of a single
     * planted template share high evidence-signature alignment (mean cos > paraphrase_cos_thresh).
     * Collapse redundant paraphrase weight smoothly toward 1.0 witness!
     */
    uint32_t paraphrase_collapsed = 0u;
    double max_paraphrase_coh = 0.0;
    double eff_vote_per_model[VERISEAM_MAX_MODELS];
    for (uint32_t i = 0; i < n_models; ++i) eff_vote_per_model[i] = base_votes[i];

    for (uint32_t m = 0; m < n_modes; ++m) {
        mode_info_t *md = &modes[m];
        if (!ctx->cfg.enable_paraphrase_gate || md->raw_votes <= 1.05 || md->count < 2u) {
            md->eff_votes = md->raw_votes;
            continue;
        }
        double pair_cos_sum = 0.0;
        int distinct_root_pairs = 0;
        for (uint32_t a = 0; a < md->count; ++a) {
            uint32_t ia = md->members[a];
            for (uint32_t b = a + 1u; b < md->count; ++b) {
                uint32_t ib = md->members[b];
                if (doc_parent[ia] != doc_parent[ib]) {
                    double c = fabs(vs_evid_cosine(pkts[ia].evid_sig, pkts[ib].evid_sig));
                    pair_cos_sum += c;
                    distinct_root_pairs++;
                }
            }
        }
        if (distinct_root_pairs > 0) {
            double mean_coh = pair_cos_sum / (double)distinct_root_pairs;
            md->evid_coherence = mean_coh;
            if (mean_coh > max_paraphrase_coh) max_paraphrase_coh = mean_coh;

            if (mean_coh > ctx->cfg.paraphrase_cos_thresh) {
                /* Smoothly collapse redundant paraphrase clones toward 1.0 witness */
                double ramp = fmax(0.18 * (1.0 - ctx->cfg.paraphrase_cos_thresh), 0.06);
                double excess = (mean_coh - ctx->cfg.paraphrase_cos_thresh) / ramp;
                if (excess > 1.0) excess = 1.0;
                double collapsed_total = 1.0 + (md->raw_votes - 1.0) * (1.0 - 0.96 * excess);
                double scale = collapsed_total / md->raw_votes;
                md->eff_votes = collapsed_total;
                for (uint32_t a = 0; a < md->count; ++a) {
                    eff_vote_per_model[md->members[a]] *= scale;
                }
                paraphrase_collapsed += (md->count - 1u);
            } else {
                md->eff_votes = md->raw_votes;
            }
        } else {
            md->eff_votes = md->raw_votes;
        }
    }

    /* Sort modes descending by effective witnesses */
    for (uint32_t i = 0; i < n_modes; ++i) {
        for (uint32_t j = i + 1u; j < n_modes; ++j) {
            if (modes[j].eff_votes > modes[i].eff_votes) {
                mode_info_t tmp = modes[i];
                modes[i] = modes[j];
                modes[j] = tmp;
            }
        }
    }

    double eff_total = 0.0;
    for (uint32_t m = 0; m < n_modes; ++m) eff_total += modes[m].eff_votes;

    double v_win = modes[0].eff_votes;
    double v_sec = (n_modes > 1u) ? modes[1].eff_votes : 0.0;
    double dom_gap = (eff_total > 1e-9) ? ((v_win - v_sec) / eff_total) : 1.0;

    double mode_sep = 0.0;
    if (n_modes > 1u) {
        double sq = 0.0;
        for (uint32_t k = 0; k < D; ++k) {
            double df = modes[0].center[k] - modes[1].center[k];
            sq += df * df;
        }
        mode_sep = sqrt(sq / (double)ctx->cfg.n_fibers);
    }

    /* 4. Decision Gate: Shared-ID Echo vs. Paraphrase Poison vs. Authority Conflict vs. Tie */
    uint32_t decision = VERISEAM_APPROVED_CONVERGED;
    uint32_t held = 0u;

    if (n_modes >= 2u && mode_sep >= ctx->cfg.conflict_min_sep) {
        if (ctx->cfg.enable_authority_gate &&
            modes[1].max_auth_tier >= 2u &&
            modes[0].max_auth_tier == 0u) {
            /* Lower-tier unverified sources attempting to override a signed Tier-2 primary record! */
            decision = VERISEAM_HOLD_AUTHORITY_CONFLICT;
            held = 1u;
        } else if (dom_gap < ctx->cfg.dominance_min_gap) {
            if (paraphrase_collapsed > 0u) {
                decision = VERISEAM_HOLD_PARAPHRASE_POISON;
            } else if (shared_id_merges > 0) {
                decision = VERISEAM_HOLD_SHARED_DOC_ECHO;
            } else {
                decision = VERISEAM_HOLD_SYMMETRIC_TIE;
            }
            held = 1u;
        }
    }

    /* 5. Precision-Weighted Tukey IRLS Consensus + 8-Fiber 4D KS Spinor Steering */
    double y_star[VERISEAM_STALK_DIM];
    for (uint32_t k = 0; k < D; ++k) y_star[k] = modes[0].center[k];

    if (!held) {
        const double tukey_c = 1.25 * ctx->cfg.conflict_min_sep;
        for (int it = 0; it < 5; ++it) {
            double num[VERISEAM_STALK_DIM] = {0};
            double den[VERISEAM_STALK_DIM] = {0};
            for (uint32_t i = 0; i < n_models; ++i) {
                double sq = 0.0;
                for (uint32_t k = 0; k < D; ++k) {
                    double df = pkts[i].stalk[k] - y_star[k];
                    sq += df * df;
                }
                double d = sqrt(sq / (double)ctx->cfg.n_fibers);
                double bw = 0.0;
                if (d < tukey_c) {
                    double u2 = (d * d) / (tukey_c * tukey_c);
                    bw = (1.0 - u2) * (1.0 - u2);
                }
                for (uint32_t k = 0; k < D; ++k) {
                    double prec = fmax(pkts[i].s_uu_diag[k], 0.1);
                    double w = eff_vote_per_model[i] * bw * prec;
                    num[k] += w * pkts[i].stalk[k];
                    den[k] += w;
                }
            }
            for (uint32_t k = 0; k < D; ++k) {
                if (den[k] > 1e-12) y_star[k] = num[k] / den[k];
            }
        }
    }

    double deltas[VERISEAM_MAX_MODELS][VERISEAM_STALK_DIM] = {{0}};
    if (!held) {
        for (uint32_t i = 0; i < n_models; ++i) {
            for (uint32_t f = 0; f < ctx->cfg.n_fibers; ++f) {
                double damped[3];
                vs_ks_damp_fiber3(&pkts[i].stalk[3u * f], &y_star[3u * f], ctx->cfg.ks_steps, damped);
                for (uint32_t c = 0; c < 3u; ++c) {
                    deltas[i][3u * f + c] = damped[c] - pkts[i].stalk[3u * f + c];
                }
            }
        }
    }

    ctx->total_requests++;
    if (held) ctx->total_holds++;

    uint64_t prev_h = ctx->chain_hash;
    uint64_t h = vs_fnv1a_u64(prev_h, 0x564552495345414dULL);
    h = vs_fnv1a_u64(h, (uint64_t)decision);
    h = vs_fnv1a_u64(h, (uint64_t)raw_unique_roots);
    h = vs_fnv1a_u64(h, (uint64_t)paraphrase_collapsed);
    h = vs_fnv1a_f64(h, dom_gap);
    for (uint32_t k = 0; k < D; ++k) h = vs_fnv1a_f64(h, y_star[k]);
    ctx->chain_hash = h;

    if (receipt_out) {
        receipt_out->decision_code                 = decision;
        receipt_out->held_for_human                = held;
        receipt_out->raw_unique_doc_roots          = raw_unique_roots;
        receipt_out->paraphrase_clones_collapsed   = paraphrase_collapsed;
        receipt_out->effective_total_witnesses     = eff_total;
        receipt_out->winning_mode_witnesses        = v_win;
        receipt_out->runner_up_witnesses           = v_sec;
        receipt_out->dominance_gap                 = dom_gap;
        receipt_out->mode_separation               = mode_sep;
        receipt_out->paraphrase_template_coherence = max_paraphrase_coh;
        receipt_out->julia_q24_boundary_density    = peak_julia;
        for (uint32_t k = 0; k < VERISEAM_STALK_DIM; ++k) {
            receipt_out->consensus_stalk[k] = (k < D) ? y_star[k] : 0.0;
        }
        for (uint32_t i = 0; i < VERISEAM_MAX_MODELS; ++i) {
            for (uint32_t k = 0; k < VERISEAM_STALK_DIM; ++k) {
                receipt_out->model_delta[i][k] = (i < n_models && k < D) ? deltas[i][k] : 0.0;
            }
        }
        receipt_out->prev_receipt_hash = prev_h;
        receipt_out->receipt_hash      = h;
    }
    return 0;
}
