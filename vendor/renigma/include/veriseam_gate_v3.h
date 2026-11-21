#ifndef VERISEAM_GATE_V3_H
#define VERISEAM_GATE_V3_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * VeriSeam Gate v3.0 — Paraphrase-Hardened Multi-LLM Boundary Assurance
 * Upgrades over v2.0:
 *   1. OneSource Direct Lineage Deduplication (shared chunk IDs -> 1 vote)
 *   2. ParaphraseShield Subspace Rank Collapse (catches 3 LLM-paraphrased
 *      poisoned documents with DISTINCT doc_ids via nuisance participation
 *      ratio & off-diagonal template coherence!)
 *   3. AuthorityLock Tier Precedence (blocks Tier-0 scraped/email claims
 *      from overriding a contradicting Tier-2 signed primary record)
 *   4. AVX-512 Q40.24 Stability Probe + 8-Fiber 4D KS Outlier Damping
 * ========================================================================= */

#define VERISEAM_MAX_MODELS   8
#define VERISEAM_MAX_FIBERS   8
#define VERISEAM_STALK_DIM    24   /* 8 fibers * 3D */
#define VERISEAM_EVID_DIM     8    /* Orthogonal evidence-context signature */

/* Gate Decisions */
#define VERISEAM_APPROVED_CONVERGED       0
#define VERISEAM_HOLD_SHARED_DOC_ECHO     1
#define VERISEAM_HOLD_PARAPHRASE_POISON   2
#define VERISEAM_HOLD_AUTHORITY_CONFLICT  3
#define VERISEAM_HOLD_SYMMETRIC_TIE       4

typedef struct {
    double   stalk[VERISEAM_STALK_DIM];      /* Aligned canonical claim coordinates */
    double   evid_sig[VERISEAM_EVID_DIM];    /* Orthogonal evidence-diversity signature */
    double   s_uu_diag[VERISEAM_STALK_DIM];  /* Per-dimension precision weights */
    uint64_t doc_lineage_mask;               /* Direct document/chunk provenance bits */
    uint32_t authority_tier;                 /* 0=unverified, 1=internal, 2=signed primary */
    uint32_t model_id;
} veriseam_model_pkt_t;

typedef struct {
    uint32_t n_fibers;               /* 1..8 (default 8 => 24D stalk) */
    uint32_t enable_paraphrase_gate; /* 1 = active ParaphraseShield */
    uint32_t enable_authority_gate;  /* 1 = active AuthorityLock */
    uint32_t ks_steps;               /* Spinor damping substeps (default 32) */
    double   coboundary_eps;         /* Cluster linkage threshold */
    double   conflict_min_sep;       /* Minimum inter-cluster separation to trigger hold */
    double   dominance_min_gap;      /* Minimum effective-witness dominance gap (default 0.22) */
    double   paraphrase_cos_thresh;  /* Evidence template cosine threshold (default 0.72) */
} veriseam_cfg_t;

typedef struct {
    uint32_t decision_code;
    uint32_t held_for_human;
    uint32_t raw_unique_doc_roots;
    uint32_t paraphrase_clones_collapsed;
    double   effective_total_witnesses;
    double   winning_mode_witnesses;
    double   runner_up_witnesses;
    double   dominance_gap;
    double   mode_separation;
    double   paraphrase_template_coherence;
    double   julia_q24_boundary_density;
    double   consensus_stalk[VERISEAM_STALK_DIM];
    double   model_delta[VERISEAM_MAX_MODELS][VERISEAM_STALK_DIM];
    uint64_t prev_receipt_hash;
    uint64_t receipt_hash;
} veriseam_receipt_t;

typedef struct {
    veriseam_cfg_t cfg;
    uint64_t chain_hash;
    uint64_t total_requests;
    uint64_t total_holds;
} veriseam_ctx_t;

_Static_assert(sizeof(veriseam_ctx_t) <= 512, "veriseam_ctx_t must be compact static SRAM");

void veriseam_default_cfg(veriseam_cfg_t *cfg);
void veriseam_ctx_init(veriseam_ctx_t *ctx, const veriseam_cfg_t *cfg);

int veriseam_solve_v3(veriseam_ctx_t *ctx,
                      const veriseam_model_pkt_t *pkts,
                      uint32_t n_models,
                      veriseam_receipt_t *receipt_out);

#ifdef __cplusplus
}
#endif

#endif /* VERISEAM_GATE_V3_H */
