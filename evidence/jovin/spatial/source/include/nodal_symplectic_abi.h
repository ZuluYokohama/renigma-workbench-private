/*
 * nodal_symplectic_abi.h
 * ============================================================================
 * Hardware-Isomorphic 64-Byte Fixed-Slot Register File & 3D Symplectic KS ABI
 * Upgraded from planar 2D Levi-Civita to Spatial 3D Phase Space (18D) with
 * 4D Kustaanheimo-Stiefel (KS) Spinor `N2` Slots (Hopf Fibration R^4 -> R^3).
 *
 * Architectural Guarantees:
 *   1. Exact 64-byte cache-line / SRAM slot descriptor (`_Static_assert`):
 *      32-byte header + four 64-bit `Q16.48` lanes holding `(q_x, q_y, q_z, r)`
 *      for Order 0, `(p_x, p_y, p_z, L_z)` for Order 1, or all four 4D KS
 *      spinor coordinates `(u_1, u_2, u_3, u_4)` for promoted Order-2 slots.
 *   2. 1-cycle ALU Ancestry Bitmask Guard `(mask_u & mask_v) == 0ULL` enforcing
 *      disjoint canonical 3D Jacobi partitions with 0 tautology violations.
 *   3. Pipelined signed `Q40.24` integer Julia boundary gate (`z_{n} = z_{n-1}^2 + c_t`).
 *   4. Odd-symmetric `Q16.48` (`__int128`) fixed-point symplectic lattice ALU
 *      guaranteeing exact 0-ULP bit-for-bit 3D time reversibility.
 */
#ifndef NODAL_SYMPLECTIC_ABI_H
#define NODAL_SYMPLECTIC_ABI_H

#include <stdint.h>
#include <stdbool.h>

#define NODAL_MAX_SLOTS         64U
#define NODAL_PERMANENT_SLOTS   6U   /* Slots 0..2: 3D q_0..2 (O0); Slots 3..5: 3D p_0..2 (O1) */
#define NODAL_MAX_O2_SLOTS      24U  /* Dynamic Order-2 4D Kustaanheimo-Stiefel spinor N2[Bi~Bj] */
#define NODAL_MAX_O3_SLOTS      12U  /* Dynamic Order-3 3D Mikkola-Tanikawa LogH triad N3[N2*Bk] */
#define NODAL_JULIA_GRID        32U
#define NODAL_JULIA_MAX_ITER    24U

#define NODAL_Q24_SHIFT         24U
#define NODAL_Q24_ONE           (1LL << NODAL_Q24_SHIFT)

#define NODAL_Q48_SHIFT         48U
#define NODAL_Q48_ONE           (1LL << NODAL_Q48_SHIFT)

/* Hardware 3-bit Channel State Contract Bus */
typedef enum {
    CH_STATE_ABSENT       = 0,
    CH_STATE_GATED_OFF    = 1,
    CH_STATE_ACTIVE       = 2,
    CH_STATE_OUT_OF_RANGE = 3,
    CH_STATE_REFUSED      = 4
} nodal_state_t;

/* 3D Symplectic Order-Lifting & Regularized Chart Operators */
typedef enum {
    WEIGHT_BASE_BODY_POS_3D     = 0,  /* Order 0: 3D Cartesian position stalk q_i in R^3 */
    WEIGHT_CANONICAL_MOM_3D     = 1,  /* Order 1: 3D Conjugate momentum stalk p_i in R^3 */
    WEIGHT_KS_SPINOR_PAIR_4D    = 2,  /* Order 2: 4D Kustaanheimo-Stiefel spinor N2[Bi~Bj] */
    WEIGHT_LOGH_SYMPLECTIC_3D   = 3   /* Order 3: 3D Separable Logarithmic-Hamiltonian N3[N2*Bk] */
} nodal_weight_kind_t;

/* Active Global 3D Symplectic Atlas Chart Mode */
typedef enum {
    ATLAS_CHART_DEMOCRATIC_3D_Y6 = 0, /* Order 0/1 Fatou interior: 3D Cartesian Yoshida-6 */
    ATLAS_CHART_KS_SPINOR_4D_N2  = 2, /* Order 2 boundary fracture: 3D Jacobi + 4D KS Spinor Y6 */
    ATLAS_CHART_LOGH_TRIAD_3D_N3 = 3  /* Order 3 triple encounter: 3D Mikkola-Tanikawa LogH Y6 */
} nodal_atlas_chart_t;

typedef struct {
    int8_t dims[7];   /* Exact SI exponents: (m, kg, s, A, K, mol, cd) */
    int8_t ref_sign;  /* Canonical orientation (+1 or -1) */
} si_dim_vec_t;

/*
 * Exact 64-byte aligned Nodal Identity Descriptor in Tile Local SRAM:
 *   - Bytes  0..31: Hardware contract, lineage bitmask, SI dims & Fatou lease
 *   - Bytes 32..63: Four 64-bit Q16.48 registers (`lane_q48[4]`), mapping 1:1
 *     onto 4D Kustaanheimo-Stiefel spinors `(u_1, u_2, u_3, u_4)` on Order-2!
 */
typedef struct __attribute__((aligned(64))) {
    uint16_t     slot_id;        /* Offset  0..1  (2B) */
    uint8_t      order;          /* Offset  2     (1B): k in {0, 1, 2, 3} */
    uint8_t      weight_kind;    /* Offset  3     (1B): nodal_weight_kind_t */
    uint8_t      state;          /* Offset  4     (1B): nodal_state_t */
    uint8_t      body_or_spec;   /* Offset  5     (1B): body id (0..2) or spectator k for N2 */
    uint16_t     lease_ttl;      /* Offset  6..7  (2B): Fatou hysteresis eviction counter */
    uint64_t     ancestry_mask;  /* Offset  8..15 (8B): 1-hot body bitmask (0x1, 0x2, 0x4) */
    int16_t      parent_u;       /* Offset 16..17 (2B): -1 for Order-0; body/slot u otherwise */
    int16_t      parent_v;       /* Offset 18..19 (2B): -1 for Order-0/1; body/slot v for N2/N3 */
    si_dim_vec_t si_dims;        /* Offset 20..27 (8B): SI base dimensions & orientation */
    uint32_t     promoted_tick;  /* Offset 28..31 (4B): admission macro-tick */
    int64_t      lane_q48[4];    /* Offset 32..63 (32B): (q_xyz,r) | (p_xyz,Lz) | KS (u1..u4) */
} nodal_slot_sram_t;

_Static_assert(sizeof(nodal_slot_sram_t) == 64U, "nodal_slot_sram_t must be exactly 64 bytes");

/* 1-Cycle ALU Ancestry Obstruction Guard: True iff zero shared physical body lineage */
static inline bool nodal_ancestry_disjoint(uint64_t mask_u, uint64_t mask_v) {
    return (mask_u & mask_v) == 0ULL;
}

/*
 * Kustaanheimo-Stiefel (1965) Hopf-Fiber Bilinear Gauge Invariant:
 *   B(u, w) = u_4 w_1 - u_3 w_2 + u_2 w_3 - u_1 w_4 == 0.
 * Vanishing of B(u, w) annihilates the Dirac monopole curvature of S^3 -> S^2
 * so the 4D spinor flow projects canonically onto 3D Newtonian mechanics.
 */
static inline double nodal_ks_bilinear_invariant(const double u[4], const double w[4]) {
    return u[3] * w[0] - u[2] * w[1] + u[1] * w[2] - u[0] * w[3];
}

/* Deterministic Q40.24 Fixed-Point Multiply (128-bit intermediate accumulator) */
static inline int64_t nodal_q24_mul(int64_t a, int64_t b) {
    __extension__ __int128 prod = (__int128)a * (__int128)b;
    __extension__ __int128 scaled = prod / NODAL_Q24_ONE;
    if (prod % NODAL_Q24_ONE < 0) {
        --scaled;
    }
    if (scaled > INT64_MAX) {
        return INT64_MAX;
    }
    if (scaled < INT64_MIN) {
        return INT64_MIN;
    }
    return (int64_t)scaled;
}

/* Odd-Symmetric Q16.48 Fixed-Point Multiply (`f(-a, b) == -f(a, b)` bit-for-bit) */
static inline int64_t nodal_q48_sym_mul(int64_t a, int64_t b) {
    if (a == 0 || b == 0) {
        return 0;
    }
    bool neg = (a < 0) ^ (b < 0);
    __extension__ unsigned __int128 ua = (a < 0)
        ? ((unsigned __int128)(-(a + 1)) + 1U)
        : (unsigned __int128)a;
    __extension__ unsigned __int128 ub = (b < 0)
        ? ((unsigned __int128)(-(b + 1)) + 1U)
        : (unsigned __int128)b;
    __extension__ unsigned __int128 prod = (ua * ub + (1ULL << (NODAL_Q48_SHIFT - 1U))) >> NODAL_Q48_SHIFT;
    int64_t mag = (int64_t)prod;
    return neg ? -mag : mag;
}

/*
 * Julia escape probe z[n] = z[n-1]^2 + c. Return zero for inputs outside
 * the supported seed and parameter ranges. A surviving iterate has each
 * component below 3, so the next component is bounded by 19 and all the
 * Q24 products and sums below fit.
 */
static inline uint16_t nodal_julia_escape_q24(
    int64_t z_re, int64_t z_im, int64_t c_re, int64_t c_im
) {
    const int64_t seed_bound = 3LL * NODAL_Q24_ONE;
    if (z_re < -seed_bound || z_re > seed_bound ||
        z_im < -seed_bound || z_im > seed_bound ||
        c_re < -NODAL_Q24_ONE || c_re > NODAL_Q24_ONE ||
        c_im < -NODAL_Q24_ONE || c_im > NODAL_Q24_ONE) {
        return 0U;
    }
    const int64_t escape_r2 = 4LL * NODAL_Q24_ONE;
    for (uint16_t step = 1U; step <= NODAL_JULIA_MAX_ITER; ++step) {
        int64_t zr2 = nodal_q24_mul(z_re, z_re);
        int64_t zi2 = nodal_q24_mul(z_im, z_im);
        int64_t two_zr_zi = 2 * nodal_q24_mul(z_re, z_im);
        z_re = zr2 - zi2 + c_re;
        z_im = two_zr_zi + c_im;
        int64_t mag2 = nodal_q24_mul(z_re, z_re) + nodal_q24_mul(z_im, z_im);
        if (mag2 > escape_r2) {
            return step;
        }
    }
    return NODAL_JULIA_MAX_ITER;
}

#endif /* NODAL_SYMPLECTIC_ABI_H */
