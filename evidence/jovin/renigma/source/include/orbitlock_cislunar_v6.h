#ifndef ORBITLOCK_CISLUNAR_V6_H
#define ORBITLOCK_CISLUNAR_V6_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * OrbitLock v6.0 — Zero-Heap C11 Cislunar SDA & Angles-Only OD Engine
 * Target: SpaceWERX Cislunar Prime ($2M D2P2: SDA, Comms, PNT)
 * Compliance: NASA/JPL Rule 5 (0 dynamic heap, 0 stdio, static SRAM only)
 * ========================================================================= */

#define ORBITLOCK_MAX_SENSORS 4
#define ORBITLOCK_STATE_DIM   6
#define ORBITLOCK_SIGMA_PTS   13  /* 2*L + 1 for L = 6 */

/* Outcome & Status Flags */
#define ORBITLOCK_OK                  0
#define ORBITLOCK_FLAG_LUNAR_KS_MODE  (1u << 0)
#define ORBITLOCK_FLAG_EARTH_KS_MODE  (1u << 1)
#define ORBITLOCK_FLAG_GLINT_REJECTED (1u << 2)
#define ORBITLOCK_FLAG_CLONE_MERGED   (1u << 3)
#define ORBITLOCK_FLAG_MANEUVER_DET   (1u << 4)
#define ORBITLOCK_FLAG_SHADOW_UMBRA   (1u << 5)

typedef struct {
    double mu_earth;       /* 398600.4418 km^3/s^2 */
    double mu_moon;        /* 4902.800066 km^3/s^2 */
    double mu_sun;         /* 132712440018.0 km^3/s^2 */
    double r_earth_eq;     /* 6378.137 km */
    double r_moon_eq;      /* 1737.4 km */
    double j2_earth;       /* 1.08262668e-3 */
    double cr_area_over_m; /* Cannonball SRP Cr*(A/m) in km^2/kg (e.g. 2.0e-8) */
    double moon_sma_km;    /* 384400.0 km */
    double moon_omega;     /* rad/s */
    double sun_dist_km;    /* 149597870.7 km */
    double sun_omega;      /* rad/s */
    uint32_t enable_j2;
    uint32_t enable_sun;
    uint32_t enable_srp;
    uint32_t pad0;
} orbitlock_env_t;

typedef struct {
    double obs_pos_bary_km[3]; /* Observer position in Earth-Moon barycentric frame (km) */
    double ra_rad;             /* Right Ascension alpha in [-pi, pi] (rad) */
    double dec_rad;            /* Declination delta in [-pi/2, pi/2] (rad) */
    double sigma_angle_rad;    /* 1-sigma optical measurement noise (rad, e.g. 2 arcsec) */
    uint64_t provenance_mask;  /* OneSource sensor/crosslink provenance mask */
    uint32_t valid;            /* 1 if active measurement present */
    uint32_t sensor_id;
} orbitlock_optical_obs_t;

typedef struct {
    uint32_t status_flags;
    uint32_t independent_sensors_used;
    uint32_t glint_outliers_rejected;
    uint32_t ks_steps_taken;
    double   est_pos_km[3];
    double   est_vel_kms[3];
    double   pos_3d_sigma_km;
    double   max_nis;
    uint64_t prev_receipt_hash;
    uint64_t receipt_hash;
} orbitlock_od_receipt_t;

typedef struct {
    orbitlock_env_t env;
    double   t_sec;
    double   x_est[ORBITLOCK_STATE_DIM];                         /* [rx, ry, rz, vx, vy, vz] barycentric */
    double   S_chol[ORBITLOCK_STATE_DIM][ORBITLOCK_STATE_DIM];   /* Lower-triangular Cholesky of P */
    double   q_pos_km;                                           /* Process noise std (km) */
    double   q_vel_kms;                                          /* Process noise std (km/s) */
    uint64_t chain_hash;
    uint32_t step_counter;
    uint32_t consecutive_maneuver_hits;
} orbitlock_ctx_t;

/* Compile-time NASA/JPL Rule 5 SRAM footprint check (< 4 KB per spacecraft track!) */
_Static_assert(sizeof(orbitlock_ctx_t) <= 4096, "orbitlock_ctx_t must fit in 4KB static SRAM");

void orbitlock_default_env(orbitlock_env_t *env);

void orbitlock_moon_ephem(const orbitlock_env_t *env, double t_sec,
                          double r_earth_bary[3], double v_earth_bary[3],
                          double r_moon_bary[3],  double v_moon_bary[3]);

/* Regularized 4D Kustaanheimo-Stiefel propagator with SRP + Earth J2 + Sun 4th-body */
int orbitlock_propagate_ks(const orbitlock_env_t *env,
                           double t0_sec, double dt_sec,
                           const double state_in[6],
                           double state_out[6],
                           uint32_t *flags_out,
                           uint32_t *steps_out);

/* Baseline Unregularized Cowell RK4 (fixed-step onboard budget comparison) */
int orbitlock_propagate_cowell_rk4(const orbitlock_env_t *env,
                                   double t0_sec, double dt_sec,
                                   uint32_t n_substeps,
                                   const double state_in[6],
                                   double state_out[6]);

/* Initialize zero-heap Square-Root UKF cislunar custody filter */
void orbitlock_ctx_init(orbitlock_ctx_t *ctx,
                        const orbitlock_env_t *env,
                        double t0_sec,
                        const double init_state[6],
                        double sigma_pos_km,
                        double sigma_vel_kms);

/* Advance custody filter to t_target_sec and fuse multi-sensor RA/Dec angles */
int orbitlock_step_angles_od(orbitlock_ctx_t *ctx,
                             double t_target_sec,
                             const orbitlock_optical_obs_t *obs,
                             uint32_t n_obs,
                             orbitlock_od_receipt_t *receipt_out);

#ifdef __cplusplus
}
#endif

#endif /* ORBITLOCK_CISLUNAR_V6_H */
