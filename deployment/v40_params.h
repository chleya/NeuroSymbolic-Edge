/**
 * v4.0 Life Parameters Configuration
 * 
 * Critical parameters for continual learning safety.
 * These values control the "evolution" of the codebook.
 * 
 * WARNING: Improper values can cause:
 * - False learning (poisoning attacks succeed)
 * - Catastrophic forgetting
 * - System instability
 */

#ifndef V40_PARAMS_H
#define V40_PARAMS_H

/* ==================== CHAOS BUFFER PARAMETERS ==================== */

#define CHAOS_BUFFER_CAPACITY      200     /* Max rejected signals to store */
#define CHAOS_MIN_SAMPLES          20      /* Min samples before cluster detection */
#define CHAOS_WINDOW_SIZE          50      /* Sliding window for variance */

/* ==================== CLUSTER DETECTION PARAMETERS ==================== */

/**
 * DENSITY_THRESHOLD (rho)
 * 
 * How tight must a cluster be to be considered "new knowledge"?
 * 
 * Formula: density_ratio > rho
 * where density_ratio = expected_dist / actual_mean_dist
 * 
 * - rho = 1.0: Cluster must be denser than uniform distribution
 * - rho = 1.5: Moderate clustering requirement (RECOMMENDED)
 * - rho = 2.0: Strict clustering requirement
 * - rho = 3.0: Very strict (may miss subtle patterns)
 */
#define DENSITY_THRESHOLD          1.5f

/**
 * VARIANCE_THRESHOLD (tau)
 * 
 * Maximum allowed variance within a cluster.
 * Lower = tighter clusters required.
 * 
 * - tau = 0.3: Very tight clusters (noise rejected)
 * - tau = 0.5: Moderate (RECOMMENDED)
 * - tau = 0.8: Lenient (may accept noise)
 */
#define VARIANCE_THRESHOLD         0.5f

/**
 * MATURITY_PERIOD (T_mat)
 * 
 * How long must a cluster persist before triggering evolution?
 * Measured in frames (or milliseconds depending on sampling rate).
 * 
 * - T_mat = 500: Fast adaptation (may be unstable)
 * - T_mat = 1000: Balanced (RECOMMENDED)
 * - T_mat = 2000: Conservative (slower but safer)
 */
#define MATURITY_PERIOD            1000

/**
 * ISOLATION_FACTOR (kappa)
 * 
 * How far must a new cluster be from existing codes?
 * Measured in standard deviations.
 * 
 * - kappa = 1.0: Must be 1 std away
 * - kappa = 2.0: Must be 2 std away (RECOMMENDED)
 * - kappa = 3.0: Must be 3 std away (very conservative)
 */
#define ISOLATION_FACTOR          2.0f

/* ==================== EVOLUTION SAFETY PARAMETERS ==================== */

/**
 * COOLING_PERIOD (T_cool)
 * 
 * Minimum frames between evolutions.
 * Prevents rapid topology changes.
 * 
 * - T_cool = 50: Fast evolution (risky)
 * - T_cool = 100: Balanced (RECOMMENDED)
 * - T_cool = 500: Slow evolution (very safe)
 */
#define COOLING_PERIOD             100

/**
 * MAX_EVOLUTIONS_PER_HOUR
 * 
 * Rate limiting on evolutions.
 * 
 * - 10/hour: Conservative
 * - 20/hour: Moderate
 * - 50/hour: Aggressive
 */
#define MAX_EVOLUTIONS_PER_HOUR   20

/**
 * EVOLUTION_MODE
 * 
 * 0 = Manual: Human confirms all evolutions
 * 1 = Semi-Auto: Auto-detect, human confirm (RECOMMENDED)
 * 2 = Auto: Fully automatic evolution
 */
#define EVOLUTION_MODE             1

/**
 * MIN_USAGE_THRESHOLD
 * 
 * Dynamic code must be used less than this fraction
 * before it can be replaced.
 * 
 * - 0.01: Replaces rarely-used codes
 * - 0.05: More conservative
 * - 0.10: Very conservative
 */
#define MIN_USAGE_THRESHOLD       0.01f

/* ==================== SAFETY VALIDATION PARAMETERS ==================== */

typedef struct {
    /* Rate limiting */
    uint16_t max_evolutions_per_hour;
    uint32_t evolution_cooldown_ms;
    
    /* Cluster quality */
    float density_threshold;
    float variance_threshold;
    uint16_t maturity_period_ms;
    
    /* Safety margins */
    float isolation_factor;
    float bounds_margin;
    
    /* Mode */
    uint8_t evolution_mode;
} v40_Config;

static const v40_Config V40_DEFAULT_CONFIG = {
    /* Safety-critical */
    .max_evolutions_per_hour  = 20,
    .evolution_cooldown_ms    = 180000,  /* 3 minutes */
    
    /* Cluster quality */
    .density_threshold      = 1.5f,
    .variance_threshold      = 0.5f,
    .maturity_period_ms      = 60000,   /* 1 minute */
    
    /* Safety margins */
    .isolation_factor        = 2.0f,
    .bounds_margin           = 0.5f,
    
    /* Mode */
    .evolution_mode          = 1  /* Semi-auto */
};

/**
 * v4.0 Safety Validator
 * 
 * Validates potential evolutions before execution.
 */
typedef struct {
    v40_Config config;
    
    /* State */
    uint32_t last_evolution_time;
    uint16_t evolution_count_hour;
    uint32_t hour_start_time;
    float* previous_centers[50];
    uint8_t n_previous_centers;
} SafetyValidator;

void safety_validator_init(SafetyValidator* sv) {
    sv->config = V40_DEFAULT_CONFIG;
    sv->last_evolution_time = 0;
    sv->evolution_count_hour = 0;
    sv->hour_start_time = 0;
    sv->n_previous_centers = 0;
}

/**
 * Validate evolution request
 * 
 * Returns: 0 = Approved, -1 = Rejected
 */
int8_t safety_validator_check(
    SafetyValidator* sv,
    float* new_center,
    float new_variance,
    float new_density,
    uint32_t current_time
) {
    /* 1. Rate limiting check */
    if (current_time - sv->last_evolution_time < sv->config.evolution_cooldown_ms) {
        return -1;  /* Cooling period */
    }
    
    /* Hourly rate limit */
    if (current_time - sv->hour_start_time > 3600000) {
        sv->evolution_count_hour = 0;
        sv->hour_start_time = current_time;
    }
    if (sv->evolution_count_hour >= sv->config.max_evolutions_per_hour) {
        return -1;  /* Hourly limit reached */
    }
    
    /* 2. Cluster quality check */
    if (new_variance > sv->config.variance_threshold) {
        return -1;  /* Too noisy */
    }
    if (new_density < sv->config.density_threshold) {
        return -1;  /* Not dense enough */
    }
    
    /* 3. Diversity check */
    for (int i = 0; i < sv->n_previous_centers; i++) {
        float dist = euclidean_distance(new_center, sv->previous_centers[i], CODE_DIM);
        if (dist < sv->config.isolation_factor * CODE_DIM) {
            return -1;  /* Too similar to existing code */
        }
    }
    
    /* 4. Mode check */
    if (sv->config.evolution_mode == 0) {
        /* Manual mode: requires human confirmation */
        return 1;  /* Pending confirmation */
    }
    
    /* Approved */
    return 0;
}

void safety_validator_record(SafetyValidator* sv, float* center) {
    sv->last_evolution_time = get_current_time_ms();
    sv->evolution_count_hour++;
    
    /* Store center for diversity check */
    if (sv->n_previous_centers < 50) {
        sv->previous_centers[sv->n_previous_centers] = center;
        sv->n_previous_centers++;
    }
}

#endif /* V40_PARAMS_H */
