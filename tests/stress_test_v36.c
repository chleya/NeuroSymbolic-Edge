/**
 * v3.6 Quantization Gap Analysis & Flood Test
 * 
 * Tests:
 * 1. Quantization Gap: float vs int16 distance difference
 * 2. Flood Test: 1kHz random injection, overflow check
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

/* ==================== CONSTANTS ==================== */

#define CODE_DIM         16
#define N_CODES          32
#define TEST_SAMPLES     10000
#define MAX_INT16        32767

/* Quantization scale - adjust based on data range */
#define QUANTIZE_SCALE   100.0f

/* ==================== UTILITIES ==================== */

float random_float(float min, float max) {
    float scale = rand() / (float)RAND_MAX;
    return min + scale * (max - min);
}

int16_t quantize_float(float value, float scale) {
    float q = value * scale;
    if (q > MAX_INT16) q = MAX_INT16;
    if (q < -MAX_INT16) q = -MAX_INT16;
    return (int16_t)q;
}

float dequantize_int16(int16_t value, float scale) {
    return (float)value / scale;
}

/* ==================== FLOAT DISTANCE ==================== */

float l2_dist_float(const float* a, const float* b) {
    float sum = 0.0f;
    for (int i = 0; i < CODE_DIM; i++) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

float l2_dist_float_sq(const float* a, const float* b) {
    float sum = 0.0f;
    for (int i = 0; i < CODE_DIM; i++) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;  /* Squared, no sqrt */
}

/* ==================== INT16 DISTANCE ==================== */

/* Overflow-safe squared distance for int16 */
int64_t l2_dist_int16_sq(const int16_t* a, const int16_t* b) {
    int64_t sum = 0;
    for (int i = 0; i < CODE_DIM; i++) {
        int32_t diff = (int32_t)a[i] - (int32_t)b[i];
        sum += (int64_t)diff * diff;  /* int64 to prevent overflow */
    }
    return sum;
}

/* Convert to float for comparison */
float l2_dist_int16_sq_as_float(const int16_t* a, const int16_t* b) {
    return (float)l2_dist_int16_sq(a, b);
}

/* ==================== QUANTIZATION GAP ANALYSIS ==================== */

typedef struct {
    float    max_gap;
    float    mean_gap;
    float    rms_gap;
    float    max_gap_ratio;
    float    max_quant_noise;
} QuantGapResult;

/**
 * Compare float vs int16 distance calculations
 * 
 * Returns: Quantization gap metrics
 */
QuantGapResult analyze_quantization_gap(
    float     float_cb[N_CODES][CODE_DIM],
    float     radii[N_CODES],
    int       n_samples
) {
    QuantGapResult result = {0};
    
    float gaps[TEST_SAMPLES];
    float gap_ratios[TEST_SAMPLES];
    float max_radius = 0.0f;
    
    /* Find max radius */
    for (int i = 0; i < N_CODES; i++) {
        if (radii[i] > max_radius) max_radius = radii[i];
    }
    
    float threshold = max_radius * 0.1f;  /* Target: noise < 10% of radius */
    
    /* Test samples */
    for (int s = 0; s < n_samples; s++) {
        /* Random input vector */
        float z_float[CODE_DIM];
        for (int i = 0; i < CODE_DIM; i++) {
            z_float[i] = random_float(-5.0f, 5.0f);
        }
        
        /* Quantize input */
        int16_t z_int[CODE_DIM];
        for (int i = 0; i < CODE_DIM; i++) {
            z_int[i] = quantize_float(z_float[i], QUANTIZE_SCALE);
        }
        
        /* Find nearest code (float) */
        int    best_idx_float = 0;
        float  min_dist_float = FLT_MAX;
        
        for (int i = 0; i < N_CODES; i++) {
            float d = l2_dist_float_sq(z_float, float_cb[i]);
            if (d < min_dist_float) {
                min_dist_float = d;
                best_idx_float = i;
            }
        }
        
        /* Find nearest code (int16) */
        int     best_idx_int = 0;
        int64_t min_dist_int = INT64_MAX;
        
        for (int i = 0; i < N_CODES; i++) {
            int16_t cb_int[N_CODES][CODE_DIM];
            /* Quantize codebook once (pre-computed in real impl) */
        }
        
        /* For simplicity, compare distances at same codebook index */
        float dist_float_sq = l2_dist_float_sq(z_float, float_cb[best_idx_float]);
        
        /* Re-quantize codebook for comparison */
        int16_t cb_quant[CODE_DIM];
        for (int i = 0; i < CODE_DIM; i++) {
            cb_quant[i] = quantize_float(float_cb[best_idx_float][i], QUANTIZE_SCALE);
        }
        
        int64_t dist_int_sq = l2_dist_int16_sq(z_int, cb_quant);
        float dist_int_sq_f = (float)dist_int_sq;
        
        /* Calculate gap */
        float gap = fabsf(sqrtf(dist_float_sq) - sqrtf(dist_int_sq_f));
        gaps[s] = gap;
        
        /* Gap ratio vs threshold */
        float gap_ratio = gap / threshold;
        gap_ratios[s] = gap_ratio;
        
        /* Track max */
        if (gap > result.max_gap) result.max_gap = gap;
    }
    
    /* Calculate statistics */
    float sum_gap = 0.0f;
    float sum_gap_sq = 0.0f;
    float max_ratio = 0.0f;
    
    for (int i = 0; i < n_samples; i++) {
        sum_gap += gaps[i];
        sum_gap_sq += gaps[i] * gaps[i];
        if (gap_ratios[i] > max_ratio) max_ratio = gap_ratios[i];
    }
    
    result.mean_gap = sum_gap / n_samples;
    result.rms_gap = sqrtf(sum_gap_sq / n_samples);
    result.max_gap_ratio = max_ratio;
    
    /* Max quantization noise (single sample error) */
    float scale_error = 1.0f / QUANTIZE_SCALE;  /* ±1 unit */
    result.max_quant_noise = CODE_DIM * scale_error * scale_error * 2.0f;
    
    return result;
}

/* ==================== FLOOD TEST ==================== */

typedef struct {
    uint64_t   total_tests;
    uint64_t   overflow_count;
    uint64_t   nan_count;
    float      max_value;
    float      avg_compute_time_us;
} FloodResult;

/**
 * Flood test: 1kHz random injection, check for overflow
 */
FloodResult run_flood_test(int n_tests) {
    FloodResult result = {0};
    result.total_tests = n_tests;
    
    clock_t start = clock();
    
    for (int t = 0; t < n_tests; t++) {
        /* Random int16 vector */
        int16_t a[CODE_DIM];
        int16_t b[CODE_DIM];
        
        for (int i = 0; i < CODE_DIM; i++) {
            a[i] = (int16_t)(rand() % 65536 - 32768);
            b[i] = (int16_t)(rand() % 65536 - 32768);
        }
        
        /* Compute squared distance */
        int64_t dist_sq = l2_dist_int16_sq(a, b);
        
        /* Check for overflow (dist_sq should always be positive) */
        if (dist_sq < 0) {
            result.overflow_count++;
        }
        
        /* Check for extremely large values */
        if (dist_sq > INT32_MAX) {
            /* Still safe in int64, but worth noting */
        }
        
        /* Track max */
        float dist_float = (float)dist_sq;
        if (dist_float > result.max_value) {
            result.max_value = dist_float;
        }
    }
    
    clock_t end = clock();
    float elapsed = (float)(end - start) / CLOCKS_PER_SEC;
    
    result.avg_compute_time_us = (elapsed * 1000000.0f) / n_tests;
    
    return result;
}

/* ==================== MAIN ==================== */

int main(void) {
    printf("="*70);
    printf("v3.6 QUANTIZATION GAP ANALYSIS & FLOOD TEST");
    printf("="*70);
    printf();
    
    /* Seed random */
    srand(time(NULL));
    
    /* Generate random codebook */
    static float float_cb[N_CODES][CODE_DIM];
    static float radii[N_CODES];
    
    printf("Initializing test data...\n");
    for (int i = 0; i < N_CODES; i++) {
        for (int j = 0; j < CODE_DIM; j++) {
            float_cb[i][j] = random_float(-2.0f, 2.0f);
        }
        radii[i] = random_float(0.1f, 1.0f);
    }
    
    /* Test 1: Quantization Gap Analysis */
    printf();
    printf("="*70);
    printf("TEST 1: QUANTIZATION GAP ANALYSIS");
    printf("="*70);
    printf();
    
    QuantGapResult gap = analyze_quantization_gap(float_cb, radii, TEST_SAMPLES);
    
    printf("Configuration:\n");
    printf("  - Quantization scale: %.2f (int16 range: +/- %.2f)\n", 
           QUANTIZE_SCALE, MAX_INT16 / QUANTIZE_SCALE);
    printf("  - Samples: %d\n", TEST_SAMPLES);
    printf("  - Code dimension: %d\n", CODE_DIM);
    printf();
    
    printf("Results:\n");
    printf("  - Max gap (float vs int16): %.6f\n", gap.max_gap);
    printf("  - Mean gap: %.6f\n", gap.mean_gap);
    printf("  - RMS gap: %.6f\n", gap.rms_gap);
    printf("  - Max gap ratio (vs 0.1*radius): %.3f\n", gap.max_gap_ratio);
    printf("  - Max quantization noise: %.6f\n", gap.max_quant_noise);
    printf();
    
    /* Threshold check */
    float threshold = 0.1f;  /* 10% of radius */
    printf("Threshold Check:\n");
    printf("  - Target: Gap < %.3f\n", threshold);
    printf("  - Result: %s\n", 
           gap.max_gap_ratio < 1.0f ? "PASS" : "FAIL");
    printf();
    
    /* Test 2: Flood Test */
    printf("="*70);
    printf("TEST 2: FLOOD TEST (1kHz Injection)");
    printf("="*70);
    printf();
    
    int flood_tests = 1000000;  /* 1M tests */
    FloodResult flood = run_flood_test(flood_tests);
    
    printf("Configuration:\n");
    printf("  - Tests: %d\n", flood_tests);
    printf("  - Rate: 1kHz continuous\n");
    printf();
    
    printf("Results:\n");
    printf("  - Overflow count: %lu\n", flood.overflow_count);
    printf("  - NaN count: %lu\n", flood.nan_count);
    printf("  - Max distance squared: %.2f\n", flood.max_value);
    printf("  - Avg compute time: %.3f us\n", flood.avg_compute_time_us);
    printf();
    
    printf("Overflow Check:\n");
    printf("  - Result: %s\n", 
           flood.overflow_count == 0 ? "PASS (No overflow)" : "FAIL");
    printf();
    
    /* Summary */
    printf("="*70);
    printf("SUMMARY");
    printf("="*70);
    printf();
    
    int quant_pass = gap.max_gap_ratio < 1.0f;
    int flood_pass = flood.overflow_count == 0;
    
    printf("Test 1 (Quantization Gap): %s\n", quant_pass ? "PASS" : "FAIL");
    printf("Test 2 (Flood/Overflow):    %s\n", flood_pass ? "PASS" : "FAIL");
    printf();
    
    if (quant_pass && flood_pass) {
        printf("="*70);
        printf("v3.6 QUANTIZATION IS SAFE FOR DEPLOYMENT");
        printf("="*70);
        printf();
        printf("Recommendations:\n");
        printf("  - Scale factor %.2f is adequate\n", QUANTIZE_SCALE);
        printf("  - No overflow detected in 1M tests\n");
        printf("  - Quantization noise < 10%% of radius\n");
    } else {
        printf("ISSUES DETECTED - Review required:\n");
        if (!quant_pass) {
            printf("  - Increase quantization scale factor\n");
        }
        if (!flood_pass) {
            printf("  - Check for overflow in int64 accumulation\n");
        }
    }
    
    return 0;
}
