/**
 * v3.6 Multi-Task Concurrent Demo
 * 
 * Demonstrates "One Perception, Multiple Interpretations"
 * AC Control and Security Monitoring share same LPPS stream
 */

#ifndef STM32_MULTI_TASK_DEMO_H
#define STM32_MULTI_TASK_DEMO_H

#include "lpps_v36_optimized.h"
#include <stdio.h>
#include <string.h>

/* ==================== TASK CONFIGURATIONS ==================== */

#define TASK_AC         0
#define TASK_SECURITY  1
#define TASK_LIGHT     2
#define N_TASKS        3

/* Task Names */
static const char* TASK_NAMES[] = {
    "AC Control",
    "Security",
    "Lighting"
};

/* ==================== DICTIONARY DEFINITIONS ==================== */

/**
 * AC Control Dictionary
 * 
 * Temperature-based decisions:
 * - Symbol 0-3: Cold/Comfort (standby)
 * - Symbol 4-7: Hot (on)
 * - Symbol 32: Chaos (hold)
 */
static const uint8_t AC_DICTIONARY[N_CODES] = {
    /* Temperature features (0-7) */
    0,  /* 0: Very cold - off */
    2,  /* 1: Cold - standby */
    2,  /* 2: Comfort - standby */
    2,  /* 3: Warm - standby */
    1,  /* 4: Hot - on */
    1,  /* 5: Very hot - on */
    1,  /* 6: Hot + person - on */
    0,  /* 7: Hot + no person - off */
    
    /* Occupancy (8-15) */
    2, 2, 2, 2, 2, 2, 2, 2,
    
    /* Temporal (16-23) */
    2, 2, 2, 2, 2, 2, 2, 2,
    
    /* Dynamic (24-31) */
    2, 2, 2, 2, 2, 2, 2, 2,
    
    /* Chaos (32) */
    2   /* Hold */
};

/* AC Actions */
typedef enum {
    AC_OFF = 0,
    AC_STANDBY = 1,
    AC_ON = 2
} AC_Action;

static const char* AC_ACTION_NAMES[] = {
    "OFF",
    "STANDBY",
    "ON"
};

/**
 * Security Monitoring Dictionary
 * 
 * Movement-based decisions:
 * - Symbol 8-11: No/slow movement (safe)
 * - Symbol 12-15: Rapid movement (alarm)
 * - Symbol 32: Chaos (hold)
 */
static const uint8_t SECURITY_DICTIONARY[N_CODES] = {
    /* Temperature (0-7) - not used */
    0, 0, 0, 0, 0, 0, 0, 0,
    
    /* Occupancy/Movement (8-15) */
    0,  /* 8: No person - safe */
    1,  /* 9: Person present - monitor */
    1,  /* 10: Person moving slowly - monitor */
    2,  /* 11: Rapid movement - warn */
    3,  /* 12: Very rapid - alarm */
    3,  /* 13: Sustained high activity - alarm */
    3,  /* 14: Night + activity - alarm */
    0,  /* 15: Night + no activity - safe */
    
    /* Temporal (16-23) */
    1, 1, 1, 1, 0, 0, 0, 0,
    
    /* Dynamic (24-31) */
    1, 1, 1, 1, 1, 1, 1, 1,
    
    /* Chaos (32) */
    1   /* Hold - maintain previous state */
};

/* Security Actions */
typedef enum {
    SEC_SAFE = 0,
    SEC_MONITOR = 1,
    SEC_WARN = 2,
    SEC_ALARM = 3
} Security_Action;

static const char* SECURITY_ACTION_NAMES[] = {
    "SAFE",
    "MONITOR",
    "WARN",
    "ALARM"
};

/**
 * Lighting Control Dictionary
 * 
 * Light level + occupancy:
 * - Symbol 16-19: Light off when no person
 * - Symbol 20-23: Light on when person present
 * - Symbol 32: Chaos (hold)
 */
static const uint8_t LIGHT_DICTIONARY[N_CODES] = {
    /* Temperature (0-7) - not used */
    0, 0, 0, 0, 0, 0, 0, 0,
    
    /* Occupancy (8-15) - not used */
    0, 0, 0, 0, 0, 0, 0, 0,
    
    /* Light + Occupancy (16-23) */
    0,  /* 16: Dark + no person - off */
    0,  /* 17: Dark + person - on */
    0,  /* 18: Dim + no person - off */
    1,  /* 19: Dim + person - on */
    0,  /* 20: Bright + no person - off */
    1,  /* 21: Bright + person - on */
    0,  /* 22: Very bright + no person - off */
    1,  /* 23: Very bright + person - on */
    
    /* Dynamic (24-31) */
    1, 1, 1, 1, 1, 1, 1, 1,
    
    /* Chaos (32) */
    1   /* Hold */
};

/* Lighting Actions */
typedef enum {
    LIGHT_OFF = 0,
    LIGHT_ON = 1
} Light_Action;

static const char* LIGHT_ACTION_NAMES[] = {
    "OFF",
    "ON"
};

/* ==================== MULTI-TASK CONTEXT ==================== */

typedef struct {
    /* Shared perception */
    LPPS_Context      perception;
    OptimizedCodebook codebook;
    
    /* Task states */
    uint8_t           task_symbols[N_TASKS];
    uint8_t           task_actions[N_TASKS];
    uint8_t           task_confidences[N_TASKS];
    
    /* Keyframes */
    Keyframe          task_keyframes[N_TASKS];
    
    /* Statistics */
    uint32_t          frames_processed;
    uint32_t          chaos_counts[N_TASKS];
    uint32_t          action_changes[N_TASKS];
    uint8_t           last_actions[N_TASKS];
} MultiTaskContext;

/* ==================== INITIALIZATION ==================== */

void multi_task_init(MultiTaskContext* ctx, const float* float_cb, const float* radii) {
    memset(ctx, 0, sizeof(MultiTaskContext));
    
    /* Initialize optimized codebook */
    init_optimized_codebook(&ctx->codebook, 
                          (const float(*)[16])float_cb,
                          radii);
    
    /* Initialize last actions */
    ctx->last_actions[TASK_AC] = AC_STANDBY;
    ctx->last_actions[TASK_SECURITY] = SEC_SAFE;
    ctx->last_actions[TASK_LIGHT] = LIGHT_OFF;
}

/* ==================== CORE PROCESSING ==================== */

/**
 * Process sensor input through shared LPPS perception
 * 
 * Returns symbol assigned to each task
 */
uint8_t multi_task_perceive(
    MultiTaskContext* ctx,
    const float* sensor_input,
    uint8_t* confidences,
    bool* is_keyframe
) {
    /* Shared projection (called once) */
    uint8_t shared_symbol = optimized_projection(
        &ctx->codebook,
        sensor_input,
        &ctx->perception,
        &confidences[TASK_AC],  /* Use AC confidence as shared */
        is_keyframe
    );
    
    /* All tasks see the same symbol (Semantic Fan-out) */
    ctx->task_symbols[TASK_AC] = shared_symbol;
    ctx->task_symbols[TASK_SECURITY] = shared_symbol;
    ctx->task_symbols[TASK_LIGHT] = shared_symbol;
    
    return shared_symbol;
}

/**
 * Dictionary lookup for each task
 * 
 * Each task interprets the same symbol differently
 */
void multi_task_interpret(MultiTaskContext* ctx) {
    /* AC Task */
    uint8_t ac_action = AC_DICTIONARY[ctx->task_symbols[TASK_AC]];
    if (ac_action == 32) {
        /* Chaos: Hold previous action */
        ctx->task_actions[TASK_AC] = ctx->last_actions[TASK_AC];
        ctx->chaos_counts[TASK_AC]++;
    } else {
        ctx->task_actions[TASK_AC] = ac_action;
        if (ac_action != ctx->last_actions[TASK_AC]) {
            ctx->action_changes[TASK_AC]++;
        }
    }
    
    /* Security Task */
    uint8_t sec_action = SECURITY_DICTIONARY[ctx->task_symbols[TASK_SECURITY]];
    if (sec_action == 32) {
        ctx->task_actions[TASK_SECURITY] = ctx->last_actions[TASK_SECURITY];
        ctx->chaos_counts[TASK_SECURITY]++;
    } else {
        ctx->task_actions[TASK_SECURITY] = sec_action;
        if (sec_action != ctx->last_actions[TASK_SECURITY]) {
            ctx->action_changes[TASK_SECURITY]++;
        }
    }
    
    /* Lighting Task */
    uint8_t light_action = LIGHT_DICTIONARY[ctx->task_symbols[TASK_LIGHT]];
    if (light_action == 32) {
        ctx->task_actions[TASK_LIGHT] = ctx->last_actions[TASK_LIGHT];
        ctx->chaos_counts[TASK_LIGHT]++;
    } else {
        ctx->task_actions[TASK_LIGHT] = light_action;
        if (light_action != ctx->last_actions[TASK_LIGHT]) {
            ctx->action_changes[TASK_LIGHT]++;
        }
    }
    
    /* Update last actions */
    ctx->last_actions[TASK_AC] = ctx->task_actions[TASK_AC];
    ctx->last_actions[TASK_SECURITY] = ctx->task_actions[TASK_SECURITY];
    ctx->last_actions[TASK_LIGHT] = ctx->task_actions[TASK_LIGHT];
}

/**
 * Complete inference step
 * 
 * Input: sensor_input (128 dims)
 * Output: task_actions[3]
 */
void multi_task_inference(
    MultiTaskContext* ctx,
    const float* sensor_input,
    uint8_t* ac_action,
    uint8_t* security_action,
    uint8_t* light_action,
    uint8_t* shared_symbol,
    uint8_t* confidence,
    bool* is_keyframe
) {
    /* Step 1: Shared perception */
    *shared_symbol = multi_task_perceive(ctx, sensor_input, confidence, is_keyframe);
    
    /* Step 2: Task-specific interpretation */
    multi_task_interpret(ctx);
    
    /* Step 3: Output actions */
    *ac_action = ctx->task_actions[TASK_AC];
    *security_action = ctx->task_actions[TASK_SECURITY];
    *light_action = ctx->task_actions[TASK_LIGHT];
    
    /* Statistics */
    ctx->frames_processed++;
}

/* ==================== DEMONSTRATION ==================== */

void run_demo(void) {
    printf("="*70);
    printf("NeuroSymbolic-Edge v3.6 Multi-Task Demo");
    printf("="*70);
    printf();
    
    /* Initialize context */
    MultiTaskContext ctx;
    static const float float_cb[N_CODES][CODE_DIM] = {0};
    static const float radii[N_CODES] = {0.3f};
    
    multi_task_init(&ctx, &float_cb[0][0], radii);
    
    /* Simulate sensor inputs */
    float sensor_input[128] = {0};
    
    printf("Scenario 1: Normal Operation");
    printf("-"*60);
    
    /* Scenario 1: Comfortable room, person present */
    sensor_input[0] = 24.0f;  /* Temperature */
    sensor_input[1] = 0.0f;  /* Acceleration X */
    sensor_input[2] = 0.0f;   /* Acceleration Y */
    sensor_input[3] = 0.0f;   /* Acceleration Z */
    sensor_input[4] = 1.0f;    /* Person detected */
    
    uint8_t ac, sec, light, symbol, conf;
    bool is_keyframe;
    
    multi_task_inference(&ctx, sensor_input, &ac, &sec, &light, &symbol, &conf, &is_keyframe);
    
    printf("Input: Temp=%.1fC, Person=%d", sensor_input[0], (int)sensor_input[4]);
    printf("Symbol=%d, Confidence=%d", symbol, conf);
    printf("AC: %s, Security: %s, Light: %s",
           AC_ACTION_NAMES[ac],
           SECURITY_ACTION_NAMES[sec],
           LIGHT_ACTION_NAMES[light]);
    
    printf();
    printf("Scenario 2: Hot Room");
    printf("-"*60);
    
    /* Scenario 2: Very hot, person present */
    sensor_input[0] = 32.0f;  /* Very hot */
    sensor_input[4] = 1.0f;    /* Person present */
    
    multi_task_inference(&ctx, sensor_input, &ac, &sec, &light, &symbol, &conf, &is_keyframe);
    
    printf("Input: Temp=%.1fC, Person=%d", sensor_input[0], (int)sensor_input[4]);
    printf("Symbol=%d, Confidence=%d", symbol, conf);
    printf("AC: %s, Security: %s, Light: %s",
           AC_ACTION_NAMES[ac],
           SECURITY_ACTION_NAMES[sec],
           LIGHT_ACTION_NAMES[light]);
    
    printf();
    printf("Scenario 3: Intruder Detected");
    printf("-"*60);
    
    /* Scenario 3: Rapid movement at night */
    sensor_input[0] = 20.0f;   /* Comfortable */
    sensor_input[1] = 5.0f;    /* Rapid movement X */
    sensor_input[2] = 4.0f;    /* Rapid movement Y */
    sensor_input[3] = 3.0f;   /* Rapid movement Z */
    sensor_input[4] = 1.0f;    /* Person detected */
    sensor_input[5] = 2.0f;    /* Hour (2 AM) */
    
    multi_task_inference(&ctx, sensor_input, &ac, &sec, &light, &symbol, &conf, &is_keyframe);
    
    printf("Input: Temp=%.1fC, Accel=(%.1f,%.1f,%.1f), Hour=%.1f",
           sensor_input[0], sensor_input[1], sensor_input[2], sensor_input[3], sensor_input[5]);
    printf("Symbol=%d, Confidence=%d", symbol, conf);
    printf("AC: %s, Security: %s, Light: %s",
           AC_ACTION_NAMES[ac],
           SECURITY_ACTION_NAMES[sec],
           LIGHT_ACTION_NAMES[light]);
    
    printf();
    printf("="*70);
    printf("KEY INSIGHT: Same physical state -> Different interpretations!");
    printf("- Hot room -> AC turns ON (cooling priority)");
    printf("- Intruder -> Security ALARMS (safety priority)");
    printf("- Same symbol, different actions = Semantic Fan-out!");
    printf("="*70);
}

/* ==================== STATISTICS ==================== */

void print_statistics(const MultiTaskContext* ctx) {
    printf();
    printf("="*70);
    printf("MULTI-TASK STATISTICS");
    printf("="*70);
    printf();
    printf("Frames processed: %lu", ctx->frames_processed);
    printf();
    printf("Task          | Chaos Count | Action Changes");
    printf("-"*60);
    printf("AC Control    | %lu         | %lu", 
           ctx->chaos_counts[TASK_AC], 
           ctx->action_changes[TASK_AC]);
    printf("Security      | %lu         | %lu", 
           ctx->chaos_counts[TASK_SECURITY], 
           ctx->action_changes[TASK_SECURITY]);
    printf("Lighting      | %lu         | %lu", 
           ctx->chaos_counts[TASK_LIGHT], 
           ctx->action_changes[TASK_LIGHT]);
    printf();
    printf("="*70);
}

#endif /* STM32_MULTI_TASK_DEMO_H */
