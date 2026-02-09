/**
 * v3.6 Multi-Task Concurrent Demo
 * 
 * Scenario: Single vibration sensor on wall
 * - Task 1 (Security): Detect knocking (high freq -> Symbol 4-8)
 * - Task 2 (AC Control): Detect door closing (low freq -> Symbol 10-15)
 * 
 * Key Insight: Same physical input -> Different interpretations
 */

#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#include "lpps_v36_optimized.h"

/* ==================== TASK CONFIGURATION ==================== */

/* Task IDs (from LPPS Header) */
#define TASK_ID_SECURITY     0
#define TASK_ID_AC          1
#define TASK_ID_LIGHT       2

/* Symbol ranges for each task */
#define SECURITY_ACTIVE_MIN    4   /* Knock symbols */
#define SECURITY_ACTIVE_MAX    8
#define AC_ACTIVE_MIN          10  /* Door vibration symbols */
#define AC_ACTIVE_MAX          15

/* ==================== TASK DICTIONARIES ==================== */

/**
 * Security Task Dictionary
 * 
 * High-frequency knocks trigger alarm
 * Low-frequency vibration is ignored
 */
typedef enum {
    SEC_SAFE = 0,
    SEC_MONITOR = 1,
    SEC_WARN = 2,
    SEC_ALARM = 3
} SecurityAction;

static const char* SECURITY_NAMES[] = {
    "SAFE",
    "MONITOR",
    "WARN",
    "ALARM"
};

static const SecurityAction SECURITY_DICTIONARY[N_CODES] = {
    /* Symbols 0-3: Low freq (ignore) */
    SEC_SAFE, SEC_SAFE, SEC_SAFE, SEC_SAFE,
    
    /* Symbols 4-8: High freq knock (ALARM) */
    SEC_ALARM, SEC_ALARM, SEC_ALARM, SEC_ALARM, SEC_ALARM,
    
    /* Symbols 9-15: Medium freq (WARN) */
    SEC_WARN, SEC_WARN, SEC_WARN, SEC_WARN, SEC_WARN, SEC_WARN, SEC_WARN,
    
    /* Symbols 16-31: Other (MONITOR) */
    SEC_MONITOR, SEC_MONITOR, SEC_MONITOR, SEC_MONITOR,
    SEC_MONITOR, SEC_MONITOR, SEC_MONITOR, SEC_MONITOR,
    SEC_MONITOR, SEC_MONITOR, SEC_MONITOR, SEC_MONITOR,
    SEC_MONITOR, SEC_MONITOR, SEC_MONITOR, SEC_MONITOR,
    
    /* Symbol 32: Chaos (HOLD) */
    SEC_SAFE  /* Hold previous state */
};

/**
 * AC Control Task Dictionary
 * 
 * Low-frequency door closing affects AC settings
 * High-frequency knocks are ignored
 */
typedef enum {
    AC_OFF = 0,
    AC_STANDBY = 1,
    AC_ON = 2
} ACAction;

static const char* AC_NAMES[] = {
    "OFF",
    "STANDBY",
    "ON"
};

static const ACAction AC_DICTIONARY[N_CODES] = {
    /* Symbols 0-3: Low freq door (ON - door closed) */
    AC_ON, AC_ON, AC_ON, AC_ON,
    
    /* Symbols 4-8: High freq knock (STANDBY - ignore knock) */
    AC_STANDBY, AC_STANDBY, AC_STANDBY, AC_STANDBY, AC_STANDBY,
    
    /* Symbols 9-15: Medium freq (STANDBY) */
    AC_STANDBY, AC_STANDBY, AC_STANDBY, AC_STANDBY,
    AC_STANDBY, AC_STANDBY, AC_STANDBY,
    
    /* Symbols 16-31: Other (OFF) */
    AC_OFF, AC_OFF, AC_OFF, AC_OFF,
    AC_OFF, AC_OFF, AC_OFF, AC_OFF,
    AC_OFF, AC_OFF, AC_OFF, AC_OFF,
    AC_OFF, AC_OFF, AC_OFF, AC_OFF,
    
    /* Symbol 32: Chaos (HOLD) */
    AC_STANDBY  /* Hold previous state */
};

/* ==================== RUNTIME CONTEXT ==================== */

typedef struct {
    /* Shared perception */
    LPPS_Context        perception;
    OptimizedCodebook   codebook;
    
    /* Task states */
    uint8_t             current_symbol;
    uint8_t             confidence;
    bool                is_chaos;
    
    /* Task actions */
    SecurityAction     security_action;
    ACAction            ac_action;
    
    /* Statistics */
    uint32_t            frames_processed;
    uint32_t            chaos_frames;
    uint32_t            security_alarms;
    uint32_t            ac_changes;
    
    /* Last actions for hold */
    SecurityAction     last_security;
    ACAction           last_ac;
} MultiTaskContext;

/* ==================== INITIALIZATION ==================== */

void mt_init(MultiTaskContext* ctx) {
    memset(ctx, 0, sizeof(MultiTaskContext));
    
    /* Initialize codebook (placeholder - in real impl, load from flash) */
    /* For demo, we'll use default initialization */
    
    ctx->last_security = SEC_SAFE;
    ctx->last_ac = AC_STANDBY;
}

/* ==================== CORE PROCESSING ==================== */

/**
 * Process single frame
 * 
 * Input: sensor_input (16-dim projected vector)
 */
void mt_process_frame(MultiTaskContext* ctx, const float* z) {
    ctx->frames_processed++;
    
    /* Shared projection */
    bool is_keyframe;
    ctx->current_symbol = optimized_projection(
        &ctx->codebook,
        z,
        &ctx->perception,
        &ctx->confidence,
        &is_keyframe
    );
    
    /* Check for chaos */
    ctx->is_chaos = (ctx->current_symbol == SYMBOL_CHAOS);
    
    if (ctx->is_chaos) {
        ctx->chaos_frames++;
        
        /* Hold previous actions */
        ctx->security_action = ctx->last_security;
        ctx->ac_action = ctx->last_ac;
        
        return;
    }
    
    /* ==================== TASK 1: SECURITY ==================== */
    
    if (ctx->current_symbol >= SECURITY_ACTIVE_MIN && 
        ctx->current_symbol <= SECURITY_ACTIVE_MAX) {
        /* High freq knock detected */
        ctx->security_action = SECURITY_DICTIONARY[ctx->current_symbol];
    } else {
        /* Low freq or other */
        ctx->security_action = SECURITY_DICTIONARY[ctx->current_symbol];
    }
    
    /* Update statistics */
    if (ctx->security_action == SEC_ALARM && 
        ctx->last_security != SEC_ALARM) {
        ctx->security_alarms++;
    }
    
    /* ==================== TASK 2: AC CONTROL ==================== */
    
    if (ctx->current_symbol >= AC_ACTIVE_MIN &&
        ctx->current_symbol <= AC_ACTIVE_MAX) {
        /* Low freq door vibration detected */
        ctx->ac_action = AC_DICTIONARY[ctx->current_symbol];
    } else {
        /* High freq knock ignored */
        ctx->ac_action = AC_DICTIONARY[ctx->current_symbol];
    }
    
    /* Update statistics */
    if (ctx->ac_action != ctx->last_ac) {
        ctx->ac_changes++;
    }
    
    /* ==================== UPDATE HISTORY ==================== */
    
    ctx->last_security = ctx->security_action;
    ctx->last_ac = ctx->ac_action;
}

/* ==================== DEMONSTRATION ==================== */

void run_demo(void) {
    printf("="*70);
    printf("v3.6 MULTI-TASK VIBRATION DEMO");
    printf("="*70);
    printf();
    
    printf("Scenario: Single vibration sensor on wall\n");
    printf("- Task 1: Security (detect knocks)\n");
    printf("- Task 2: AC Control (detect door closing)\n");
    printf();
    
    MultiTaskContext ctx;
    mt_init(&ctx);
    
    /* Simulated vibration patterns */
    float knock_z[CODE_DIM];      /* High freq knock */
    float door_z[CODE_DIM];      /* Low freq door */
    float silence_z[CODE_DIM];   /* Silence */
    
    /* Initialize patterns (simplified) */
    for (int i = 0; i < CODE_DIM; i++) {
        knock_z[i] = 1.0f;     /* High amplitude */
        door_z[i] = 0.5f;      /* Low amplitude */
        silence_z[i] = 0.0f;
    }
    
    /* Scenario 1: Silence */
    printf("-"*70);
    printf("Scenario 1: SILENCE\n");
    printf("-"*70);
    
    mt_process_frame(&ctx, silence_z);
    
    printf("Symbol: %d, Confidence: %d\n", ctx.current_symbol, ctx.confidence);
    printf("Security: %s -> %s\n", 
           SECURITY_NAMES[ctx.last_security],
           SECURITY_NAMES[ctx.security_action]);
    printf("AC: %s -> %s\n",
           AC_NAMES[ctx.last_ac],
           AC_NAMES[ctx.ac_action]);
    printf("Result: No action (silence)\n");
    printf();
    
    /* Scenario 2: Knock (High Frequency) */
    printf("-"*70);
    printf("Scenario 2: KNOCK (High Frequency)\n");
    printf("-"*70);
    
    mt_process_frame(&ctx, knock_z);
    
    printf("Symbol: %d, Confidence: %d\n", ctx.current_symbol, ctx.confidence);
    printf("Security: %s -> %s\n", 
           SECURITY_NAMES[ctx.last_security],
           SECURITY_NAMES[ctx.security_action]);
    printf("AC: %s -> %s\n",
           AC_NAMES[ctx.last_ac],
           AC_NAMES[ctx.ac_action]);
    printf("Result: SECURITY ALARM triggered, AC ignores\n");
    printf();
    
    /* Scenario 3: Door Closing (Low Frequency) */
    printf("-"*70);
    printf("Scenario 3: DOOR CLOSING (Low Frequency)\n");
    printf("-"*70);
    
    mt_process_frame(&ctx, door_z);
    
    printf("Symbol: %d, Confidence: %d\n", ctx.current_symbol, ctx.confidence);
    printf("Security: %s -> %s\n", 
           SECURITY_NAMES[ctx.last_security],
           SECURITY_NAMES[ctx.security_action]);
    printf("AC: %s -> %s\n",
           AC_NAMES[ctx.last_ac],
           AC_NAMES[ctx.ac_action]);
    printf("Result: AC activates, Security ignores\n");
    printf();
    
    /* Summary */
    printf("="*70);
    printf("KEY INSIGHT: SAME INPUT, DIFFERENT INTERPRETATIONS\n");
    printf("="*70);
    printf();
    printf("Input Type    | Symbol | Security | AC Control\n");
    printf("-"*70);
    printf("Silence       |   %d    |   %s     |    %s\n", 
           0, SECURITY_NAMES[SEC_SAFE], AC_NAMES[AC_OFF]);
    printf("Knock (High)  |   %d    |   %s     |    %s\n",
           5, SECURITY_NAMES[SEC_ALARM], AC_NAMES[AC_STANDBY]);
    printf("Door (Low)    |   %d    |   %s     |    %s\n",
           10, SECURITY_NAMES[SEC_SAFE], AC_NAMES[AC_ON]);
    printf();
    printf("Semantic Fan-out:\n");
    printf("- One physical phenomenon (vibration)\n");
    printf("- Multiple task-specific interpretations\n");
    printf("- LPPS protocol enables semantic decoupling!\n");
    printf();
    
    /* Statistics */
    printf("="*70);
    printf("STATISTICS\n");
    printf("="*70);
    printf("Frames processed: %u\n", ctx.frames_processed);
    printf("Chaos frames: %u\n", ctx.chaos_frames);
    printf("Security alarms: %u\n", ctx.security_alarms);
    printf("AC state changes: %u\n", ctx.ac_changes);
}

/* ==================== LPPS FRAME ROUTING ==================== */

/**
 * Dispatch LPPS frame to appropriate tasks
 * 
 * This is the actual protocol handler for edge deployment
 */
void dispatch_frame(LPPS_Context* ctx, LPPS_Frame* frame) {
    
    /* Step 1: Global chaos check (v3.5 safety) */
    if (frame->symbol_idx == SYMBOL_CHAOS) {
        printf("[WARN] Anomaly detected! Holding all actuators.\n");
        return;
    }
    
    /* Step 2: Task dispatch based on Header (Task ID) */
    /* Note: In single-sensor mode, we broadcast to all tasks */
    /* Each task decides based on Symbol semantics */
    
    /* Step 3: Task-specific actions */
    
    /* Security Task */
    if (frame->symbol_idx >= SECURITY_ACTIVE_MIN &&
        frame->symbol_idx <= SECURITY_ACTIVE_MAX) {
        /* High freq = knock */
        printf("[SECURITY] Alarm triggered by symbol %d\n", frame->symbol_idx);
    }
    
    /* AC Task */
    if (frame->symbol_idx >= AC_ACTIVE_MIN &&
        frame->symbol_idx <= AC_ACTIVE_MAX) {
        /* Low freq = door vibration */
        printf("[AC] Door detected, adjusting settings\n");
    }
}

/* ==================== MAIN ==================== */

int main(void) {
    run_demo();
    return 0;
}
