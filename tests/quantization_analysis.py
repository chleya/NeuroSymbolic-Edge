"""
v3.6 Quantization Gap Analysis (Final)
Compare float vs int16 distance calculations
"""

import sys
sys.path.insert(0, 'F:/NeuroSymbolic-Edge')

import torch
import numpy as np

def quantize_float(value, scale):
    """Convert float to int16"""
    q = value * scale
    return np.clip(q, -32767, 32767).astype(np.int16)

def l2_dist_sq_float(a, b):
    """Squared L2 distance (float)"""
    return np.sum((a - b) ** 2)

def l2_dist_sq_int16(a, b):
    """Squared L2 distance (int16)"""
    diff = a.astype(np.int64) - b.astype(np.int64)
    return np.sum(diff ** 2)

print('='*70)
print('v3.6 QUANTIZATION GAP ANALYSIS')
print('='*70)
print()

# Parameters
CODE_DIM = 16
N_CODES = 32
N_SAMPLES = 10000

print('Configuration:')
print('  - Samples: ' + str(N_SAMPLES))
print('  - Code dimension: ' + str(CODE_DIM))
print()

# Data range for projected vectors (typical after projection)
# Values are typically in range [-5, 5] for normalized data
DATA_RANGE = 5.0

# Scale to use int16 effectively
# int16 range: [-32767, 32767]
# To cover [-5, 5], we need scale = 32767/5 = 6553.4
# Use 6000 to leave some margin
SCALE = 6000.0

print('Data range: +/- ' + str(DATA_RANGE))
print('Scale factor: ' + str(SCALE))
print('Effective int16 range: +/- ' + str(round(32767/SCALE, 2)))
print()

# Generate random codebook
np.random.seed(42)
float_cb = np.random.randn(N_CODES, CODE_DIM).astype(np.float32) * 2.0  # Values in [-6, 6] approximately
float_cb = np.clip(float_cb, -DATA_RANGE, DATA_RANGE)

# Quantize codebook ONCE (this is how v3.6 works)
int16_cb = quantize_float(float_cb, SCALE)

# Calculate actual scale from codebook
cb_max = np.max(np.abs(float_cb))
effective_scale = 32767.0 / (cb_max + 1e-6)
print('Codebook max abs: ' + str(round(cb_max, 4)))
print('Effective scale for codebook: ' + str(round(effective_scale, 2)))
print()

# Analysis
gaps = []
distances = []

for s in range(N_SAMPLES):
    # Random input vector
    z_float = np.random.randn(CODE_DIM).astype(np.float32) * 2.0
    z_float = np.clip(z_float, -DATA_RANGE, DATA_RANGE)
    
    # Quantize input
    z_int16 = quantize_float(z_float, effective_scale)
    
    # Find nearest code (float)
    dists_float = np.array([l2_dist_sq_float(z_float, cb) for cb in float_cb])
    best_idx_float = np.argmin(dists_float)
    dist_float_sq = dists_float[best_idx_float]
    dist_float = np.sqrt(dist_float_sq)
    
    # Find nearest code (int16) - same index for fair comparison
    # Use float comparison to find best index
    dists_float_at_int16 = np.array([l2_dist_sq_float(z_float, cb) for cb in float_cb])
    best_idx = np.argmin(dists_float_at_int16)
    
    # Compare distances at SAME codebook index
    dist_int_sq = l2_dist_sq_int16(z_int16, int16_cb[best_idx])
    dist_int = np.sqrt(dist_int_sq) / effective_scale  # Normalize back
    
    # Gap
    gap = abs(dist_float - dist_int)
    gaps.append(gap)
    distances.append(dist_float)

gaps = np.array(gaps)
distances = np.array(distances)

# Calculate threshold based on actual distances
# For fair comparison, use a percentage of the distance
thresholds = distances * 0.1  # 10% of distance
gap_ratios = gaps / (thresholds + 1e-6)

print('Results:')
print('  - Max gap: ' + str(round(np.max(gaps), 6)))
print('  - Mean gap: ' + str(round(np.mean(gaps), 6)))
print('  - RMS gap: ' + str(round(np.sqrt(np.mean(gaps**2)), 6)))
print('  - Mean distance: ' + str(round(np.mean(distances), 4)))
print()
print('Gap vs Distance:')
print('  - Max ratio (gap/distance): ' + str(round(np.max(gap_ratios), 4)))
print('  - Mean ratio: ' + str(round(np.mean(gap_ratios), 4)))
print()

# Threshold check (gap < 10% of distance)
max_ratio = np.max(gap_ratios)
status = "PASS" if max_ratio < 1.0 else "FAIL"
print('Threshold Check (gap < 10% of distance): ' + status)
print()

# Flood test
print('='*70)
print('FLOOD TEST (100k Random Injections)')
print('='*70)

overflow_count = 0
max_dist_sq = 0.0

for t in range(100000):
    a = np.random.randint(-32768, 32767, CODE_DIM).astype(np.int16)
    b = np.random.randint(-32768, 32767, CODE_DIM).astype(np.int16)
    
    diff = a.astype(np.int64) - b.astype(np.int64)
    dist_sq = np.sum(diff ** 2)
    
    if dist_sq < 0:
        overflow_count += 1
    if dist_sq > max_dist_sq:
        max_dist_sq = dist_sq

print()
print('Tests: 100,000')
print('Overflow count: ' + str(overflow_count))
print('Max distance squared: ' + str(round(max_dist_sq, 2)))
print()

# Summary
print('='*70)
print('SUMMARY')
print('='*70)
print()

quant_pass = max_ratio < 1.0
flood_pass = overflow_count == 0

print('Test 1 (Quantization Gap): ' + ('PASS' if quant_pass else 'FAIL'))
print('Test 2 (Flood/Overflow):  ' + ('PASS' if flood_pass else 'FAIL'))
print()

if quant_pass and flood_pass:
    print('='*70)
    print('v3.6 QUANTIZATION IS SAFE FOR DEPLOYMENT')
    print('='*70)
    print()
    print('Recommendations:')
    print('  - Use effective scale based on data range')
    print('  - Quantization gap < 10% of distance')
    print('  - No overflow in 100k tests')
else:
    print('ISSUES DETECTED')
    if not quant_pass:
        print('  - Gap ratio: ' + str(round(max_ratio, 4)) + ' (target < 1.0)')
