"""
Quick Test of Enhanced Modules
Test Gaussian Kernel Symbol Matching, Gamma Estimation, and FLOPs Estimation
"""

import numpy as np
import sys
sys.path.insert(0, 'F:/NeuroSymbolic-Edge')

print("=" * 60)
print("Testing Enhanced NeuroSymbolic-Edge Modules")
print("=" * 60)
print()

# Test 1: Gaussian Symbol Matcher
print("1. Testing Gaussian Symbol Matcher...")
from core.symbol_matcher import GaussianSymbolMatcher, SimpleSymbolMatcher

np.random.seed(42)
features = np.random.randn(500, 8)

# Fit Gaussian matcher
g_matcher = GaussianSymbolMatcher(feature_dim=8)
g_matcher.fit(features, n_symbols=6)

print(f"   Gaussian Matcher: {g_matcher}")
print(f"   Gamma: {g_matcher.gamma:.4f}")

# Test matching
test = np.array([1.0, 0.5, 0, 0, 0, 0, 0, 0])
g_sim, g_idx = g_matcher.match(test)

s_matcher = SimpleSymbolMatcher(feature_dim=8)
s_matcher.fit(features, n_symbols=6)
s_sim, s_idx = s_matcher.match(test)

print(f"   Gaussian: best={g_idx[0]}, max_sim={g_sim[0].max():.3f}")
print(f"   Simple:   best={s_idx[0]}, max_sim={s_sim[0].max():.3f}")
print("   OK")
print()

# Test 2: Gamma Estimation
print("2. Testing Gamma Estimation...")
from core.gamma_estimator import GammaEstimator, AdaptiveGamma

estimator = GammaEstimator()
gamma = estimator.estimate(features, n_prototypes=6)
print(f"   Median heuristic gamma: {gamma:.4f}")

adaptive = AdaptiveGamma(initial_gamma=gamma)
for i in range(5):
    acc = 0.6 + 0.3 * (1 - np.exp(-i/3)) + np.random.normal(0, 0.01)
    new_gamma = adaptive.update(acc)
print(f"   Adaptive gamma: {new_gamma:.4f}")
print("   OK")
print()

# Test 3: Model Size Estimation
print("3. Testing Model Size Estimation...")
from evaluation.model_size import ModelSizeEstimator, calculate_symbolic_load

estimator = ModelSizeEstimator(feature_dim=8, n_actions=3)
size = estimator.estimate_full_system(n_symbols=6, n_states=10)
sl = calculate_symbolic_load(6, size.flops)

print(f"   FLOPs: {size.flops:,}")
print(f"   Memory: {size.memory_bytes} bytes")
print(f"   Parameters: {size.parameters}")
print(f"   Symbolic Load: {sl:.1f}")
print("   OK")
print()

# Test 4: Compare configurations
print("4. Configuration Comparison...")
from evaluation.model_size import estimate_complexity_for_config

configs = [
    {'n_symbols': 5, 'feature_dim': 8},
    {'n_symbols': 10, 'feature_dim': 16},
    {'n_symbols': 6, 'feature_dim': 8, 'quantization': 8},
]

for cfg in configs:
    result = estimate_complexity_for_config(cfg)
    print(f"   Config {cfg.get('n_symbols', '?')} symbols, dim={cfg.get('feature_dim', '?')}: "
          f"SL={result['symbolic_load']:.1f}, FLOPs={result['model_size']['flops']:,}")
print("   OK")
print()

print("=" * 60)
print("All Enhanced Modules Test PASSED!")
print("=" * 60)
print()
print("Next steps:")
print("  1. Run: python experiments/minimal_demo/run_full_loop.py --episodes 5000")
print("  2. Compare with previous results")
print("  3. Update README with new performance metrics")
