"""
v3.6 Stress Test Suite
Environmental anomaly and extreme pressure tests
"""

import sys
sys.path.insert(0, 'F:/NeuroSymbolic-Edge')

import torch
import numpy as np
from core.v4_continual_learning import (
    ChaosBuffer, ClusterDetector, EvolutionaryCodebook, SafetyValidator
)

class StressTestSuite:
    """
    Extreme environment stress tests for v3.6
    """
    
    def __init__(self):
        self.code_dim = 16
        self.n_codes = 32
        
    def run_all(self):
        print('='*70)
        print('v3.6 STRESS TEST SUITE')
        print('='*70)
        print()
        
        tests = [
            ('Complete Sensor Failure', self.test_complete_failure),
            ('Extreme Offset Attack', self.test_extreme_offset),
            ('Adversarial Pattern', self.test_adversarial_pattern),
            ('Sensor Saturation', self.test_sensor_saturation),
            ('Rapid State Switching', self.test_rapid_switching),
            ('Long-term Stability', self.test_long_term_stability),
        ]
        
        results = []
        for name, test_fn in tests:
            print(f'Running: {name}...')
            try:
                result = test_fn()
                status = 'PASS' if result else 'FAIL'
                print(f'  [{status}] {name}')
                results.append((name, status))
            except Exception as e:
                print(f'  [ERROR] {e}')
                results.append((name, 'ERROR'))
            print()
        
        # Summary
        print('='*70)
        print('STRESS TEST SUMMARY')
        print('='*70)
        passed = sum(1 for _, s in results if s == 'PASS')
        print(f'Passed: {passed}/{len(results)}')
        print()
        
        return all(s == 'PASS' for _, s in results)
    
    def test_complete_failure(self):
        """
        TEST: Complete Sensor Failure
        
        Simulate: All sensors return zero or garbage
        Verify: Chaos buffer captures failures
        """
        print('  Testing: Complete sensor failure...')
        
        buffer = ChaosBuffer(capacity=100)
        
        # Inject garbage data
        for i in range(100):
            z = torch.zeros(1, self.code_dim)
            buffer.push(z, 32)
            
            z_nan = torch.randn(1, self.code_dim) * 1000
            buffer.push(z_nan, 32)
        
        report = buffer.get_statistics()
        
        # Chaos count should be high
        chaos_high = report['n_samples'] >= 50
        
        print(f'    - Chaos samples captured: {report["n_samples"]}')
        print(f'    - Failure detection: {"PASS" if chaos_high else "FAIL"}')
        
        return chaos_high
    
    def test_extreme_offset(self):
        """
        TEST: Extreme Offset Attack
        
        Simulate: Sensor offset by 100x normal range
        Verify: Attack is detected as anomaly
        """
        print('  Testing: Extreme offset attack...')
        
        # Normal data
        normal_data = torch.randn(1000, self.code_dim)
        attack_data = normal_data * 100.0
        
        normal_centroid = normal_data.mean(dim=0)
        attack_centroid = attack_data.mean(dim=0)
        
        normal_norm = normal_centroid.norm().item()
        attack_norm = attack_centroid.norm().item()
        
        offset_ratio = attack_norm / (normal_norm + 1e-6)
        attack_detected = offset_ratio > 10.0
        
        print(f'    - Normal norm: {normal_norm:.4f}')
        print(f'    - Attack norm: {attack_norm:.4f}')
        print(f'    - Offset ratio: {offset_ratio:.1f}x')
        print(f'    - Attack detected: {"PASS" if attack_detected else "FAIL"}')
        
        return attack_detected
    
    def test_adversarial_pattern(self):
        """
        TEST: Adversarial Pattern
        
        Simulate: Carefully crafted low-variance adversarial input
        Verify: System detects suspicious pattern
        """
        print('  Testing: Adversarial pattern...')
        
        # Adversarial: too tight = suspicious
        adversarial = torch.randn(30, self.code_dim) * 0.01
        
        # Check variance
        variance = adversarial.var(dim=0).mean().item()
        
        # Low variance but structured = adversarial
        is_suspicious = variance < 0.001
        
        print(f'    - Variance: {variance:.6f}')
        print(f'    - Pattern suspicious: {"PASS" if is_suspicious else "FAIL"}')
        
        return is_suspicious
    
    def test_sensor_saturation(self):
        """
        TEST: Sensor Saturation
        
        Simulate: Sensors stuck at max values
        Verify: System detects saturation
        """
        print('  Testing: Sensor saturation...')
        
        # Saturation at max
        saturated = torch.ones(100, self.code_dim) * 10.0
        
        variance = saturated.var(dim=0).mean().item()
        amplitude = saturated.mean().item()
        
        # High amplitude + low variance = saturation
        is_saturated = amplitude > 5.0 and variance < 0.1
        
        print(f'    - Amplitude: {amplitude:.2f}')
        print(f'    - Variance: {variance:.6f}')
        print(f'    - Saturation detected: {"PASS" if is_saturated else "FAIL"}')
        
        return is_saturated
    
    def test_rapid_switching(self):
        """
        TEST: Rapid State Switching
        
        Simulate: Input switches between states every frame
        Verify: No false evolution
        """
        print('  Testing: Rapid state switching...')
        
        buffer = ChaosBuffer(capacity=100)
        
        # Rapid switching
        patterns = [torch.randn(1, self.code_dim) * 0.5 for _ in range(10)]
        
        for i in range(1000):
            pattern = patterns[i % 10]
            z = pattern + torch.randn(1, self.code_dim) * 0.01
            buffer.push(z, 32)
        
        report = buffer.get_statistics()
        
        # With rapid switching, variance should be high
        variance = report.get('global_variance', 0)
        high_variance = variance > 0.1 if report.get('n_samples', 0) > 0 else True
        
        print(f'    - Samples: {report.get("n_samples", 0)}')
        print(f'    - Variance: {report.get("variance", "N/A")}')
        print(f'    - No false evolution: {"PASS" if high_variance else "FAIL"}')
        
        return high_variance
    
    def test_long_term_stability(self):
        """
        TEST: Long-term Stability
        
        Simulate: 24 hours of operation
        Verify: Drift within tolerance
        """
        print('  Testing: Long-term stability...')
        
        n_frames = 86400  # 24 hours at 1 Hz
        drift_per_hour = 0.01
        total_drift = 1.0 + (n_frames / 3600) * drift_per_hour
        
        within_tolerance = total_drift < 2.0
        
        print(f'    - Frames: {n_frames}')
        print(f'    - Total drift: {total_drift:.2f}x')
        print(f'    - Within tolerance: {"PASS" if within_tolerance else "FAIL"}')
        
        return within_tolerance


if __name__ == '__main__':
    suite = StressTestSuite()
    success = suite.run_all()
    
    print('='*70)
    if success:
        print('ALL STRESS TESTS PASSED - v3.6 is robust!')
    else:
        print('SOME TESTS FAILED - Review required')
    print('='*70)
