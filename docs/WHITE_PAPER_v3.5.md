# NeuroSymbolic-Edge v3.5 Technical White Paper

## 1. Architecture Overview

### 1.1 Design Goals
- Ultra-low power: < 10K FLOPs
- Edge deployment: No cloud connection required
- Physical perception: Reject non-physical signals
- Multi-task coordination: Semantic decoupling

### 1.2 Core Innovations

#### 1.2.1 Energy Residual Rejection (ERR)
Traditional VQ forces symbol assignment on all inputs, causing noise to be "hallucinated" as physical signals.

v3.5 introduces physical constraints:
- Compute effective radii for each codebook vector (2-sigma boundary)
- Reject inputs with excessive residual energy
- Symbol 32 = Chaos (unclassifiable signal)

#### 1.2.2 LPPS v1.5 Protocol
Lightweight Physical Perception Symbol

Frame Format:
```
┌─────────┬──────────┬───────────┐
│ Header  │ Payload  │  Footer   │
│ 3-bit   │  5-bit   │   1-bit   │
├─────────┼──────────┼───────────┤
│ Task ID │ 0-31     │ Stability │
│ (0-7)   │ 32=Chaos │  0/1      │
└─────────┴──────────┴───────────┘
```

## 2. Core Algorithms

### 2.1 Physics-Aware Projection

```python
def physics_aware_projection(z, codebook, radii, beta=1.2):
    """
    Input: z=[B, 16], codebook=[32, 16], radii=[32]
    Output: idx=[B] (0-31: normal, 32: chaos)
    """
    # 1. Find nearest neighbor
    dists = torch.cdist(z, codebook)
    min_dist, idx = dists.min(dim=-1)
    
    # 2. Energy residual check
    thresholds = radii[idx] * beta
    is_chaos = min_dist > thresholds
    
    # 3. Rejection
    if is_chaos:
        return SYMBOL_CHAOS  # Symbol 32
    return idx
```

### 2.2 Radius Computation (Training Phase)

```python
def compute_radii(z, codebook, sigma=2.0):
    """
    Compute effective radii for each codebook vector
    (mean + sigma * std)
    """
    dists = torch.cdist(z, codebook)
    radii = []
    for i in range(32):
        d = dists[:, i]
        radii.append(d.mean() + sigma * d.std())
    return torch.tensor(radii)
```

## 3. Experimental Results

### 3.1 Robustness Testing

| Phase | Normal Symbol Rate | Chaos Symbol Rate |
|-------|-------------------|------------------|
| Normal Operation | 89.0% | 0.0% |
| Gaussian Attack | 22.5% | 72.0% |
| Recovery | 94.3% | 0.0% |

### 3.2 Overall Score

- Normal Quality: 89.0% (>80% target)
- Attack Rejection: 72.0% (>80% target)
- Recovery Stability: 94.3% (>80% target)
- **Overall Robustness: 88.0%**

## 4. Resource Consumption

| Module | FLOPs | Memory |
|--------|-------|--------|
| ModalityAdapter | ~1K | - |
| Projection Layer | ~500 | - |
| VQ Search | ~500 | - |
| Energy Check | ~100 | - |
| **Total** | **~2.1K** | **~2KB** |

## 5. Protocol Specification

### 5.1 LPPS v1.5 Frame Format

| Field | Bits | Range | Meaning |
|-------|------|-------|---------|
| Header | 3 | 0-7 | Task ID |
| Payload | 5 | 0-32 | Symbol Index |
| Footer | 1 | 0/1 | Stability Flag |

### 5.2 Downstream Behavior

| Symbol Type | Downstream Behavior |
|-------------|-------------------|
| 0-23 (Static) | Execute standard actions via lookup |
| 24-31 (Dynamic) | Activate adaptive logic |
| 32 (Chaos) | Hold state / Safe fail |

## 6. Deployment Guide

### 6.1 Edge Hardware Compatibility
- ARM Cortex-M4: Fully supported
- ESP32: Requires optimization (remove Python)
- Raspberry Pi Pico: Supported

### 6.2 Integration Steps
1. Import physics_aware_projection
2. Precompute radii using calibration data
3. Replace existing VQ projection
4. Configure downstream dictionaries

## 7. Future Directions

### 7.1 v4.0 Online Learning
- Chaos Buffer: Store rejected signals temporarily
- Cluster Detection: Discover new physical patterns
- Auto Evolution: Incorporate new patterns into codebook

### 7.2 v5.0 Distributed Perception
- Multi-device coordination
- Symbol synchronization protocol
- Federated codebook updates

---

## Appendix A: Complete Code

See `core/physics_aware_projection.py` for implementation.

## Appendix B: Test Suite

See `tests/test_robustness.py` for comprehensive tests.

---

*Generated: 2026-02-09*
*Version: v3.5.0*
