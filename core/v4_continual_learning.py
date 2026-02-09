"""
v4.0 Online Continual Learning - From Chaos to Knowledge

Core Components:
1. ChaosBuffer: Stores rejected signals for potential learning
2. ClusterDetector: Identifies stable patterns in chaos
3. EvolutionaryCodebook: Adapts codebook based on new patterns
4. SafetyValidator: Prevents malicious pattern injection
"""

import torch
import numpy as np
from collections import deque
from typing import Optional, Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


# ==================== Chaos Buffer ====================

class ChaosBuffer:
    """
    Chaos Buffer
    
    Temporarily stores signals rejected by the physics-aware projection.
    These signals may represent novel physical states worth learning.
    
    Key Design:
    - Fixed capacity (FIFO eviction)
    - Sliding window statistics
    - Efficient clustering detection
    """
    
    def __init__(
        self,
        capacity: int = 200,
        window_size: int = 50,
        novelty_threshold: float = 0.5,
        min_samples: int = 20
    ):
        self.capacity = capacity
        self.window_size = window_size
        self.novelty_threshold = novelty_threshold
        self.min_samples = min_samples
        
        # Storage: deque of (z_vector, timestamp)
        self.buffer: deque = deque(maxlen=capacity)
        self.timestamps: deque = deque(maxlen=capacity)
        
        # Statistics
        self.total_rejected = 0
        self.cluster_history: List[Dict] = []
        
    def push(self, z: torch.Tensor, symbol_idx: int) -> Optional[Dict]:
        """
        Attempt to store a rejected signal
        
        Args:
            z: Input vector [1, code_dim]
            symbol_idx: Symbol assigned by physics-aware projection (should be 32)
            
        Returns:
            Cluster info if novel pattern detected, None otherwise
        """
        if symbol_idx != 32:
            # Only store chaotic signals
            return None
            
        self.total_rejected += 1
        
        # Store (detach, move to CPU, convert to numpy)
        z_np = z.detach().cpu().numpy().flatten()
        
        self.buffer.append(z_np)
        self.timestamps.append(self.total_rejected)
        
        # Attempt clustering
        return self._try_cluster()
    
    def _try_cluster(self) -> Optional[Dict]:
        """
        Check if buffer contains a stable cluster
        
        Returns cluster info if stable pattern found, None otherwise
        """
        if len(self.buffer) < self.min_samples:
            return None
        
        # Convert to numpy array
        Z = np.array(self.buffer)
        
        # Check for stability (low variance = good cluster)
        variance = np.var(Z, axis=0).mean()
        
        # Compute density (mean pairwise distance)
        if len(Z) > 1:
            distances = np.linalg.norm(Z[:, np.newaxis] - Z, axis=-1)
            # Upper triangle only (unique pairs)
            n = len(Z)
            upper_idx = np.triu_indices(n, k=1)
            mean_dist = distances[upper_idx].mean() if len(upper_idx[0]) > 0 else 1.0
        else:
            mean_dist = 1.0
        
        # Novelty score (high density + low variance = good)
        novelty_score = 1.0 / (variance * mean_dist + 1e-6)
        
        if novelty_score > self.novelty_threshold and variance < 0.5:
            # Stable cluster detected!
            center = Z.mean(axis=0)
            
            cluster_info = {
                'center': center,
                'variance': variance,
                'density': mean_dist,
                'novelty_score': novelty_score,
                'n_samples': len(self.buffer),
                'timestamp': self.total_rejected
            }
            
            self.cluster_history.append(cluster_info)
            logger.info(f"[NOVELTY] Cluster detected! Score={novelty_score:.4f}, Samples={len(self.buffer)}")
            
            return cluster_info
        
        return None
    
    def get_statistics(self) -> Dict:
        """Get buffer statistics"""
        if len(self.buffer) == 0:
            return {
                'n_samples': 0,
                'total_rejected': self.total_rejected,
                'clusters_found': len(self.cluster_history)
            }
        
        Z = np.array(self.buffer)
        
        return {
            'n_samples': len(self.buffer),
            'total_rejected': self.total_rejected,
            'clusters_found': len(self.cluster_history),
            'global_variance': float(np.var(Z).mean()),
            'latest_cluster': self.cluster_history[-1] if self.cluster_history else None
        }
    
    def clear(self):
        """Clear buffer (use with caution)"""
        self.buffer.clear()
        self.timestamps.clear()


# ==================== Cluster Detector ====================

class ClusterDetector:
    """
    Enhanced Cluster Detection
    
    Uses multiple algorithms for robust novel pattern detection:
    1. Variance check (low variance = stable)
    2. Density check (high density = cohesive)
    3. Temporal check (persistent over time)
    4. Isolation check (not noise)
    """
    
    def __init__(
        self,
        variance_threshold: float = 0.5,
        density_threshold: float = 0.3,
        temporal_window: int = 100,
        isolation_factor: float = 2.0
    ):
        self.variance_threshold = variance_threshold
        self.density_threshold = density_threshold
        self.temporal_window = temporal_window
        self.isolation_factor = isolation_factor
        
    def detect(
        self,
        Z: np.ndarray,
        timestamps: Optional[np.ndarray] = None
    ) -> Optional[Dict]:
        """
        Detect stable clusters in buffer
        
        Args:
            Z: Array of vectors [n_samples, code_dim]
            timestamps: Optional array of timestamps
            
        Returns cluster info or None
        """
        if len(Z) < 10:
            return None
        
        # 1. Variance check
        variance = np.var(Z, axis=0).mean()
        if variance > self.variance_threshold:
            logger.debug(f"Variance check failed: {variance:.4f} > {self.variance_threshold}")
            return None
        
        # 2. Density check
        distances = np.linalg.norm(Z[:, np.newaxis] - Z, axis=-1)
        n = len(Z)
        upper_idx = np.triu_indices(n, k=1)
        mean_dist = distances[upper_idx].mean()
        
        # Compare to expected distance if uniformly distributed
        # For uniform in unit cube, expected distance ~ code_dim / 3
        expected_dist = Z.shape[1] / 3.0
        density_ratio = expected_dist / (mean_dist + 1e-6)
        
        if density_ratio < self.density_threshold:
            logger.debug(f"Density check failed: {density_ratio:.4f} < {self.density_threshold}")
            return None
        
        # 3. Temporal check (cluster persists over time)
        if timestamps is not None and len(timestamps) > 1:
            temporal_span = timestamps[-1] - timestamps[0]
            if temporal_span < self.temporal_window:
                logger.debug(f"Temporal check failed: span={temporal_span} < {self.temporal_window}")
                return None
        
        # 4. Isolation check (not just a single outlier)
        # Check if cluster is well-separated from origin
        center = Z.mean(axis=0)
        center_norm = np.linalg.norm(center)
        if center_norm < self.isolation_factor * np.sqrt(Z.shape[1]):
            logger.debug(f"Isolation check failed: center_norm={center_norm:.4f}")
            return None
        
        # All checks passed - stable cluster found!
        return {
            'center': center,
            'variance': variance,
            'density_ratio': density_ratio,
            'novelty_score': 1.0 / (variance * mean_dist + 1e-6),
            'n_samples': len(Z),
            'temporal_span': int(timestamps[-1] - timestamps[0]) if timestamps is not None else 0
        }


# ==================== Evolutionary Codebook ====================

class EvolutionaryCodebook:
    """
    Evolutionary Codebook
    
    Dynamically adapts codebook based on detected novel patterns.
    
    Key Features:
    - Tracks usage frequency of each codebook vector
    - Replaces least-used vectors with new patterns
    - Preserves static codes (common sense)
    - Smooth transitions (EMA smoothing)
    """
    
    def __init__(
        self,
        n_static: int = 24,
        n_dynamic: int = 8,
        code_dim: int = 16,
        decay_rate: float = 0.95,
        min_usage_threshold: float = 0.01
    ):
        self.n_static = n_static
        self.n_dynamic = n_dynamic
        self.n_codes = n_static + n_dynamic
        self.code_dim = code_dim
        self.decay_rate = decay_rate
        self.min_usage_threshold = min_usage_threshold
        
        # Initialize codebooks
        self._init_codebooks()
        
        # Usage tracking with EMA
        self.register_buffer('usage_ema', torch.zeros(self.n_codes))
        self.register_buffer('step_counter', torch.tensor(0))
        
        # Evolution history
        self.evolution_history: List[Dict] = []
        
    def _init_codebooks(self):
        """Initialize static and dynamic codebooks"""
        # Static codes (physical priors)
        self.static_codes = self._create_static_codes()
        
        # Dynamic codes (learnable)
        self.dynamic_codes = torch.randn(self.n_dynamic, self.code_dim) * 0.1
        
        # Combined view
        self.codebook = torch.cat([self.static_codes, self.dynamic_codes], dim=0)
        
    def _create_static_codes(self) -> torch.Tensor:
        """Create static codes based on physical priors"""
        codes = []
        
        # Temperature features (6)
        for t in range(6):
            v = torch.zeros(self.code_dim)
            v[t] = 1.0
            codes.append(v)
        
        # Occupancy state (1)
        v = torch.zeros(self.code_dim)
        v[6] = 1.0
        codes.append(v)
        
        # Activity level (1)
        v = torch.zeros(self.code_dim)
        v[7] = 1.0
        codes.append(v)
        
        # Hour features (4)
        for h in range(4):
            v = torch.zeros(self.code_dim)
            v[8 + h] = 0.25 * h
            codes.append(v)
        
        # Trend features (3)
        for i, dim in enumerate([12, 13, 14]):
            v = torch.zeros(self.code_dim)
            v[dim] = 1.0
            codes.append(v)
        
        # Mixed features (9)
        for i in range(9):
            v = torch.zeros(self.code_dim)
            indices = torch.randint(0, self.code_dim, (3,))
            v[indices] = 1.0 / 3
            codes.append(v)
        
        return torch.stack(codes[:self.n_static])
    
    def update_usage(self, symbol_idx: int):
        """
        Update usage statistics for a symbol
        
        Uses exponential moving average for smooth tracking
        """
        # Increment step counter
        self.step_counter += 1
        
        # Decay all EMA values
        self.usage_ema = self.usage_ema * self.decay_rate
        
        # Increment current symbol
        if 0 <= symbol_idx < self.n_codes:
            self.usage_ema[symbol_idx] += 1.0
    
    def get_least_used_dynamic(self) -> int:
        """
        Get the least-used dynamic codebook index
        
        Returns index in [n_static, n_static + n_dynamic)
        """
        start = self.n_static
        end = self.n_static + self.n_dynamic
        
        dynamic_usage = self.usage_ema[start:end]
        _, idx = dynamic_usage.min(dim=0)
        
        return start + idx.item()
    
    def evolve(
        self,
        new_center: np.ndarray,
        replace_idx: Optional[int] = None,
        smoothing: float = 0.5
    ) -> bool:
        """
        Evolve codebook by incorporating new pattern
        
        Args:
            new_center: Center of detected cluster [code_dim]
            replace_idx: Index to replace (auto-select if None)
            smoothing: Blend factor for smooth transition
            
        Returns:
            True if evolution successful, False otherwise
        """
        # Auto-select least-used dynamic code if not specified
        if replace_idx is None:
            replace_idx = self.get_least_used_dynamic()
        
        # Validate: can only replace dynamic codes
        if replace_idx < self.n_static:
            logger.warning(f"Cannot replace static code {replace_idx}")
            return False
        
        # Convert to tensor
        if isinstance(new_center, np.ndarray):
            new_vector = torch.from_numpy(new_center).float()
        else:
            new_vector = new_center.clone()
        
        # Ensure correct dimension
        if new_vector.shape[0] != self.code_dim:
            logger.warning(f"Dimension mismatch: {new_vector.shape[0]} != {self.code_dim}")
            # Project to correct dimension
            if new_vector.shape[0] > self.code_dim:
                new_vector = new_vector[:self.code_dim]
            else:
                padded = torch.zeros(self.code_dim)
                padded[:new_vector.shape[0]] = new_vector
                new_vector = padded
        
        # Smooth transition
        dynamic_idx = replace_idx - self.n_static
        old_vector = self.dynamic_codes[dynamic_idx].clone()
        self.dynamic_codes[dynamic_idx] = (
            smoothing * new_vector + (1 - smoothing) * old_vector
        )
        
        # Update combined view
        self.codebook = torch.cat([self.static_codes, self.dynamic_codes], dim=0)
        
        # Reset usage for this code
        self.usage_ema[replace_idx] = 0.0
        
        # Record evolution
        evolution_record = {
            'timestamp': int(self.step_counter),
            'replaced_idx': replace_idx,
            'old_vector': old_vector.detach().cpu().numpy(),
            'new_vector': new_vector.detach().cpu().numpy(),
            'smoothing': smoothing
        }
        self.evolution_history.append(evolution_record)
        
        logger.info(f"[EVOLUTION] Dynamic code {dynamic_idx} evolved at step {self.step_counter}")
        
        return True
    
    def get_usage_report(self) -> Dict:
        """Get usage statistics report"""
        usage_np = self.usage_ema.detach().cpu().numpy()
        
        return {
            'static_usage': usage_np[:self.n_static].tolist(),
            'dynamic_usage': usage_np[self.n_static:].tolist(),
            'total_steps': int(self.step_counter),
            'least_used_dynamic': self.get_least_used_dynamic(),
            'evolution_count': len(self.evolution_history)
        }


# ==================== Safety Validator ====================

class SafetyValidator:
    """
    Safety Validator
    
    Prevents malicious pattern injection through:
    1. Rate limiting on evolutions
    2. Diversity checks
    3. Sanity bounds
    """
    
    def __init__(
        self,
        max_evolutions_per_hour: int = 10,
        min_cluster_variance: float = 0.01,
        max_cluster_variance: float = 0.5,
        bounds_margin: float = 2.0
    ):
        self.max_evolutions_per_hour = max_evolutions_per_hour
        self.min_cluster_variance = min_cluster_variance
        self.max_cluster_variance = max_cluster_variance
        self.bounds_margin = bounds_margin
        
        self.evolution_times: deque = deque(maxlen=100)
        self.previous_centers: List[np.ndarray] = []
        
    def validate(
        self,
        cluster_info: Dict,
        codebook: torch.Tensor
    ) -> Tuple[bool, str]:
        """
        Validate if evolution should be allowed
        
        Returns:
            (is_safe, reason)
        """
        # 1. Rate limit check
        now = cluster_info['timestamp']
        recent_evolutions = sum(1 for t in self.evolution_times if now - t < 3600)
        if recent_evolutions >= self.max_evolutions_per_hour:
            return False, f"Rate limit exceeded: {recent_evolutions}/hour"
        
        # 2. Variance bounds
        variance = cluster_info['variance']
        if variance < self.min_cluster_variance:
            return False, f"Variance too low (possible artifact): {variance:.4f}"
        if variance > self.max_cluster_variance:
            return False, f"Variance too high (not stable): {variance:.4f}"
        
        # 3. Diversity check (not too similar to existing codes)
        center = cluster_info['center']
        if len(self.previous_centers) > 0:
            centers_arr = np.array(self.previous_centers)
            distances = np.linalg.norm(centers_arr - center, axis=-1)
            min_dist = distances.min()
            if min_dist < self.bounds_margin:
                return False, f"Not diverse enough: min_dist={min_dist:.4f}"
        
        # 4. Bounds check (within codebook space)
        codebook_np = codebook.detach().cpu().numpy()
        min_vals = codebook_np.min(axis=0)
        max_vals = codebook_np.max(axis=0)
        
        margin = self.bounds_margin * (max_vals - min_vals)
        if np.any(center < min_vals - margin) or np.any(center > max_vals + margin):
            return False, "Cluster center out of bounds"
        
        # All checks passed
        return True, "Safe"
    
    def record_evolution(self, cluster_info: Dict):
        """Record an approved evolution"""
        self.evolution_times.append(cluster_info['timestamp'])
        self.previous_centers.append(cluster_info['center'])
        
        # Keep only last 50 centers
        if len(self.previous_centers) > 50:
            self.previous_centers.pop(0)

    def safety_validator_check(
        self,
        new_center: np.ndarray,
        new_variance: float,
        new_density: float,
        current_time: int
    ) -> int:
        """
        Simplified check for testing
        
        Returns: 0=approved, -1=rejected, 1=pending
        """
        # Rate limit check
        recent = sum(1 for t in self.evolution_times if current_time - t < 3600000)
        if recent >= self.max_evolutions_per_hour:
            return -1
        
        # Variance check
        if new_variance < self.min_cluster_variance:
            return -1
        if new_variance > self.max_cluster_variance:
            return -1
        
        # Diversity check
        if len(self.previous_centers) > 0:
            centers_arr = np.array(self.previous_centers)
            distances = np.linalg.norm(centers_arr - new_center, axis=-1)
            if distances.min() < self.bounds_margin:
                return -1
        
        return 0  # Approved


# ==================== v4.0 System Integrator ====================

class v4System:
    """
    v4.0 Online Continual Learning System
    
    Integrates all components for seamless operation:
    1. Physics-aware projection (from v3.5)
    2. Chaos buffering
    3. Cluster detection
    4. Safe evolution
    """
    
    def __init__(
        self,
        n_static: int = 24,
        n_dynamic: int = 8,
        code_dim: int = 16,
        beta: float = 1.2,
        chaos_capacity: int = 200
    ):
        # Core components
        self.chaos_buffer = ChaosBuffer(capacity=chaos_capacity)
        self.cluster_detector = ClusterDetector()
        self.evo_codebook = EvolutionaryCodebook(
            n_static=n_static,
            n_dynamic=n_dynamic,
            code_dim=code_dim
        )
        self.safety_validator = SafetyValidator()
        
        # Parameters
        self.beta = beta
        self.code_dim = code_dim
        
        # Initialize codebook
        self.codebook = self.evo_codebook.codebook.detach().clone()
        
        # Compute radii (placeholder - should be computed from training data)
        self.register_buffer('radii', torch.ones(n_static + n_dynamic) * 0.3)
        
    def forward(self, x: torch.Tensor) -> Tuple[int, torch.Tensor, bool]:
        """
        Forward pass with continuous learning
        
        Args:
            x: Input [1, input_dim]
            
        Returns:
            symbol_idx: Assigned symbol (0-31: normal, 32: chaos)
            z: Projected vector [1, code_dim]
            evolved: Whether an evolution occurred
        """
        # Project
        z = x @ self.proj
        
        # Physics-aware projection
        symbol_idx = self._physics_aware_project(z)
        
        # Update usage
        self.evo_codebook.update_usage(symbol_idx)
        
        # Check for learning opportunity
        evolved = False
        if symbol_idx == 32:
            cluster = self.chaos_buffer.push(z, symbol_idx)
            
            if cluster is not None:
                # Validate safety
                is_safe, reason = self.safety_validator.validate(cluster, self.codebook)
                
                if is_safe:
                    # Evolve
                    success = self.evo_codebook.evolve(cluster['center'])
                    if success:
                        # Update codebook
                        self.codebook = self.evo_codebook.codebook.detach().clone()
                        self.safety_validator.record_evolution(cluster)
                        evolved = True
                        logger.info(f"[v4] Evolution triggered! Cluster score: {cluster['novelty_score']:.4f}")
                else:
                    logger.debug(f"Evolution rejected: {reason}")
        
        return symbol_idx, z, evolved
    
    def _physics_aware_project(self, z: torch.Tensor) -> int:
        """Physics-aware projection (simplified)"""
        dists = torch.cdist(z, self.codebook)
        min_dist, idx = dists.min(dim=-1)
        thresholds = self.radii * self.beta
        
        if min_dist > thresholds[idx]:
            return 32  # Chaos
        return idx.item()


# ==================== Demo ====================

if __name__ == "__main__":
    print("="*70)
    print("v4.0 Online Continual Learning - Complete Demo")
    print("="*70)
    print()
    
    # This would require full implementation with proper initialization
    # For now, refer to the individual component tests above
    
    print("Core Components:")
    print("  1. ChaosBuffer - Stores rejected signals")
    print("  2. ClusterDetector - Identifies stable patterns")
    print("  3. EvolutionaryCodebook - Adapts codebook")
    print("  4. SafetyValidator - Prevents malicious injection")
    print()
    print("Workflow:")
    print("  Normal Input -> Physics Projection -> Symbol")
    print("  Attack Input -> Physics Projection -> Chaos Symbol -> Buffer")
    print("  Chaos Buffer -> Cluster Detection -> Stable Pattern?")
    print("  Yes -> Safety Validation -> Evolution -> Codebook Update")
    print()
    print("="*70)
