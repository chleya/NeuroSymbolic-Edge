"""
Model Size and FLOPs Estimator
NeuroSymbolic-Edge - Resource Consumption Estimation

估算符号系统的计算量和内存占用
用于计算 Symbolic Load 和硬件约束
"""

import numpy as np
from typing import Dict, Tuple
from dataclasses import dataclass


@dataclass
class ModelSize:
    """模型大小估计"""
    flops: int          # 每决策 FLOPs
    memory_bytes: int   # 内存占用（字节）
    parameters: int     # 参数数量
    n_symbols: int      # 符号数量
    
    def to_dict(self) -> Dict:
        return {
            'flops': self.flops,
            'memory_kb': self.memory_bytes / 1024,
            'memory_mb': self.memory_bytes / 1024 / 1024,
            'parameters': self.parameters,
            'n_symbols': self.n_symbols
        }


class ModelSizeEstimator:
    """
    模型大小估算器
    
    估算符号系统的：
    - FLOPs（每次决策的计算量）
    - 内存占用
    - 参数数量
    """
    
    def __init__(self, 
                 feature_dim: int = 8,
                 n_actions: int = 3,
                 sparsity: float = 1.0):
        """
        初始化
        
        Args:
            feature_dim: 特征维度
            n_actions: 动作数量
            sparsity: 稀疏度 (0~1)，1=完全密集
        """
        self.feature_dim = feature_dim
        self.n_actions = n_actions
        self.sparsity = sparsity
    
    def estimate_symbol_matching(self, n_symbols: int) -> ModelSize:
        """
        估算符号匹配的计算量
        
        计算流程：
        1. 特征投影（可选）：feature_dim × feature_dim
        2. L2距离计算：n_symbols × feature_dim × 2 (减法+平方)
        3. 高斯核：n_symbols × 2 (exp + mul)
        4. 归一化：n_symbols (除法)
        """
        # 特征投影
        projection_flops = self.feature_dim * self.feature_dim
        
        # L2距离
        l2_flops = n_symbols * self.feature_dim * 2
        
        # 高斯核
        gaussian_flops = n_symbols * 2
        
        # 归一化
        normalize_flops = n_symbols
        
        total_flops = projection_flops + l2_flops + gaussian_flops + normalize_flops
        
        # 内存：存储原型
        memory = n_symbols * self.feature_dim * 4  # float32 = 4 bytes
        
        return ModelSize(
            flops=int(total_flops * self.sparsity),
            memory_bytes=int(memory * self.sparsity),
            parameters=n_symbols * self.feature_dim,
            n_symbols=n_symbols
        )
    
    def estimate_q_table(self, n_states: int = 10) -> ModelSize:
        """
        估算 Q表的计算量和内存
        
        Q表：n_states × n_actions
        """
        # Q表查找：O(1)
        lookup_flops = 1
        
        # 更新（训练时）：n_states × n_actions
        update_flops = n_states * self.n_actions
        
        total_flops = lookup_flops + update_flops
        
        # Q表内存
        memory = n_states * self.n_actions * 4
        
        return ModelSize(
            flops=total_flops,
            memory_bytes=memory,
            parameters=n_states * self.n_actions,
            n_symbols=n_states
        )
    
    def estimate_full_system(self, 
                             n_symbols: int, 
                             n_states: int = 10) -> ModelSize:
        """
        估算完整系统的计算量
        
        Returns:
            包含所有组件的汇总
        """
        symbol_size = self.estimate_symbol_matching(n_symbols)
        q_size = self.estimate_q_table(n_states)
        
        total_flops = symbol_size.flops + q_size.flops
        total_memory = symbol_size.memory_bytes + q_size.memory_bytes
        total_params = symbol_size.parameters + q_size.parameters
        
        return ModelSize(
            flops=total_flops,
            memory_bytes=total_memory,
            parameters=total_params,
            n_symbols=n_symbols
        )
    
    def estimate_with_quantization(self, 
                                    n_symbols: int,
                                    n_states: int = 10,
                                    bits: int = 8) -> ModelSize:
        """
        量化后的估算
        
        Args:
            bits: 量化位数（8=INT8, 16=FP16, 32=FP32）
        """
        size = self.estimate_full_system(n_symbols, n_states)
        
        # 量化压缩比例
        compression = 32 / bits
        
        return ModelSize(
            flops=int(size.flops),  # FLOPs 不变
            memory_bytes=int(size.memory_bytes / compression),
            parameters=size.parameters,
            n_symbols=n_symbols
        )


def calculate_symbolic_load(n_symbols: int, 
                             flops: int, 
                             flop_budget: float = 1e6) -> float:
    """
    计算 Symbolic Load
    
    Symbolic Load = 有效符号数 / 算力预算(FLOPs) × 10^6
    
    Args:
        n_symbols: 有效符号数
        flops: 实际 FLOPs 消耗
        flop_budget: 算力预算（默认 1M FLOPs）
        
    Returns:
        Symbolic Load 值
    """
    if flops <= 0:
        return 0.0
    
    return (n_symbols / flops) * 1e6


def estimate_complexity_for_config(config: dict) -> Dict:
    """
    根据配置估算复杂度
    
    Args:
        config: 配置字典
            - feature_dim: 特征维度
            - n_symbols: 符号数量
            - n_actions: 动作数量
            - n_states: 状态数量
            - quantization: 量化位数
            - sparsity: 稀疏度
    """
    estimator = ModelSizeEstimator(
        feature_dim=config.get('feature_dim', 8),
        n_actions=config.get('n_actions', 3),
        sparsity=config.get('sparsity', 1.0)
    )
    
    n_symbols = config.get('n_symbols', 6)
    n_states = config.get('n_states', 10)
    bits = config.get('quantization', 32)
    
    if bits < 32:
        size = estimator.estimate_with_quantization(n_symbols, n_states, bits)
    else:
        size = estimator.estimate_full_system(n_symbols, n_states)
    
    symbolic_load = calculate_symbolic_load(n_symbols, size.flops)
    
    return {
        'model_size': size.to_dict(),
        'symbolic_load': symbolic_load,
        'config': config
    }


if __name__ == "__main__":
    print("=== Model Size Estimator Test ===")
    print()
    
    estimator = ModelSizeEstimator(
        feature_dim=8,
        n_actions=3,
        sparsity=1.0
    )
    
    # 估算不同配置
    configs = [
        {'n_symbols': 5, 'feature_dim': 8},
        {'n_symbols': 10, 'feature_dim': 16},
        {'n_symbols': 20, 'feature_dim': 32},
    ]
    
    print("Complexity by config:")
    print("-" * 70)
    
    for cfg in configs:
        result = estimate_complexity_for_config(cfg)
        size = result['model_size']
        sl = result['symbolic_load']
        
        print(f"n_symbols={cfg['n_symbols']}, dim={cfg['feature_dim']}:")
        print(f"  FLOPs: {size['flops']:,}")
        print(f"  Memory: {size['memory_kb']:.2f} KB")
        print(f"  Symbolic Load: {sl:.1f}")
        print()
    
    # 量化对比
    print("Quantization comparison (10 symbols, dim=16):")
    print("-" * 70)
    
    for bits in [32, 16, 8]:
        result = estimate_complexity_for_config({
            'n_symbols': 10, 'feature_dim': 16, 'quantization': bits
        })
        size = result['model_size']
        print(f"{bits}-bit: Memory={size['memory_kb']:.2f} KB")
    
    print()
    print("=== Test Complete ===")
