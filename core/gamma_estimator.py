"""
Gamma Estimator - 自动 gamma 估计
NeuroSymbolic-Edge - Median Heuristic for Gaussian Kernel Bandwidth

使用中位启发式自动估计高斯核带宽 gamma：
    gamma = 1 / (median_distance^2)

参考：ProtoNN (ICML 2017) 的 gamma 初始化策略
"""

import numpy as np
from typing import Optional
from scipy.spatial.distance import cdist


class GammaEstimator:
    """
    Gamma 自动估计器
    
    使用中位启发式：
    1. 对特征进行 K-means 聚类得到原型
    2. 计算所有特征到原型的距离
    3. gamma = 1 / (median_distance^2)
    """
    
    def __init__(self, min_gamma: float = 0.01, max_gamma: float = 100.0):
        """
        初始化
        
        Args:
            min_gamma: 最小 gamma 值
            max_gamma: 最大 gamma 值
        """
        self.min_gamma = min_gamma
        self.max_gamma = max_gamma
        self.feature_history = []
    
    def estimate(self, 
                 features: np.ndarray, 
                 n_prototypes: int = 10,
                 sample_size: int = 1000) -> float:
        """
        估计 gamma 值
        
        Args:
            features: 特征矩阵 [N, dim]
            n_prototypes: 原型数量
            sample_size: 采样大小（用于加速）
            
        Returns:
            gamma: 估计的高斯核带宽
        """
        if len(features) < n_prototypes:
            return 1.0
        
        # 采样（如果数据量太大）
        if len(features) > sample_size:
            indices = np.random.choice(len(features), sample_size, replace=False)
            sampled_features = features[indices]
        else:
            sampled_features = features
        
        # K-means 聚类找原型
        from sklearn.cluster import KMeans
        
        kmeans = KMeans(n_clusters=n_prototypes, random_state=42, n_init=10)
        kmeans.fit(sampled_features)
        prototypes = kmeans.cluster_centers_
        
        # 计算距离
        distances = cdist(sampled_features, prototypes, metric='euclidean')
        
        # 中位距离（排除零距离）
        non_zero_distances = distances[distances > 0]
        if len(non_zero_distances) == 0:
            return 1.0
        
        median_dist = np.median(non_zero_distances)
        
        # Gamma = 1 / (median_distance^2)
        if median_dist > 0:
            gamma = 1.0 / (median_dist ** 2)
        else:
            gamma = 1.0
        
        # 裁剪到合理范围
        gamma = np.clip(gamma, self.min_gamma, self.max_gamma)
        
        return gamma
    
    def estimate_from_distances(self, distances: np.ndarray) -> float:
        """
        从预计算的距离矩阵估计 gamma
        
        Args:
            distances: 距离矩阵 [N, M] 或一维距离数组
            
        Returns:
            gamma: 估计的 gamma
        """
        if distances.ndim == 2:
            distances = distances.ravel()
        
        non_zero = distances[distances > 0]
        if len(non_zero) == 0:
            return 1.0
        
        median_dist = np.median(non_zero)
        
        if median_dist > 0:
            gamma = 1.0 / (median_dist ** 2)
        else:
            gamma = 1.0
        
        return np.clip(gamma, self.min_gamma, self.max_gamma)
    
    def update_and_estimate(self, 
                            new_features: np.ndarray,
                            n_prototypes: int = 10) -> float:
        """
        添加新特征后更新并估计
        
        Args:
            new_features: 新特征 [N, dim]
            n_prototypes: 原型数量
            
        Returns:
            gamma: 新的 gamma 估计
        """
        self.feature_history.append(new_features)
        
        if len(self.feature_history) < 2:
            return 1.0
        
        # 合并所有历史特征
        all_features = np.vstack(self.feature_history)
        
        return self.estimate(all_features, n_prototypes)


class AdaptiveGamma:
    """
    自适应 gamma 调整器
    
    根据训练过程中的性能动态调整 gamma
    """
    
    def __init__(self, 
                 initial_gamma: float = 1.0,
                 adjustment_rate: float = 0.05,
                 window_size: int = 100):
        """
        初始化
        
        Args:
            initial_gamma: 初始 gamma
            adjustment_rate: 调整速率
            window_size: 滑动窗口大小
        """
        self.gamma = initial_gamma
        self.adjustment_rate = adjustment_rate
        self.window_size = window_size
        
        self.accuracy_history = []
    
    def update(self, accuracy: float) -> float:
        """
        根据准确率更新 gamma
        
        Args:
            accuracy: 当前准确率
            
        Returns:
            新的 gamma 值
        """
        self.accuracy_history.append(accuracy)
        
        if len(self.accuracy_history) < self.window_size:
            return self.gamma
        
        # 滑动窗口
        window = self.accuracy_history[-self.window_size:]
        
        # 计算趋势
        recent_trend = np.polyfit(range(len(window)), window, 1)[0]
        
        # 如果准确率在下降，稍微增大 gamma（增加探索）
        # 如果准确率在上升且稳定，稍微减小 gamma（增加利用）
        if recent_trend < -0.001:  # 准确率下降
            self.gamma *= (1 + self.adjustment_rate)
        elif recent_trend > 0.001 and np.std(window) < 0.02:  # 稳定上升
            self.gamma *= (1 - self.adjustment_rate)
        
        # 限制范围
        self.gamma = np.clip(self.gamma, 0.01, 100.0)
        
        return self.gamma
    
    def get_gamma(self) -> float:
        """获取当前 gamma"""
        return self.gamma


if __name__ == "__main__":
    print("=== Gamma Estimator Test ===")
    print()
    
    # 生成测试数据
    np.random.seed(42)
    n_samples = 1000
    dim = 8
    n_prototypes = 5
    
    # 模拟多簇特征
    features = np.vstack([
        np.random.randn(200, dim) + [2, 0, 0, 0, 0, 0, 0, 0],
        np.random.randn(200, dim) + [-2, 0, 0, 0, 0, 0, 0, 0],
        np.random.randn(200, dim) + [0, 2, 0, 0, 0, 0, 0, 0],
        np.random.randn(200, dim) + [0, -2, 0, 0, 0, 0, 0, 0],
        np.random.randn(200, dim) + [0, 0, 2, 0, 0, 0, 0, 0],
    ])
    
    # 测试中位启发式估计
    estimator = GammaEstimator()
    gamma = estimator.estimate(features, n_prototypes)
    
    print(f"Estimated gamma (median heuristic): {gamma:.4f}")
    print()
    
    # 测试自适应调整
    adaptive = AdaptiveGamma(initial_gamma=gamma)
    
    # 模拟训练过程
    print("Simulating training with adaptive gamma:")
    for epoch in range(10):
        # 模拟准确率（先上升后稳定）
        base_acc = 0.5 + 0.3 * (1 - np.exp(-epoch / 3))
        noise = np.random.normal(0, 0.02)
        acc = min(0.95, base_acc + noise)
        
        new_gamma = adaptive.update(acc)
        
        if (epoch + 1) % 2 == 0:
            print(f"  Epoch {epoch+1}: accuracy={acc:.1%}, gamma={new_gamma:.4f}")
    
    print()
    print("=== Test Complete ===")
