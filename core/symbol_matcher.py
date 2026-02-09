"""
Symbol Matcher with Gaussian Kernel Similarity
NeuroSymbolic-Edge - ProtoNN-style Symbol Matching

从欧氏距离 → 高斯核相似度
更平滑、可微、更鲁棒（尤其噪声环境）
"""

import numpy as np
from typing import Tuple, Optional


class GaussianSymbolMatcher:
    """
    高斯核符号匹配器
    
    使用高斯核计算特征与原型的相似度：
        sim(x, p) = exp(-gamma * ||x - p||^2)
    
    相比简单欧氏距离：
    - 平滑的相似度曲线
    - 可微（适合梯度学习）
    - 对噪声更鲁棒
    """
    
    def __init__(self, 
                 feature_dim: int = 8,
                 gamma: Optional[float] = None,
                 normalize: bool = True):
        """
        初始化
        
        Args:
            feature_dim: 特征维度
            gamma: 高斯核带宽（None=自动估计）
            normalize: 是否归一化相似度
        """
        self.feature_dim = feature_dim
        self.gamma = gamma
        self.normalize = normalize
        
        # 符号原型：shape = (n_symbols, feature_dim)
        self.prototypes = None
        self.n_symbols = 0
        
        # 历史特征（用于gamma估计）
        self.feature_history = []
    
    def fit(self, features: np.ndarray, n_symbols: int):
        """
        使用 K-means 初始化原型
        
        Args:
            features: 历史特征 [N, feature_dim]
            n_symbols: 要创建的符号数量
        """
        from sklearn.cluster import KMeans
        
        # 记录历史
        self.feature_history.extend(features.tolist())
        
        # K-means 聚类找原型
        kmeans = KMeans(n_clusters=n_symbols, random_state=42, n_init=10)
        kmeans.fit(features)
        
        self.prototypes = kmeans.cluster_centers_
        self.n_symbols = n_symbols
        
        # 自动估计 gamma（如果未指定）
        if self.gamma is None:
            self.gamma = self._estimate_gamma_median(features)
        
        return self
    
    def _estimate_gamma_median(self, features: np.ndarray) -> float:
        """
        使用中位启发式估计 gamma
        
        gamma = 1 / (median_distance^2)
        """
        if len(features) < self.n_symbols:
            return 1.0
        
        # 随机采样计算距离（加速）
        n_sample = min(1000, len(features))
        sample_idx = np.random.choice(len(features), n_sample, replace=False)
        sample_features = features[sample_idx]
        
        # 计算到原型的距离
        distances = self._compute_distances(sample_features)
        
        # 中位距离
        median_dist = np.median(distances[distances > 0])
        
        if median_dist > 0:
            gamma = 1.0 / (median_dist ** 2)
        else:
            gamma = 1.0
        
        return gamma
    
    def _compute_distances(self, features: np.ndarray) -> np.ndarray:
        """
        计算特征到所有原型的欧氏距离
        
        Args:
            features: [batch, feature_dim] 或 [feature_dim]
            
        Returns:
            distances: [batch, n_symbols] 或 [n_symbols]
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # ||x - p||^2 = ||x||^2 + ||p||^2 - 2·x·p
        # 使用这个公式避免显式构建大矩阵
        norm_x = np.sum(features ** 2, axis=1, keepdims=True)  # [batch, 1]
        norm_p = np.sum(self.prototypes ** 2, axis=1)  # [n_symbols]
        cross = features @ self.prototypes.T  # [batch, n_symbols]
        
        dist_sq = norm_x + norm_p - 2 * cross
        
        # 数值稳定性
        dist_sq = np.maximum(dist_sq, 0)
        
        return np.sqrt(dist_sq)
    
    def compute_similarity(self, features: np.ndarray) -> np.ndarray:
        """
        计算高斯核相似度
        
        Args:
            features: 输入特征 [batch, feature_dim] 或 [feature_dim]
            
        Returns:
            similarity: [batch, n_symbols] 或 [n_symbols]
        """
        if self.prototypes is None:
            raise ValueError("请先调用 fit() 初始化原型")
        
        # 计算距离
        distances_sq = self._compute_distances(features) ** 2
        
        # 高斯核
        similarity = np.exp(-self.gamma * distances_sq)
        
        if self.normalize:
            similarity = similarity / (similarity.sum(axis=-1, keepdims=True) + 1e-10)
        
        return similarity
    
    def match(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        匹配符号：返回相似度和最近符号索引
        
        Args:
            features: 输入特征 [batch, dim] 或 [dim]
            
        Returns:
            similarity: 相似度
            best_idx: 最佳符号索引
        """
        similarity = self.compute_similarity(features)
        best_idx = np.argmax(similarity, axis=-1)
        
        if similarity.ndim == 1:
            similarity = similarity.reshape(1, -1)
            best_idx = np.array([best_idx])
        
        return similarity, best_idx
    
    def update_prototype(self, 
                         symbol_idx: int, 
                         new_features: np.ndarray,
                         lr: float = 0.1):
        """
        在线更新原型（类似 ProtoNN 的原型更新）
        
        Args:
            symbol_idx: 要更新的符号索引
            new_features: 新特征 [dim]
            lr: 学习率
        """
        if self.prototypes is None:
            return
        
        # 原型向新特征移动
        self.prototypes[symbol_idx] = (
            (1 - lr) * self.prototypes[symbol_idx] + lr * new_features
        )
        
        # 记录
        self.feature_history.append(new_features.tolist())
        
        # 定期重新估计 gamma（每100次更新）
        if len(self.feature_history) % 100 == 0:
            features = np.array(self.feature_history[-1000:])
            if len(features) >= self.n_symbols:
                old_gamma = self.gamma
                self.gamma = self._estimate_gamma_median(features)
    
    def get_binding_strength(self, similarity: np.ndarray) -> np.ndarray:
        """
        从相似度计算绑定强度
        
        Args:
            similarity: 相似度 [n_symbols]
            
        Returns:
            binding: 绑定强度 [n_symbols]
        """
        # 使用相似度作为初始绑定强度
        return similarity
    
    def __repr__(self) -> str:
        return (f"GaussianSymbolMatcher("
                f"n_symbols={self.n_symbols}, "
                f"gamma={self.gamma:.4f}, "
                f"dim={self.feature_dim})")


class SimpleSymbolMatcher:
    """
    简单欧氏距离符号匹配器（对比用）
    """
    
    def __init__(self, feature_dim: int = 8):
        self.feature_dim = feature_dim
        self.prototypes = None
        self.n_symbols = 0
    
    def fit(self, features: np.ndarray, n_symbols: int):
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=n_symbols, random_state=42, n_init=10)
        kmeans.fit(features)
        self.prototypes = kmeans.cluster_centers_
        self.n_symbols = n_symbols
        return self
    
    def match(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # 欧氏距离
        dist_sq = np.sum(
            (features[:, None, :] - self.prototypes[None, :, :]) ** 2, 
            axis=-1
        )
        
        # 转换为"相似度"（距离越小相似度越高）
        similarity = 1.0 / (dist_sq + 1.0)
        similarity = similarity / similarity.sum(axis=-1, keepdims=True)
        
        best_idx = np.argmin(dist_sq, axis=-1)
        return similarity, best_idx
    
    def __repr__(self) -> str:
        return f"SimpleSymbolMatcher(n_symbols={self.n_symbols}, dim={self.feature_dim})"


if __name__ == "__main__":
    print("=== Gaussian Symbol Matcher Test ===")
    print()
    
    # 生成测试数据
    np.random.seed(42)
    n_samples = 500
    dim = 8
    n_symbols = 6
    
    # 模拟特征（不同簇对应不同符号）
    features = np.vstack([
        np.random.randn(100, dim) + [1, 1, 0, 0, 0, 0, 0, 0],
        np.random.randn(100, dim) + [-1, -1, 0, 0, 0, 0, 0, 0],
        np.random.randn(100, dim) + [0, 0, 2, 2, 0, 0, 0, 0],
        np.random.randn(100, dim) + [0, 0, -2, -2, 0, 0, 0, 0],
        np.random.randn(100, dim) + [0, 0, 0, 0, 1, -1, 0, 0],
    ])
    
    # 测试高斯匹配器
    matcher = GaussianSymbolMatcher(feature_dim=dim, gamma=None)
    matcher.fit(features, n_symbols)
    
    print(f"Matcher: {matcher}")
    print()
    
    # 测试匹配
    test_feature = np.array([1.2, 0.9, 0.1, 0.0, 0, 0, 0, 0])
    similarity, best_idx = matcher.match(test_feature)
    
    print(f"Test feature: {test_feature[:4]}...")
    print(f"Best symbol: {best_idx[0]}")
    print(f"Similarity: {similarity[0].round(3)}")
    print()
    
    # 对比简单匹配器
    simple_matcher = SimpleSymbolMatcher(feature_dim=dim)
    simple_matcher.fit(features, n_symbols)
    
    simple_sim, simple_idx = simple_matcher.match(test_feature)
    print(f"Simple matcher best: {simple_idx[0]}, similarity: {simple_sim[0].max():.3f}")
    print(f"Gaussian matcher best: {best_idx[0]}, similarity: {similarity[0].max():.3f}")
    print()
    
    print("=== Test Complete ===")
