"""
核心模块：大模型特征提取与符号生成
NeuroSymbolic-Edge - Feature Extractor
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class FeatureVector:
    """特征向量"""
    data: np.ndarray
    source: str  # 来源：'image', 'text', 'sensor'
    timestamp: float


@dataclass
class Symbol:
    """符号定义"""
    name: str
    features: np.ndarray  # 聚类中心
    cluster_id: int
    frequency: float  # 出现频率


class FeatureExtractor(ABC):
    """特征提取器基类"""
    
    @abstractmethod
    def extract(self, raw_data) -> FeatureVector:
        """提取特征"""
        pass
    
    @abstractmethod
    def get_feature_dim(self) -> int:
        """获取特征维度"""
        pass


class SymbolGenerator:
    """符号生成器 - 将特征聚类转化为符号"""
    
    def __init__(self, n_clusters: int = 10):
        self.n_clusters = n_clusters
        self.symbols: Dict[str, Symbol] = {}
        self.cluster_centers: Optional[np.ndarray] = None
        self.is_fitted = False
    
    def fit(self, features: np.ndarray) -> List[Symbol]:
        """
        对特征进行聚类，生成符号
        
        Args:
            features: 特征矩阵 [n_samples, n_features]
        
        Returns:
            生成的符号列表
        """
        from sklearn.cluster import KMeans
        
        # K-means聚类
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        labels = kmeans.fit_predict(features)
        self.cluster_centers = kmeans.cluster_centers_
        
        # 生成符号
        for i, center in enumerate(self.cluster_centers):
            symbol = Symbol(
                name=f"S_{i}",
                features=center,
                cluster_id=i,
                frequency=np.sum(labels == i) / len(labels)
            )
            self.symbols[symbol.name] = symbol
        
        self.is_fitted = True
        return list(self.symbols.values())
    
    def transform(self, features: np.ndarray) -> List[str]:
        """将特征转换为符号"""
        if not self.is_fitted:
            raise ValueError("SymbolGenerator must be fitted first")
        
        labels = self.predict(features)
        return [f"S_{label}" for label in labels]
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """预测特征对应的聚类标签"""
        return self.cluster_centers.predict(features)
    
    def get_symbol(self, name: str) -> Optional[Symbol]:
        """获取指定符号"""
        return self.symbols.get(name)


# 测试代码
if __name__ == "__main__":
    # 示例：模拟特征数据
    np.random.seed(42)
    features = np.random.randn(100, 128)  # 100个样本，128维特征
    
    # 创建符号生成器
    generator = SymbolGenerator(n_clusters=5)
    
    # 聚类生成符号
    symbols = generator.fit(features)
    
    print(f"Generated {len(symbols)} symbols:")
    for sym in symbols:
        print(f"  {sym.name}: cluster={sym.cluster_id}, freq={sym.frequency:.2f}")
    
    # 转换新特征
    new_features = np.random.randn(10, 128)
    new_symbols = generator.transform(new_features)
    print(f"\\nNew samples mapped to: {new_symbols}")
