"""
边缘小模型的符号化存储模块
NeuroSymbolic-Edge - Edge Symbolic Storage
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import json


@dataclass
class EdgeSymbol:
    """边缘设备上的符号"""
    name: str
    feature_center: np.ndarray  # 特征中心向量
    binding_strength: float = 1.0  # 绑定强度
    last_used: float = 0.0  # 最后使用时间
    use_count: int = 0  # 使用次数


@dataclass
class SymbolicRule:
    """符号规则：感知符号 -> 动作符号"""
    condition_symbols: List[str]  # 条件符号组合
    action_symbol: str  # 动作符号
    confidence: float = 1.0  # 置信度
    strength: float = 1.0  # 规则强度
    space_binding: str = "default"  # 空间绑定


class EdgeSymbolicStorage:
    """
    边缘小模型的符号化存储
    
    特点：
    - 轻量化：每个边缘模型仅存储1-3个符号
    - 键值对存储：符号-特征中心的快速映射
    - 符号整存整取
    """
    
    def __init__(self, max_symbols: int = 3, device_id: str = "default"):
        """
        初始化边缘符号存储
        
        Args:
            max_symbols: 最大存储符号数
            device_id: 设备标识
        """
        self.device_id = device_id
        self.max_symbols = max_symbols
        self.symbols: Dict[str, EdgeSymbol] = {}
        self.rules: List[SymbolicRule] = []
        self.decision_log: List[Dict] = []
    
    def store_symbol(self, symbol: EdgeSymbol):
        """
        存储符号
        
        如果符号数量超过限制，根据绑定强度淘汰
        """
        if len(self.symbols) >= self.max_symbols:
            # 淘汰绑定强度最低的符号
            weakest = min(self.symbols.values(), key=lambda x: x.binding_strength)
            del self.symbols[weakest.name]
            print(f"Evicted symbol: {weakest.name}")
        
        self.symbols[symbol.name] = symbol
        print(f"Stored symbol: {symbol.name}")
    
    def load_symbol(self, symbol_name: str) -> Optional[EdgeSymbol]:
        """加载符号"""
        symbol = self.symbols.get(symbol_name)
        if symbol:
            symbol.last_used = self._get_timestamp()
            symbol.use_count += 1
        return symbol
    
    def store_rule(self, rule: SymbolicRule):
        """存储符号规则"""
        self.rules.append(rule)
        print(f"Stored rule: {' AND '.join(rule.condition_symbols)} -> {rule.action_symbol}")
    
    def query(self, perception_features: np.ndarray) -> Tuple[str, float]:
        """
        查询：给定感知特征，返回匹配的符号和相似度
        
        Args:
            perception_features: 感知数据特征向量
        
        Returns:
            (匹配的符号名, 相似度)
        """
        best_match = None
        best_similarity = -1.0
        
        for name, symbol in self.symbols.items():
            similarity = self._cosine_similarity(
                perception_features, 
                symbol.feature_center
            )
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name
        
        return best_match, best_similarity
    
    def add_binding_strength(self, symbol_name: str, delta: float):
        """增加符号的绑定强度"""
        if symbol_name in self.symbols:
            self.symbols[symbol_name].binding_strength = max(
                0.0, 
                min(2.0, self.symbols[symbol_name].binding_strength + delta)
            )
    
    def decay_binding(self, decay_rate: float = 0.01):
        """衰减绑定强度（模拟神经可塑性）"""
        for symbol in self.symbols.values():
            symbol.binding_strength = max(
                0.0, 
                symbol.binding_strength * (1 - decay_rate)
            )
    
    def export(self) -> Dict:
        """导出存储数据"""
        return {
            "device_id": self.device_id,
            "symbols": {
                name: {
                    "name": s.name,
                    "feature_center": s.feature_center.tolist(),
                    "binding_strength": s.binding_strength,
                    "use_count": s.use_count
                }
                for name, s in self.symbols.items()
            },
            "rules": [
                {
                    "conditions": r.condition_symbols,
                    "action": r.action_symbol,
                    "strength": r.strength
                }
                for r in self.rules
            ]
        }
    
    def save_to_file(self, filepath: str):
        """保存到文件"""
        data = self.export()
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved to {filepath}")
    
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """计算余弦相似度"""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
    
    @staticmethod
    def _get_timestamp() -> float:
        """获取时间戳"""
        import time
        return time.time()


class DistributedEdgeStorage:
    """
    分布式边缘存储管理
    
    多个边缘小模型协同，通过符号共享实现联动
    """
    
    def __init__(self):
        self.devices: Dict[str, EdgeSymbolicStorage] = {}
    
    def register_device(self, device_id: str, storage: EdgeSymbolicStorage):
        """注册设备"""
        self.devices[device_id] = storage
        print(f"Registered device: {device_id}")
    
    def broadcast_symbol(self, symbol_name: str, source_device: str):
        """广播符号到所有设备"""
        if source_device not in self.devices:
            return
        
        source_storage = self.devices[source_device]
        symbol = source_storage.load_symbol(symbol_name)
        
        if symbol:
            for device_id, storage in self.devices.items():
                if device_id != source_device:
                    storage.store_symbol(symbol)
            print(f"Broadcast symbol '{symbol_name}' from {source_device}")


# 测试代码
if __name__ == "__main__":
    # 创建边缘存储
    edge = EdgeSymbolicStorage(max_symbols=3, device_id="living_room")
    
    # 模拟存储符号
    for i in range(3):
        symbol = EdgeSymbol(
            name=f"S_{i}",
            feature_center=np.random.randn(128),
            binding_strength=1.0
        )
        edge.store_symbol(symbol)
    
    # 模拟规则
    rule = SymbolicRule(
        condition_symbols=["S_0", "S_1"],
        action_symbol="turn_on_light",
        strength=1.0
    )
    edge.store_rule(rule)
    
    # 查询测试
    test_features = np.random.randn(128)
    matched_symbol, similarity = edge.query(test_features)
    print(f"\\nQuery result: {matched_symbol} (similarity: {similarity:.3f})")
    
    # 导出
    data = edge.export()
    print(f"\\nExported {len(data['symbols'])} symbols and {len(data['rules'])} rules")
