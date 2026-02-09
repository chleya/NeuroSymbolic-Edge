"""
神经可塑性演化模块
NeuroSymbolic-Edge - Neuroplasticity Evolution
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import time


@dataclass
class SynapticRule:
    """突触规则"""
    antecedent_symbols: List[str]  # 前件符号
    consequent_symbol: str  # 后件符号
    weight: float  # 权重
    last_fired: float  # 最后激活时间
    fire_count: int  # 激活次数


@dataclass
class PlasticityState:
    """可塑性状态"""
    active_symbols: List[str]  # 当前激活的符号
    firing_rules: List[str]  # 激活的规则
    attention_level: float  # 注意水平


class NeuroPlasticityEvolver:
    """
    神经可塑性演化器
    
    借鉴大脑突触"用进废退"机制：
    - 常用规则：绑定强度提升
    - 少用规则：绑定强度衰减
    - 新规则：竞争上岗
    """
    
    def __init__(self, decay_rate: float = 0.01, growth_rate: float = 0.05,
                 threshold: float = 0.1, max_rules: int = 20):
        """
        初始化可塑性演化器
        
        Args:
            decay_rate: 衰减率（不使用时）
            growth_rate: 增长率（使用时）
            threshold: 淘汰阈值
            max_rules: 最大规则数
        """
        self.decay_rate = decay_rate
        self.growth_rate = growth_rate
        self.threshold = threshold
        self.max_rules = max_rules
        
        self.rules: Dict[str, SynapticRule] = {}
        self.weights: Dict[str, float] = {}  # 规则权重
        self.last_update: float = time.time()
        
        # 演化历史
        self.evolution_log: List[Dict] = []
    
    def fire_rule(self, rule_name: str):
        """
        激活规则（突触强化）
        
        规则被使用时，权重增加
        """
        if rule_name in self.weights:
            self.weights[rule_name] = min(
                1.0,  # 最大权重
                self.weights[rule_name] + self.growth_rate
            )
            
            # 更新规则激活时间
            if rule_name in self.rules:
                self.rules[rule_name].last_fired = time.time()
                self.rules[rule_name].fire_count += 1
    
    def decay_all(self):
        """
        衰减所有规则（周期性调用）
        
        模拟神经可塑性的自然遗忘
        """
        current_time = time.time()
        decayed_rules = []
        
        for rule_name, weight in self.weights.items():
            new_weight = weight * (1 - self.decay_rate)
            
            if new_weight < self.threshold:
                decayed_rules.append(rule_name)
            else:
                self.weights[rule_name] = new_weight
        
        # 移除过弱规则
        for rule_name in decayed_rules:
            del self.weights[rule_name]
            if rule_name in self.rules:
                del self.rules[rule_name]
        
        # 记录演化
        if decayed_rules:
            self.evolution_log.append({
                "time": current_time,
                "decayed": len(decayed_rules),
                "remaining": len(self.weights)
            })
        
        self.last_update = current_time
    
    def add_rule(self, antecedent: List[str], consequent: str) -> str:
        """
        添加新规则（竞争上岗）
        
        新规则从低权重开始，通过使用逐步提升
        """
        rule_name = f"rule_{len(self.rules)}"
        
        rule = SynapticRule(
            antecedent_symbols=antecedent,
            consequent_symbol=consequent,
            weight=0.3,  # 新规则从低权重开始
            last_fired=time.time(),
            fire_count=0
        )
        
        self.rules[rule_name] = rule
        self.weights[rule_name] = 0.3
        
        # 如果超过最大规则数，移除最弱的
        if len(self.weights) > self.max_rules:
            weakest = min(self.weights.keys(), 
                         key=lambda r: self.weights[r])
            del self.weights[weakest]
            if weakest in self.rules:
                del self.rules[weakest]
        
        return rule_name
    
    def infer(self, active_symbols: List[str]) -> List[Tuple[str, float]]:
        """
        推理：根据激活的符号推断结论
        
        Args:
            active_symbols: 当前激活的符号列表
        
        Returns:
            [(结论符号, 置信度), ...] 按置信度排序
        """
        candidates: Dict[str, float] = {}
        
        for rule_name, rule in self.rules.items():
            # 检查前件是否匹配
            if all(ant in active_symbols for ant in rule.antecedent_symbols):
                weight = self.weights[rule_name]
                # 考虑规则使用频率
                frequency_factor = min(1.0, rule.fire_count / 10)
                confidence = weight * (0.7 + 0.3 * frequency_factor)
                
                if rule.consequent_symbol not in candidates:
                    candidates[rule.consequent_symbol] = 0.0
                candidates[rule.consequent_symbol] = max(
                    candidates[rule.consequent_symbol],
                    confidence
                )
        
        # 按置信度排序
        results = sorted(candidates.items(), key=lambda x: -x[1])
        return results
    
    def get_active_rules(self) -> List[str]:
        """获取活跃规则"""
        return [r for r, w in self.weights.items() if w > 0.3]
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            "total_rules": len(self.rules),
            "active_rules": len(self.get_active_rules()),
            "avg_weight": np.mean(list(self.weights.values())) if self.weights else 0,
            "evolution_events": len(self.evolution_log)
        }


class SpaceIsolatedEvolution:
    """
    空间隔离演化机制
    
    让符号规则与物理空间绑定：
    - "客厅热 → 开空调"
    - "卧室热 → 开风扇"
    
    避免全局规则冲突，实现局部场景自主演化
    """
    
    def __init__(self):
        self.space_rules: Dict[str, Dict[str, str]] = {}  # {空间: {条件: 动作}}
        self.current_space: str = "default"
    
    def set_space(self, space: str):
        """设置当前空间"""
        self.current_space = space
        if space not in self.space_rules:
            self.space_rules[space] = {}
    
    def add_space_rule(self, condition: str, action: str):
        """为当前空间添加规则"""
        self.space_rules[self.current_space][condition] = action
    
    def get_action(self, condition: str) -> Optional[str]:
        """获取当前空间下的动作"""
        return self.space_rules.get(self.current_space, {}).get(condition)
    
    def copy_rules_from(self, source_space: str):
        """从其他空间复制规则"""
        if source_space in self.space_rules:
            self.space_rules[self.current_space].update(
                self.space_rules[source_space]
            )
    
    def export_space_rules(self) -> Dict:
        """导出所有空间规则"""
        return self.space_rules


# 测试代码
if __name__ == "__main__":
    # 测试神经可塑性演化
    print("Testing Neuroplasticity Evolution...")
    
    evolver = NeuroPlasticityEvolver(decay_rate=0.1, max_rules=10)
    
    # 添加规则
    evolver.add_rule(["dark", "someone"], "turn_on_light")
    evolver.add_rule(["hot", "someone"], "turn_on_fan")
    evolver.add_rule(["noise", "night"], "turn_on_alarm")
    
    print(f"Initial rules: {len(evolver.rules)}")
    
    # 模拟使用
    for i in range(20):
        if i % 2 == 0:
            evolver.fire_rule("rule_0")  # 常用
        elif i % 3 == 0:
            evolver.fire_rule("rule_1")  # 一般
        # rule_2 很少使用
    
    # 衰减
    evolver.decay_all()
    
    print(f"After evolution: {len(evolver.rules)} rules")
    print(f"Weights: {dict((k, round(v,2)) for k,v in evolver.weights.items())}")
    
    # 推理测试
    result = evolver.infer(["dark", "someone"])
    print(f"\\nInference ['dark', 'someone']: {result}")
    
    # 测试空间隔离
    print("\\nTesting Space-Isolated Evolution...")
    
    space_evolver = SpaceIsolatedEvolution()
    
    # 客厅
    space_evolver.set_space("living_room")
    space_evolver.add_space_rule("hot", "turn_on_ac")
    
    # 卧室
    space_evolver.set_space("bedroom")
    space_evolver.add_space_rule("hot", "turn_on_fan")
    
    # 测试
    space_evolver.set_space("living_room")
    action = space_evolver.get_action("hot")
    print(f"Living room 'hot': {action}")
    
    space_evolver.set_space("bedroom")
    action = space_evolver.get_action("hot")
    print(f"Bedroom 'hot': {action}")
