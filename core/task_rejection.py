"""
符号化任务拒绝能力模块
NeuroSymbolic-Edge - Task Rejection Capability
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class ConstraintSymbol:
    """约束符号"""
    name: str  # 如 "无人", "非工作时间", "能源不足"
    priority: int  # 优先级（数字越大优先级越高）
    enabled: bool = True


@dataclass
class RejectionRule:
    """拒绝规则"""
    base_action: str  # 基础动作
    constraint_symbols: List[str]  # 约束符号列表
    rejection_message: str  # 拒绝时的消息
    enabled: bool = True


class TaskRejector:
    """
    任务拒绝器
    
    为符号规则添加约束符号，实现任务拒绝能力：
    - 当感知信号匹配约束符号时，自动拒绝执行
    - 无需复杂的逻辑推理，契合边缘低算力特性
    """
    
    def __init__(self):
        # 约束符号库
        self.constraints: Dict[str, ConstraintSymbol] = {}
        
        # 拒绝规则库
        self.rejection_rules: List[RejectionRule] = {}
        
        # 拒绝历史
        self.rejection_history: List[Dict] = []
    
    def add_constraint(self, name: str, priority: int = 1):
        """
        添加约束符号
        
        Args:
            name: 约束名称（如 "无人"）
            priority: 优先级
        """
        self.constraints[name] = ConstraintSymbol(
            name=name,
            priority=priority
        )
        print(f"Added constraint: {name} (priority: {priority})")
    
    def add_rejection_rule(self, rule_id: str, base_action: str, 
                          constraints: List[str], message: str):
        """
        添加拒绝规则
        
        Args:
            rule_id: 规则ID
            base_action: 基础动作（如 "开灯"）
            constraints: 触发拒绝的约束列表
            message: 拒绝时的消息
        """
        self.rejection_rules[rule_id] = RejectionRule(
            base_action=base_action,
            constraint_symbols=constraints,
            rejection_message=message,
            enabled=True
        )
        print(f"Added rejection rule: {rule_id}")
    
    def check_and_reject(self, action: str, active_constraints: List[str]) -> Tuple[bool, str]:
        """
        检查是否应该拒绝执行
        
        Args:
            action: 基础动作
            active_constraints: 当前激活的约束符号列表
        
        Returns:
            (是否拒绝, 拒绝消息/空字符串)
        """
        for rule_id, rule in self.rejection_rules.items():
            if not rule.enabled:
                continue
            
            # 检查是否匹配此规则
            if rule.base_action == action:
                # 检查约束是否激活
                triggered_constraints = [
                    c for c in rule.constraint_symbols 
                    if c in active_constraints
                ]
                
                if triggered_constraints:
                    # 拒绝执行
                    self.rejection_history.append({
                        "action": action,
                        "triggered_constraints": triggered_constraints,
                        "message": rule.rejection_message
                    })
                    
                    return True, rule.rejection_message
        
        return False, ""
    
    def get_constraints_status(self) -> Dict:
        """获取所有约束状态"""
        return {
            name: {
                "priority": c.priority,
                "enabled": c.enabled
            }
            for name, c in self.constraints.items()
        }
    
    def get_rejection_stats(self) -> Dict:
        """获取拒绝统计"""
        return {
            "total_rejections": len(self.rejection_history),
            "rejection_by_action": self._count_by_action()
        }
    
    def _count_by_action(self) -> Dict[str, int]:
        """按动作统计拒绝次数"""
        counts = {}
        for entry in self.rejection_history:
            action = entry["action"]
            counts[action] = counts.get(action, 0) + 1
        return counts
    
    def export_constraints(self) -> Dict:
        """导出约束配置"""
        return {
            "constraints": {
                name: {
                    "priority": c.priority,
                    "enabled": c.enabled
                }
                for name, c in self.constraints.items()
            },
            "rejection_rules": {
                rule_id: {
                    "base_action": rule.base_action,
                    "constraints": rule.constraint_symbols,
                    "message": rule.rejection_message
                }
                for rule_id, rule in self.rejection_rules.items()
            }
        }


class SymbolicConstraintEngine:
    """
    符号约束推理引擎
    
    组合多个符号进行约束判断
    """
    
    def __init__(self):
        self.soft_constraints: Dict[str, float] = {}  # 软约束权重
        self.hard_constraints: Dict[str, bool] = {}  # 硬约束（必须满足）
        self.preference_order: List[str] = []  # 偏好顺序
    
    def add_soft_constraint(self, symbol: str, weight: float):
        """添加软约束（有则更好，无也可）"""
        self.soft_constraints[symbol] = weight
    
    def add_hard_constraint(self, symbol: str, required: bool):
        """添加硬约束（必须满足/必须不满足）"""
        self.hard_constraints[symbol] = required
    
    def set_preference(self, symbols: List[str]):
        """设置偏好顺序"""
        self.preference_order = symbols
    
    def evaluate(self, active_symbols: List[str]) -> Tuple[bool, List[str]]:
        """
        评估约束是否满足
        
        Returns:
            (是否满足所有约束, 不满足的约束列表)
        """
        violated = []
        
        # 检查硬约束
        for symbol, required in self.hard_constraints.items():
            if required and symbol not in active_symbols:
                violated.append(f"Missing required: {symbol}")
            elif not required and symbol in active_symbols:
                violated.append(f"Violated forbidden: {symbol}")
        
        # 计算软约束得分
        soft_score = sum(
            self.soft_constraints.get(s, 0) 
            for s in active_symbols 
            if s in self.soft_constraints
        )
        
        return len(violated) == 0, violated


# 测试代码
if __name__ == "__main__":
    # 测试任务拒绝器
    print("Testing Task Rejector...")
    
    rejector = TaskRejector()
    
    # 添加约束符号
    rejector.add_constraint("无人", priority=3)
    rejector.add_constraint("非工作时间", priority=2)
    rejector.add_constraint("能源不足", priority=2)
    
    # 添加拒绝规则
    rejector.add_rejection_rule(
        rule_id="reject_light_when_noone",
        base_action="开灯",
        constraints=["无人"],
        message="房间无人，不开灯节能"
    )
    
    rejector.add_rejection_rule(
        rule_id="reject_fan_off_hours",
        base_action="开风扇",
        constraints=["非工作时间"],
        message="非工作时间，不执行"
    )
    
    # 测试拒绝
    print("\\n--- Test 1: 有人开灯 ---")
    should_reject, msg = rejector.check_and_reject(
        action="开灯",
        active_constraints=["有人"]
    )
    print(f"Should reject: {should_reject}, Message: {msg}")
    
    print("\\n--- Test 2: 无人开灯 ---")
    should_reject, msg = rejector.check_and_reject(
        action="开灯",
        active_constraints=["无人"]
    )
    print(f"Should reject: {should_reject}, Message: {msg}")
    
    # 测试约束引擎
    print("\\n--- Testing Symbolic Constraint Engine ---")
    
    engine = SymbolicConstraintEngine()
    engine.add_hard_constraint("安全", required=True)
    engine.add_soft_constraint("节能", weight=0.5)
    engine.add_hard_constraint("有人", required=False)  # 禁止
    engine.set_preference(["节能", "舒适"])
    
    # 测试
    symbols1 = ["安全", "舒适", "节能"]
    valid, violated = engine.evaluate(symbols1)
    print(f"Symbols {symbols1}: Valid={valid}")
    
    symbols2 = ["安全", "舒适", "有人"]  # 包含禁止的"有人"
    valid, violated = engine.evaluate(symbols2)
    print(f"Symbols {symbols2}: Valid={valid}, Violated: {violated}")
    
    # 统计
    print(f"\\nRejection stats: {rejector.get_rejection_stats()}")
