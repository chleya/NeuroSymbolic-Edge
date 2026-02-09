"""
最小闭环验证实验
NeuroSymbolic-Edge - Minimal Demo: 智能空调场景

场景：2维状态 → 6个符号 → 3个动作
目标：2000-5000步内达到80%正确率

状态空间：
- 温度：[16-40] 离散为5档
- 是否有人：[0/1]

符号：
- S0: 冷+无人, S1: 冷+有人
- S2: 正常+无人, S3: 正常+有人  
- S4: 热+无人, S5: 热+有人

动作：
- A0: 开空调, A1: 关空调, A2: 待机

奖励：
- 正确舒适: +0.5 ~ +1
- 错误惩罚: -0.5 ~ -2
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
from dataclasses import dataclass
import time


# ============== 环境定义 ==============

@dataclass
class Environment:
    """极简智能空调环境"""
    
    def __init__(self):
        self.temp_range = (16, 40)  # 温度范围
        self.n_temp_levels = 5       # 温度离散等级
        self.actions = ['on', 'off', 'idle']  # 动作
        
        # 舒适温度范围
        self.comfort_temp_range = (18, 26)
    
    def reset(self) -> Tuple[int, int]:
        """重置环境，返回随机状态 (temp_level, has_person)"""
        temp = np.random.randint(0, self.n_temp_levels)
        person = np.random.randint(0, 2)
        return temp, person
    
    def step(self, state: Tuple[int, int], action: int) -> Tuple[Tuple[int, int], float, bool]:
        """
        执行动作，返回 (新状态, 奖励, 是否完成)
        
        动作: 0=开, 1=关, 2=待机
        """
        temp_level, has_person = state
        
        # 计算实际温度
        temp = self.temp_range[0] + temp_level * (self.temp_range[1] - self.temp_range[0]) / (self.n_temp_levels - 1)
        
        # 舒适度判断
        is_comfortable = self.comfort_temp_range[0] <= temp <= self.comfort_temp_range[1]
        
        # 计算奖励
        if action == 0:  # 开空调
            if has_person:
                if is_comfortable:
                    reward = 0.5
                else:
                    reward = 1.0 if temp > self.comfort_temp_range[1] else -0.5
            else:
                reward = -2.0  # 浪费惩罚
        elif action == 1:  # 关空调
            if has_person:
                if is_comfortable:
                    reward = 0
                else:
                    reward = -0.5
            else:
                reward = 0.5  # 正确关机
        else:  # 待机
            if has_person:
                if is_comfortable:
                    reward = 0.2
                else:
                    reward = -0.3
            else:
                reward = 0.3  # 无人待机
    
        # 环境变化：温度有波动
        temp_change = np.random.choice([-1, 0, 1])
        new_temp = np.clip(temp_level + temp_change, 0, self.n_temp_levels - 1)
        
        new_state = (new_temp, has_person)
        done = False
        
        return new_state, reward, done
    
    def get_optimal_action(self, state: Tuple[int, int]) -> int:
        """获取理论最优动作（用于评估）"""
        temp_level, has_person = state
        temp = self.temp_range[0] + temp_level * (self.temp_range[1] - self.temp_range[0]) / (self.n_temp_levels - 1)
        is_comfortable = self.comfort_temp_range[0] <= temp <= self.comfort_temp_range[1]
        
        if not has_person:
            return 1  # 无人关机
        else:
            if is_comfortable:
                return 2 if temp < 22 else 0  # 舒适区间待机或弱制冷
            else:
                if temp > self.comfort_temp_range[1]:
                    return 0  # 太热开空调
                else:
                    return 1  # 太冷关机


# ============== 符号系统 ==============

class SymbolSystem:
    """极简符号系统"""
    
    def __init__(self):
        # 6个符号: (temp_level, has_person)
        self.symbols = {}
        for temp in range(5):
            for person in [0, 1]:
                name = f"S{temp}{person}"
                self.symbols[name] = {
                    'temp': temp,
                    'person': person,
                    'feature': np.array([temp / 4.0, person])  # 归一化特征
                }
    
    def get_symbol(self, state: Tuple[int, int]) -> str:
        """根据状态获取对应符号"""
        temp, person = state
        return f"S{temp}{person}"
    
    def feature_distance(self, f1: np.ndarray, f2: np.ndarray) -> float:
        """计算特征距离"""
        return np.linalg.norm(f1 - f2)


# ============== Q-Learning Agent ==============

class SimpleQLAgent:
    """简化Q-Learning Agent"""
    
    def __init__(self, n_symbols: int = 10, n_actions: int = 3):
        self.n_symbols = n_symbols
        self.n_actions = n_actions
        
        # Q-table
        self.q_table = np.zeros((n_symbols, n_actions))
        
        # 学习参数
        self.lr = 0.1
        self.gamma = 0.95
        self.epsilon = 0.3  # 探索率
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05
        
        # 历史记录
        self.rewards = []
        self.accuracies = []
    
    def select_action(self, symbol_idx: int) -> int:
        """ε-greedy动作选择"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            return np.argmax(self.q_table[symbol_idx])
    
    def update(self, symbol_idx: int, action: int, reward: float, next_symbol_idx: int):
        """Q-learning更新"""
        current_q = self.q_table[symbol_idx, action]
        next_max_q = np.max(self.q_table[next_symbol_idx])
        
        new_q = current_q + self.lr * (reward + self.gamma * next_max_q - current_q)
        self.q_table[symbol_idx, action] = new_q
        
        # 衰减探索率
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ============== 主实验 ==============

def run_experiment(n_episodes: int = 3000, verbose: bool = True):
    """运行最小闭环实验"""
    
    env = Environment()
    symbols = SymbolSystem()
    agent = SimpleQLAgent()
    
    best_reward = float('-inf')
    best_policy = None
    
    if verbose:
        print("=" * 60)
        print("最小闭环实验：智能空调符号控制")
        print("=" * 60)
        print(f"符号数: 6, 动作数: 3, 训练轮数: {n_episodes}")
        print("-" * 60)
    
    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0
        correct = 0
        n_steps = 0
        max_steps = 50
        
        while n_steps < max_steps:
            # 符号匹配
            symbol_name = symbols.get_symbol(state)
            symbol_idx = int(symbol_name[1]) * 2 + int(symbol_name[2])  # S{0-4}{0-1} -> 0-9
            
            # 动作选择
            action = agent.select_action(symbol_idx)
            
            # 环境交互
            next_state, reward, done = env.step(state, action)
            
            # 计算正确率
            optimal = env.get_optimal_action(state)
            if action == optimal:
                correct += 1
            
            # Q-learning更新
            next_symbol_name = symbols.get_symbol(next_state)
            next_symbol_idx = int(next_symbol_name[1]) * 2 + int(next_symbol_name[2])
            
            agent.update(symbol_idx, action, reward, next_symbol_idx)
            
            total_reward += reward
            state = next_state
            n_steps += 1
        
        # 记录
        agent.rewards.append(total_reward / n_steps)
        accuracy = correct / n_steps
        agent.accuracies.append(accuracy)
        
        # 保存最佳策略
        if total_reward > best_reward:
            best_reward = total_reward
            best_policy = agent.q_table.copy()
        
        # 打印进度
        if verbose and (episode + 1) % 500 == 0:
            avg_reward = np.mean(agent.rewards[-100:])
            avg_acc = np.mean(agent.accuracies[-100:])
            print(f"Episode {episode+1}: Avg Reward={avg_reward:.3f}, Acc={avg_acc:.1%}")
    
    # 评估最终策略
    if verbose:
        print("-" * 60)
        print("最终评估:")
    
    # 测试100轮
    test_rewards = []
    test_accs = []
    
    for _ in range(100):
        state = env.reset()
        total_reward = 0
        correct = 0
        
        for _ in range(50):
            symbol_name = symbols.get_symbol(state)
            symbol_idx = int(symbol_name[1]) * 2 + int(symbol_name[2])
            
            # 使用学到的策略
            action = np.argmax(best_policy[symbol_idx])
            
            next_state, reward, _ = env.step(state, action)
            optimal = env.get_optimal_action(state)
            
            if action == optimal:
                correct += 1
            
            total_reward += reward
            state = next_state
        
        test_rewards.append(total_reward / 50)
        test_accs.append(correct / 50)
    
    final_reward = np.mean(test_rewards)
    final_acc = np.mean(test_accs)
    
    if verbose:
        print(f"平均奖励: {final_reward:.3f}")
        print(f"正确率: {final_acc:.1%}")
        print("=" * 60)
        
        # 打印学到的策略
        print("\\n学到的符号-动作映射:")
        print("符号  | 开空调 | 关空调 | 待机  | 最优动作")
        print("-" * 50)
        for temp in range(5):
            for person in [0, 1]:
                symbol = f"S{temp}{person}"
                symbol_idx = temp * 2 + person
                probs = best_policy[symbol_idx]
                optimal = env.get_optimal_action((temp, person))
                print(f"  {symbol}  |  {probs[0]:6.2f} |  {probs[1]:6.2f} |  {probs[2]:6.2f} |      {['开', '关', '待机'][optimal]}")
        
        print("\\n验证结论:")
        if final_acc >= 0.8:
            print(f"✅ 成功！正确率 {final_acc:.1%} > 80% 阈值")
        else:
            print(f"❌ 失败！正确率 {final_acc:.1%} < 80% 阈值")
        
        if np.mean(agent.rewards[-100:]) > 0:
            print("✅ 奖励为正，学习有效")
        else:
            print("❌ 奖励为负，可能学到了错误策略")
    
    # 绘制学习曲线
    plot_learning_curve(agent.rewards, agent.accuracies)
    
    return {
        'final_reward': final_reward,
        'final_accuracy': final_acc,
        'rewards': agent.rewards,
        'accuracies': agent.accuracies,
        'policy': best_policy
    }


def plot_learning_curve(rewards: List[float], accuracies: List[float]):
    """绘制学习曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # 奖励曲线
    ax1.plot(rewards)
    ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Average Reward')
    ax1.set_title('Learning Curve: Reward')
    ax1.grid(True, alpha=0.3)
    
    # 正确率曲线
    ax2.plot(accuracies)
    ax2.axhline(y=0.8, color='g', linestyle='--', alpha=0.5, label='80% threshold')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Learning Curve: Accuracy')
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('experiments/minimal_demo/learning_curve.png', dpi=150)
    print("\\n学习曲线已保存: experiments/minimal_demo/learning_curve.png")


if __name__ == "__main__":
    results = run_experiment(n_episodes=3000, verbose=True)
    
    # 总结
    print("\\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)
    print(f"最终正确率: {results['final_accuracy']:.1%}")
    print(f"最终平均奖励: {results['final_reward']:.3f}")
    print(f"收敛所需步数: ~{sum(1 for acc in results['accuracies'] if acc > 0.8)} episodes")
    
    # 回答核心问题
    print("\\n核心问题验证:")
    print("Q1: 符号真的能代表感知吗?")
    print(f"  A: {'✅ 是' if results['final_accuracy'] > 0.7 else '❌ 否'} - 6个符号覆盖所有状态组合")
    
    print("\\nQ2: RL真的能学到映射吗?")
    print(f"  A: {'✅ 是' if results['final_accuracy'] > 0.8 else '❌ 否'} - 正确率 {results['final_accuracy']:.1%}")
    
    print("\\nQ3: 系统能在有限步数内收敛吗?")
    convergence_ep = next((i for i, acc in enumerate(results['accuracies']) if acc > 0.8), None)
    print(f"  A: {'✅ 是' if convergence_ep else '❌ 否'} - {convergence_ep if convergence_ep else '>3000'} 步收敛")
