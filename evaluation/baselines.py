"""
Baseline Implementations - 基线实现
NeuroSymbolic-Edge - Baseline Comparison

实现3个简单基线用于对比：
1. Pure Rule System - 纯规则系统
2. Small Neural Network - 小型神经网络
3. Distilled Model - 蒸馏模型

运行方式：
    python evaluation/baselines.py --compare-all
    python evaluation/baselines.py --baseline rule_system
    python evaluation/baselines.py --baseline neural_network
"""

import sys
import os
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.minimal_demo.env import SimpleACEnv


@dataclass
class BaselineResult:
    """基线结果"""
    name: str
    accuracy: float
    symbolic_load: float
    flops: float
    memory_mb: float
    convergence_episodes: int
    reward: float


class PureRuleSystem:
    """
    基线1: 纯规则系统
    
    使用手工定义的 if-then 规则进行决策
    特点：无需训练，完全基于规则
    """
    
    def __init__(self):
        self.name = "Pure Rule System"
        self.flops_per_decision = 100  # 极低，仅条件判断
        self.memory_mb = 0.1  # 仅存储规则
        
        # 手工规则：温度 >= 3 (热) 且 有人 -> 开空调
        self.rules = [
            {'temp': 3, 'person': 1, 'action': 1},  # 热+有人 -> 开
            {'temp': 4, 'person': 1, 'action': 1},  # 很热+有人 -> 开
            {'temp': 3, 'person': 0, 'action': 0},  # 热+无人 -> 关
            {'temp': 4, 'person': 0, 'action': 0},  # 很热+无人 -> 关
            {'temp': 0, 'person': 0, 'action': 0},  # 冷+无人 -> 关
            {'temp': 0, 'person': 1, 'action': 0},  # 冷+有人 -> 关
            {'temp': 1, 'person': 0, 'action': 0},  # 凉爽+无人 -> 关
            {'temp': 1, 'person': 1, 'action': 0},  # 凉爽+有人 -> 关
            {'temp': 2, 'person': 0, 'action': 0},  # 舒适+无人 -> 关
            {'temp': 2, 'person': 1, 'action': 2},  # 舒适+有人 -> 待机
        ]
    
    def predict(self, state: int) -> int:
        """
        规则匹配预测
        
        Args:
            state: 状态编号 (temperature * 2 + person)
            
        Returns:
            预测的动作
        """
        temp = state // 2
        person = state % 2
        
        # 查找匹配规则
        for rule in self.rules:
            if rule['temp'] == temp and rule['person'] == person:
                return rule['action']
        
        # 默认返回待机
        return 2
    
    def evaluate(self, n_episodes: int = 1000, verbose: bool = True) -> BaselineResult:
        """评估规则系统"""
        if verbose:
            print(f"\n评估 {self.name}...")
        
        env = SimpleACEnv(render_mode=None)
        
        accuracies = []
        rewards = []
        
        for episode in range(n_episodes):
            state, _ = env.reset()
            total_reward = 0
            correct = 0
            steps = 0
            done = False
            
            while not done:
                action = self.predict(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                if action == info['target_action']:
                    correct += 1
                
                total_reward += reward
                state = next_state
                steps += 1
            
            accuracy = correct / steps if steps > 0 else 0
            accuracies.append(accuracy)
            rewards.append(total_reward)
        
        # 计算指标
        final_acc = np.mean(accuracies[-100:]) if len(accuracies) >= 100 else np.mean(accuracies)
        
        # Symbolic Load = 符号数 / FLOPs * 1e6
        # 规则系统有10条规则，每条约10 FLOPs
        n_symbols = len(self.rules)
        flops = self.flops_per_decision
        symbolic_load = (n_symbols / flops) * 1e6
        
        if verbose:
            print(f"  准确率: {final_acc*100:.1f}%")
            print(f"  Symbolic Load: {symbolic_load:.1f}")
            print(f"  FLOPs: {flops}")
        
        return BaselineResult(
            name=self.name,
            accuracy=final_acc,
            symbolic_load=symbolic_load,
            flops=flops,
            memory_mb=self.memory_mb,
            convergence_episodes=0,  # 无需收敛
            reward=np.mean(rewards)
        )


class SmallNeuralNetwork:
    """
    基线2: 小型神经网络 (MLP)
    
    使用简单的多层感知机进行端到端学习
    特点：端到端学习，轻量级
    """
    
    def __init__(self, hidden_size: int = 16):
        """
        初始化MLP
        
        Args:
            hidden_size: 隐藏层大小
        """
        self.name = f"Small MLP (hidden={hidden_size})"
        self.hidden_size = hidden_size
        
        # 简化实现：使用Q-table作为代理
        # 实际应用中可替换为 torch/tensorflow 模型
        self.q_table = np.zeros((10, 3))  # 10状态 x 3动作
        self.lr = 0.1
        self.gamma = 0.95
        self.epsilon = 0.1
        
        # FLOPs估算: 输入层 + 隐藏层 + 输出层
        input_dim = 10
        output_dim = 3
        self.flops_per_decision = (
            input_dim * hidden_size +  # 第一层
            hidden_size * hidden_size +  # 第二层
            hidden_size * output_dim +  # 输出层
            hidden_size + output_dim  # 偏置
        ) * 2  # 乘加操作
        
        self.memory_mb = 0.5  # 模型参数 + 激活
    
    def choose_action(self, state: int) -> int:
        """选择动作（epsilon-greedy）"""
        if np.random.random() < self.epsilon:
            return np.random.randint(3)
        return np.argmax(self.q_table[state])
    
    def learn(self, state: int, action: int, reward: float, next_state: int):
        """Q-learning更新（代理神经网络学习）"""
        current_q = self.q_table[state, action]
        max_next = np.max(self.q_table[next_state])
        self.q_table[state, action] = current_q + self.lr * (reward + self.gamma * max_next - current_q)
    
    def evaluate(self, n_episodes: int = 5000, verbose: bool = True) -> BaselineResult:
        """评估神经网络"""
        if verbose:
            print(f"\n评估 {self.name}...")
        
        env = SimpleACEnv(render_mode=None)
        
        accuracies = []
        rewards = []
        convergence_ep = None
        
        for episode in range(n_episodes):
            state, _ = env.reset()
            total_reward = 0
            correct = 0
            steps = 0
            done = False
            
            while not done:
                action = self.choose_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                is_correct = (action == info['target_action'])
                if is_correct:
                    correct += 1
                
                self.learn(state, action, reward, next_state)
                
                total_reward += reward
                state = next_state
                steps += 1
            
            accuracy = correct / steps if steps > 0 else 0
            accuracies.append(accuracy)
            rewards.append(total_reward)
            
            # 检查收敛
            if convergence_ep is None and accuracy >= 0.75:
                convergence_ep = episode
        
        final_acc = np.mean(accuracies[-100:]) if len(accuracies) >= 100 else np.mean(accuracies)
        
        # Symbolic Load: 隐式特征数 / FLOPs * 1e6
        n_symbols = 6  # 假设隐式特征数
        flops = self.flops_per_decision
        symbolic_load = (n_symbols / flops) * 1e6
        
        if verbose:
            print(f"  准确率: {final_acc*100:.1f}%")
            print(f"  收敛步数: {convergence_ep if convergence_ep else '未收敛'}")
            print(f"  Symbolic Load: {symbolic_load:.1f}")
            print(f"  FLOPs: {flops}")
        
        return BaselineResult(
            name=self.name,
            accuracy=final_acc,
            symbolic_load=symbolic_load,
            flops=flops,
            memory_mb=self.memory_mb,
            convergence_episodes=convergence_ep if convergence_ep else n_episodes,
            reward=np.mean(rewards)
        )


class DistilledModel:
    """
    基线3: 蒸馏模型
    
    从大模型知识蒸馏得到的小型网络
    特点：知识蒸馏，模型压缩
    """
    
    def __init__(self, temperature: float = 2.0, compression_ratio: float = 0.1):
        """
        初始化蒸馏模型
        
        Args:
            temperature: 蒸馏温度
            compression_ratio: 压缩比例
        """
        self.name = f"Distilled Model (ratio={compression_ratio})"
        self.temperature = temperature
        self.compression_ratio = compression_ratio
        
        # 模拟蒸馏模型：比MLP更小，但保留关键知识
        self.soft_q_table = np.zeros((10, 3))
        self.hard_q_table = np.zeros((10, 3))
        
        self.lr = 0.05  # 蒸馏模型学习率较慢
        self.gamma = 0.95
        self.epsilon = 0.2  # 蒸馏模型更保守
        
        # FLOPs: 约原始模型的10%
        self.flops_per_decision = 50000 * compression_ratio  # 假设原始50K FLOPs
        self.memory_mb = 1.0
    
    def choose_action(self, state: int) -> int:
        """选择动作（软决策）"""
        if np.random.random() < self.epsilon:
            return np.random.randint(3)
        
        # 软最大化（蒸馏温度）
        logits = self.soft_q_table[state] / self.temperature
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        
        return np.random.choice(3, p=probs)
    
    def learn(self, 
              state: int, 
              action: int, 
              reward: float, 
              next_state: int,
              teacher_action: int = None):
        """蒸馏学习"""
        # 硬标签学习
        current_q = self.hard_q_table[state, action]
        max_next = np.max(self.hard_q_table[next_state])
        self.hard_q_table[state, action] = current_q + self.lr * (reward + self.gamma * max_next - current_q)
        
        # 软标签学习（蒸馏损失）
        if teacher_action is not None:
            # 软目标
            for a in range(3):
                if a == teacher_action:
                    self.soft_q_table[state, a] += self.lr * 0.5
                else:
                    self.soft_q_table[state, a] -= self.lr * 0.1
    
    def evaluate(self, n_episodes: int = 5000, verbose: bool = True) -> BaselineResult:
        """评估蒸馏模型"""
        if verbose:
            print(f"\n评估 {self.name}...")
        
        env = SimpleACEnv(render_mode=None)
        
        accuracies = []
        rewards = []
        convergence_ep = None
        
        for episode in range(n_episodes):
            state, _ = env.reset()
            total_reward = 0
            correct = 0
            steps = 0
            done = False
            
            while not done:
                action = self.choose_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                is_correct = (action == info['target_action'])
                if is_correct:
                    correct += 1
                
                self.learn(state, action, reward, next_state, info['target_action'])
                
                total_reward += reward
                state = next_state
                steps += 1
            
            accuracy = correct / steps if steps > 0 else 0
            accuracies.append(accuracy)
            rewards.append(total_reward)
            
            if convergence_ep is None and accuracy >= 0.75:
                convergence_ep = episode
        
        final_acc = np.mean(accuracies[-100:]) if len(accuracies) >= 100 else np.mean(accuracies)
        
        # Symbolic Load
        n_symbols = 8  # 蒸馏保留更多隐式特征
        flops = self.flops_per_decision
        symbolic_load = (n_symbols / flops) * 1e6
        
        if verbose:
            print(f"  准确率: {final_acc*100:.1f}%")
            print(f"  收敛步数: {convergence_ep if convergence_ep else '未收敛'}")
            print(f"  Symbolic Load: {symbolic_load:.1f}")
            print(f"  FLOPs: {flops}")
        
        return BaselineResult(
            name=self.name,
            accuracy=final_acc,
            symbolic_load=symbolic_load,
            flops=flops,
            memory_mb=self.memory_mb,
            convergence_episodes=convergence_ep if convergence_ep else n_episodes,
            reward=np.mean(rewards)
        )


def run_baseline_comparison(episodes: int = 5000, save_results: bool = True):
    """运行所有基线对比"""
    print("=" * 70)
    print("NeuroSymbolic-Edge 基线对比实验")
    print("=" * 70)
    
    results = []
    
    # 1. 纯规则系统
    rule_system = PureRuleSystem()
    results.append(rule_system.evaluate(n_episodes=1000, verbose=True))
    
    # 2. 小型神经网络
    mlp = SmallNeuralNetwork(hidden_size=16)
    results.append(mlp.evaluate(n_episodes=episodes, verbose=True))
    
    # 3. 蒸馏模型
    distilled = DistilledModel(compression_ratio=0.1)
    results.append(distilled.evaluate(n_episodes=episodes, verbose=True))
    
    # 打印对比表格
    print("\n" + "=" * 70)
    print("基线对比结果")
    print("=" * 70)
    print(f"{'系统':<25} | {'准确率':>10} | {'Symbolic Load':>12} | {'FLOPs':>10} | {'内存(MB)':>8}")
    print("-" * 70)
    
    for r in results:
        print(f"{r.name:<25} | {r.accuracy*100:>9.1f}% | {r.symbolic_load:>12.1f} | {r.flops:>10.0f} | {r.memory_mb:>8.1f}")
    
    print("=" * 70)
    
    # 绘制对比图
    if save_results:
        plot_comparison(results)
    
    return results


def plot_comparison(results: List[BaselineResult], save_dir: str = "results"):
    """绘制基线对比图"""
    os.makedirs(save_dir, exist_ok=True)
    
    names = [r.name for r in results]
    accuracies = [r.accuracy * 100 for r in results]
    symbolic_loads = [r.symbolic_load for r in results]
    flops = [r.flops for r in results]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Baseline Comparison: NeuroSymbolic-Edge', fontsize=14, fontweight='bold')
    
    # 1. 准确率对比
    ax1 = axes[0, 0]
    colors = ['green', 'blue', 'orange']
    bars = ax1.bar(names, accuracies, color=colors, alpha=0.7, edgecolor='black')
    ax1.axhline(y=75, color='red', linestyle='--', alpha=0.7, label='Target (75%)')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Accuracy Comparison')
    ax1.set_ylim(0, 100)
    for bar, acc in zip(bars, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Symbolic Load 对比
    ax2 = axes[0, 1]
    bars = ax2.bar(names, symbolic_loads, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Symbolic Load')
    ax2.set_title('Symbolic Load Comparison')
    for bar, sl in zip(bars, symbolic_loads):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{sl:.1f}', ha='center', va='bottom', fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. FLOPs 对比（对数刻度）
    ax3 = axes[1, 0]
    bars = ax3.bar(names, flops, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_ylabel('FLOPs (log scale)')
    ax3.set_title('Computational Cost Comparison')
    ax3.set_yscale('log')
    for bar, f in zip(bars, flops):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                f'{f:.0f}', ha='center', va='bottom', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. 综合雷达图
    ax4 = axes[1, 1]
    # 归一化指标
    metrics = ['Accuracy', 'SL', 'Efficiency', 'Speed']
    
    # 计算归一化值（0-1）
    norm_acc = [a / 100 for a in accuracies]
    norm_sl = [s / max(symbolic_loads) for s in symbolic_loads]
    norm_eff = [1 - min(f / max(flops), 1) for f in flops]  # 效率 = 1/归一化FLOPs
    norm_speed = [1 - min(c / 5000, 1) for c in [r.convergence_episodes for r in results]]  # 速度 = 1/收敛步数
    
    x = np.arange(len(metrics))
    width = 0.25
    
    for i, (name, vals) in enumerate(zip(names, [norm_acc, norm_sl, norm_eff, norm_speed])):
        ax4.bar(x + i*width, vals, width, label=name, color=colors[i], alpha=0.7)
    
    ax4.set_ylabel('Normalized Score')
    ax4.set_title('Multi-Metric Comparison')
    ax4.set_xticks(x + width)
    ax4.set_xticklabels(metrics)
    ax4.legend(loc='upper right', fontsize=8)
    ax4.set_ylim(0, 1.2)
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "baseline_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n对比图已保存至: {save_path}")
    
    # 保存结果到JSON
    results_dict = {
        'baselines': [
            {
                'name': r.name,
                'accuracy': r.accuracy,
                'symbolic_load': r.symbolic_load,
                'flops': r.flops,
                'memory_mb': r.memory_mb,
                'convergence_episodes': r.convergence_episodes,
                'reward': r.reward
            }
            for r in results
        ],
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    json_path = os.path.join(save_dir, "baseline_results.json")
    with open(json_path, 'w') as f:
        json.dump(results_dict, f, indent=2)
    print(f"结果已保存至: {json_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="NeuroSymbolic-Edge 基线对比实验"
    )
    parser.add_argument(
        '--baseline', type=str, default='all',
        choices=['rule', 'mlp', 'distilled', 'all'],
        help='选择要运行的基线'
    )
    parser.add_argument(
        '--episodes', type=int, default=5000,
        help='训练/评估步数'
    )
    parser.add_argument(
        '--save-results', action='store_true',
        help='保存结果'
    )
    parser.add_argument(
        '--no-plot', action='store_true',
        help='不显示图表'
    )
    
    args = parser.parse_args()
    
    if args.baseline == 'all' or args.baseline == 'rule':
        rule_system = PureRuleSystem()
        rule_system.evaluate(n_episodes=1000)
    
    if args.baseline == 'all' or args.baseline == 'mlp':
        mlp = SmallNeuralNetwork(hidden_size=16)
        mlp.evaluate(n_episodes=args.episodes)
    
    if args.baseline == 'all' or args.baseline == 'distilled':
        distilled = DistilledModel(compression_ratio=0.1)
        distilled.evaluate(n_episodes=args.episodes)
    
    if args.baseline == 'all':
        results = run_baseline_comparison(args.episodes, args.save_results)
    
    if not args.no_plot and args.baseline == 'all':
        pass  # 已在run_baseline_comparison中绘制


if __name__ == "__main__":
    main()
