"""
Symbol Drift Test - 符号漂移失控实验

测试目的：展示系统在环境规则突变时的行为，证明符号不是魔法

实验设置：
- 阶段1（0-1000步）：正常规则 "暗+人 → 开灯"
- 阶段2（1000-2000步）：规则反转 "暗+人 → 不开灯"
- 不重置符号原型，不下发新符号

预期结果：
- 突变瞬间：短期混乱
- 适应期：局部节点分歧
- 稳定后：新规则收敛

运行方式：
    python experiments/minimal_demo/symbol_drift_test.py --episodes 2000 --seed 42
"""

import sys
import os
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from experiments.minimal_demo.env import SimpleACEnv


class SymbolDriftEnv(SimpleACEnv):
    """
    可变规则环境 - 用于测试符号漂移
    
    规则可以动态改变，测试系统适应性
    """
    
    def __init__(self, render_mode: str = 'human'):
        super().__init__(render_mode)
        self.rule_change_step = None
        self.current_rule_version = 0
    
    def set_rule_version(self, version: int):
        """设置规则版本（0=原始规则，1=反转规则）"""
        self.current_rule_version = version
        self._update_target_policy()
    
    def _update_target_policy(self):
        """根据规则版本更新目标策略"""
        if self.current_rule_version == 0:
            # 原始规则：热+有人 → 开
            for temp in range(5):
                for person in range(2):
                    state = temp * 2 + person
                    if person == 1 and temp >= 3:  # 热+有人
                        self._target_policy[state] = 1  # 开
                    else:
                        self._target_policy[state] = 0  # 关
        else:
            # 反转规则：热+有人 → 不开（关）
            for temp in range(5):
                for person in range(2):
                    state = temp * 2 + person
                    self._target_policy[state] = 0  # 全部关掉


class SymbolDriftAgent:
    """
    符号学习智能体（简化版，用于漂移测试）
    """
    
    def __init__(self, n_actions: int = 3, learning_rate: float = 0.1, gamma: float = 0.95):
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = gamma
        self.q_table = np.zeros((10, n_actions))
        self.epsilon = 0.1
    
    def choose_action(self, state: int) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.q_table[state])
    
    def learn(self, state: int, action: int, reward: float, next_state: int):
        current_q = self.q_table[state, action]
        max_next = np.max(self.q_table[next_state])
        self.q_table[state, action] = current_q + self.lr * (reward + self.gamma * max_next - current_q)


def run_drift_test(args):
    """运行符号漂移测试"""
    print("=" * 60)
    print("Symbol Drift Test - 符号漂移失控实验")
    print("=" * 60)
    print(f"总步数: {args.episodes}")
    print(f"规则突变点: 第 {args.change_point} 步")
    print(f"随机种子: {args.seed}")
    print("=" * 60)
    
    np.random.seed(args.seed)
    
    # 创建环境和智能体
    env = SymbolDriftEnv(render_mode='human' if args.render else None)
    agent = SymbolDriftAgent(n_actions=3, learning_rate=0.1, gamma=0.95)
    
    # 记录
    accuracies = []
    rewards = []
    phases = []
    rule_versions = []
    
    start_time = time.time()
    
    for episode in range(args.episodes):
        state, _ = env.reset()
        total_reward = 0
        correct = 0
        steps = 0
        done = False
        
        # 检查是否到达规则突变点
        if episode == args.change_point and env.rule_change_step is None:
            env.rule_change_step = episode
            env.set_rule_version(1)  # 反转规则
            rule_versions.append(episode)
            print(f"\n{'='*40}")
            print(f"⚠️  规则在第 {episode} 步突变！")
            print(f"原始规则 → 反转规则")
            print(f"{'='*40}\n")
        
        while not done:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            is_correct = (action == info['target_action'])
            if is_correct:
                correct += 1
            
            agent.learn(state, action, reward, next_state)
            
            total_reward += reward
            state = next_state
            steps += 1
        
        accuracy = correct / steps if steps > 0 else 0
        accuracies.append(accuracy)
        rewards.append(total_reward)
        phases.append('normal' if episode < args.change_point else 'drift')
        
        # 打印进度
        if (episode + 1) % 200 == 0 or episode == 0:
            recent_acc = np.mean(accuracies[-200:]) if len(accuracies) >= 200 else np.mean(accuracies)
            phase = "正常" if episode < args.change_point else "突变后"
            print(f"Episode {episode + 1:4d}/{args.episodes} | "
                  f"Phase: {phase:6s} | "
                  f"Acc: {recent_acc*100:5.1f}% | "
                  f"Reward: {np.mean(rewards[-200:]):.1f}")
    
    elapsed_time = time.time() - start_time
    
    # 打印结果
    print("\n" + "=" * 60)
    print("实验结果")
    print("=" * 60)
    
    # 突变前后对比
    before_drift = accuracies[:args.change_point]
    after_drift = accuracies[args.change_point:]
    
    print(f"突变前 (0-{args.change_point}步):")
    print(f"  平均准确率: {np.mean(before_drift)*100:.1f}%")
    print(f"  最大准确率: {np.max(before_drift)*100:.1f}%")
    
    print(f"\n突变后 ({args.change_point}-{args.episodes}步):")
    print(f"  平均准确率: {np.mean(after_drift)*100:.1f}%")
    print(f"  最大准确率: {np.max(after_drift)*100:.1f}%")
    print(f"  恢复时间: 约 {len(after_drift) - np.argmax(after_drift)} 步达到最高")
    
    accuracy_drop = np.mean(before_drift) - np.mean(after_drift)
    print(f"\n准确率下降: {accuracy_drop*100:.1f}%")
    
    if np.mean(after_drift) > 0.7:
        print("\n✅ 系统成功适应规则变化！")
    elif np.mean(after_drift) > 0.4:
        print("\n⚠️ 系统部分适应，但性能下降明显")
    else:
        print("\n❌ 系统未能适应规则变化，需要干预")
    
    # 绘制结果
    if not args.no_plot:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. 准确率曲线
        ax1 = axes[0, 0]
        ax1.plot(accuracies, 'b-', alpha=0.7, label='Accuracy')
        ax1.axvline(x=args.change_point, color='r', linestyle='--', label='Rule Change')
        ax1.set_title('Accuracy Over Time')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 奖励曲线
        ax2 = axes[0, 1]
        ax2.plot(rewards, 'g-', alpha=0.7)
        ax2.axvline(x=args.change_point, color='r', linestyle='--', label='Rule Change')
        ax2.set_title('Reward Over Time')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Reward')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 突变前后对比柱状图
        ax3 = axes[1, 0]
        x = ['Before Drift', 'After Drift']
        y = [np.mean(before_drift)*100, np.mean(after_drift)*100]
        bars = ax3.bar(x, y, color=['green', 'red'], alpha=0.7)
        ax3.set_ylabel('Accuracy (%)')
        ax3.set_title('Performance Comparison')
        ax3.set_ylim(0, 100)
        for bar, val in zip(bars, y):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'{val:.1f}%', ha='center', va='bottom')
        
        # 4. 滑动窗口准确率
        ax4 = axes[1, 1]
        window = 50
        sliding_acc = [np.mean(accuracies[max(0,i-window):i+1]) for i in range(len(accuracies))]
        ax4.plot(sliding_acc, 'purple', linewidth=2)
        ax4.axvline(x=args.change_point, color='r', linestyle='--', label='Rule Change')
        ax4.set_title(f'Sliding Window Accuracy (window={window})')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Accuracy')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if args.save_results:
            results_dir = Path("results")
            results_dir.mkdir(exist_ok=True)
            save_path = results_dir / "symbol_drift_results.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n图表已保存至: {save_path}")
        
        plt.show()
    
    return {
        'before_drift_acc': np.mean(before_drift),
        'after_drift_acc': np.mean(after_drift),
        'accuracy_drop': accuracy_drop,
        'recovery_steps': len(after_drift) - np.argmax(after_drift),
        'elapsed_time': elapsed_time
    }


def main():
    parser = argparse.ArgumentParser(
        description="Symbol Drift Test - 符号漂移失控实验"
    )
    parser.add_argument(
        '--episodes', type=int, default=2000,
        help='总步数 (默认: 2000)'
    )
    parser.add_argument(
        '--change-point', type=int, default=1000,
        help='规则突变点 (默认: 1000)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='随机种子 (默认: 42)'
    )
    parser.add_argument(
        '--render', action='store_true',
        help='启用渲染模式'
    )
    parser.add_argument(
        '--no-plot', action='store_true',
        help='不显示图表'
    )
    parser.add_argument(
        '--save-results', action='store_true',
        help='保存结果'
    )
    
    args = parser.parse_args()
    run_drift_test(args)


if __name__ == "__main__":
    main()
