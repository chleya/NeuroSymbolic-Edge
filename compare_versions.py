"""
Quick Comparison: Old vs New (Enhanced) Version
Compare Euclidean matching vs Gaussian Kernel matching
"""

import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, 'F:/NeuroSymbolic-Edge')

from experiments.minimal_demo.env import SimpleACEnv


class OldStyleAgent:
    """旧版本：简单欧氏距离匹配"""
    
    def __init__(self):
        self.q_table = np.zeros((10, 3))
        self.lr = 0.1
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.995
        
        # 简单符号原型
        self.prototypes = None
        self.n_symbols = 6
    
    def match(self, state):
        """欧氏距离匹配"""
        if self.prototypes is None:
            return 0
        
        temp = state // 2
        person = state % 2
        feature = np.zeros(8)
        feature[temp] = 1.0
        feature[5 + person] = 1.0
        feature[7] = temp / 4.0
        
        # 简单距离
        dist = np.sum((self.prototypes - feature) ** 2, axis=1)
        return np.argmin(dist)
    
    def choose_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            return np.random.randint(3)
        return np.argmax(self.q_table[state])
    
    def learn(self, state, action, reward, next_state):
        current_q = self.q_table[state, action]
        max_next = np.max(self.q_table[next_state])
        self.q_table[state, action] = current_q + self.lr * (reward + self.gamma * max_next - current_q)
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class NewStyleAgent:
    """新版本：高斯核匹配"""
    
    def __init__(self):
        from core.symbol_matcher import GaussianSymbolMatcher
        
        self.q_table = np.zeros((10, 3))
        self.lr = 0.1
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.995
        
        self.matcher = GaussianSymbolMatcher(feature_dim=8, gamma=None)
    
    def choose_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            return np.random.randint(3)
        return np.argmax(self.q_table[state])
    
    def learn(self, state, action, reward, next_state):
        current_q = self.q_table[state, action]
        max_next = np.max(self.q_table[next_state])
        self.q_table[state, action] = current_q + self.lr * (reward + self.gamma * max_next - current_q)
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def run_trial(AgentClass, n_episodes=2000, seed=42, name="Agent"):
    """运行单次实验"""
    np.random.seed(seed)
    env = SimpleACEnv(render_mode=None)
    agent = AgentClass()
    
    # 初始化（旧版本：随机原型；新版本：聚类）
    features = []
    for _ in range(200):
        state, _ = env.reset()
        temp = state // 2
        person = state % 2
        feature = np.zeros(8)
        feature[temp] = 1.0
        feature[5 + person] = 1.0
        feature[7] = temp / 4.0
        features.append(feature)
        env.step(np.random.randint(3))
    
    if hasattr(agent, 'match') and not hasattr(agent, 'matcher'):
        # 旧版本：随机原型
        agent.prototypes = np.random.randn(6, 8) * 0.5
    elif hasattr(agent, 'matcher'):
        # 新版本：高斯核聚类
        agent.matcher.fit(np.array(features), n_symbols=6)
    
    accuracies = []
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        correct = 0
        steps = 0
        done = False
        
        while not done:
            action = agent.choose_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            if action == info['target_action']:
                correct += 1
            
            agent.learn(state, action, reward, next_state)
            
            state = next_state
            steps += 1
        
        accuracy = correct / steps if steps > 0 else 0
        accuracies.append(accuracy)
        
        agent.decay_epsilon()
        
        if (episode + 1) % 500 == 0:
            recent_acc = np.mean(accuracies[-100:])
            print(f"  {name} Ep {episode+1}: Acc={recent_acc*100:.1f}%")
    
    return accuracies


def main():
    print("=" * 60)
    print("Quick Comparison: Old vs New (Enhanced) Version")
    print("=" * 60)
    print()
    
    n_episodes = 2000
    seeds = [42, 123, 456]
    
    old_results = []
    new_results = []
    
    for seed in seeds:
        print(f"\nSeed {seed}:")
        print("-" * 40)
        
        # 旧版本
        print("Running Old Version (Euclidean)...")
        old_acc = run_trial(OldStyleAgent, n_episodes, seed, "Old")
        old_results.append(old_acc)
        
        # 新版本
        print("Running New Version (Gaussian)...")
        new_acc = run_trial(NewStyleAgent, n_episodes, seed, "New")
        new_results.append(new_acc)
    
    # 汇总结果
    print()
    print("=" * 60)
    print("Results Summary")
    print("=" * 60)
    
    # 计算平均值
    old_avg = np.mean(old_results, axis=0)
    new_avg = np.mean(new_results, axis=0)
    
    final_old = np.mean([r[-100:] for r in old_results], axis=0).mean() * 100
    final_new = np.mean([r[-100:] for r in new_results], axis=0).mean() * 100
    
    print(f"\nFinal Accuracy (last 100 episodes, avg over seeds):")
    print(f"  Old Version (Euclidean): {final_old:.1f}%")
    print(f"  New Version (Gaussian):  {final_new:.1f}%")
    
    improvement = final_new - final_old
    print(f"\n  Improvement: {improvement:+.1f}%")
    
    # 绘图对比
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 学习曲线
    ax1 = axes[0]
    episodes = list(range(n_episodes))
    ax1.plot(episodes, [a * 100 for a in old_avg], 'b-', linewidth=2, label='Old (Euclidean)')
    ax1.plot(episodes, [a * 100 for a in new_avg], 'r-', linewidth=2, label='New (Gaussian)')
    ax1.axhline(y=75, color='green', linestyle='--', alpha=0.7, label='Target (75%)')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Learning Curve Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # 最终准确率对比
    ax2 = axes[1]
    x = ['Old\n(Euclidean)', 'New\n(Gaussian)']
    y = [final_old, final_new]
    colors = ['blue', 'red']
    bars = ax2.bar(x, y, color=colors, alpha=0.7, edgecolor='black')
    ax2.axhline(y=75, color='green', linestyle='--', alpha=0.7, label='Target')
    ax2.set_ylabel('Final Accuracy (%)')
    ax2.set_title('Final Accuracy Comparison')
    ax2.set_ylim(0, 100)
    for bar, val in zip(bars, y):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('results/old_vs_new_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\nComparison chart saved to: results/old_vs_new_comparison.png")
    
    plt.show()
    
    return {
        'old_final': final_old,
        'new_final': final_new,
        'improvement': improvement
    }


if __name__ == "__main__":
    main()
