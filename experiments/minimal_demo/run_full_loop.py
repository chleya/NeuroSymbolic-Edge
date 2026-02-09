"""
Minimal Demo: 智能空调符号学习完整闭环 (Enhanced)
NeuroSymbolic-Edge - Full Loop Demo with Gaussian Symbol Matching

新增功能：
- 高斯核符号匹配 (Gaussian kernel similarity)
- 自动 gamma 估计 (Median heuristic)
- 精确 FLOPs 估算

运行方式：
    python experiments/minimal_demo/run_full_loop.py --episodes 5000
    python experiments/minimal_demo/run_full_loop.py --episodes 5000 --save-results
"""

import sys
import os
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 添加项目根目录
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from experiments.minimal_demo.env import SimpleACEnv
from core.symbol_matcher import GaussianSymbolMatcher
from core.gamma_estimator import AdaptiveGamma
from evaluation.model_size import (
    ModelSizeEstimator, 
    calculate_symbolic_load,
    estimate_complexity_for_config
)


class NeuroSymbolicAgent:
    """神经符号融合智能体（增强版：高斯核匹配）"""
    
    def __init__(self, 
                 n_actions: int = 3,
                 max_symbols: int = 10,
                 feature_dim: int = 8,
                 learning_rate: float = 0.1,
                 gamma: float = 0.95,
                 epsilon: float = 1.0,
                 epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.1,
                 auto_gamma: bool = True,
                 gamma_value: float = None):
        """
        初始化
        
        Args:
            n_actions: 动作数量
            max_symbols: 最大符号数
            feature_dim: 特征维度
            learning_rate: 学习率
            gamma: 折扣因子
            epsilon: 探索率
            epsilon_decay: 探索率衰减
            epsilon_min: 最小探索率
            auto_gamma: 是否自动估计 gamma
            gamma_value: 指定的 gamma 值（None=自动）
        """
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.feature_dim = feature_dim
        
        # 高斯核符号匹配器
        self.matcher = GaussianSymbolMatcher(
            feature_dim=feature_dim,
            gamma=gamma_value  # None=自动估计
        )
        
        # 自适应 gamma 调整器
        if auto_gamma:
            self.adaptive_gamma = AdaptiveGamma(
                initial_gamma=gamma_value if gamma_value else 1.0,
                adjustment_rate=0.02,
                window_size=50
            )
        else:
            self.adaptive_gamma = None
        
        # Q表
        self.q_table = np.zeros((10, n_actions))
        
        # 特征历史（用于初始化原型）
        self.feature_history = []
        
        # 历史记录
        self.symbol_count_history = []
        self.binding_history = []
        self.gamma_history = []
        
        # 模型大小估算器
        self.size_estimator = ModelSizeEstimator(
            feature_dim=feature_dim,
            n_actions=n_actions
        )
    
    def initialize_symbols(self, features: np.ndarray, n_symbols: int):
        """初始化符号原型"""
        # 记录特征
        self.feature_history.extend(features.tolist())
        
        # 用高斯匹配器初始化原型
        self.matcher.fit(np.array(features), n_symbols)
        
        # 更新 gamma 历史
        if self.matcher.gamma:
            self.gamma_history.append(self.matcher.gamma)
    
    def encode_state(self, state: int, info: dict) -> np.ndarray:
        """
        将状态编码为特征向量
        
        Args:
            state: 状态编号 (0-9)
            info: 环境信息
            
        Returns:
            特征向量
        """
        temp = state // 2  # 温度级别 0-4
        person = state % 2  # 人员 0-1
        
        # 特征 = one-hot(温度) + 人员
        feature = np.zeros(self.feature_dim)
        feature[temp] = 1.0  # 温度 one-hot
        feature[5 + person] = 1.0  # 人员
        feature[7] = temp / 4.0  # 归一化温度
        
        return feature
    
    def choose_action(self, state: int, training: bool = True) -> int:
        """选择动作"""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.q_table[state])
    
    def learn(self, state: int, action: int, reward: float, next_state: int):
        """Q-learning 更新"""
        current_q = self.q_table[state, action]
        max_next = np.max(self.q_table[next_state])
        new_q = current_q + self.lr * (reward + self.gamma * max_next - current_q)
        self.q_table[state, action] = new_q
    
    def update(self, state: int, action: int, reward: float, 
               next_state: int, accuracy: float):
        """综合更新"""
        # Q学习
        self.learn(state, action, reward, next_state)
        
        # 更新 gamma（如果启用）
        if self.adaptive_gamma:
            new_gamma = self.adaptive_gamma.update(accuracy)
            self.matcher.gamma = new_gamma
            self.gamma_history.append(new_gamma)
    
    def decay_epsilon(self):
        """衰减探索率"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def record_stats(self):
        """记录统计"""
        # 符号数 = 匹配器中的原型数
        n_symbols = self.matcher.n_symbols if self.matcher.prototypes is not None else 0
        self.symbol_count_history.append(n_symbols)
        
        # 简化：绑定强度 = 1.0（高斯相似度本身已归一化）
        self.binding_history.append([1.0] * max(1, n_symbols))
    
    def get_model_size(self) -> dict:
        """获取模型大小"""
        n_symbols = self.matcher.n_symbols if self.matcher.prototypes is not None else 6
        size = self.size_estimator.estimate_full_system(n_symbols, n_states=10)
        sl = calculate_symbolic_load(n_symbols, size.flops)
        
        return {
            'flops': size.flops,
            'memory_bytes': size.memory_bytes,
            'symbolic_load': sl,
            'n_symbols': n_symbols
        }
    
    def get_info(self) -> dict:
        return {
            'epsilon': self.epsilon,
            'n_symbols': self.matcher.n_symbols if self.matcher.prototypes else 0,
            'gamma': self.matcher.gamma if self.matcher.gamma else 0
        }


def run_experiment(args):
    """运行实验"""
    print("=" * 60)
    print("NeuroSymbolic-Edge - 智能空调符号学习 Demo (Enhanced)")
    print("=" * 60)
    print(f"最大步数: {args.episodes}")
    print(f"随机种子: {args.seed}")
    print(f"高斯核匹配: 启用")
    print(f"自动 gamma: 启用")
    print("=" * 60)
    
    np.random.seed(args.seed)
    
    # 创建环境和智能体
    env = SimpleACEnv(render_mode='human' if args.render else None)
    
    agent = NeuroSymbolicAgent(
        n_actions=3,
        max_symbols=10,
        feature_dim=8,
        learning_rate=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.1,
        auto_gamma=True,
        gamma_value=None  # 自动估计
    )
    
    # 记录
    episode_rewards = []
    episode_accuracies = []
    symbolic_loads = []
    n_symbols_history = []
    model_sizes = []
    
    start_time = time.time()
    
    # 收集初始特征
    print("\n初始化符号原型...")
    init_features = []
    for _ in range(200):  # 收集200个特征
        state, _ = env.reset()
        temp = state // 2
        person = state % 2
        feature = np.zeros(8)
        feature[temp] = 1.0
        feature[5 + person] = 1.0
        feature[7] = temp / 4.0
        init_features.append(feature)
        
        # 随机动作收集经验
        action = np.random.randint(3)
        env.step(action)
    
    # 初始化符号
    agent.initialize_symbols(np.array(init_features), n_symbols=6)
    print(f"符号初始化完成: {agent.matcher.n_symbols} 个符号, gamma={agent.matcher.gamma:.4f}")
    
    # 训练循环
    for episode in range(args.episodes):
        state, _ = env.reset()
        total_reward = 0
        correct = 0
        steps = 0
        done = False
        
        while not done:
            action = agent.choose_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            is_correct = (action == info['target_action'])
            if is_correct:
                correct += 1
            
            # 计算准确率用于 gamma 调整
            acc = correct / (steps + 1) if steps + 1 > 0 else 0
            
            # 更新
            agent.update(state, action, reward, next_state, acc)
            
            total_reward += reward
            state = next_state
            steps += 1
            
            if args.render and steps % 10 == 0:
                env.render()
        
        # 更新 epsilon
        agent.decay_epsilon()
        agent.record_stats()
        
        # 计算准确率
        accuracy = correct / steps if steps > 0 else 0
        episode_rewards.append(total_reward)
        episode_accuracies.append(accuracy)
        
        # 模型大小和 Symbolic Load
        model_info = agent.get_model_size()
        symbolic_loads.append(model_info['symbolic_load'])
        n_symbols_history.append(model_info['n_symbols'])
        model_sizes.append(model_info)
        
        # 打印进度
        if (episode + 1) % 100 == 0 or episode == 0:
            recent_acc = np.mean(episode_accuracies[-100:]) if len(episode_accuracies) >= 100 else np.mean(episode_accuracies)
            recent_sl = np.mean(symbolic_loads[-100:]) if len(symbolic_loads) >= 100 else np.mean(symbolic_loads)
            current_gamma = agent.matcher.gamma if agent.matcher.gamma else 0
            
            print(f"Episode {episode + 1:5d}/{args.episodes} | "
                  f"Acc: {recent_acc*100:5.1f}% | "
                  f"SL: {recent_sl:6.1f} | "
                  f"Symbols: {model_info['n_symbols']} | "
                  f"γ: {current_gamma:.4f} | "
                  f"ε: {agent.epsilon:.3f}")
    
    elapsed_time = time.time() - start_time
    
    # 最终结果
    print("\n" + "=" * 60)
    print("实验完成！")
    print("=" * 60)
    
    final_acc = np.mean(episode_accuracies[-100:])
    final_sl = np.mean(symbolic_loads[-100:])
    final_n_symbols = np.mean(n_symbols_history[-100:])
    
    print(f"总耗时: {elapsed_time:.1f} 秒")
    print(f"最终准确率: {final_acc*100:.1f}%")
    print(f"平均 Symbolic Load: {final_sl:.1f}")
    print(f"活跃符号数: {final_n_symbols:.1f}")
    print(f"平均 FLOPs: {np.mean([m['flops'] for m in model_sizes]):.0f}")
    
    # 绘制结果
    if not args.no_plot:
        plot_results(
            episode_rewards,
            episode_accuracies,
            symbolic_loads,
            n_symbols_history,
            agent.gamma_history,
            args.save_results
        )
    
    # 保存数据
    if args.save_results:
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        np.savez(
            results_dir / "enhanced_experiment_results.npz",
            accuracies=episode_accuracies,
            rewards=episode_rewards,
            symbolic_loads=symbolic_loads,
            n_symbols=n_symbols_history
        )
        print(f"\n结果已保存至: results/enhanced_experiment_results.npz")
    
    return {
        'final_accuracy': final_acc,
        'final_symbolic_load': final_sl,
        'n_symbols': final_n_symbols,
        'elapsed_time': elapsed_time
    }


def plot_results(rewards, accuracies, symbolic_loads, n_symbols, gamma_history, save=False):
    """绘制结果"""
    os.makedirs("results", exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('NeuroSymbolic-Edge Training Results (Gaussian Kernel)', fontsize=14, fontweight='bold')
    
    episodes = list(range(len(accuracies)))
    
    # 1. 准确率曲线
    ax1 = axes[0, 0]
    ax1.plot(episodes, [a * 100 for a in accuracies], 'b-', linewidth=2, alpha=0.7, label='Accuracy')
    
    window = min(100, len(accuracies) // 10)
    if window > 0:
        sliding = np.convolve(accuracies, np.ones(window)/window, mode='valid')
        ax1.plot(range(window-1, len(accuracies)), [a * 100 for a in sliding], 'r-', 
                linewidth=2, label=f'Sliding Mean (w={window})')
    
    ax1.axhline(y=75, color='green', linestyle='--', alpha=0.7, label='Target (75%)')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Learning Curve: Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # 2. Symbolic Load 曲线
    ax2 = axes[0, 1]
    ax2.plot(episodes, symbolic_loads, 'r-', linewidth=2)
    ax2.axhline(y=50, color='green', linestyle='--', alpha=0.7, label='Target (>50)')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Symbolic Load')
    ax2.set_title('Symbolic Load Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 累计奖励
    ax3 = axes[1, 0]
    ax3.plot(episodes, np.cumsum(rewards), 'g-', linewidth=2)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Cumulative Reward')
    ax3.set_title('Cumulative Reward Over Time')
    ax3.grid(True, alpha=0.3)
    
    # 4. 符号数量和 Gamma
    ax4 = axes[1, 1]
    ax4_twin = ax4.twinx()
    
    line1, = ax4.plot(episodes, n_symbols, 'purple', linewidth=2, label='Symbols')
    line2, = ax4_twin.plot(episodes, gamma_history, 'orange', linewidth=2, label='Gamma')
    
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Number of Symbols', color='purple')
    ax4_twin.set_ylabel('Gamma', color='orange')
    ax4.set_title('Symbols and Gamma Over Time')
    ax4.tick_params(axis='y', labelcolor='purple')
    ax4_twin.tick_params(axis='y', labelcolor='orange')
    
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax4.legend(lines, labels, loc='upper left')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = "results/enhanced_training_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存至: {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="NeuroSymbolic-Edge 智能空调 Demo (Enhanced)"
    )
    parser.add_argument(
        '--episodes', type=int, default=5000,
        help='最大训练步数 (默认: 5000)'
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
        help='不显示学习曲线图'
    )
    parser.add_argument(
        '--save-results', action='store_true',
        help='保存结果到 results/'
    )
    
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
