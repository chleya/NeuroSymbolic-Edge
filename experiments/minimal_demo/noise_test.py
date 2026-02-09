"""
Noise Robustness Test - 噪声鲁棒性测试 (增强版)

支持两种匹配器对比：
- euclidean: 简单欧氏距离匹配
- gaussian: 高斯核匹配（自动gamma估计）

实验设置：
- 噪声水平：0%, 5%, 10%, 15%, 20%, 25%, 30%
- 测量指标：准确率、收敛速度、稳定性

运行方式（对比实验）：
```bash
# 欧氏距离版本
python experiments/minimal_demo/noise_test.py --matcher euclidean --noise-levels 0,5,10,15,20,25 --episodes 500 --runs 3 --seed 42 --output-dir results/noise_euclidean

# 高斯核版本
python experiments/minimal_demo/noise_test.py --matcher gaussian --noise-levels 0,5,10,15,20,25 --episodes 500 --runs 3 --seed 42 --output-dir results/noise_gaussian
```
"""

import sys
import os
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from experiments.minimal_demo.env import SimpleACEnv


class NoisyACEnv(SimpleACEnv):
    """带噪声的智能空调环境"""
    
    def __init__(self, 
                 render_mode: str = 'human',
                 noise_level: float = 0.0):
        super().__init__(render_mode)
        self.noise_level = noise_level
    
    def set_noise_level(self, level: float):
        """设置噪声水平"""
        self.noise_level = level
    
    def _get_obs(self) -> int:
        """获取带噪声的观察"""
        temp = self._temperature + np.random.normal(0, self.noise_level)
        person = self._person_present + np.random.normal(0, self.noise_level)
        
        temp = np.clip(round(temp), 0, self.temperature_levels - 1)
        person = 1 if person >= 0.5 else 0
        
        return temp * 2 + person


@dataclass
class NoiseTestResult:
    """噪声测试结果"""
    noise_level: float
    mean_accuracy: float
    std_accuracy: float
    mean_reward: float
    final_accuracy: float
    converged: bool
    convergence_episode: int
    accuracy_history: list  # 新增：记录准确率历史


class GaussianMatcher:
    """高斯核匹配器"""
    
    def __init__(self, feature_dim: int = 8, gamma: Optional[float] = None):
        self.feature_dim = feature_dim
        self.gamma = gamma
        self.prototypes = None
        self.n_symbols = 0
    
    def fit(self, features: np.ndarray, n_symbols: int):
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=n_symbols, random_state=42, n_init=10)
        kmeans.fit(features)
        self.prototypes = kmeans.cluster_centers_
        self.n_symbols = n_symbols
        
        if self.gamma is None and len(features) >= n_symbols:
            # 中位启发式估计 gamma
            from scipy.spatial.distance import cdist
            distances = cdist(features, self.prototypes)
            median_dist = np.median(distances[distances > 0])
            if median_dist > 0:
                self.gamma = 1.0 / (median_dist ** 2)
            else:
                self.gamma = 1.0
    
    def match(self, features: np.ndarray) -> np.ndarray:
        """计算相似度"""
        if self.prototypes is None:
            return np.ones(6) / 6
        
        # 高斯核相似度
        diff = features[:, None, :] - self.prototypes[None, :, :]
        l2_sq = np.sum(diff ** 2, axis=-1)
        similarity = np.exp(-self.gamma * l2_sq)
        
        # 归一化
        similarity = similarity / (similarity.sum(axis=-1, keepdims=True) + 1e-10)
        
        return similarity
    
    def get_binding_strength(self, state: int) -> np.ndarray:
        """从状态获取绑定强度"""
        temp = state // 2
        person = state % 2
        feature = np.zeros(self.feature_dim)
        feature[temp] = 1.0
        feature[5 + person] = 1.0
        feature[7] = temp / 4.0
        
        return self.match(feature.reshape(1, -1)).flatten()


class EuclideanMatcher:
    """欧氏距离匹配器"""
    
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
    
    def match(self, features: np.ndarray) -> np.ndarray:
        """计算相似度（基于距离的倒数）"""
        if self.prototypes is None:
            return np.ones(6) / 6
        
        diff = features[:, None, :] - self.prototypes[None, :, :]
        dist_sq = np.sum(diff ** 2, axis=-1)
        
        # 距离转相似度
        similarity = 1.0 / (dist_sq + 1.0)
        similarity = similarity / (similarity.sum(axis=-1, keepdims=True) + 1e-10)
        
        return similarity
    
    def get_binding_strength(self, state: int) -> np.ndarray:
        """从状态获取绑定强度"""
        temp = state // 2
        person = state % 2
        feature = np.zeros(self.feature_dim)
        feature[temp] = 1.0
        feature[5 + person] = 1.0
        feature[7] = temp / 4.0
        
        return self.match(feature.reshape(1, -1)).flatten()


def run_noise_test(args):
    """运行噪声测试"""
    print("=" * 60)
    print(f"Noise Robustness Test - {args.matcher.upper()} Matcher")
    print("=" * 60)
    print(f"匹配器: {args.matcher}")
    print(f"噪声水平: {args.noise_levels}")
    print(f"每级别测试步数: {args.episodes}")
    print(f"重复次数: {args.runs}")
    print("=" * 60)
    
    noise_levels = [float(x) for x in args.noise_levels.split(',')]
    results: List[NoiseTestResult] = []
    
    for noise in noise_levels:
        print(f"\n{'='*40}")
        print(f"Testing Noise Level: {noise*100:.0f}%")
        print(f"{'='*40}")
        
        all_accuracies = []
        all_rewards = []
        convergences = []
        accuracy_histories = []
        
        for run in range(args.runs):
            np.random.seed(args.seed + run)
            
            env = NoisyACEnv(render_mode=None, noise_level=noise)
            
            # 根据匹配器类型创建
            if args.matcher == 'gaussian':
                matcher = GaussianMatcher(feature_dim=8, gamma=None)
            else:
                matcher = EuclideanMatcher(feature_dim=8)
            
            # 初始化原型
            init_features = []
            for _ in range(200):
                state, _ = env.reset()
                temp, person = state // 2, state % 2
                f = np.zeros(8)
                f[temp], f[5+person], f[7] = 1.0, 1.0, temp/4.0
                init_features.append(f)
                env.step(np.random.randint(3))
            matcher.fit(np.array(init_features), n_symbols=6)
            
            # Q表
            q_table = np.zeros((10, 3))
            lr, gamma_discount, epsilon = 0.1, 0.95, 1.0
            epsilon_min, epsilon_decay = 0.1, 0.995
            
            run_accuracies = []
            run_rewards = []
            
            for episode in range(args.episodes):
                state, _ = env.reset()
                total_reward = 0
                correct, steps = 0, 0
                done = False
                
                while not done:
                    # ε-greedy
                    action = np.argmax(q_table[state]) if np.random.random() >= epsilon else np.random.randint(3)
                    next_state, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    
                    if action == info['target_action']:
                        correct += 1
                    
                    # Q-learning更新
                    current_q = q_table[state, action]
                    max_next = np.max(q_table[next_state])
                    q_table[state, action] = current_q + lr * (reward + gamma_discount * max_next - current_q)
                    
                    total_reward += reward
                    state = next_state
                    steps += 1
                
                accuracy = correct / steps if steps > 0 else 0
                run_accuracies.append(accuracy)
                run_rewards.append(total_reward)
                epsilon = max(epsilon_min, epsilon * epsilon_decay)
            
            all_accuracies.extend(run_accuracies)
            all_rewards.extend(run_rewards)
            accuracy_histories.append(run_accuracies)
            
            # 检查收敛
            conv_ep = None
            for i, acc in enumerate(run_accuracies):
                if acc >= 0.75:
                    conv_ep = i
                    break
            convergences.append(conv_ep)
        
        # 统计
        mean_acc = np.mean(all_accuracies)
        std_acc = np.std(all_accuracies)
        mean_reward = np.mean(all_rewards) if all_rewards else 0
        final_acc = np.mean(all_accuracies[-100:]) if len(all_accuracies) >= 100 else mean_acc
        converged = final_acc >= 0.75
        avg_conv_ep = np.mean([c for c in convergences if c is not None]) if any(c is not None for c in convergences) else None
        
        result = NoiseTestResult(
            noise_level=noise,
            mean_accuracy=mean_acc,
            std_accuracy=std_acc,
            mean_reward=mean_reward,
            final_accuracy=final_acc,
            converged=converged,
            convergence_episode=avg_conv_ep,
            accuracy_history=np.mean(accuracy_histories, axis=0).tolist()
        )
        results.append(result)
        
        print(f"  Mean Accuracy: {mean_acc*100:.1f}% ± {std_acc*100:.1f}%")
        print(f"  Final Accuracy: {final_acc*100:.1f}%")
        print(f"  Convergence: {avg_conv_ep:.0f} eps" if avg_conv_ep else "  Convergence: Not converged")
        print(f"  Status: {'OK' if converged else 'NEED ATTENTION'}")
    
    # 汇总表
    print("\n" + "=" * 70)
    print("SUMMARY - Accuracy vs Noise Level")
    print("=" * 70)
    print(f"{'Noise':>8s} | {'Mean Acc':>10s} | {'Std':>8s} | {'Final':>8s} | {'Conv@':>8s} | {'Status':>12s}")
    print("-" * 70)
    
    for r in results:
        status = "OK" if r.mean_accuracy > 0.7 else "WARNING" if r.mean_accuracy > 0.4 else "FAIL"
        conv_str = f"{r.convergence_episode:.0f}" if r.convergence_episode else "-"
        print(f"{r.noise_level*100:>7.0f}% | {r.mean_accuracy*100:>9.1f}% | {r.std_accuracy*100:>7.1f}% | {r.final_accuracy*100:>7.1f}% | {conv_str:>8s} | {status:>12s}")
    
    print("=" * 70)
    
    # 绘图
    if not args.no_plot:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Noise Robustness Test - {args.matcher.upper()} Matcher', fontsize=14, fontweight='bold')
        
        noises = [r.noise_level * 100 for r in results]
        means = [r.mean_accuracy * 100 for r in results]
        stds = [r.std_accuracy * 100 for r in results]
        finals = [r.final_accuracy * 100 for r in results]
        
        # 1. 准确率曲线
        ax1 = axes[0, 0]
        ax1.errorbar(noises, means, yerr=stds, fmt='o-', capsize=5, color='blue', linewidth=2)
        ax1.axhline(y=75, color='green', linestyle='--', alpha=0.7, label='Target (75%)')
        ax1.axhline(y=45, color='red', linestyle='--', alpha=0.7, label='Failure (45%)')
        ax1.set_xlabel('Noise Level (%)')
        ax1.set_ylabel('Accuracy (%)')
        ax1.set_title('Accuracy vs Noise Level')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 100)
        
        # 2. 柱状图
        ax2 = axes[0, 1]
        colors = ['green' if m > 70 else 'orange' if m > 40 else 'red' for m in means]
        bars = ax2.bar(noises, means, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Noise Level (%)')
        ax2.set_ylabel('Mean Accuracy (%)')
        ax2.set_title('Performance Summary')
        ax2.axhline(y=75, color='green', linestyle='--', alpha=0.5)
        ax2.set_ylim(0, 100)
        for bar, m in zip(bars, means):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f'{m:.0f}%', ha='center', fontsize=9)
        
        # 3. 学习曲线（不同噪声水平）
        ax3 = axes[1, 0]
        colors_curve = plt.cm.viridis(np.linspace(0, 1, len(results)))
        for i, r in enumerate(results):
            history = r.accuracy_history
            ax3.plot(range(len(history)), [a*100 for a in history], color=colors_curve[i], 
                    label=f'{r.noise_level*100:.0f}%', linewidth=1.5, alpha=0.8)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Accuracy (%)')
        ax3.set_title('Learning Curves by Noise Level')
        ax3.legend(title='Noise', loc='lower right')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 100)
        
        # 4. 收敛速度
        ax4 = axes[1, 1]
        conv_eps = [r.convergence_episode if r.convergence_episode else args.episodes for r in results]
        ax4.bar(noises, conv_eps, color='steelblue', alpha=0.7, edgecolor='black')
        ax4.set_xlabel('Noise Level (%)')
        ax4.set_ylabel('Episodes to 75%')
        ax4.set_title('Convergence Speed')
        for i, (n, c) in enumerate(zip(noises, conv_eps)):
            ax4.text(n, c + 10, f'{c:.0f}', ha='center', fontsize=9)
        
        plt.tight_layout()
        
        # 保存
        if args.save_results:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(exist_ok=True)
            
            plt.savefig(output_dir / "noise_test_results.png", dpi=150, bbox_inches='tight')
            
            # 保存数据
            import json
            data = {
                'matcher': args.matcher,
                'noise_levels': noises,
                'mean_accuracies': means,
                'std_accuracies': stds,
                'final_accuracies': finals,
                'convergence_episodes': conv_eps
            }
            with open(output_dir / "noise_test_data.json", 'w') as f:
                json.dump(data, f, indent=2)
            
            print(f"\nResults saved to: {output_dir}")
        
        plt.show()
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Noise Robustness Test - Compare Euclidean vs Gaussian matching"
    )
    parser.add_argument(
        '--matcher', type=str, default='gaussian', choices=['euclidean', 'gaussian'],
        help='Matcher type (default: gaussian)'
    )
    parser.add_argument(
        '--noise-levels', type=str, default='0,5,10,15,20,25',
        help='Noise levels (default: 0,5,10,15,20,25)'
    )
    parser.add_argument(
        '--episodes', type=int, default=500,
        help='Episodes per noise level (default: 500)'
    )
    parser.add_argument(
        '--runs', type=int, default=3,
        help='Runs per noise level (default: 3)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--no-plot', action='store_true',
        help='Skip plotting'
    )
    parser.add_argument(
        '--save-results', action='store_true',
        help='Save results to output-dir'
    )
    parser.add_argument(
        '--output-dir', type=str, default='results/noise_test',
        help='Output directory (default: results/noise_test)'
    )
    
    args = parser.parse_args()
    run_noise_test(args)


if __name__ == "__main__":
    main()
