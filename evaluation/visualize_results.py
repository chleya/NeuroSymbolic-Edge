"""
Visualization Script - 可视化脚本
NeuroSymbolic-Edge - Plot training results

使用方式：
    python evaluation/visualize_results.py --input results/experiment_results.npz
    python evaluation/visualize_results.py --input results/ --save-all
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_results(data_path: str) -> dict:
    """加载结果数据"""
    if os.path.isfile(data_path) and data_path.endswith('.npz'):
        return np.load(data_path)
    elif os.path.isdir(data_path):
        npz_files = list(Path(data_path).glob('*.npz'))
        if npz_files:
            return np.load(str(npz_files[0]))
    return None


def plot_comprehensive_results(data: np.lib.npyloaded.NpzFile, 
                                save_dir: str = "results",
                                show: bool = True):
    """
    绘制完整结果图
    
    包含：
    1. 准确率曲线
    2. 累计奖励曲线
    3. Symbolic Load 曲线
    4. 符号数量变化
    """
    keys = list(data.keys())
    print(f"数据包含: {keys}")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('NeuroSymbolic-Edge Training Results', fontsize=14, fontweight='bold')
    
    episodes = None
    
    # 1. 准确率曲线
    ax1 = axes[0, 0]
    if 'accuracies' in keys:
        accuracies = data['accuracies'] * 100
        episodes = list(range(len(accuracies)))
        ax1.plot(episodes, accuracies, 'b-', linewidth=2, alpha=0.7)
        
        # 滑动平均
        window = min(100, len(accuracies) // 10)
        if window > 0:
            sliding = np.convolve(accuracies, np.ones(window)/window, mode='valid')
            ax1.plot(range(window-1, len(accuracies)), sliding, 'r-', linewidth=2, 
                    label=f'Sliding Mean (w={window})')
        
        ax1.axhline(y=75, color='green', linestyle='--', alpha=0.7, label='Target (75%)')
        ax1.axhline(y=80, color='orange', linestyle='--', alpha=0.7, label='Target (80%)')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Accuracy (%)')
        ax1.set_title('Learning Curve: Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 100)
    
    # 2. 累计奖励曲线
    ax2 = axes[0, 1]
    if 'rewards' in keys:
        rewards = data['rewards']
        cum_reward = np.cumsum(rewards)
        ax2.plot(episodes or range(len(cum_reward)), cum_reward, 'g-', linewidth=2)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Cumulative Reward')
        ax2.set_title('Cumulative Reward Over Time')
        ax2.grid(True, alpha=0.3)
    
    # 3. Symbolic Load 曲线
    ax3 = axes[1, 0]
    if 'symbolic_loads' in keys:
        sl_values = data['symbolic_loads']
        steps = list(range(len(sl_values)))
        ax3.plot(steps, sl_values, 'r-', linewidth=2)
        ax3.axhline(y=50, color='green', linestyle='--', alpha=0.7, label='Target (>50)')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Symbolic Load')
        ax3.set_title('Symbolic Load Over Time')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # 4. 符号数量变化
    ax4 = axes[1, 1]
    if 'n_symbols' in keys:
        n_symbols = data['n_symbols']
        ax4.plot(episodes or range(len(n_symbols)), n_symbols, 'purple', linewidth=2)
        ax4.fill_between(episodes or range(len(n_symbols)), n_symbols, alpha=0.3)
        
        # 统计
        mean_n = np.mean(n_symbols[-100:]) if len(n_symbols) >= 100 else np.mean(n_symbols)
        ax4.axhline(y=mean_n, color='red', linestyle='--', alpha=0.7, 
                   label=f'Mean: {mean_n:.1f}')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Number of Symbols')
        ax4.set_title('Symbol Count Dynamics')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "comprehensive_results.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"综合结果图已保存至: {save_path}")
    
    if show:
        plt.show()
    
    return save_path


def plot_symbolic_load_detailed(data: np.lib.npyloaded.NpzFile,
                                  save_dir: str = "results",
                                  show: bool = True):
    """
    详细的 Symbolic Load 分析图
    """
    keys = list(data.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Symbolic Load Analysis', fontsize=14, fontweight='bold')
    
    # 1. Symbolic Load 分布直方图
    ax1 = axes[0, 0]
    if 'symbolic_loads' in keys:
        sl = data['symbolic_loads']
        ax1.hist(sl, bins=30, color='blue', alpha=0.7, edgecolor='black')
        ax1.axvline(x=np.mean(sl), color='red', linestyle='--', label=f'Mean: {np.mean(sl):.1f}')
        ax1.axvline(x=np.median(sl), color='green', linestyle='--', label=f'Median: {np.median(sl):.1f}')
        ax1.set_xlabel('Symbolic Load')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Symbolic Load Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # 2. Symbolic Load vs Accuracy
    ax2 = axes[0, 1]
    if 'symbolic_loads' in keys and 'accuracies' in keys:
        sl = data['symbolic_loads']
        acc = data['accuracies'] * 100
        
        ax2.scatter(sl, acc, alpha=0.5, c='blue', s=20)
        
        # 趋势线
        z = np.polyfit(sl, acc, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(sl), max(sl), 100)
        ax2.plot(x_line, p(x_line), 'r-', linewidth=2, label='Trend')
        
        ax2.set_xlabel('Symbolic Load')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Symbolic Load vs Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    # 3. 符号数量分布
    ax3 = axes[1, 0]
    if 'n_symbols' in keys:
        n_symbols = data['n_symbols']
        ax3.hist(n_symbols, bins=min(20, len(set(n_symbols))), 
                color='purple', alpha=0.7, edgecolor='black')
        ax3.axvline(x=np.mean(n_symbols), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(n_symbols):.1f}')
        ax3.set_xlabel('Number of Symbols')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Symbol Count Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # 4. 滑动窗口指标
    ax4 = axes[1, 1]
    if 'accuracies' in keys:
        acc = data['accuracies'] * 100
        window = 50
        sliding = np.convolve(acc, np.ones(window)/window, mode='valid')
        
        ax4.plot(range(window-1, len(acc)), sliding, 'b-', linewidth=2, label='Accuracy')
        
        if 'symbolic_loads' in keys:
            sl = data['symbolic_loads']
            sl_sliding = np.convolve(sl, np.ones(window)/window, mode='valid')
            ax4_twin = ax4.twinx()
            ax4_twin.plot(range(window-1, len(sl)), sl_sliding, 'r-', linewidth=2, alpha=0.7)
            ax4_twin.set_ylabel('Symbolic Load', color='red')
        
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Accuracy (%)', color='blue')
        ax4.set_title(f'Sliding Window Analysis (w={window})')
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "symbolic_load_analysis.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Symbolic Load 分析图已保存至: {save_path}")
    
    if show:
        plt.show()
    
    return save_path


def generate_summary_table(data: np.lib.npyloaded.NpzFile) -> str:
    """生成汇总表格"""
    keys = list(data.keys())
    
    summary = []
    summary.append("=" * 60)
    summary.append("NeuroSymbolic-Edge 实验结果汇总")
    summary.append("=" * 60)
    
    if 'accuracies' in keys:
        acc = data['accuracies']
        summary.append(f"\n准确率 (Accuracy):")
        summary.append(f"  最终: {acc[-1]*100:.1f}%")
        summary.append(f"  最高: {np.max(acc)*100:.1f}%")
        summary.append(f"  平均: {np.mean(acc[-100:])*100:.1f}%")
    
    if 'rewards' in keys:
        rewards = data['rewards']
        summary.append(f"\n奖励 (Reward):")
        summary.append(f"  总奖励: {np.sum(rewards):.1f}")
        summary.append(f"  平均: {np.mean(rewards):.2f}")
    
    if 'symbolic_loads' in keys:
        sl = data['symbolic_loads']
        summary.append(f"\n符号负载 (Symbolic Load):")
        summary.append(f"  平均: {np.mean(sl):.2f}")
        summary.append(f"  最大: {np.max(sl):.2f}")
        summary.append(f"  最小: {np.min(sl):.2f}")
    
    if 'n_symbols' in keys:
        n_sym = data['n_symbols']
        summary.append(f"\n符号数量 (Symbol Count):")
        summary.append(f"  平均: {np.mean(n_sym):.1f}")
        summary.append(f"  范围: {np.min(n_sym)} - {np.max(n_sym)}")
    
    summary.append("\n" + "=" * 60)
    
    return "\n".join(summary)


def main():
    parser = argparse.ArgumentParser(
        description="NeuroSymbolic-Edge 结果可视化"
    )
    parser.add_argument(
        '--input', type=str, default='results/experiment_results.npz',
        help='输入文件路径 (npz文件或目录)'
    )
    parser.add_argument(
        '--save-dir', type=str, default='results',
        help='保存目录'
    )
    parser.add_argument(
        '--no-show', action='store_true',
        help='不显示图表'
    )
    parser.add_argument(
        '--save-all', action='store_true',
        help='保存所有图表'
    )
    
    args = parser.parse_args()
    
    data = load_results(args.input)
    
    if data is None:
        print(f"错误: 无法加载数据 {args.input}")
        print("请确保运行过实验并保存了结果")
        return
    
    # 生成汇总
    print(generate_summary_table(data))
    
    # 绘制图表
    show = not args.no_show
    
    plot_comprehensive_results(data, args.save_dir, show=show)
    
    if args.save_all:
        plot_symbolic_load_detailed(data, args.save_dir, show=show)
    
    print(f"\n所有图表已保存至: {args.save_dir}/")


if __name__ == "__main__":
    main()
