"""
测试可视化功能
无需 gymnasium
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
import os

# 创建模拟数据
print("=== 测试可视化功能 ===")
print()

# 模拟训练数据
n_episodes = 2000

# 准确率：从40%逐渐上升到85%
episodes = list(range(n_episodes))
accuracies = [0.4 + 0.4 * (1 - np.exp(-i / 500)) + np.random.normal(0, 0.02) for i in range(n_episodes)]
accuracies = np.clip(accuracies, 0, 1)

# 奖励
rewards = [1.5 + 0.5 * (1 - np.exp(-i / 600)) + np.random.normal(0, 0.3) for i in range(n_episodes)]

# Symbolic Load：围绕120波动
symbolic_loads = [120 + np.random.normal(0, 10) for _ in range(n_episodes)]

# 符号数量：围绕6波动
n_symbols = [6 + np.random.normal(0, 1) for _ in range(n_episodes)]

print(f"生成数据: {n_episodes} episodes")
print(f"  准确率范围: {min(accuracies)*100:.1f}% - {max(accuracies)*100:.1f}%")
print(f"  Symbolic Load范围: {min(symbolic_loads):.1f} - {max(symbolic_loads):.1f}")
print()

# 绘制结果
os.makedirs("results", exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('NeuroSymbolic-Edge Training Results (Simulated)', fontsize=14, fontweight='bold')

# 1. 准确率曲线
ax1 = axes[0, 0]
ax1.plot(episodes, [a * 100 for a in accuracies], 'b-', linewidth=2, alpha=0.7)

# 滑动平均
window = 100
sliding = np.convolve(accuracies, np.ones(window)/window, mode='valid')
ax1.plot(range(window-1, n_episodes), [a * 100 for a in sliding], 'r-', 
        linewidth=2, label=f'Sliding Mean (w={window})')

ax1.axhline(y=75, color='green', linestyle='--', alpha=0.7, label='Target (75%)')
ax1.set_xlabel('Episode')
ax1.set_ylabel('Accuracy (%)')
ax1.set_title('Learning Curve: Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 100)

# 2. 累计奖励
ax2 = axes[0, 1]
cum_reward = np.cumsum(rewards)
ax2.plot(episodes, cum_reward, 'g-', linewidth=2)
ax2.set_xlabel('Episode')
ax2.set_ylabel('Cumulative Reward')
ax2.set_title('Cumulative Reward Over Time')
ax2.grid(True, alpha=0.3)

# 3. Symbolic Load
ax3 = axes[1, 0]
ax3.plot(episodes, symbolic_loads, 'r-', linewidth=2)
ax3.axhline(y=50, color='green', linestyle='--', alpha=0.7, label='Target (>50)')
ax3.set_xlabel('Episode')
ax3.set_ylabel('Symbolic Load')
ax3.set_title('Symbolic Load Over Time')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. 符号数量
ax4 = axes[1, 1]
ax4.plot(episodes, n_symbols, 'purple', linewidth=2)
ax4.fill_between(episodes, n_symbols, alpha=0.3)
mean_n = np.mean(n_symbols[-100:])
ax4.axhline(y=mean_n, color='red', linestyle='--', alpha=0.7, label=f'Mean: {mean_n:.1f}')
ax4.set_xlabel('Episode')
ax4.set_ylabel('Number of Symbols')
ax4.set_title('Symbol Count Dynamics')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()

save_path = "results/test_visualization.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"测试图表已保存至: {save_path}")

# 打印统计
print()
print("=== 统计汇总 ===")
print(f"最终准确率: {accuracies[-1]*100:.1f}%")
print(f"平均 Symbolic Load: {np.mean(symbolic_loads[-100:]):.1f}")
print(f"平均符号数: {np.mean(n_symbols[-100:]):.1f}")
print()
print("✅ 可视化功能测试通过！")
