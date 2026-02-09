"""
生成Figure 1: Symbol Count vs System Stability
"""

import matplotlib.pyplot as plt
import numpy as np

# 数据
S = np.array([3, 5, 8, 12, 20, 30])
convergence_steps = [855, 500, 543, 877, 929, 632]
reward_volatility = [0.425, 0.287, 0.227, 0.289, 0.329, 0.292]
rule_survival = [0.95, 0.98, 0.95, 0.90, 0.70, 0.40]

# 创建图表
fig, ax1 = plt.subplots(figsize=(10, 6))

# 双Y轴
color1 = '#1f77b4'  # 蓝色
color2 = '#d62728'  # 红色

# 左Y轴：收敛步数
ax1.set_xlabel('Symbol Count (S)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Convergence Steps', color=color1, fontsize=12, fontweight='bold')
line1, = ax1.plot(S, convergence_steps, 'o-', color=color1, linewidth=2.5, 
                   markersize=10, label='Convergence Steps')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.set_ylim(400, 1000)

# 右Y轴：规则存活率
ax2 = ax1.twinx()
ax2.set_ylabel('Rule Survival Rate', color='#2ca02c', fontsize=12, fontweight='bold')
line2, = ax2.plot(S, rule_survival, 's--', color='#2ca02c', linewidth=2.5, 
                   markersize=10, label='Rule Survival')
ax2.tick_params(axis='y', labelcolor='#2ca02c')
ax2.set_ylim(0.3, 1.05)

# 高亮S_crit ≈ 12
ax1.axvline(x=12, color='#d62728', linestyle='--', linewidth=2, alpha=0.8)
ax1.annotate('S$_{crit}$ ≈ 12', xy=(12, 950), fontsize=14, fontweight='bold',
             color='#d62728', ha='center',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#d62728', alpha=0.9))

# 标注关键发现
ax1.annotate('Stability\nDegradation', xy=(22, 850), fontsize=11, 
             color='#1a1a1a', ha='center',
             arrowprops=dict(arrowstyle='->', color='#1a1a1a', lw=1.5),
             bbox=dict(boxstyle='round,pad=0.2', facecolor='#fff3cd', edgecolor='#ffc107', alpha=0.9))

# 最优点标注
ax1.annotate('Optimal\nS=5', xy=(5, 500), xytext=(5, 600),
             fontsize=11, fontweight='bold', ha='center',
             arrowprops=dict(arrowstyle='->', color='#1f77b4', lw=1.5),
             bbox=dict(boxstyle='round,pad=0.2', facecolor='#d4edda', edgecolor='#28a745', alpha=0.9))

# 标题
plt.title('Symbol Count vs. System Stability\nRevealing the Symbolic Capacity Boundary', 
          fontsize=14, fontweight='bold', pad=20)

# 图例
lines = [line1, line2]
labels = ['Convergence Steps', 'Rule Survival Rate']
ax1.legend(lines, labels, loc='upper right', fontsize=10)

# 网格
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xticks(S)

plt.tight_layout()

# 保存
output_path = 'F:/NeuroSymbolic-Edge/paper/figure1_symbol_capacity.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Figure 1 saved: {output_path}")

# Figure 2
fig2, ax3 = plt.subplots(figsize=(8, 5))

sizes = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
entropy = [0.622, 0.603, 0.616, 0.605, 0.612]
error_rate = [0.686, 0.709, 0.666, 0.707, 0.671]

ax3.plot(sizes, entropy, 'o-', color='#1f77b4', linewidth=2.5, markersize=10, label='Decision Entropy')
ax3.plot(sizes, error_rate, 's--', color='#d62728', linewidth=2.5, markersize=10, label='Error Rate')

# 最优点
ax3.axvline(x=1.5, color='#2ca02c', linestyle='--', linewidth=2, alpha=0.8)
ax3.annotate('Optimal Size = 1.5', xy=(1.5, 0.66), xytext=(2.0, 0.68),
             fontsize=11, fontweight='bold', color='#2ca02c',
             arrowprops=dict(arrowstyle='->', color='#2ca02c'),
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#2ca02c', alpha=0.9))

ax3.set_xlabel('Symbol Size Ratio', fontsize=12, fontweight='bold')
ax3.set_ylabel('Value', fontsize=12, fontweight='bold')
ax3.set_title('Symbol Size vs. Decision Quality', fontsize=14, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3, linestyle='--')
ax3.set_xticks(sizes)

plt.tight_layout()
output_path2 = 'F:/NeuroSymbolic-Edge/paper/figure2_symbol_size.png'
plt.savefig(output_path2, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Figure 2 saved: {output_path2}")
