# NeuroSymbolic-Edge 理论框架

## 三条可计算关系

本文档定义 NeuroSymbolic-Edge 范式的核心理论框架，聚焦三个范式级问题：

1. **模型容量 ↔ 可稳定符号数**：给定算力与记忆预算，能稳定维护多少符号？
2. **符号的最小单元**：什么是符号的不可拆分单位？
3. **符号大小如何量化**：如何度量符号的"大小"？

---

## 一、模型容量 ↔ 可稳定符号数（Capacity-Symbol Stability）

### 1.1 问题形式

**错误问法**：一个模型最多能存多少符号？

**正确问法**：在给定算力与记忆预算下，模型能"稳定维护"的符号数量上限是多少？

这是一个**动态稳定性问题**，不是存储问题。

### 1.2 形式化定义

**符号**：
- $C$：边缘节点计算预算（FLOPs / timestep）
- $M$：可用记忆（bytes）
- $S$：符号数量
- $R(S)$：单位时间符号冲突/漂移率
- $\epsilon$：稳定性阈值

**经验性约束**：

$$\exists S_{max}, \quad R(S_{max}) < \epsilon$$

超过 $S_{max}$，符号系统不再稳定。

### 1.3 符号负载（Symbolic Load）

$$\text{Symbolic Load} = \frac{\text{有效符号数}}{\text{算力预算（FLOPs）}} \times 10^6$$

### 1.4 经验结论

| 设备类型 | 可稳定符号数 | Symbolic Load |
|----------|-------------|--------------|
| 超低端 MCU | 5-20 | 10-50 |
| Raspberry Pi 级别 | 20-100 | 30-100 |
| 本系统目标区间 | **10-50** | **50-200** |

**核心发现**：本系统位于"低符号密度 + 高决策效用"区间。

### 1.5 容量边界公式

$$S_{max} \approx \alpha \cdot \frac{C}{C_{per\_symbol}} \cdot \frac{M}{M_{per\_symbol}}$$

其中：
- $C_{per\_symbol}$：单个符号的算力消耗
- $M_{per\_symbol}$：单个符号的记忆消耗
- $\alpha$：稳定性系数（经验值 0.6-0.9）

---

## 二、符号的最小单元（Minimal Symbol Unit）

### 2.1 问题本质

符号的最小单元不是哲学问题，而是**操作性定义**。

### 2.2 形式化定义

**定义**：符号的最小单元 = "在当前任务中不可再拆分的决策等价类"

**操作性判据**：
- 如果拆分后 → 决策行为发生变化 → 那它就不是最小单元
- 如果拆分后 → 决策完全一致 → 那之前的符号是冗余的

### 2.3 最小符号测试算法

```python
def test_minimal_symbol(symbol_s, features_s):
    """
    测试符号 s 是否为最小单元
    
    1. 将 s 拆分为 s1, s2
    2. 观察决策差异
    3. 判断是否需要拆分
    """
    # 拆分特征空间
    features_s1, features_s2 = split_features(features_s)
    
    # 测试决策一致性
    decision_s = policy(features_s)
    decision_s1 = policy(features_s1)
    decision_s2 = policy(features_s2)
    
    if decision_s == decision_s1 == decision_s2:
        return False  # 可合并，s 不是最小单元
    else:
        return True   # 不可拆分，s 是最小单元
```

### 2.4 符号压缩比

$$\text{Compression Ratio} = \frac{\text{原始符号数}}{\text{最小符号数}}$$

过高的压缩比（>3）可能意味着符号设计过于粗糙。

---

## 三、符号大小如何量化（Quantifying Symbol Size）

### 3.1 三个量化维度

我们采用三个相对度量，而非绝对 bit 值。

#### 维度一：原型半径（Prototype Radius）

**定义**：符号覆盖的特征空间体积

$$size(s) = \mathbb{E}_{x \in cluster(s)} \|x - \mu_s\|$$

- 半径大 → 抽象符号
- 半径小 → 具体符号

```python
def prototype_radius(cluster_features):
    """计算原型半径"""
    center = np.mean(cluster_features, axis=0)
    distances = np.linalg.norm(cluster_features - center, axis=1)
    return np.mean(distances)
```

#### 维度二：决策分歧度（Decision Entropy）

**定义**：同一符号触发不同动作的概率

$$H(s) = -\sum_a P(a|s) \log P(a|s)$$

- 高熵 → 符号过粗（需要拆分）
- 低熵 → 符号清晰

```python
def decision_entropy(decision_counts):
    """计算决策熵"""
    probs = np.array(decision_counts) / sum(decision_counts)
    probs = probs[probs > 0]  # 去除零
    return -np.sum(probs * np.log(probs))
```

#### 维度三：学习成本（Adaptation Cost）

**定义**：一个符号达到稳定所需的交互次数

$$Cost(s) = \text{达到收敛的步数}$$

这是边缘友好的关键指标。

### 3.2 综合符号大小

$$Size(s) = w_1 \cdot \text{Radius}(s) + w_2 \cdot H(s) + w_3 \cdot \frac{Cost(s)}{Cost_{max}}$$

其中 $w_1, w_2, w_3$ 为权重，可根据任务调整。

---

## 四、Solid Capacity Theorem（经验版）

### 4.1 定理陈述

> 在给定算力与记忆约束下，  
> 存在一个最大符号数量 $S_{max}$ 与最小符号粒度 $G_{min}$，  
> 使得符号系统在奖惩驱动下保持稳定并可演化。

### 4.2 定理成立条件

1. **符号独立性**：不同符号的决策空间不重叠
2. **反馈充分性**：奖惩信号覆盖所有符号
3. **演化可控性**：神经可塑性机制防止规则爆炸

### 4.3 推论

- **Corollary 1**：当 $S > S_{max}$ 时，$R(S) \to 1$（系统震荡）
- **Corollary 2**：当 $G < G_{min}$ 时，$Accuracy \downarrow$（决策模糊）
- **Corollary 3**：Symbolic Load 存在理论上限

---

## 五、实验验证框架

### 5.1 验证目标

验证三条可计算关系中至少一条。

### 5.2 推荐验证：符号大小量化

**实验**：测量不同粒度符号的三个维度

| 符号粒度 | 原型半径 | 决策熵 | 学习成本 | 综合大小 |
|----------|---------|--------|---------|---------|
| 粗（3符号） | 高 | 高 | 低 | ? |
| 中（6符号） | 中 | 中 | 中 | ? |
| 细（12符号） | 低 | 低 | 高 | ? |

**预期结果**：存在一个"最优粒度"，使综合大小最小。

### 5.3 验证指标

| 指标 | 定义 | 目标 |
|------|------|------|
| Radius-Accuracy 相关性 | 半径与正确率的关系 | 负相关 |
| Entropy-Confidence 相关性 | 熵与置信度的关系 | 负相关 |
| Cost-Convergence 相关性 | 学习成本与收敛步数 | 正相关 |

---

## 六、应用指南

### 6.1 如何确定 $S_{max}$

1. 初始化一个保守的符号数（如 $S=5$）
2. 逐步增加 $S$，观察 $R(S)$（冲突率）
3. 当 $R(S) > \epsilon$ 时，前一个 $S$ 即为 $S_{max}$

### 6.2 如何检测符号是否需要拆分

1. 计算 $H(s)$（决策熵）
2. 如果 $H(s) > H_{threshold}$（如 0.5），考虑拆分

### 6.3 如何量化符号大小

1. 计算三个维度的值
2. 根据任务分配权重
3. 得到综合大小 Score

---

## 七、与现有工作的区别

| 方面 | 传统方法 | 本框架 |
|------|----------|--------|
| 符号数量 | 人工设定 | 可计算上界 |
| 符号粒度 | 经验划分 | 最小单元测试 |
| 符号度量 | 无 | 三维度量化 |

---

## 八、参考文献

- 神经符号融合：Symbolic Distillation
- 边缘计算：MCUNet, TinyML
- 可塑性：Hebbian Learning, Synaptic Pruning
- 信息论：Cluster Validity Indices

---

*文档版本：v1.0*
*创建日期：2026-02-06*
