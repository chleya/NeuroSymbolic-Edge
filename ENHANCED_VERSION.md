# NeuroSymbolic-Edge - Enhanced Version (v2.0)

## 新增功能

### 1. 高斯核符号匹配 (Gaussian Kernel Symbol Matching)

**位置**: `core/symbol_matcher.py`

**改进**: 从简单欧氏距离 → 高斯核相似度

```python
# 之前
similarity = 1.0 / (distance + 1.0)

# 现在
similarity = exp(-gamma * ||x - p||^2)
```

**好处**:
- 平滑的相似度曲线
- 可微（适合梯度学习）
- 对噪声更鲁棒

### 2. 自动 Gamma 估计 (Auto Gamma Estimation)

**位置**: `core/gamma_estimator.py`

**改进**: 使用中位启发式自动估计 gamma

```python
gamma = 1 / (median_distance^2)
```

**好处**:
- 替代固定的衰减率
- 根据数据分布自适应调整
- `AdaptiveGamma` 类支持在线调整

### 3. 精确 FLOPs 估算

**位置**: `evaluation/model_size.py`

**改进**: 精确计算每次决策的 FLOPs 消耗

```python
# 估算公式
projection_flops = feature_dim * feature_dim
l2_flops = n_symbols * feature_dim * 2
gaussian_flops = n_symbols * 2
total_flops = projection_flops + l2_flops + gaussian_flops
```

**更新后的 Symbolic Load**:
```
Symbolic Load = (有效符号数 / 实际FLOPs) × 10^6
```

---

## 文件结构

```
NeuroSymbolic-Edge/
├── core/
│   ├── symbol_matcher.py      # ✅ 新增：高斯核匹配
│   └── gamma_estimator.py     # ✅ 新增：Gamma自动估计
├── evaluation/
│   ├── model_size.py          # ✅ 新增：FLOPs估算
│   ├── metrics.py
│   └── baselines.py
├── experiments/minimal_demo/
│   ├── env.py                 # 智能空调环境
│   ├── run_full_loop.py       # ✅ 更新：使用高斯核
│   ├── symbol_drift_test.py
│   └── noise_test.py
└── configs/
    └── default.yaml
```

---

## 运行方式

```bash
# 基础运行
python experiments/minimal_demo/run_full_loop.py --episodes 5000

# 保存结果
python experiments/minimal_demo/run_full_loop.py --episodes 5000 --save-results

# 单独测试新模块
python test_enhanced_modules.py
```

---

## 预期改进

| 指标 | 之前 | 之后 | 变化 |
|------|------|------|------|
| 符号匹配 | 欧氏距离 | 高斯核 | 更平滑 |
| Gamma | 固定 0.1 | 自动估计 | 自适应 |
| Symbolic Load | 估算 | 精确计算 | 更准确 |
| 噪声鲁棒性 | 基础 | 高斯核 | 提升 |

---

## 配置示例

```yaml
# configs/default.yaml

symbol_system:
  max_symbols: 10
  feature_dim: 8
  gamma: auto  # 新增：自动估计

rl:
  algorithm: qlearning
  learning_rate: 0.1
  epsilon_start: 1.0
  epsilon_end: 0.1
```

---

## 后续计划

1. **短期 (1-2天)**:
   - 跑通完整实验，对比新旧版本性能
   - 更新 README 中的结果

2. **中期 (1-2周)**:
   - 添加 TFLite 导出功能
   - 实现贝叶斯超参搜索

3. **长期 (1-2月)**:
   - 参考 TinyNS 实现硬件在环优化
   - 添加更多边缘设备支持

---

## 参考项目

详见 `reference_projects/REFERENCE.md`:
- TinyNS (平台感知搜索)
- IBM Neuro-Symbolic AI Toolkit
- Awesome XRL / LLM+NeSy
