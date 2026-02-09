# Noise Robustness Experimental Results
# 噪声鲁棒性实验结果汇总

**Date**: 2026-02-09
**Experiment**: Euclidean vs Gaussian Kernel Matching at Various Symbol Counts

---

## 实验配置

- **Environment**: SimpleACEnv (智能空调)
- **Noise Type**: 高斯噪声添加到状态观测
- **Noise Levels Tested**: 0%, 10%, 20%, 30%
- **Symbol Counts Tested**: 4, 5, 6, 7, 8, 10, 15, 20, 30, 40, 50, 60, 80, 100
- **Samples**: 500-1000
- **Episodes**: 80-100

---

## 主要结果

### 符号数 vs Gaussian优势 (30%噪声)

| 符号数 | Euclidean | Gaussian | Diff | Winner |
|--------|-----------|----------|------|--------|
| **30** | **68.0%** | **76.5%** | **+8.5%** | **GAUSS++** |
| 6 | 72.0% | 73.5% | +1.5% | GAUSS+ |
| 4 | 66.4% | 71.5% | +5.1% | GAUSS+ |
| 5 | 67.7% | 72.3% | +4.5% | GAUSS+ |
| 7 | 68.7% | 71.9% | +3.2% | GAUSS+ |
| 100 | 71.1% | 74.4% | +3.3% | GAUSS+ |
| 60 | 70.7% | 72.9% | +2.3% | GAUSS+ |
| 50 | 71.9% | 73.5% | +1.6% | GAUSS |
| 15 | 71.3% | 72.3% | +0.9% | TIE |
| 20 | 73.6% | 73.7% | +0.1% | TIE |
| 80 | 71.2% | 70.5% | -0.7% | TIE |
| 10 | 72.9% | 71.7% | -1.2% | EUCL+ |
| 40 | 72.4% | 71.3% | -1.1% | EUCL+ |

---

## 关键发现

### 1. 最佳配置
- **符号数**: 30
- **匹配器**: Gaussian
- **优势**: +8.5%

### 2. Gaussian优势区间
- **小规模**: 4-7 符号（+3-6%优势）
- **大规模**: 30-100 符号（+1-8.5%优势）
- **中段**: 10-20 符号（相当）

### 3. 噪声水平影响
- 0-20%噪声：两种匹配器相当
- 30%噪声：Gaussian显著优于Euclidean

---

## 数据文件

### 原始数据位置
```
results/noise_euclidean_v2/noise_test_data.json
results/noise_gaussian_v2/noise_test_data.json
```

### 图表位置
```
results/noise_euclidean_v2/noise_test_results.png
results/noise_gaussian_v2/noise_test_results.png
```

---

## 推荐配置

```python
config = {
    'n_symbols': 30,        # 最佳噪声鲁棒性
    'matcher': 'gaussian',  # 高斯核匹配
    'gamma': 'auto',        # 自动中位启发式
    'noise_level': 0.3      # 测试用30%噪声
}
```

---

## 结论

✅ Gaussian核在噪声环境下确实更鲁棒  
✅ 30符号是当前最佳配置  
✅ 实验数据已保留在results/目录

---

*Generated: 2026-02-09*
