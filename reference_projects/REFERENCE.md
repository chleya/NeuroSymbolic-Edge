# NeuroSymbolic-Edge 参考项目

## 概述

本目录包含项目参考的外部资源，用于借鉴和学习。

---

## 1. TinyNS（最高推荐）⭐⭐⭐

**GitHub**: https://github.com/nesl/neurosymbolic-tinyml

**核心特点**：
- 平台感知的神经符号 Auto TinyML 框架
- 自动联合优化符号算子和神经算子
- 支持在微控制器上自动生成代码（5种神经符号模型类型）
- 使用贝叶斯优化在硬件约束下搜索最佳组合
- 针对极低资源（内存、计算、功耗）场景

**与本项目的重合点**：
- 边缘部署
- 符号与神经融合
- 资源受限场景
- 自动优化

**建议借鉴**：
- 搜索空间设计（符号模板 + 神经组件）
- 代码生成和解析器逻辑（如何把符号规则转成可执行代码）
- 如何把硬件约束（FLOPs、内存）融入优化目标
- 可把 Symbolic Load 指标作为搜索过程中的评估维度

**论文**：
- TinyNS 原论文（ACM TECS 2024）- 详细描述平台感知搜索、符号+神经混合模型的生成和部署

---

## 2. IBM Neuro-Symbolic AI Toolkit

**GitHub**: https://github.com/IBM/neuro-symbolic-ai

**特点**：
- 工具集和论文入口
- 包含可解释性、逻辑注入等模块
- 符号部分的结构化表示方式

**建议借鉴**：
- 符号的结构化表示
- 逻辑注入方法
- 可解释性设计

---

## 3. Awesome Explainable Reinforcement Learning

**GitHub**: https://github.com/Plankson/awesome-explainable-reinforcement-learning

**特点**：
- Neurosymbolic RL 的论文和部分代码链接
- 可用于 RL 循环部分参考

**建议借鉴**：
- RL 循环设计
- 可解释 RL 方法

---

## 4. Awesome LLM Reasoning with NeSy

**GitHub**: https://github.com/LAMDASZ-ML/Awesome-LLM-Reasoning-with-NeSy

**特点**：
- 聚焦大模型时代的神经符号推理
- 适合把大模型特征提取和符号推理更紧密结合

**建议借鉴**：
- 大模型 + 符号推理的结合方式
- 推理增强方法

---

## 论文参考

| 论文 | 方向 | 借鉴点 |
|------|------|--------|
| TinyNS (ACM TECS 2024) | 平台感知搜索 | 硬件约束优化、代码生成 |
| Neurosymbolic RL Survey (arXiv:2309.01038) | 神经符号RL综述 | 边缘/IoT场景讨论 |
| INSIGHT (arXiv:2403.12451) | 端到端视觉+符号 | 符号参与RL训练 |
| Three Pathways to NeSy RL (arXiv:2402.05307) | 三种可解释路径 | Minimal demo扩展 |

---

## 文件结构

```
reference_projects/
├── tinyns/                    # TinyNS 项目
│   ├── README.md
│   ├── tinyns/               # 核心代码
│   ├── examples/             # 示例
│   └── ...
├── ibm_nesy_toolkit/         # IBM 工具包
│   ├── README.md
│   ├── tools/
│   └── ...
├── awesome_xrl/              # 可解释RL资源
│   ├── README.md
│   └── papers/
├── awesome_llm_nesy/         # LLM+NeSy资源
│   ├── README.md
│   └── papers/
└── REFERENCE.md             # 本文件
```

---

## 使用建议

1. **首先阅读 TinyNS**：了解如何设计搜索空间和代码生成
2. **参考 IBM 工具包**：学习符号的结构化表示
3. **借鉴 RL 设计**：从 survey 论文中获取灵感
4. **扩展到 LLM**：未来可结合大模型特征提取

---

## 更新日志

- 2026-02-09: 初始添加参考项目
