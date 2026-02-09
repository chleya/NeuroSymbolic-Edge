#!/usr/bin/env python3
"""Backup NeuroSymbolic-Edge"""

import shutil
import os
from datetime import datetime

SOURCE = "F:/NeuroSymbolic-Edge"
BACKUP = f"F:/backup_neurosymbolic_edge_{datetime.now().strftime('%Y%m%d')}"

print("=" * 60)
print("NEUROSYMBOLIC-EDGE BACKUP")
print("=" * 60)

# Create dirs
os.makedirs(BACKUP, exist_ok=True)
os.makedirs(f"{BACKUP}/core", exist_ok=True)
os.makedirs(f"{BACKUP}/experiments/minimal_demo", exist_ok=True)
os.makedirs(f"{BACKUP}/evaluation", exist_ok=True)
os.makedirs(f"{BACKUP}/paper", exist_ok=True)
os.makedirs(f"{BACKUP}/docs", exist_ok=True)

# Copy files
files = [
    ("README.md", ""),
    ("core/feature_extractor.py", "core/"),
    ("core/edge_storage.py", "core/"),
    ("core/rl_mapping.py", "core/"),
    ("core/neuro_plasticity.py", "core/"),
    ("core/task_rejection.py", "core/"),
    ("experiments/minimal_demo/run_full_loop.py", "experiments/minimal_demo/"),
    ("experiments/minimal_demo/symbol_drift_test.py", "experiments/minimal_demo/"),
    ("experiments/minimal_demo/noise_test.py", "experiments/minimal_demo/"),
    ("evaluation/metrics.py", "evaluation/"),
    ("evaluation/baselines.py", "evaluation/"),
    ("docs/THEORY.md", "docs/"),
    ("docs/LIMITATIONS.md", "docs/"),
    ("paper/main_paper.md", "paper/"),
]

copied = 0
for src_rel, dst_dir in files:
    src = f"{SOURCE}/{src_rel}"
    name = src_rel.split("/")[-1]
    dst = f"{BACKUP}/{dst_dir}{name}"
    
    if os.path.exists(src):
        shutil.copy2(src, dst)
        size = os.path.getsize(dst)
        print(f"[OK] {src_rel} ({size:,} bytes)")
        copied += 1

# Manifest
manifest = f"""# NeuroSymbolic-Edge Backup
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Source: {SOURCE}
Backup: {BACKUP}
Files: {copied}

## Modules
- feature_extractor.py (大模型特征提取)
- edge_storage.py (边缘符号化存储)
- rl_mapping.py (强化学习符号映射)
- neuro_plasticity.py (神经可塑性演化)

## Key Metric
Symbolic Load: ~50 (极低算力下高符号负载)

## Paper
main_paper.md (完整论文)
"""

with open(f"{BACKUP}/MANIFEST.md", 'w') as f:
    f.write(manifest)

print(f"\n{'='*60}")
print(f"BACKUP COMPLETE!")
print(f"Location: {BACKUP}")
print(f"Files: {copied}")
print("="*60)
