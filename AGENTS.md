# AlphaSecure-Quantum — Agent Loop Tracker

| Field | Value |
|-------|-------|
| **最新 Loop** | **R1** |
| **Repo** | https://github.com/chenxingqiang/AlphaSecure-Quantum |
| **旗杆** | QuaSec-Gen Tier I/II + AlphaSecure NQI submission |

## Loop R1（2026-07-03 go loops）

- **Track A（实验）**：`triple_gate_ablation.py` — AES-micro / BGV-512 / Kyber-512 三重门控对照
- **证据**：`experiments_output/triple_gate_ablation_20260703_142925.json`
- **结论**：triple 三门均 0% 不安全 ΔT；Kyber 上 classic-only 仍允许 100% ΔT（Q→0），triple 守住 Q=1.0
- **Track B（文稿）**：QuaSec-Gen Table `tab:triple_gate` + SI S12
- **Git**：loop R1 commit

## 下一轮 R2 候选

1. BGV/AES 上跑 GRPO 启发式（非 strip-T）看 triple 是否允许合法压缩
2. 全量 AES-256 regression + MPS 长训
3. PyZX/tket 基线对比
