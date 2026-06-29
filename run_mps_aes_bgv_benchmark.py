#!/usr/bin/env python3
"""AES vs BGV benchmark on Apple MPS (Metal) with security-reward ablation."""
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def count_t(circuit) -> int:
    return sum(1 for inst in circuit.data if inst.operation.name in ("t", "tdg"))


def run_circuit(cc, grpo_mod, name: str, security_reward_weight: float) -> dict:
    circuit_obj = cc.create_circuit(name)
    circuit_obj.build_circuit()
    circuit = circuit_obj.circuit.copy()
    original_t = count_t(circuit)

    config = grpo_mod.GRPOConfig(
        num_iterations=5,
        group_size=8,
        steps_per_iteration=3,
        batch_size=1,
        grpo_iterations=1,
        learning_rate=1e-4,
        security_reward_weight=security_reward_weight,
    )
    grpo = grpo_mod.GRPOOptimizer(config)
    if str(grpo.device) != "mps":
        raise RuntimeError(f"Expected MPS device, got {grpo.device}")

    start = time.time()
    train_error = None
    try:
        grpo.train([circuit], num_iterations=config.num_iterations)
    except Exception as train_err:
        train_error = str(train_err)
    train_s = time.time() - start

    opt_start = time.time()
    optimized = grpo.optimize_circuit(circuit.copy())
    opt_s = time.time() - opt_start

    optimized_t = count_t(optimized)
    reduction = (original_t - optimized_t) / max(original_t, 1) * 100.0
    return {
        "circuit": name,
        "device": str(grpo.device),
        "security_reward_weight": security_reward_weight,
        "original_t_count": original_t,
        "optimized_t_count": optimized_t,
        "reduction_percentage": round(reduction, 2),
        "train_seconds": round(train_s, 2),
        "optimize_seconds": round(opt_s, 2),
        "total_seconds": round(train_s + opt_s, 2),
        "train_error": train_error,
    }


def main():
    if not torch.backends.mps.is_available():
        print("MPS not available on this machine.", file=sys.stderr)
        sys.exit(1)

    cc = load_module("cryptographic_circuits", "alphasecure_quantum/cryptographic_circuits.py")
    grpo_mod = load_module("grpo_optimization", "alphasecure_quantum/grpo_optimization.py")

    print(f"MPS benchmark started at {datetime.now().isoformat()}")
    print(f"PyTorch {torch.__version__}, device=mps\n")

    results = []
    for name in ("BGV-512", "AES-256"):
        for w in (0.2, 0.0):
            print(f"=== {name} security_reward_weight={w} ===", flush=True)
            row = run_circuit(cc, grpo_mod, name, w)
            results.append(row)
            print(
                f"  T: {row['original_t_count']} -> {row['optimized_t_count']} "
                f"({row['reduction_percentage']}%) "
                f"train={row['train_seconds']}s optimize={row['optimize_seconds']}s",
                flush=True,
            )

    payload = {
        "timestamp": datetime.now().isoformat(),
        "backend": "mps",
        "pytorch_version": torch.__version__,
        "results": results,
    }
    out = ROOT / "experiments_output" / f"mps_aes_bgv_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
