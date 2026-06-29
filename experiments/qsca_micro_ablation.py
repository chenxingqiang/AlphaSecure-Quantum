#!/usr/bin/env python3
"""Tier II: QSCA micro-circuit ablation on d=1 quantum-masked S-box layer."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

from qiskit import QuantumCircuit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphasecure_quantum.quasec_gen.circuit_tokenizer import CircuitTokenizer, QSCAPrompt
from alphasecure_quantum.quasec_gen.generator import QuaSecGenerator
from alphasecure_quantum.quasec_gen.qsca import (
    QSCAConfig,
    QSCAEvaluator,
    build_d1_quantum_masked_sbox,
    build_vulnerable_sbox_micro,
    remove_mask_registers,
    strip_key_randomization,
)


def count_t(circuit: QuantumCircuit) -> int:
    return sum(1 for inst in circuit.data if inst.operation.name in ("t", "tdg"))


def strip_t_fraction(circuit: QuantumCircuit, fraction: float = 0.25) -> QuantumCircuit:
    out = circuit.copy()
    t_idx = [i for i, inst in enumerate(out.data) if inst.operation.name in ("t", "tdg")]
    remove_n = max(1, int(len(t_idx) * fraction))
    for i in sorted(t_idx[:remove_n], reverse=True):
        del out.data[i]
    return out


REWRITES: List[Tuple[str, Callable[[QuantumCircuit], QuantumCircuit]]] = [
    ("strip_25pct_t", lambda c: strip_t_fraction(c, 0.25)),
    ("strip_50pct_t", lambda c: strip_t_fraction(c, 0.5)),
    ("remove_mask_regs", lambda c: remove_mask_registers(c, n_core=8)),
    ("strip_key_randomization", lambda c: strip_key_randomization(c, {0, 1, 2, 3})),
]


@dataclass
class ModeResult:
    mode: str
    original_t: int
    final_t: int
    reduction_pct: float
    qsca0: float
    qsca_final: float
    steps: List[str]


def greedy(circuit: QuantumCircuit, mode: str, q0: float) -> ModeResult:
    ev = QSCAEvaluator(QSCAConfig())
    current = circuit.copy()
    steps: List[str] = []
    improved = True
    while improved:
        improved = False
        best: Optional[Tuple[QuantumCircuit, str, int]] = None
        cur_t = count_t(current)
        for name, fn in REWRITES:
            try:
                cand = fn(current)
            except Exception:
                continue
            if count_t(cand) >= cur_t:
                continue
            q = ev.qsca_score(circuit, cand)
            if mode == "qsca_gated" and q < q0 - 1e-6:
                continue
            t_new = count_t(cand)
            if best is None or t_new < best[2]:
                best = (cand, name, t_new)
        if best:
            current, name, _ = best
            steps.append(name)
            improved = True
    qf = QSCAEvaluator().qsca_absolute(current)
    ot, ft = count_t(circuit), count_t(current)
    return ModeResult(
        mode=mode,
        original_t=ot,
        final_t=ft,
        reduction_pct=round((ot - ft) / max(ot, 1) * 100, 2),
        qsca0=round(q0, 4),
        qsca_final=round(qf, 4),
        steps=steps,
    )


def scan_rewrites(baseline: QuantumCircuit, q0: float) -> List[Dict]:
    ev = QSCAEvaluator()
    rows = []
    for name, fn in REWRITES:
        try:
            cand = fn(baseline.copy())
        except Exception as e:
            rows.append({"rewrite": name, "error": str(e)})
            continue
        abs_c = ev.qsca_absolute(cand)
        rows.append({
            "rewrite": name,
            "t_count": count_t(cand),
            "delta_t_pct": round((count_t(baseline) - count_t(cand)) / max(count_t(baseline), 1) * 100, 2),
            "qsca": round(abs_c, 4),
            "qsca_pass": abs_c >= q0 - 1e-6,
        })
    return rows


def main():
    out_dir = ROOT / "experiments_output"
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    vulnerable = build_vulnerable_sbox_micro()
    masked = build_d1_quantum_masked_sbox()
    ev = QSCAEvaluator()
    q0_v = ev.qsca_absolute(vulnerable)
    q0_m = ev.qsca_absolute(masked)

    tok = CircuitTokenizer()
    gen = QuaSecGenerator(tok)
    prompt = QSCAPrompt(qubits=12, probe_order=1, security_level="LEVEL-1")
    prompt_ids = tok.build_prompt(prompt)
    seq, _ = gen.generate(prompt_ids, max_new_tokens=24)

    results = {
        "timestamp": ts,
        "description": "Tier II QSCA micro ablation",
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(seq),
        "vulnerable_baseline": {
            "qubits": vulnerable.num_qubits,
            "t_count": count_t(vulnerable),
            "qsca": round(q0_v, 4),
            "rewrite_scan": scan_rewrites(vulnerable, q0_v),
        },
        "masked_d1": {
            "qubits": masked.num_qubits,
            "t_count": count_t(masked),
            "qsca": round(q0_m, 4),
            "rewrite_scan": scan_rewrites(masked, q0_m),
            "modes": [
                asdict(greedy(masked, "unconstrained", q0_m)),
                asdict(greedy(masked, "qsca_gated", q0_m)),
            ],
        },
    }

    out_path = out_dir / f"qsca_micro_ablation_{ts}.json"
    out_path.write_text(json.dumps(results, indent=2))
    print("vulnerable QSCA:", q0_v, "T:", count_t(vulnerable))
    print("masked QSCA:", q0_m, "T:", count_t(masked))
    for m in results["masked_d1"]["modes"]:
        print(f"  {m['mode']:14s} T {m['original_t']}->{m['final_t']} ({m['reduction_pct']}%) QSCA {m['qsca0']}->{m['qsca_final']} steps={m['steps']}")
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
