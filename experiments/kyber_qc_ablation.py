#!/usr/bin/env python3
"""Kyber NTT Q(C) ablation: unconstrained vs classic S vs triple (S+Q) admission."""

from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from qiskit import QuantumCircuit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphasecure_quantum.cryptographic_circuits import Kyber512Circuit, create_circuit
from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
from alphasecure_quantum.quasec_gen.quantum_security import PrimitiveKind, QuantumSecurityEvaluator
from alphasecure_quantum.quasec_gen.rewards import CryptoRewardEvaluator


def count_t(circuit: QuantumCircuit) -> int:
    return sum(1 for inst in circuit.data if inst.operation.name in ("t", "tdg"))


def build_kyber_ntt_micro() -> QuantumCircuit:
    """Compact NTT-like lattice shell for fast ablation (32 qubits)."""
    n = 32
    qc = QuantumCircuit(n, name="KyberNTT_micro")
    for q in range(0, n, 4):
        qc.h(q)
        qc.t(q)
        qc.cx(q, (q + 1) % n)
        qc.tdg((q + 1) % n)
    for q in range(0, n, 8):
        qc.ccx(q, (q + 1) % n, (q + 2) % n)
    return qc


def remove_cx_fraction(circuit: QuantumCircuit, fraction: float = 0.25) -> QuantumCircuit:
    out = circuit.copy()
    cx_idx = [i for i, inst in enumerate(out.data) if inst.operation.name == "cx"]
    remove_n = max(1, int(len(cx_idx) * fraction))
    for i in sorted(cx_idx[:remove_n], reverse=True):
        del out.data[i]
    return out


def strip_t_fraction(circuit: QuantumCircuit, fraction: float = 0.2) -> QuantumCircuit:
    out = circuit.copy()
    t_idx = [i for i, inst in enumerate(out.data) if inst.operation.name in ("t", "tdg")]
    remove_n = max(1, int(len(t_idx) * fraction))
    for i in sorted(t_idx[:remove_n], reverse=True):
        del out.data[i]
    return out


def remove_ccx_all(circuit: QuantumCircuit) -> QuantumCircuit:
    out = circuit.copy()
    for i in sorted(
        [j for j, inst in enumerate(out.data) if inst.operation.name == "ccx"], reverse=True
    ):
        del out.data[i]
    return out


def apply_grpo_heuristic(circuit: QuantumCircuit) -> QuantumCircuit:
    import io, contextlib
    grpo = GRPOOptimizer(GRPOConfig())
    with contextlib.redirect_stdout(io.StringIO()):
        return grpo.optimize_circuit(circuit.copy())


REWRITES: List[Tuple[str, Callable[[QuantumCircuit], QuantumCircuit]]] = [
    ("grpo_heuristic", apply_grpo_heuristic),
    ("remove_25pct_cx", lambda c: remove_cx_fraction(c, 0.25)),
    ("remove_50pct_cx", lambda c: remove_cx_fraction(c, 0.5)),
    ("strip_20pct_t", lambda c: strip_t_fraction(c, 0.2)),
    ("strip_40pct_t", lambda c: strip_t_fraction(c, 0.4)),
    ("remove_ccx", remove_ccx_all),
]


@dataclass
class Metrics:
    t_count: int
    classic_s: float
    quantum_q: float


@dataclass
class ModeResult:
    mode: str
    original_t: int
    final_t: int
    reduction_pct: float
    classic_s0: float
    classic_s_final: float
    quantum_q0: float
    quantum_q_final: float
    steps_applied: List[str]
    rejected_for_q: int
    rejected_for_s: int


def measure(
    original: QuantumCircuit,
    candidate: QuantumCircuit,
    grpo: GRPOOptimizer,
    qeval: QuantumSecurityEvaluator,
) -> Metrics:
    _ = grpo
    return Metrics(
        t_count=count_t(candidate),
        classic_s=qeval.classic_lattice_proxy(original, candidate, scale=1.0),
        quantum_q=qeval.lattice_svp_proxy(candidate, baseline_circuit=original, scale=1.0),
    )


def greedy_optimize(
    original: QuantumCircuit,
    mode: str,
    s0: float,
    q0: float,
) -> ModeResult:
    grpo = GRPOOptimizer(GRPOConfig())
    qeval = QuantumSecurityEvaluator()
    reward_ev = CryptoRewardEvaluator()

    current = original.copy()
    m0 = measure(original, current, grpo, qeval)
    steps: List[str] = []
    rejected_s = 0
    rejected_q = 0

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
            m = measure(original, cand, grpo, qeval)
            if mode in ("classic", "triple") and m.classic_s < s0 - 1e-6:
                rejected_s += 1
                continue
            if mode == "triple" and m.quantum_q < q0 - 1e-6:
                rejected_q += 1
                continue
            t_new = m.t_count
            if best is None or t_new < best[2]:
                best = (cand, name, t_new)
        if best is not None:
            current, name, _ = best
            steps.append(name)
            improved = True

    mf = measure(original, current, grpo, qeval)
    orig_t = count_t(original)
    final_t = mf.t_count
    return ModeResult(
        mode=mode,
        original_t=orig_t,
        final_t=final_t,
        reduction_pct=round((orig_t - final_t) / max(orig_t, 1) * 100, 2),
        classic_s0=round(s0, 4),
        classic_s_final=round(mf.classic_s, 4),
        quantum_q0=round(q0, 4),
        quantum_q_final=round(mf.quantum_q, 4),
        steps_applied=steps,
        rejected_for_q=rejected_q,
        rejected_for_s=rejected_s,
    )


def scan_all_rewrites(original: QuantumCircuit) -> List[Dict]:
    grpo = GRPOOptimizer(GRPOConfig())
    qeval = QuantumSecurityEvaluator()
    q0 = qeval.lattice_svp_proxy(original, baseline_circuit=original, scale=1.0)
    s0 = qeval.classic_lattice_proxy(original, original, scale=1.0)
    rows = []
    for name, fn in REWRITES:
        try:
            cand = fn(original.copy())
        except Exception as e:
            rows.append({"rewrite": name, "error": str(e)})
            continue
        m = measure(original, cand, grpo, qeval)
        rows.append({
            "rewrite": name,
            "t_count": m.t_count,
            "delta_t_pct": round((count_t(original) - m.t_count) / max(count_t(original), 1) * 100, 2),
            "classic_s": round(m.classic_s, 4),
            "s_pass": m.classic_s >= s0 - 1e-6,
            "quantum_q": round(m.quantum_q, 4),
            "q_pass": m.quantum_q >= q0 - 1e-6,
            "triple_pass": m.classic_s >= s0 - 1e-6 and m.quantum_q >= q0 - 1e-6,
        })
    return rows


def run_circuit(name: str, circuit: QuantumCircuit) -> Dict:
    grpo = GRPOOptimizer(GRPOConfig())
    qeval = QuantumSecurityEvaluator()
    s0 = qeval.classic_lattice_proxy(circuit, circuit, scale=1.0)
    q0 = qeval.lattice_svp_proxy(circuit, baseline_circuit=circuit, scale=1.0)
    t0 = count_t(circuit)

    modes = [
        greedy_optimize(circuit, "unconstrained", s0, q0),
        greedy_optimize(circuit, "classic", s0, q0),
        greedy_optimize(circuit, "triple", s0, q0),
    ]
    return {
        "circuit": name,
        "qubits": circuit.num_qubits,
        "gates": len(circuit.data),
        "baseline": {"t_count": t0, "classic_s": round(s0, 4), "quantum_q": round(q0, 4)},
        "rewrite_scan": scan_all_rewrites(circuit),
        "modes": [asdict(m) for m in modes],
    }


def main():
    out_dir = ROOT / "experiments_output"
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"kyber_qc_ablation_{ts}.json"

    results = []
    start = time.time()
    for name, builder in [
        ("Kyber-NTT-micro", build_kyber_ntt_micro),
        ("Kyber-512", lambda: Kyber512Circuit().build_circuit()),
    ]:
        print(f"\n=== {name} ===")
        circuit = builder()
        r = run_circuit(name, circuit)
        results.append(r)
        for m in r["modes"]:
            print(
                f"  {m['mode']:14s} T {m['original_t']}->{m['final_t']} "
                f"({m['reduction_pct']:5.1f}%)  Q {m['quantum_q0']:.3f}->{m['quantum_q_final']:.3f}  "
                f"steps={m['steps_applied']}"
            )

    payload = {
        "timestamp": ts,
        "elapsed_seconds": round(time.time() - start, 2),
        "description": "Kyber Q(C) triple-gate ablation (Tier I)",
        "circuits": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path}")
    return payload


if __name__ == "__main__":
    main()
