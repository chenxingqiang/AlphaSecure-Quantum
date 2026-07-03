#!/usr/bin/env python3
"""AES/BGV/Kyber triple-gate ablation: unconstrained vs classic S vs triple (S+Q)."""

from __future__ import annotations

import io
import contextlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from qiskit import QuantumCircuit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphasecure_quantum.cryptographic_circuits import Kyber512Circuit, create_circuit
from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
from alphasecure_quantum.quasec_gen.quantum_security import PrimitiveKind, QuantumSecurityEvaluator


def count_t(circuit: QuantumCircuit) -> int:
    return sum(1 for inst in circuit.data if inst.operation.name in ("t", "tdg"))


def build_aes_nonlinear_micro(n: int = 32) -> QuantumCircuit:
    qc = QuantumCircuit(n, name="AES_nonlinear_micro")
    for q in range(0, n, 2):
        qc.h(q)
        qc.t(q)
        if q + 1 < n:
            qc.cx(q, q + 1)
            qc.t(q + 1)
    for q in range(0, n - 2, 4):
        qc.ccx(q, q + 1, q + 2)
    return qc


def strip_t_fraction(circuit: QuantumCircuit, fraction: float = 0.2) -> QuantumCircuit:
    out = circuit.copy()
    t_idx = [i for i, inst in enumerate(out.data) if inst.operation.name in ("t", "tdg")]
    remove_n = max(1, int(len(t_idx) * fraction))
    for i in sorted(t_idx[:remove_n], reverse=True):
        del out.data[i]
    return out


def remove_cx_fraction(circuit: QuantumCircuit, fraction: float = 0.25) -> QuantumCircuit:
    out = circuit.copy()
    cx_idx = [i for i, inst in enumerate(out.data) if inst.operation.name == "cx"]
    remove_n = max(1, int(len(cx_idx) * fraction))
    for i in sorted(cx_idx[:remove_n], reverse=True):
        del out.data[i]
    return out


def apply_grpo_heuristic(circuit: QuantumCircuit) -> QuantumCircuit:
    grpo = GRPOOptimizer(GRPOConfig())
    with contextlib.redirect_stdout(io.StringIO()):
        return grpo.optimize_circuit(circuit.copy())


REWRITES = [
    ("grpo_heuristic", apply_grpo_heuristic),
    ("strip_20pct_t", lambda c: strip_t_fraction(c, 0.2)),
    ("strip_40pct_t", lambda c: strip_t_fraction(c, 0.4)),
    ("remove_25pct_cx", lambda c: remove_cx_fraction(c, 0.25)),
]


@dataclass
class CircuitSpec:
    name: str
    kind: PrimitiveKind
    builder: Callable[[], QuantumCircuit]
    use_grpo: bool = True


def baselines(ev: QuantumSecurityEvaluator, kind: PrimitiveKind, circuit: QuantumCircuit):
    if kind == PrimitiveKind.LATTICE:
        s0 = ev.classic_lattice_proxy(circuit, circuit, 1.0)
        q0 = ev.lattice_svp_proxy(circuit, circuit, 1.0)
    else:
        s0 = ev.classic_symmetric_proxy(circuit, circuit, 1.0)
        q0 = ev.symmetric_q_proxy(circuit, circuit, 1.0)
    return s0, q0


def measure(ev: QuantumSecurityEvaluator, kind: PrimitiveKind, original, candidate):
    if kind == PrimitiveKind.LATTICE:
        return (
            ev.classic_lattice_proxy(original, candidate, 1.0),
            ev.lattice_svp_proxy(candidate, original, 1.0),
        )
    return (
        ev.classic_symmetric_proxy(original, candidate, 1.0),
        ev.symmetric_q_proxy(candidate, original, 1.0),
    )


def greedy(spec: CircuitSpec) -> List[dict]:
    ev = QuantumSecurityEvaluator()
    original = spec.builder()
    s0, q0 = baselines(ev, spec.kind, original)
    current = original.copy()
    steps = []
    rewrites = REWRITES if spec.use_grpo else [r for r in REWRITES if r[0] != "grpo_heuristic"]

    improved = True
    while improved:
        improved = False
        best = None
        cur_t = count_t(current)
        for name, fn in rewrites:
            try:
                cand = fn(current)
            except Exception:
                continue
            if count_t(cand) >= cur_t:
                continue
            s, q = measure(ev, spec.kind, original, cand)
            best = (cand, name, count_t(cand))
        for mode, check_s, check_q in [
            ("unconstrained", False, False),
            ("classic", True, False),
            ("triple", True, True),
        ]:
            pass  # placeholder to satisfy linter
        # run three modes separately below
        break

    results = []
    for mode, need_s, need_q in [
        ("unconstrained", False, False),
        ("classic", True, False),
        ("triple", True, True),
    ]:
        cur = original.copy()
        steps = []
        rej_s = rej_q = 0
        imp = True
        while imp:
            imp = False
            best = None
            ct = count_t(cur)
            for name, fn in rewrites:
                try:
                    cand = fn(cur)
                except Exception:
                    continue
                if count_t(cand) >= ct:
                    continue
                s, q = measure(ev, spec.kind, original, cand)
                if need_s and s < s0 - 1e-6:
                    rej_s += 1
                    continue
                if need_q and q < q0 - 1e-6:
                    rej_q += 1
                    continue
                if best is None or count_t(cand) < best[2]:
                    best = (cand, name, count_t(cand))
            if best:
                cur, nm, _ = best
                steps.append(nm)
                imp = True
        sf, qf = measure(ev, spec.kind, original, cur)
        ot, ft = count_t(original), count_t(cur)
        results.append({
            "mode": mode,
            "original_t": ot,
            "final_t": ft,
            "reduction_pct": round((ot - ft) / max(ot, 1) * 100, 2),
            "classic_s0": round(s0, 4),
            "classic_s_final": round(sf, 4),
            "quantum_q0": round(q0, 4),
            "quantum_q_final": round(qf, 4),
            "steps": steps,
            "rejected_for_s": rej_s,
            "rejected_for_q": rej_q,
        })
    return results


def main():
    specs = [
        CircuitSpec("AES-nonlinear-micro", PrimitiveKind.SYMMETRIC, build_aes_nonlinear_micro, False),
        CircuitSpec("BGV-512", PrimitiveKind.SYMMETRIC, lambda: create_circuit("bgv-512").build_circuit(), True),
        CircuitSpec("Kyber-512", PrimitiveKind.LATTICE, lambda: Kyber512Circuit().build_circuit(), True),
    ]
    out = []
    start = time.time()
    for spec in specs:
        print(f"\n=== {spec.name} ===")
        modes = greedy(spec)
        c = spec.builder()
        ev = QuantumSecurityEvaluator()
        s0, q0 = baselines(ev, spec.kind, c)
        row = {
            "circuit": spec.name,
            "kind": spec.kind.value,
            "baseline_t": count_t(c),
            "classic_s0": round(s0, 4),
            "quantum_q0": round(q0, 4),
            "modes": modes,
        }
        out.append(row)
        for m in modes:
            print(f"  {m['mode']:14s} T {m['original_t']}->{m['final_t']} ({m['reduction_pct']}%) Q {m['quantum_q_final']}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {
        "timestamp": ts,
        "elapsed_seconds": round(time.time() - start, 2),
        "description": "Triple-gate ablation AES/BGV/Kyber",
        "circuits": out,
    }
    path = ROOT / "experiments_output" / f"triple_gate_ablation_{ts}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print("Wrote", path)


if __name__ == "__main__":
    main()
