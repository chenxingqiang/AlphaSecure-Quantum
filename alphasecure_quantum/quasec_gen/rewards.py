"""Reward and triple admission: functional, classic S(C), quantum Q(C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from qiskit import QuantumCircuit

from .quantum_security import PrimitiveKind, QuantumSecurityEvaluator


@dataclass
class RewardConfig:
    veto_penalty: float = -10.0
    security_bonus_weight: float = 0.2
    quantum_bonus_weight: float = 0.15
    baseline_t: int = 64
    require_quantum_gate: bool = True


@dataclass
class AdmissionResult:
    reward: float
    valid: bool
    classic_pass: bool
    quantum_pass: bool
    functional_pass: bool


class CryptoRewardEvaluator:
    """Independent evaluator with optional quantum-adversary admission."""

    def __init__(self, config: Optional[RewardConfig] = None):
        self.config = config or RewardConfig()
        self.quantum_eval = QuantumSecurityEvaluator()

    def count_t(self, circuit: QuantumCircuit) -> int:
        return sum(1 for inst in circuit.data if inst.operation.name in ("t", "tdg"))

    def functional_ok(self, circuit: QuantumCircuit) -> bool:
        return circuit.num_qubits > 0 and len(circuit.data) > 0

    def security_ok(self, security_score: float, baseline: float) -> bool:
        return security_score >= baseline

    def evaluate(
        self,
        circuit: QuantumCircuit,
        security_score: float,
        baseline_security: float,
        baseline_t: Optional[int] = None,
        quantum_score: Optional[float] = None,
        baseline_quantum: Optional[float] = None,
        primitive_kind: PrimitiveKind = PrimitiveKind.GENERIC,
    ) -> AdmissionResult:
        cfg = self.config
        func_ok = self.functional_ok(circuit)
        classic_ok = self.security_ok(security_score, baseline_security)

        if quantum_score is None:
            q_base = baseline_quantum if baseline_quantum is not None else 1.0
            quantum_score = self.quantum_eval.score(circuit, primitive_kind, q_base)
        q_base = baseline_quantum if baseline_quantum is not None else quantum_score
        quantum_ok = True
        if cfg.require_quantum_gate and baseline_quantum is not None:
            quantum_ok = self.quantum_eval.quantum_ok(quantum_score, baseline_quantum)

        if not func_ok or not classic_ok or not quantum_ok:
            return AdmissionResult(cfg.veto_penalty, False, classic_ok, quantum_ok, func_ok)

        t = self.count_t(circuit)
        base = baseline_t or cfg.baseline_t
        r_t = -(t - base) / max(base, 1)
        r_s = cfg.security_bonus_weight * max(0.0, security_score - baseline_security)
        r_q = cfg.quantum_bonus_weight * max(0.0, quantum_score - (baseline_quantum or quantum_score))
        return AdmissionResult(r_t + r_s + r_q, True, classic_ok, quantum_ok, func_ok)

    def compute(
        self,
        circuit: QuantumCircuit,
        security_score: float,
        baseline_security: float,
        baseline_t: Optional[int] = None,
        quantum_score: Optional[float] = None,
        baseline_quantum: Optional[float] = None,
        primitive_kind: PrimitiveKind = PrimitiveKind.GENERIC,
    ) -> float:
        return self.evaluate(
            circuit,
            security_score,
            baseline_security,
            baseline_t,
            quantum_score,
            baseline_quantum,
            primitive_kind,
        ).reward
