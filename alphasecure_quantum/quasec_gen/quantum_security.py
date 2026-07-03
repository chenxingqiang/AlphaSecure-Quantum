"""Operational quantum-adversary security proxies for CryptoGRPO admission.

These are compilation-time surrogates, not game-based IND-CPA or QROM reductions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from qiskit import QuantumCircuit


class PrimitiveKind(str, Enum):
    SYMMETRIC = "symmetric"
    LATTICE = "lattice"
    HASH = "hash"
    GENERIC = "generic"


@dataclass
class QuantumSecurityConfig:
    grover_penalty_weight: float = 1.0
    lattice_svp_weight: float = 1.0
    hash_collision_weight: float = 1.0


class QuantumSecurityEvaluator:
    """Compute Q(C) and classic lattice proxies relative to a baseline circuit."""

    def __init__(self, config: Optional[QuantumSecurityConfig] = None):
        self.config = config or QuantumSecurityConfig()

    @staticmethod
    def _structure_features(circuit: QuantumCircuit) -> Tuple[float, float, float]:
        n = max(len(circuit.data), 1)
        cx = sum(1 for inst in circuit.data if inst.operation.name == "cx")
        ccx = sum(1 for inst in circuit.data if inst.operation.name == "ccx")
        t = sum(1 for inst in circuit.data if inst.operation.name in ("t", "tdg"))
        return cx / n, ccx / n, t / n

    @staticmethod
    def _relative_factors(
        baseline: QuantumCircuit, candidate: QuantumCircuit
    ) -> Tuple[float, float, float]:
        b_ent, b_nl, b_t = QuantumSecurityEvaluator._structure_features(baseline)
        c_ent, c_nl, c_t = QuantumSecurityEvaluator._structure_features(candidate)

        def rel(c_val: float, b_val: float) -> float:
            if b_val < 1e-9:
                return 1.0 if c_val < 1e-9 else 0.0
            return min(1.0, c_val / b_val)

        return rel(c_ent, b_ent), rel(c_nl, b_nl), rel(c_t, b_t)


    def classic_symmetric_proxy(
        self,
        baseline_circuit: QuantumCircuit,
        candidate: QuantumCircuit,
        scale: float = 1.0,
    ) -> float:
        ent_f, nl_f, t_f = self._relative_factors(baseline_circuit, candidate)
        return scale * min(1.0, 0.4 * ent_f + 0.35 * nl_f + 0.25 * t_f)

    def symmetric_q_proxy(
        self,
        circuit: QuantumCircuit,
        baseline_circuit: Optional[QuantumCircuit] = None,
        scale: float = 1.0,
    ) -> float:
        base = baseline_circuit or circuit
        ent_f, nl_f, t_f = self._relative_factors(base, circuit)
        return scale * min(ent_f, nl_f, t_f)

    def classic_lattice_proxy(
        self,
        baseline_circuit: QuantumCircuit,
        candidate: QuantumCircuit,
        scale: float = 1.0,
    ) -> float:
        """Classic compilation security: entanglement + nonlinear shell (ignores T-stripping)."""
        ent_f, nl_f, _ = self._relative_factors(baseline_circuit, candidate)
        return scale * min(1.0, 0.55 * ent_f + 0.45 * nl_f)

    def lattice_svp_proxy(
        self,
        circuit: QuantumCircuit,
        baseline_circuit: Optional[QuantumCircuit] = None,
        scale: float = 1.0,
    ) -> float:
        """Quantum-adversary proxy: conservative min over entanglement, nonlinear, T density."""
        base = baseline_circuit or circuit
        ent_f, nl_f, t_f = self._relative_factors(base, circuit)
        return scale * min(ent_f, nl_f, t_f)

    def effective_key_bits(self, circuit: QuantumCircuit, nominal_bits: int = 128) -> float:
        t_count = sum(1 for inst in circuit.data if inst.operation.name in ("t", "tdg"))
        depth = circuit.depth()
        nonlinear_density = t_count / max(depth, 1)
        penalty = max(0.0, 0.15 - nonlinear_density) * self.config.grover_penalty_weight
        return max(0.0, nominal_bits / 2.0 - penalty * nominal_bits)

    def hash_collision_proxy(self, circuit: QuantumCircuit, bits: int = 256) -> float:
        width = circuit.num_qubits
        return bits * min(1.0, width / max(bits / 8, 1))

    def score(
        self,
        circuit: QuantumCircuit,
        kind: PrimitiveKind = PrimitiveKind.GENERIC,
        baseline_circuit: Optional[QuantumCircuit] = None,
        scale: float = 1.0,
    ) -> float:
        base = baseline_circuit or circuit
        if kind == PrimitiveKind.SYMMETRIC:
            return self.effective_key_bits(circuit) / 64.0
        if kind == PrimitiveKind.LATTICE:
            return self.lattice_svp_proxy(circuit, base, scale)
        if kind == PrimitiveKind.HASH:
            return self.hash_collision_proxy(circuit) / 256.0
        return scale

    def quantum_ok(self, score: float, baseline: float) -> bool:
        return score >= baseline - 1e-9
