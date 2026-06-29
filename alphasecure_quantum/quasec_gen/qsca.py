"""Quantum side-channel (QSCA) operational metrics and masked micro-circuits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set, Tuple

from qiskit import QuantumCircuit, QuantumRegister


@dataclass
class QSCAConfig:
    probe_order: int = 1
    key_qubits: Tuple[int, ...] = (0, 1, 2, 3)
    data_qubits: Tuple[int, ...] = (4, 5, 6, 7)


class QSCAEvaluator:
    """Operational QSCA proxy: masking, randomization, leakage, nonlinear data layer."""

    def __init__(self, config: Optional[QSCAConfig] = None):
        self.config = config or QSCAConfig()

    def _key_data_cx_count(self, circuit: QuantumCircuit) -> int:
        keys = set(self.config.key_qubits)
        data = set(self.config.data_qubits)
        count = 0
        for inst in circuit.data:
            if inst.operation.name != "cx":
                continue
            qs = {circuit.find_bit(q).index for q in inst.qubits}
            if qs & keys and qs & data:
                count += 1
        return count

    def _randomization_score(self, circuit: QuantumCircuit) -> float:
        keys = set(self.config.key_qubits)
        h_on_key = sum(
            1 for inst in circuit.data
            if inst.operation.name == "h"
            and any(circuit.find_bit(q).index in keys for q in inst.qubits)
        )
        return min(1.0, h_on_key / max(len(keys) * self.config.probe_order, 1))

    def _mask_register_score(self, circuit: QuantumCircuit) -> float:
        core = max(self.config.key_qubits) + 1 + len(self.config.data_qubits)
        if circuit.num_qubits <= core:
            return 0.0
        extra = circuit.num_qubits - core
        needed = len(self.config.key_qubits) * self.config.probe_order
        return min(1.0, extra / max(needed, 1))

    def _nonlinear_on_data(self, circuit: QuantumCircuit) -> int:
        data = set(self.config.data_qubits)
        return sum(
            1 for inst in circuit.data
            if inst.operation.name in ("t", "tdg")
            and any(circuit.find_bit(q).index in data for q in inst.qubits)
        )

    def qsca_absolute(self, circuit: QuantumCircuit, scale: float = 1.0) -> float:
        """Absolute QSCA strength in [0, scale]."""
        leak = self._key_data_cx_count(circuit)
        leak_f = max(0.0, 1.0 - leak / max(len(self.config.key_qubits), 1))
        rand_f = self._randomization_score(circuit)
        mask_f = self._mask_register_score(circuit)
        t_data = self._nonlinear_on_data(circuit)
        t_f = min(1.0, t_data / max(len(self.config.data_qubits), 1))
        return scale * min(1.0, 0.25 * leak_f + 0.25 * rand_f + 0.25 * mask_f + 0.25 * t_f)

    def qsca_score(
        self,
        baseline: QuantumCircuit,
        candidate: QuantumCircuit,
        scale: float = 1.0,
    ) -> float:
        """Relative QSCA admission score; baseline self-score uses absolute metric."""
        abs_b = self.qsca_absolute(baseline, scale)
        abs_c = self.qsca_absolute(candidate, scale)
        if abs_c < abs_b - 1e-6:
            return abs_c
        return scale * min(1.0, abs_c / max(abs_b, 1e-6))

    def qsca_ok(self, score: float, baseline: float) -> bool:
        return score >= baseline - 1e-9


def build_vulnerable_sbox_micro(n_key: int = 4, n_data: int = 4) -> QuantumCircuit:
    n = n_key + n_data
    qc = QuantumCircuit(n, name="SBOX_vulnerable")
    for k in range(n_key):
        qc.h(k)
        qc.t(k)
    for k in range(n_key):
        qc.cx(k, n_key + (k % n_data))
    for d in range(n_key, n):
        qc.t(d)
    return qc


def build_d1_quantum_masked_sbox(n_key: int = 4, n_data: int = 4) -> QuantumCircuit:
    n_mask = n_key
    key = QuantumRegister(n_key, "k")
    data = QuantumRegister(n_data, "d")
    mask = QuantumRegister(n_mask, "m")
    qc = QuantumCircuit(key, data, mask, name="SBOX_qmask_d1")
    for i in range(n_key):
        qc.h(mask[i])
        qc.h(key[i])
    for i in range(n_key):
        qc.cx(key[i], mask[i])
        qc.cx(mask[i], data[i % n_data])
        qc.t(data[i % n_data])
        qc.cx(mask[i], data[i % n_data])
    for i in range(n_key):
        qc.h(key[i])
    return qc


def remove_mask_registers(circuit: QuantumCircuit, n_core: int = 8) -> QuantumCircuit:
    out = QuantumCircuit(n_core, name=circuit.name)
    for inst in circuit.data:
        idxs = [circuit.find_bit(q).index for q in inst.qubits]
        if any(i >= n_core for i in idxs):
            continue
        out.append(inst.operation, [out.qubits[i] for i in idxs], [])
    return out


def strip_key_randomization(circuit: QuantumCircuit, key_qubits: Set[int]) -> QuantumCircuit:
    out = circuit.copy()
    for i in sorted(
        [
            j for j, inst in enumerate(out.data)
            if inst.operation.name == "h"
            and any(out.find_bit(q).index in key_qubits for q in inst.qubits)
        ],
        reverse=True,
    ):
        del out.data[i]
    return out
