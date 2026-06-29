#!/usr/bin/env python3
"""Smoke test: QuaSec-Gen generator + CryptoGRPO advantage on synthetic rewards."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from qiskit import QuantumCircuit

from alphasecure_quantum.quasec_gen.circuit_tokenizer import CircuitTokenizer, TaskPrompt
from alphasecure_quantum.quasec_gen.generator import QuaSecGenerator
from alphasecure_quantum.quasec_gen.rewards import CryptoRewardEvaluator
from alphasecure_quantum.quasec_gen.quantum_security import PrimitiveKind
from alphasecure_quantum.quasec_gen.cryptogrpo_aligner import (
    CryptoGRPOAligner,
    CryptoGRPOConfig,
    GeneratedSample,
)


def dummy_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    for i in range(4):
        qc.h(i)
        qc.t(i)
    return qc


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = CircuitTokenizer()
    gen = QuaSecGenerator(tok).to(device)
    prompt = TaskPrompt(task="S-box", qubits=4)
    prompt_ids = tok.build_prompt(prompt)

    seq, lps = gen.generate(prompt_ids, max_new_tokens=32)
    print("generated tokens:", len(seq), "logprob steps:", lps.numel())

    ev = CryptoRewardEvaluator()
    c = dummy_circuit()
    ar = ev.evaluate(c, security_score=0.95, baseline_security=0.9, baseline_t=4, baseline_quantum=0.4, primitive_kind=PrimitiveKind.SYMMETRIC)
    r = ar.reward
    print("reward:", round(r, 4), "triple_pass:", ar.valid)

    aligner = CryptoGRPOAligner(gen, ev, CryptoGRPOConfig(group_size=4))
    samples = [
        GeneratedSample(seq, lps, r, True),
        GeneratedSample(seq, lps, r - 0.1, True),
        GeneratedSample(seq, torch.zeros(0), -10.0, False),
        GeneratedSample(seq, lps, r + 0.05, True),
    ]
    adv = aligner.compute_advantages(samples)
    print("advantages:", [round(float(x), 3) for x in adv])
    print("OK")


if __name__ == "__main__":
    main()
