"""Tensor-factor tokenization for QuaSec-Gen prompts and sequences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Iterable


SPECIAL_TOKENS = [
    "<pad>", "<bos>", "<eos>", "<sep>",
    "[TASK:", "[QUBITS:", "[SECURITY:", "[GOAL:",
    "[FACTOR]", "[/FACTOR]", "[ANCHOR]", "[/ANCHOR]",
    "MIN_T_COUNT", "MAX_QUANTUM_SECURITY", "LEVEL-1", "LEVEL-2",
    "[ADVERSARY:", "QUANTUM", "CLASSICAL",
    "S-box", "BGV", "AES", "KEY_SCHEDULE", "QSCA", "QMASK",
    "RAND_MEASURE", "ORTHOGONAL", "PROBE-ORDER-1", "PROBE-ORDER-2",
    "[QMASK]", "[/QMASK]", "[RAND]", "[/RAND]",
]


@dataclass
class TaskPrompt:
    task: str
    qubits: int
    security_level: str = "LEVEL-1"
    adversary: str = "QUANTUM"
    goal: str = "MIN_T_COUNT"

    def to_tokens(self) -> List[str]:
        return [
            "<bos>",
            "[TASK:", self.task, "]",
            "[QUBITS:", str(self.qubits), "]",
            "[SECURITY:", self.security_level, "]",
            "[GOAL:", self.goal, "]",
            "[ADVERSARY:", self.adversary, "]",
            "<sep>",
        ]


@dataclass
class QSCAPrompt:
    """Prompt for Tier-II quantum side-channel protected generation."""

    qubits: int
    probe_order: int = 1
    security_level: str = "LEVEL-1"
    adversary: str = "QUANTUM"
    task: str = "QSCA"
    goal: str = "MIN_T_COUNT"

    def to_tokens(self) -> List[str]:
        order_tok = f"PROBE-ORDER-{self.probe_order}"
        return [
            "<bos>",
            "[TASK:", self.task, "]",
            "[QUBITS:", str(self.qubits), "]",
            "[SECURITY:", self.security_level, "]",
            "[GOAL:", self.goal, "]",
            "[ADVERSARY:", self.adversary, "]",
            order_tok,
            "QMASK", "RAND_MEASURE", "ORTHOGONAL",
            "<sep>",
        ]


class CircuitTokenizer:
    """Vocabulary for tensor-factor / OpenQASM hybrid token streams."""

    def __init__(self, max_factor_dim: int = 16):
        self.max_factor_dim = max_factor_dim
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        idx = 0
        for tok in SPECIAL_TOKENS:
            self._add(tok, idx)
            idx += 1
        for d in range(max_factor_dim):
            self._add(f"D{d}", idx)
            idx += 1
        for c in ["C0", "C1", "C-1", "H", "T", "Tdg", "CX"]:
            self._add(c, idx)
            idx += 1
        self.pad_id = self.token_to_id["<pad>"]
        self.bos_id = self.token_to_id["<bos>"]
        self.eos_id = self.token_to_id["<eos>"]

    def _add(self, tok: str, idx: int) -> None:
        self.token_to_id[tok] = idx
        self.id_to_token[idx] = tok

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode(self, tokens: Iterable[str]) -> List[int]:
        return [self.token_to_id.get(t, self.pad_id) for t in tokens]

    def decode(self, ids: Iterable[int]) -> List[str]:
        return [self.id_to_token.get(i, "<pad>") for i in ids]

    def build_prompt(self, prompt: TaskPrompt) -> List[int]:
        return self.encode(prompt.to_tokens())
