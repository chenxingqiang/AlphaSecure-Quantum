"""Three-stage QuaSec-Gen training: pretrain, SFT, CryptoGRPO alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

from .circuit_tokenizer import CircuitTokenizer, TaskPrompt
from .generator import QuaSecGenerator, GeneratorConfig
from .rewards import CryptoRewardEvaluator
from .cryptogrpo_aligner import CryptoGRPOAligner, CryptoGRPOConfig, GeneratedSample


@dataclass
class TrainingConfig:
    pretrain_epochs: int = 1
    sft_epochs: int = 1
    grpo_iterations: int = 5
    group_size: int = 8
    device: str = "cpu"


class QuaSecGenTrainer:
    """Orchestrates pretrain -> SFT -> CryptoGRPO."""

    def __init__(
        self,
        tokenizer: Optional[CircuitTokenizer] = None,
        gen_config: Optional[GeneratorConfig] = None,
        train_config: Optional[TrainingConfig] = None,
    ):
        self.tokenizer = tokenizer or CircuitTokenizer()
        self.gen = QuaSecGenerator(self.tokenizer, gen_config)
        self.train_config = train_config or TrainingConfig()
        self.evaluator = CryptoRewardEvaluator()
        self.aligner = CryptoGRPOAligner(
            self.gen,
            self.evaluator,
            CryptoGRPOConfig(group_size=self.train_config.group_size),
        )

    def pretrain_step(self, batch_ids: torch.Tensor) -> float:
        self.gen.train()
        logits = self.gen(batch_ids[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            batch_ids[:, 1:].reshape(-1),
        )
        self.aligner.optimizer.zero_grad()
        loss.backward()
        self.aligner.optimizer.step()
        return float(loss.detach())

    def grpo_iteration(self, prompt: TaskPrompt, circuits_fn) -> float:
        """Sample group_size candidates per prompt; circuits_fn maps token seq -> (circuit, S)."""
        cfg = self.train_config
        prompt_ids = self.tokenizer.build_prompt(prompt)
        samples: List[GeneratedSample] = []
        baseline_s = 0.9
        baseline_t = 64
        for _ in range(cfg.group_size):
            seq, lps = self.gen.generate(prompt_ids, max_new_tokens=64)
            circuit, sec = circuits_fn(seq)
            r = self.evaluator.compute(circuit, sec, baseline_s, baseline_t)
            valid = r > self.evaluator.config.veto_penalty + 1
            samples.append(GeneratedSample(seq, lps.detach().requires_grad_(True), r, valid))
        return self.aligner.train_step(samples)
