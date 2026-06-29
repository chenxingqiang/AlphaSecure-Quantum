"""CryptoGRPO: security-gated group-relative alignment for generative policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F

from .generator import QuaSecGenerator
from .rewards import CryptoRewardEvaluator


@dataclass
class CryptoGRPOConfig:
    group_size: int = 64
    clip_epsilon: float = 0.2
    kl_coefficient: float = 0.04
    invalid_advantage: float = -2.0
    learning_rate: float = 1e-5


@dataclass
class GeneratedSample:
    token_ids: List[int]
    log_probs: torch.Tensor
    reward: float
    valid: bool


class CryptoGRPOAligner:
    """Align QuaSecGenerator with security-first group-relative advantages."""

    def __init__(
        self,
        generator: QuaSecGenerator,
        evaluator: CryptoRewardEvaluator,
        config: Optional[CryptoGRPOConfig] = None,
    ):
        self.generator = generator
        self.evaluator = evaluator
        self.config = config or CryptoGRPOConfig()
        self.optimizer = torch.optim.AdamW(generator.parameters(), lr=self.config.learning_rate)

    def compute_advantages(self, samples: Sequence[GeneratedSample]) -> torch.Tensor:
        cfg = self.config
        valid_rewards = [s.reward for s in samples if s.valid]
        if not valid_rewards:
            return torch.full((len(samples),), cfg.invalid_advantage)
        mean_r = sum(valid_rewards) / len(valid_rewards)
        var = sum((r - mean_r) ** 2 for r in valid_rewards) / max(len(valid_rewards), 1)
        std = max(var ** 0.5, 1e-6)
        adv = []
        for s in samples:
            if s.valid:
                adv.append((s.reward - mean_r) / std)
            else:
                adv.append(cfg.invalid_advantage)
        return torch.tensor(adv, dtype=torch.float32)

    def policy_loss(self, samples: Sequence[GeneratedSample], advantages: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        losses = []
        for s, adv in zip(samples, advantages):
            if s.log_probs.numel() == 0:
                continue
            ratio = torch.exp(s.log_probs.sum())
            clipped = torch.clamp(ratio, 1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon)
            losses.append(-torch.min(ratio * adv, clipped * adv))
        if not losses:
            return torch.tensor(0.0, requires_grad=True)
        return torch.stack(losses).mean()

    def train_step(self, samples: Sequence[GeneratedSample]) -> float:
        self.generator.train()
        advantages = self.compute_advantages(samples)
        loss = self.policy_loss(samples, advantages)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.generator.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.detach())
