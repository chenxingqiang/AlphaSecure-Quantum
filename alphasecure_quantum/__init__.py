"""AlphaSecure-Quantum: Reinforcement Learning for T-Gate Optimization in Quantum Cryptographic Circuits.

This package extends AlphaTensor-Quantum to optimize T-gate counts in quantum cryptographic circuits
while preserving security properties.

Key features:
- Cryptography-aware tensor decomposition
- Security-preserving gadgetization techniques
- Multi-objective optimization for T-count reduction and security preservation
- Support for various cryptographic primitives (BGV, CKKS, zk-SNARK, Kyber, Dilithium, AES, SHA-3)
- Advanced gadgetization (Toffoli, CS, measurement-based uncomputation, Hadamard)
- Automatic pattern discovery using reinforcement learning
- Multi-objective optimization (T-count, T-depth, latency, energy)
- Hardware-specific adaptation for major quantum platforms
- Security-aware randomization and key-data separation
- Group Relative Policy Optimization (GRPO) for efficient RL training
"""

__version__ = "2.1.0"
__author__ = "Xingqiang Chen"
__email__ = "chenxingqiang@turingai.cc"

from . import cryptographic_circuits
from . import security_preserving_optimization
from . import experiments
from . import visualization
from . import tensor_decomposition_optimizer
from . import real_optimization
from . import gadgetization
from . import auto_discovery
from . import multi_objective_optimization
from . import hardware_adaptation
from . import grpo_optimization

__all__ = [
    "cryptographic_circuits",
    "security_preserving_optimization", 
    "experiments",
    "visualization",
    "tensor_decomposition_optimizer",
    "real_optimization",
    "gadgetization",
    "auto_discovery",
    "multi_objective_optimization",
    "hardware_adaptation",
    "grpo_optimization"
] 