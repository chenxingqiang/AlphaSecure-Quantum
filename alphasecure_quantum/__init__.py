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
from . import grpo_optimization

_OPTIONAL = [
    "tensor_decomposition_optimizer",
    "real_optimization",
    "gadgetization",
    "auto_discovery",
    "multi_objective_optimization",
    "hardware_adaptation",
]
__all__ = [
    "cryptographic_circuits",
    "security_preserving_optimization",
    "experiments",
    "visualization",
    "grpo_optimization",
]
for _name in _OPTIONAL:
    try:
        _mod = __import__(f"{__name__}.{_name}", fromlist=[_name])
        globals()[_name] = _mod
        __all__.append(_name)
    except ImportError:
        pass
 