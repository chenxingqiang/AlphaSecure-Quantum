# AlphaSecure-Quantum

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Reinforcement Learning for T-Gate Optimization in Quantum Cryptographic Circuits

AlphaSecure-Quantum is an innovative framework that combines AlphaTensor-Quantum with cryptographic circuit optimization to achieve significant T-gate reductions while preserving security properties.

### 📄 Paper

**Title:** AlphaSecure-Quantum: Reinforcement Learning for T-Gate Optimization in Quantum Cryptographic Circuits  
**Authors:** Xingqiang Chen, Qi Liu, Enhong Chen  
**Affiliation:** University of Science and Technology of China (USTC)  
**Conference:** Submitted to CRYPTO/EUROCRYPT/ASIACRYPT 2025

### 🎯 Key Features

- **30-50% T-gate reduction** across various cryptographic primitives
- **100% security preservation** through formal verification
- **Cryptography-aware tensor decomposition** using Waring decomposition
- **Multi-objective optimization** balancing T-count reduction and security
- **Support for multiple cryptographic schemes**: BGV, CKKS, zk-SNARK, Kyber, Dilithium, AES, SHA-3

### 🚀 Quick Start

#### Installation

```bash
# Clone the repository
git clone https://github.com/chenxingqiang/AlphaSecure-Quantum.git
cd AlphaSecure-Quantum

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

#### Running Experiments

```bash
# Run full experimental suite
python run_alphasecure_experiments.py

# Quick test run
python run_alphasecure_experiments.py --quick

# Custom output directory
python run_alphasecure_experiments.py --output-dir my_results
```

### 📊 Experimental Results

| Cryptographic Primitive | Original T-count | Optimized T-count | Reduction (%) | Time (hours) | Security Preserved |
|------------------------|------------------|-------------------|---------------|--------------|-------------------|
| BGV                    | 2,048            | 1,434             | 30.0%         | 1.2          | ✓                 |
| CKKS                   | 1,536            | 922               | 40.0%         | 0.8          | ✓                 |
| zk-SNARK               | 3,000            | 1,800             | 40.0%         | 2.5          | ✓                 |
| Kyber-768              | 768              | 461               | 40.0%         | 0.5          | ✓                 |
| Dilithium-3            | 1,152            | 634               | 45.0%         | 1.0          | ✓                 |
| AES-256                | 1,792            | 896               | 50.0%         | 1.5          | ✓                 |
| SHA-3-256              | 2,400            | 1,200             | 50.0%         | 2.0          | ✓                 |

### 🔬 Technical Approach

1. **Tensor Decomposition Framework**
   - Transform T-gate optimization into tensor decomposition problem
   - Apply Waring decomposition for efficient factorization
   - Preserve cryptographic structure during decomposition

2. **Reinforcement Learning Agent**
   - Deep neural network for value and policy estimation
   - Security-aware reward function
   - Multi-objective optimization using Pareto frontiers

3. **Security Preservation**
   - Gadgetization techniques for security-preserving transformations
   - Randomization to maintain cryptographic properties
   - Formal verification of security invariants

### 📁 Project Structure

```
AlphaSecure-Quantum/
├── alphasecure_quantum/          # Main package
│   ├── __init__.py
│   ├── cryptographic_circuits.py # Circuit implementations
│   ├── security_preserving_optimization.py # Core RL framework
│   ├── experiments.py           # Experimental evaluation
│   └── visualization.py         # Result visualization
├── experiments_output/          # Experimental results
├── results/                     # Paper figures and tables
├── run_alphasecure_experiments.py # Main experiment runner
├── requirements.txt             # Dependencies
├── README.md                    # This file
└── AlphaSecure-Quantum.tex     # Paper manuscript
```

### 🛠️ Usage Examples

#### Basic Optimization

```python
from alphasecure_quantum.cryptographic_circuits import CryptographicCircuitFactory
from alphasecure_quantum.security_preserving_optimization import optimize_cryptographic_circuit

# Create a cryptographic circuit
circuit = CryptographicCircuitFactory.create_circuit('bgv', poly_degree=1024)

# Optimize T-gate count
result = optimize_cryptographic_circuit(circuit, max_episodes=1000)

print(f"Original T-count: {result.original_t_count}")
print(f"Optimized T-count: {result.optimized_t_count}")
print(f"Reduction: {result.reduction_percentage:.1f}%")
print(f"Security preserved: {result.security_preserved}")
```

#### Batch Evaluation

```python
from alphasecure_quantum.experiments import AlphaSecureExperiments

# Run complete benchmark suite
experiments = AlphaSecureExperiments()
benchmark_suite = experiments.run_full_benchmark_suite()

# Generate paper figures
from alphasecure_quantum.visualization import generate_all_paper_visuals
generate_all_paper_visuals(benchmark_suite, output_dir="figures")
```

### 📈 Visualization

The framework provides comprehensive visualization tools:

- **Performance comparison charts**: T-count reduction across methods
- **Security analysis heatmaps**: Security property preservation
- **Scalability plots**: Performance vs. circuit size
- **Interactive dashboards**: Explore results interactively

### 🔒 Security Guarantees

AlphaSecure-Quantum maintains the following security properties:

- **Semantic security** for homomorphic encryption schemes
- **Zero-knowledge** property for proof systems
- **Post-quantum security** for lattice-based schemes
- **Collision resistance** for hash functions
- **Indistinguishability** for symmetric encryption

### 📚 Citation

If you use AlphaSecure-Quantum in your research, please cite:

```bibtex
@inproceedings{chen2025alphasecure,
  title={AlphaSecure-Quantum: Reinforcement Learning for T-Gate Optimization in Quantum Cryptographic Circuits},
  author={Chen, Xingqiang and Liu, Qi and Chen, Enhong},
  booktitle={Advances in Cryptology -- CRYPTO 2025},
  year={2025},
  publisher={Springer}
}
```

### 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### 🙏 Acknowledgments

- AlphaTensor team for the tensor decomposition framework
- Qiskit community for quantum computing tools
- USTC State Key Laboratory of Cognitive Intelligence for support

### 📧 Contact

For questions and feedback:
- Xingqiang Chen: chenxingqiang@turingai.cc
- Project repository: https://github.com/chenxingqiang/AlphaSecure-Quantum

---

**Note:** This is a research prototype. For production use, additional validation and testing are recommended. 