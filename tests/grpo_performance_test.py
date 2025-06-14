#!/usr/bin/env python3
"""
GRPO Performance Test for AlphaSecure-Quantum

This script tests the performance of GRPO optimization with JAX acceleration.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from typing import Dict, List, Tuple
import json

from qiskit import QuantumCircuit
from alphasecure_quantum.cryptographic_circuits import (
    CryptographicCircuitFactory,
    BGVHomomorphicEncryption,
    KyberPostQuantumCrypto,
    SHA3Hash,
    AES256Cipher,
    CKKSHomomorphicEncryption,
    ZKSNARKCircuit,
    DilithiumDigitalSignature
)
from alphasecure_quantum.grpo_optimization import (
    GRPOOptimizer,
    GRPOConfig
)
from alphasecure_quantum.real_optimization import (
    TGateOptimizer,
    SecurityPreservingTGateOptimizer,
    RealOptimizationResult
)

# JAX is required for GRPO
import jax
print(f"JAX version {jax.__version__} is available.")
print(f"JAX devices: {jax.devices()}")


def create_benchmark_circuits() -> Dict[str, QuantumCircuit]:
    """Create benchmark circuits for GRPO testing."""
    print("Creating benchmark circuits...")

    circuits = {}

    # Small circuits for quick testing
    circuits["BGV-512"] = BGVHomomorphicEncryption(poly_degree=512, modulus_bits=64).build_circuit()
    circuits["CKKS-256"] = CKKSHomomorphicEncryption(slots=256, precision_bits=30).build_circuit()

    # Medium circuits
    circuits["Kyber-512"] = KyberPostQuantumCrypto(security_parameter=512).build_circuit()
    circuits["AES-256"] = AES256Cipher().build_circuit()

    # Larger circuits
    circuits["SHA3-256"] = SHA3Hash(output_bits=256).build_circuit()
    circuits["zk-SNARK-100"] = ZKSNARKCircuit(constraint_count=100, variable_count=20).build_circuit()

    # Add Dilithium for completeness
    circuits["Dilithium-2"] = DilithiumDigitalSignature(security_level=2).build_circuit()

    print(f"Created {len(circuits)} benchmark circuits.")
    return circuits


def run_grpo_benchmark(
    circuits: Dict[str, QuantumCircuit],
    output_dir: Path,
    num_iterations: int = 10
) -> Dict[str, Dict[str, List[float]]]:
    """Run GRPO optimization benchmark."""
    results = {}

    # Configure GRPO
    config = GRPOConfig(
        group_size=64,
        learning_rate=1e-6,
        kl_coefficient=0.04,
        clip_epsilon=0.2,
        num_iterations=num_iterations,
        steps_per_iteration=50
    )

    # Initialize GRPO optimizer
    print("\nInitializing GRPO optimizer...")
    grpo = GRPOOptimizer(config)

    # Train GRPO on all circuits
    print("\nTraining GRPO on benchmark circuits...")
    circuit_list = list(circuits.values())
    start_time = time.time()
    grpo.train(circuit_list, num_iterations=num_iterations)
    training_time = time.time() - start_time
    print(f"GRPO training completed in {training_time:.2f}s")

    # Test on each circuit
    for name, circuit in circuits.items():
        print(f"\nBenchmarking circuit: {name}")
        print(f"  Qubits: {circuit.num_qubits}")

        results[name] = {
            "grpo": [],
            "baseline": [],
            "secure": [],
            "t_count_reduction_grpo": [],
            "t_count_reduction_baseline": [],
            "t_count_reduction_secure": []
        }

        # Count original T-gates
        original_t_count = sum(1 for inst in circuit.data
                              if inst.operation.name in ['t', 'tdg'])
        print(f"  Original T-count: {original_t_count}")

        # Run GRPO optimization
        print("  Running GRPO optimization...")
        try:
            start_time = time.time()
            optimized_circuit = grpo.optimize_circuit(circuit)
            elapsed = time.time() - start_time

            # Count optimized T-gates
            optimized_t_count = sum(1 for inst in optimized_circuit.data
                                   if inst.operation.name in ['t', 'tdg'])
            reduction = ((original_t_count - optimized_t_count) / original_t_count * 100) if original_t_count > 0 else 0

            print(f"    Time: {elapsed:.4f}s")
            print(f"    T-count reduction: {original_t_count} → {optimized_t_count} ({reduction:.2f}%)")

            results[name]["grpo"].append(elapsed)
            results[name]["t_count_reduction_grpo"].append(reduction)
        except Exception as e:
            print(f"    Error with GRPO: {str(e)}")

        # Run baseline optimization (with JAX)
        print("  Running baseline optimization...")
        try:
            optimizer = TGateOptimizer(use_jax=True)
            start_time = time.time()
            result = optimizer.optimize_circuit(circuit)
            elapsed = time.time() - start_time

            print(f"    Time: {elapsed:.4f}s")
            print(f"    T-count reduction: {result.reduction_percentage:.2f}%")

            results[name]["baseline"].append(elapsed)
            results[name]["t_count_reduction_baseline"].append(result.reduction_percentage)
        except Exception as e:
            print(f"    Error with baseline: {str(e)}")

        # Run security-preserving optimization (with JAX)
        print("  Running security-preserving optimization...")
        try:
            optimizer = SecurityPreservingTGateOptimizer(use_jax=True)
            start_time = time.time()
            result = optimizer.optimize_circuit(circuit)
            elapsed = time.time() - start_time

            print(f"    Time: {elapsed:.4f}s")
            print(f"    T-count reduction: {result.reduction_percentage:.2f}%")

            results[name]["secure"].append(elapsed)
            results[name]["t_count_reduction_secure"].append(result.reduction_percentage)
        except Exception as e:
            print(f"    Error with secure optimization: {str(e)}")

    return results


def create_comparison_plots(results: Dict[str, Dict[str, List[float]]], output_dir: Path) -> None:
    """Create comparison plots for GRPO vs other methods."""
    output_dir.mkdir(exist_ok=True, parents=True)

    # Prepare data for plotting
    circuit_names = list(results.keys())

    # Get average times and reductions for each method
    times_grpo = [np.mean(results[name]["grpo"]) if results[name]["grpo"] else 0
                  for name in circuit_names]
    times_baseline = [np.mean(results[name]["baseline"]) if results[name]["baseline"] else 0
                     for name in circuit_names]
    times_secure = [np.mean(results[name]["secure"]) if results[name]["secure"] else 0
                   for name in circuit_names]

    reductions_grpo = [np.mean(results[name]["t_count_reduction_grpo"]) if results[name]["t_count_reduction_grpo"] else 0
                      for name in circuit_names]
    reductions_baseline = [np.mean(results[name]["t_count_reduction_baseline"]) if results[name]["t_count_reduction_baseline"] else 0
                          for name in circuit_names]
    reductions_secure = [np.mean(results[name]["t_count_reduction_secure"]) if results[name]["t_count_reduction_secure"] else 0
                        for name in circuit_names]

    # Plot 1: Execution time comparison
    plt.figure(figsize=(14, 6))
    x = np.arange(len(circuit_names))
    width = 0.25

    plt.bar(x - width, times_grpo, width, label='GRPO', color='royalblue', alpha=0.8)
    plt.bar(x, times_baseline, width, label='Baseline', color='forestgreen', alpha=0.8)
    plt.bar(x + width, times_secure, width, label='Security-Preserving', color='firebrick', alpha=0.8)

    plt.xlabel('Circuit')
    plt.ylabel('Execution Time (s)')
    plt.title('GRPO vs Other Methods: Execution Time')
    plt.xticks(x, circuit_names, rotation=45)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'grpo_execution_time_comparison.pdf')
    plt.savefig(output_dir / 'grpo_execution_time_comparison.png')
    plt.close()

    # Plot 2: T-count reduction comparison
    plt.figure(figsize=(14, 6))

    plt.bar(x - width, reductions_grpo, width, label='GRPO', color='royalblue', alpha=0.8)
    plt.bar(x, reductions_baseline, width, label='Baseline', color='forestgreen', alpha=0.8)
    plt.bar(x + width, reductions_secure, width, label='Security-Preserving', color='firebrick', alpha=0.8)

    plt.xlabel('Circuit')
    plt.ylabel('T-Count Reduction (%)')
    plt.title('GRPO vs Other Methods: T-Count Reduction')
    plt.xticks(x, circuit_names, rotation=45)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    # Add 30% target line
    plt.axhline(y=30, color='red', linestyle='--', alpha=0.5, label='30% Target')

    plt.tight_layout()
    plt.savefig(output_dir / 'grpo_t_count_reduction_comparison.pdf')
    plt.savefig(output_dir / 'grpo_t_count_reduction_comparison.png')
    plt.close()

    # Plot 3: Efficiency plot (reduction per second)
    plt.figure(figsize=(12, 6))

    efficiency_grpo = [r/t if t > 0 else 0 for r, t in zip(reductions_grpo, times_grpo)]
    efficiency_baseline = [r/t if t > 0 else 0 for r, t in zip(reductions_baseline, times_baseline)]
    efficiency_secure = [r/t if t > 0 else 0 for r, t in zip(reductions_secure, times_secure)]

    plt.bar(x - width, efficiency_grpo, width, label='GRPO', color='royalblue', alpha=0.8)
    plt.bar(x, efficiency_baseline, width, label='Baseline', color='forestgreen', alpha=0.8)
    plt.bar(x + width, efficiency_secure, width, label='Security-Preserving', color='firebrick', alpha=0.8)

    plt.xlabel('Circuit')
    plt.ylabel('Efficiency (% Reduction per Second)')
    plt.title('GRPO vs Other Methods: Optimization Efficiency')
    plt.xticks(x, circuit_names, rotation=45)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'grpo_efficiency_comparison.pdf')
    plt.savefig(output_dir / 'grpo_efficiency_comparison.png')
    plt.close()

    # Save raw data
    with open(output_dir / 'grpo_benchmark_results.json', 'w') as f:
        # Convert numpy values to regular Python types for JSON serialization
        json_results = {}
        for circuit_name, circuit_results in results.items():
            json_results[circuit_name] = {}
            for key, values in circuit_results.items():
                json_results[circuit_name][key] = [float(val) for val in values]

        json.dump(json_results, f, indent=2)

    print(f"Plots and data saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="GRPO Performance Test")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiment_results/grpo_performance",
        help="Directory to save experiment results"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of GRPO training iterations"
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="Number of repetitions for each benchmark"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print("Running GRPO Performance Test")
    print(f"Output directory: {output_dir}")
    print(f"GRPO iterations: {args.iterations}")
    print(f"Repetitions: {args.repetitions}")

    # Create benchmark circuits
    circuits = create_benchmark_circuits()

    # Run optimization benchmark
    all_results = {}

    for i in range(args.repetitions):
        print(f"\nRepetition {i+1}/{args.repetitions}")
        results = run_grpo_benchmark(
            circuits,
            output_dir,
            num_iterations=args.iterations
        )

        # Merge results
        for circuit_name, circuit_results in results.items():
            if circuit_name not in all_results:
                all_results[circuit_name] = {
                    "grpo": [],
                    "baseline": [],
                    "secure": [],
                    "t_count_reduction_grpo": [],
                    "t_count_reduction_baseline": [],
                    "t_count_reduction_secure": []
                }

            for key, values in circuit_results.items():
                all_results[circuit_name][key].extend(values)

    # Create comparison plots
    create_comparison_plots(all_results, output_dir)

    # Print summary
    print("\n=== GRPO Performance Summary ===")
    print(f"{'Circuit':<15} {'GRPO Reduction':<20} {'Baseline Reduction':<20} {'Secure Reduction':<20}")
    print("-" * 75)

    for circuit_name in all_results.keys():
        grpo_red = np.mean(all_results[circuit_name]["t_count_reduction_grpo"]) if all_results[circuit_name]["t_count_reduction_grpo"] else 0
        base_red = np.mean(all_results[circuit_name]["t_count_reduction_baseline"]) if all_results[circuit_name]["t_count_reduction_baseline"] else 0
        sec_red = np.mean(all_results[circuit_name]["t_count_reduction_secure"]) if all_results[circuit_name]["t_count_reduction_secure"] else 0

        print(f"{circuit_name:<15} {grpo_red:>18.1f}% {base_red:>18.1f}% {sec_red:>18.1f}%")

    print("\nExperiment complete!")


if __name__ == "__main__":
    main()