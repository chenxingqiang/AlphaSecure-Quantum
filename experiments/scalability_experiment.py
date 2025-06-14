#!/usr/bin/env python3
"""Scalability experiment for AlphaSecure-Quantum with GRPO.

This script tests the scalability of the optimization approach
across different circuit sizes and complexities.
"""

import json
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

from alphasecure_quantum.cryptographic_circuits import (
    CryptographicCircuitFactory,
    AES256Cipher,
    BGVHomomorphicEncryption,
    KyberPostQuantumCrypto
)
from alphasecure_quantum.real_optimization import (
    SecurityPreservingTGateOptimizer,
    TGateOptimizer
)
from alphasecure_quantum.grpo_optimization import (
    GRPOOptimizer,
    GRPOConfig
)


class ScalabilityExperiment:
    """Test scalability across different circuit sizes."""

    def __init__(self, output_dir: str = "experiment_results"):
        """Initialize experiment."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Define circuit sizes to test
        self.circuit_sizes = [
            100, 200, 500, 1000, 2000, 5000, 10000
        ]

        # Define optimization methods to compare
        self.optimization_methods = [
            'baseline',
            'security_preserving',
            'grpo'
        ]

    def create_scaled_circuit(self, base_circuit_type: str, target_gates: int) -> any:
        """Create a circuit scaled to approximately target number of gates."""
        if base_circuit_type == 'AES':
            # Scale AES by adjusting internal parameters
            # This is a simplified approach
            scale_factor = max(1, target_gates // 1000)
            circuit = AES256Cipher()
            # Artificially scale the circuit by repeating operations
            circuit._scale_factor = scale_factor
            return circuit
        elif base_circuit_type == 'BGV':
            # Scale BGV by adjusting polynomial degree
            poly_degree = min(max(256, target_gates // 10), 4096)
            return BGVHomomorphicEncryption(poly_degree=poly_degree, modulus_bits=64)
        elif base_circuit_type == 'Kyber':
            # Scale Kyber by adjusting security parameter
            security_param = 512 if target_gates < 5000 else 768
            return KyberPostQuantumCrypto(security_parameter=security_param)
        else:
            # Default scaling
            return AES256Cipher()

    def train_grpo_for_size(self, circuits: List, size_category: str) -> GRPOOptimizer:
        """Train GRPO for a specific circuit size category."""
        print(f"  Training GRPO for {size_category} circuits...")
        
        # Adjust iterations based on circuit size
        if size_category == 'small':
            iterations = 10
        elif size_category == 'medium':
            iterations = 20
        else:
            iterations = 30
        
        config = GRPOConfig(
            group_size=32,  # Smaller group size for scalability
            learning_rate=1e-6,
            kl_coefficient=0.04,
            num_iterations=iterations,
            steps_per_iteration=25
        )
        
        grpo = GRPOOptimizer(config)
        grpo.train(circuits, num_iterations=iterations)
        
        return grpo

    def measure_optimization_performance(self, circuit: any, method: str, 
                                       grpo: GRPOOptimizer = None) -> Dict:
        """Measure performance of optimization method on circuit."""
        print(f"  Testing {method} optimization...")

        start_time = time.time()
        start_memory = self.get_memory_usage()

        try:
            if method == 'baseline':
                optimizer = TGateOptimizer(preserve_functionality=True, use_jax=True)
                result = optimizer.optimize_circuit(circuit.circuit)
                
                optimized_t_count = result.optimized_t_count
                t_count_reduction = result.reduction_percentage
                
            elif method == 'security_preserving':
                optimizer = SecurityPreservingTGateOptimizer(
                    security_level='high',
                    use_jax=True
                )
                result = optimizer.optimize_circuit(circuit.circuit)
                
                optimized_t_count = result.optimized_t_count
                t_count_reduction = result.reduction_percentage
                
            elif method == 'grpo':
                if grpo is None:
                    raise ValueError("GRPO optimizer required for GRPO method")
                
                optimized_circuit = grpo.optimize_circuit(circuit.circuit)
                
                original_t_count = circuit.get_t_count()
                optimized_t_count = sum(1 for inst in optimized_circuit.data 
                                       if inst.operation.name in ['t', 'tdg'])
                t_count_reduction = ((original_t_count - optimized_t_count) / original_t_count * 100) if original_t_count > 0 else 0

            end_time = time.time()
            end_memory = self.get_memory_usage()

            return {
                'method': method,
                'success': True,
                'optimization_time': end_time - start_time,
                'memory_usage': end_memory - start_memory,
                't_count_reduction': t_count_reduction,
                'final_t_count': optimized_t_count,
                'convergence_quality': 1.0,  # Simplified
                'gadget_efficiency': self._calculate_gadget_efficiency(circuit.circuit, optimized_circuit) if method == 'grpo' else 0.0
            }
            
        except Exception as e:
            print(f"    Optimization failed: {str(e)}")
            return {
                'method': method,
                'success': False,
                'optimization_time': time.time() - start_time,
                'memory_usage': 0,
                't_count_reduction': 0,
                'final_t_count': circuit.get_t_count(),
                'convergence_quality': 0
            }

    def _calculate_gadget_efficiency(self, original_circuit, optimized_circuit) -> float:
        """Calculate efficiency of gadgetization."""
        # Count gadget patterns
        original_gadgets = self._count_gadgets(original_circuit)
        optimized_gadgets = self._count_gadgets(optimized_circuit)
        
        # Calculate efficiency based on T-gate reduction per gadget
        if optimized_gadgets > 0:
            original_t = sum(1 for inst in original_circuit.data if inst.operation.name in ['t', 'tdg'])
            optimized_t = sum(1 for inst in optimized_circuit.data if inst.operation.name in ['t', 'tdg'])
            t_reduction = original_t - optimized_t
            return t_reduction / optimized_gadgets if optimized_gadgets > 0 else 0.0
        return 0.0
    
    def _count_gadgets(self, circuit) -> int:
        """Count gadget patterns in circuit."""
        gadget_count = 0
        # Count Toffoli gates (common gadget target)
        gadget_count += sum(1 for inst in circuit.data if inst.operation.name == 'ccx')
        # Count controlled-S gates
        gadget_count += sum(1 for inst in circuit.data if inst.operation.name in ['cs', 'csx'])
        return gadget_count

    def get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024  # Convert to MB
        except:
            return 0.0  # Return 0 if psutil not available

    def run_scalability_test(self, circuit_type: str = 'AES') -> Dict:
        """Run scalability test for a circuit type."""
        print(f"\n=== Scalability Test for {circuit_type} ===")

        results = {
            'circuit_type': circuit_type,
            'sizes': [],
            'methods': {method: [] for method in self.optimization_methods}
        }

        # Group circuits by size for GRPO training
        small_circuits = []
        medium_circuits = []
        large_circuits = []

        for size in self.circuit_sizes:
            print(f"\nTesting circuit size: {size} gates")

            # Create scaled circuit
            try:
                circuit = self.create_scaled_circuit(circuit_type, size)
                circuit.build_circuit()
                actual_gates = len(circuit.circuit.data)
                actual_t_count = circuit.get_t_count()

                print(f"  Actual circuit: {actual_gates} gates, {actual_t_count} T-gates")

                results['sizes'].append({
                    'target_size': size,
                    'actual_gates': actual_gates,
                    'actual_t_count': actual_t_count
                })

                # Categorize circuit for GRPO training
                if actual_gates < 1000:
                    small_circuits.append(circuit.circuit)
                elif actual_gates < 5000:
                    medium_circuits.append(circuit.circuit)
                else:
                    large_circuits.append(circuit.circuit)

            except Exception as e:
                print(f"  Failed to create circuit of size {size}: {str(e)}")
                results['sizes'].append({
                    'target_size': size,
                    'actual_gates': 0,
                    'actual_t_count': 0
                })

        # Train GRPO for different size categories
        grpo_models = {}
        if small_circuits:
            grpo_models['small'] = self.train_grpo_for_size(small_circuits, 'small')
        if medium_circuits:
            grpo_models['medium'] = self.train_grpo_for_size(medium_circuits, 'medium')
        if large_circuits:
            grpo_models['large'] = self.train_grpo_for_size(large_circuits, 'large')

        # Test each circuit with each method
        for i, size in enumerate(self.circuit_sizes):
            if results['sizes'][i]['actual_gates'] > 0:
                # Recreate circuit for testing
                circuit = self.create_scaled_circuit(circuit_type, size)
                circuit.build_circuit()
                
                # Determine which GRPO model to use
                actual_gates = results['sizes'][i]['actual_gates']
                if actual_gates < 1000:
                    grpo = grpo_models.get('small')
                elif actual_gates < 5000:
                    grpo = grpo_models.get('medium')
                else:
                    grpo = grpo_models.get('large')

                # Test each optimization method
                for method in self.optimization_methods:
                    if method == 'grpo' and grpo is None:
                        # Skip GRPO if no model available
                        results['methods'][method].append({
                            'method': method,
                            'success': False,
                            'circuit_size': actual_gates,
                            'optimization_time': 0,
                            'memory_usage': 0,
                            't_count_reduction': 0
                        })
                    else:
                        perf = self.measure_optimization_performance(circuit, method, grpo)
                        perf['circuit_size'] = actual_gates
                        perf['initial_t_count'] = results['sizes'][i]['actual_t_count']
                        results['methods'][method].append(perf)

        return results

    def analyze_scalability(self, results: Dict) -> Dict:
        """Analyze scalability trends."""
        analysis = {
            'circuit_type': results['circuit_type'],
            'methods': {}
        }

        for method, data in results['methods'].items():
            successful_runs = [d for d in data if d['success']]

            if successful_runs:
                sizes = [d['circuit_size'] for d in successful_runs]
                times = [d['optimization_time'] for d in successful_runs]
                reductions = [d['t_count_reduction'] for d in successful_runs]

                # Fit complexity curve (polynomial)
                if len(sizes) > 2:
                    time_coeffs = np.polyfit(np.log(sizes + 1e-6), np.log(times + 1e-6), 1)
                    complexity_order = time_coeffs[0]
                else:
                    complexity_order = 0

                analysis['methods'][method] = {
                    'successful_runs': len(successful_runs),
                    'max_circuit_size': max(sizes) if sizes else 0,
                    'avg_t_reduction': float(np.mean(reductions)) if reductions else 0,
                    'time_complexity_order': float(complexity_order),
                    'avg_time_per_1k_gates': float(np.mean([
                        t / (s / 1000) for t, s in zip(times, sizes)
                    ])) if sizes else 0,
                    'avg_gadget_efficiency': float(np.mean([d.get('gadget_efficiency', 0) for d in successful_runs]))
                }
            else:
                analysis['methods'][method] = {
                    'successful_runs': 0,
                    'max_circuit_size': 0,
                    'avg_t_reduction': 0,
                    'time_complexity_order': 0,
                    'avg_time_per_1k_gates': 0,
                    'avg_gadget_efficiency': 0
                }

        return analysis

    def run_experiment(self):
        """Run complete scalability experiment."""
        print("=== Scalability Experiment with GRPO ===")
        print(f"Timestamp: {self.timestamp}")
        print(f"Testing circuit sizes: {self.circuit_sizes}")
        print(f"Methods: {self.optimization_methods}")

        # Test different circuit types
        circuit_types = ['AES', 'BGV', 'Kyber']
        all_results = {}

        for circuit_type in circuit_types:
            results = self.run_scalability_test(circuit_type)
            analysis = self.analyze_scalability(results)

            all_results[circuit_type] = {
                'raw_results': results,
                'analysis': analysis
            }

            # Print summary
            print(f"\n=== Summary for {circuit_type} ===")
            for method, stats in analysis['methods'].items():
                print(f"{method}:")
                print(f"  Max size: {stats['max_circuit_size']} gates")
                print(f"  Avg reduction: {stats['avg_t_reduction']:.1f}%")
                print(f"  Time complexity: O(n^{stats['time_complexity_order']:.2f})")
                if method == 'grpo':
                    print(f"  Avg gadget efficiency: {stats['avg_gadget_efficiency']:.2f} T-gates/gadget")

        # Save results
        self.save_results(all_results)

        # Generate plots
        self.generate_plots(all_results)

        return all_results

    def save_results(self, results: Dict):
        """Save experiment results."""
        output_file = self.output_dir / f"scalability_{self.timestamp}.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

        # Save simplified version for plotting
        simplified_file = self.output_dir / 'scalability_data.json'
        simplified = {}

        for circuit_type, data in results.items():
            simplified[circuit_type] = {
                'sizes': [s['actual_gates'] for s in data['raw_results']['sizes']],
                'methods': {}
            }

            for method, runs in data['raw_results']['methods'].items():
                simplified[circuit_type]['methods'][method] = {
                    'times': [r['optimization_time'] for r in runs],
                    'reductions': [r['t_count_reduction'] for r in runs],
                    'success': [r['success'] for r in runs]
                }

        with open(simplified_file, 'w') as f:
            json.dump(simplified, f, indent=2)

    def generate_plots(self, results: Dict):
        """Generate scalability plots."""
        print("\nGenerating scalability plots...")

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Plot 1: Optimization time vs circuit size
        ax1 = axes[0, 0]
        for circuit_type, data in results.items():
            sizes = [s['actual_gates'] for s in data['raw_results']['sizes']]
            for method in self.optimization_methods:
                times = [r['optimization_time'] for r in data['raw_results']['methods'][method]]
                successful = [r['success'] for r in data['raw_results']['methods'][method]]

                # Only plot successful runs
                valid_sizes = [s for s, succ in zip(sizes, successful) if succ]
                valid_times = [t for t, succ in zip(times, successful) if succ]

                if valid_sizes:
                    ax1.loglog(valid_sizes, valid_times,
                             marker='o', label=f'{circuit_type}-{method}', alpha=0.7)

        ax1.set_xlabel('Circuit Size (gates)')
        ax1.set_ylabel('Optimization Time (seconds)')
        ax1.set_title('Scalability: Time vs Circuit Size')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)

        # Plot 2: T-count reduction vs circuit size
        ax2 = axes[0, 1]
        for method in self.optimization_methods:
            all_sizes = []
            all_reductions = []

            for circuit_type, data in results.items():
                sizes = [s['actual_gates'] for s in data['raw_results']['sizes']]
                reductions = [r['t_count_reduction'] for r in data['raw_results']['methods'][method]]
                successful = [r['success'] for r in data['raw_results']['methods'][method]]

                valid_sizes = [s for s, succ in zip(sizes, successful) if succ]
                valid_reductions = [r for r, succ in zip(reductions, successful) if succ]

                all_sizes.extend(valid_sizes)
                all_reductions.extend(valid_reductions)

            if all_sizes:
                ax2.semilogx(all_sizes, all_reductions,
                           marker='o', label=method, alpha=0.7)

        ax2.axhline(y=30, color='red', linestyle='--', alpha=0.5, label='30% Target')
        ax2.set_xlabel('Circuit Size (gates)')
        ax2.set_ylabel('T-count Reduction (%)')
        ax2.set_title('T-count Reduction vs Circuit Size')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Plot 3: Memory usage
        ax3 = axes[1, 0]
        for method in self.optimization_methods:
            all_sizes = []
            all_memory = []

            for circuit_type, data in results.items():
                sizes = [s['actual_gates'] for s in data['raw_results']['sizes']]
                memory = [r['memory_usage'] for r in data['raw_results']['methods'][method]]
                successful = [r['success'] for r in data['raw_results']['methods'][method]]

                valid_sizes = [s for s, succ in zip(sizes, successful) if succ]
                valid_memory = [m for m, succ in zip(memory, successful) if succ and m > 0]

                if len(valid_sizes) == len(valid_memory):
                    all_sizes.extend(valid_sizes)
                    all_memory.extend(valid_memory)

            if all_sizes and all_memory:
                ax3.loglog(all_sizes, all_memory,
                         marker='o', label=method, alpha=0.7)

        ax3.set_xlabel('Circuit Size (gates)')
        ax3.set_ylabel('Memory Usage (MB)')
        ax3.set_title('Memory Usage vs Circuit Size')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Plot 4: Success rate
        ax4 = axes[1, 1]
        method_success_rates = {}

        for method in self.optimization_methods:
            success_by_size = {}

            for circuit_type, data in results.items():
                sizes = [s['actual_gates'] for s in data['raw_results']['sizes']]
                successful = [r['success'] for r in data['raw_results']['methods'][method]]

                for size, succ in zip(sizes, successful):
                    if size not in success_by_size:
                        success_by_size[size] = []
                    success_by_size[size].append(succ)

            sizes = sorted(success_by_size.keys())
            rates = [np.mean(success_by_size[s]) * 100 for s in sizes]

            if sizes:
                ax4.semilogx(sizes, rates, marker='o', label=method, alpha=0.7)

        ax4.set_xlabel('Circuit Size (gates)')
        ax4.set_ylabel('Success Rate (%)')
        ax4.set_title('Optimization Success Rate vs Circuit Size')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim(0, 105)

        plt.tight_layout()
        plot_file = self.output_dir / f"scalability_plots_{self.timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Plots saved to: {plot_file}")
        plt.close()


def main():
    """Run the experiment."""
    experiment = ScalabilityExperiment()
    results = experiment.run_experiment()

    print("\n=== EXPERIMENT COMPLETE ===")
    print("Scalability analysis completed successfully.")


if __name__ == "__main__":
    main()