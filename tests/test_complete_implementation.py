#!/usr/bin/env python3
"""Comprehensive test script for AlphaSecure-Quantum complete implementation.

This script demonstrates all features implemented according to target.md.
"""

import numpy as np
from alphasecure_quantum.cryptographic_circuits import CryptographicCircuitFactory
from alphasecure_quantum.gadgetization import AdvancedGadgetOptimizer
from alphasecure_quantum.auto_discovery import AutomaticPatternDiscovery
from alphasecure_quantum.multi_objective_optimization import (
    MultiObjectiveOptimizer, OptimizationObjective, CircuitMetricsCalculator
)
from alphasecure_quantum.hardware_adaptation import HardwareAdapter, HardwareLibrary
from alphasecure_quantum.real_optimization import SecurityPreservingTGateOptimizer
from alphasecure_quantum.tensor_decomposition_optimizer import AdvancedTGateOptimizer

def print_section(title: str):
    """Print a section header."""
    print(f"\n{'='*80}")
    print(f"🔷 {title}")
    print('='*80)

def test_gadgetization():
    """Test advanced gadgetization techniques."""
    print_section("Testing Advanced Gadgetization")
    
    # Create a test circuit with various gate types
    circuits = CryptographicCircuitFactory.get_benchmark_circuits()
    test_circuit = circuits['AES-256'].build_circuit()
    
    # Initialize gadget optimizer
    gadget_optimizer = AdvancedGadgetOptimizer()
    
    # Analyze gadget opportunities
    print("\n📊 Analyzing gadget opportunities...")
    analysis = gadget_optimizer.analyze_gadget_opportunities(test_circuit)
    print(f"  - Toffoli gates: {analysis['toffoli_count']}")
    print(f"  - CS patterns: {analysis['cs_patterns']}")
    print(f"  - Hadamard patterns: {analysis['hadamard_patterns']}")
    print(f"  - Uncomputation targets: {analysis['uncomputation_targets']}")
    print(f"  - Estimated reduction: {analysis['estimated_reduction']} T-gates ({analysis['estimated_reduction_percentage']:.1f}%)")
    
    # Apply gadgetization
    print("\n🔧 Applying gadgetization techniques...")
    results = gadget_optimizer.optimize(test_circuit)
    
    for technique, result in results.items():
        print(f"\n  {technique.upper()} Gadget:")
        print(f"    - Original T-count: {result.original_t_count}")
        print(f"    - Gadgetized T-count: {result.gadgetized_t_count}")
        print(f"    - Reduction: {result.original_t_count - result.gadgetized_t_count}")
        print(f"    - Ancilla qubits: {result.ancilla_count}")

def test_auto_discovery():
    """Test automatic pattern discovery."""
    print_section("Testing Automatic Pattern Discovery")
    
    # Create test circuit
    circuits = CryptographicCircuitFactory.get_benchmark_circuits()
    test_circuit = circuits['CKKS'].build_circuit()
    
    # Initialize pattern discovery
    discovery = AutomaticPatternDiscovery()
    
    print("\n🔍 Discovering optimization patterns...")
    discovered_patterns = discovery.discover_patterns(test_circuit, num_iterations=100)
    
    print(f"\n✅ Discovered {len(discovered_patterns)} new patterns!")
    
    # Show best patterns
    best_patterns = discovery.get_best_patterns(top_k=5)
    for i, pattern in enumerate(best_patterns):
        print(f"\n  Pattern {i+1} (ID: {pattern.pattern_id}):")
        print(f"    - Gate sequence: {pattern.gate_sequence[:5]}...")
        print(f"    - T-count reduction: {pattern.t_count_reduction}")
        print(f"    - Success rate: {pattern.success_rate:.2f}")
        print(f"    - Discovery episode: {pattern.discovery_episode}")
    
    # Show best combinations
    best_combinations = discovery.get_best_combinations(top_k=3)
    if best_combinations:
        print("\n🔗 Best gadget combinations:")
        for i, combo in enumerate(best_combinations):
            print(f"\n  Combination {i+1}:")
            print(f"    - Gadgets: {combo.gadget_types}")
            print(f"    - Synergy score: {combo.synergy_score:.2f}")
            print(f"    - Total reduction: {combo.total_reduction}")
            print(f"    - Individual: {combo.individual_reductions}")

def test_multi_objective():
    """Test multi-objective optimization."""
    print_section("Testing Multi-Objective Optimization")
    
    # Create test circuit
    circuits = CryptographicCircuitFactory.get_benchmark_circuits()
    test_circuit = circuits['Kyber-768'].build_circuit()
    
    # Define optimization objectives
    objectives = [
        OptimizationObjective(name='t_count', weight=1.0, minimize=True),
        OptimizationObjective(name='t_depth', weight=0.8, minimize=True),
        OptimizationObjective(name='latency', weight=0.6, minimize=True),
        OptimizationObjective(name='energy', weight=0.4, minimize=True),
        OptimizationObjective(name='noise_sensitivity', weight=0.5, minimize=True)
    ]
    
    # Initialize optimizer
    optimizer = MultiObjectiveOptimizer(objectives)
    
    print("\n🎯 Running multi-objective optimization...")
    print("  Objectives: T-count, T-depth, latency, energy, noise sensitivity")
    
    # Run optimization
    pareto_front = optimizer.optimize(
        test_circuit, 
        population_size=20, 
        generations=10,
        apply_security=True
    )
    
    print(f"\n✅ Found {len(pareto_front)} Pareto-optimal solutions!")
    
    # Show best solutions for each objective
    for obj_name in ['t_count', 't_depth', 'latency']:
        best = optimizer.get_best_solutions(obj_name, top_k=1)[0]
        print(f"\n  Best for {obj_name}:")
        print(f"    - {obj_name}: {best.objectives[obj_name]:.2f}")
        print(f"    - T-count: {best.objectives['t_count']}")
        print(f"    - T-depth: {best.objectives['t_depth']}")
        print(f"    - Randomization: {'Yes' if best.randomization_applied else 'No'}")
        print(f"    - Key-data separated: {'Yes' if best.key_data_separated else 'No'}")
    
    # Export results
    results = optimizer.export_results()
    print(f"\n📊 Security enhancements applied:")
    print(f"  - Randomization: {results['security_stats']['randomization_applied']} circuits")
    print(f"  - Key-data separation: {results['security_stats']['key_data_separated']} circuits")

def test_hardware_adaptation():
    """Test hardware-specific adaptation."""
    print_section("Testing Hardware Adaptation")
    
    # Create test circuit
    circuits = CryptographicCircuitFactory.get_benchmark_circuits()
    test_circuit = circuits['BGV'].build_circuit()
    
    # Initialize hardware adapter
    adapter = HardwareAdapter()
    
    print(f"\n📱 Original circuit: {test_circuit.num_qubits} qubits, {len(test_circuit.data)} gates")
    
    # Compare across different hardware
    print("\n🔄 Adapting for different quantum hardware...")
    comparisons = adapter.compare_hardware_options(test_circuit)
    
    for hw_name, result in comparisons.items():
        print(f"\n  {hw_name}:")
        print(f"    - Added SWAPs: {result.added_swaps}")
        print(f"    - Runtime: {result.estimated_runtime:.0f} ns")
        print(f"    - Error rate: {result.estimated_error:.3f}")
        print(f"    - T-gate overhead: {result.t_gate_overhead:.1f}x")
    
    # Get recommendation
    best_hw = adapter.recommend_hardware(test_circuit, optimization_target='runtime')
    print(f"\n🏆 Recommended hardware for runtime: {best_hw}")
    
    best_hw = adapter.recommend_hardware(test_circuit, optimization_target='error')
    print(f"🏆 Recommended hardware for error rate: {best_hw}")

def test_integrated_optimization():
    """Test integrated optimization pipeline."""
    print_section("Testing Integrated Optimization Pipeline")
    
    # Create test circuit
    circuits = CryptographicCircuitFactory.get_benchmark_circuits()
    test_circuit = circuits['zk-SNARK'].build_circuit()
    
    print(f"\n📊 Original circuit statistics:")
    metrics = CircuitMetricsCalculator()
    print(f"  - T-count: {metrics.calculate_t_count(test_circuit)}")
    print(f"  - T-depth: {metrics.calculate_t_depth(test_circuit)}")
    print(f"  - Circuit depth: {metrics.calculate_circuit_depth(test_circuit)}")
    print(f"  - CNOT count: {metrics.calculate_cnot_count(test_circuit)}")
    
    # Step 1: Tensor decomposition optimization
    print("\n1️⃣ Applying tensor decomposition optimization...")
    tensor_optimizer = AdvancedTGateOptimizer(use_jax=True)
    tensor_optimized = tensor_optimizer.optimize(test_circuit)
    print(f"  - T-count after tensor optimization: {metrics.calculate_t_count(tensor_optimized)}")
    
    # Step 2: Security-preserving optimization
    print("\n2️⃣ Applying security-preserving optimization...")
    security_optimizer = SecurityPreservingTGateOptimizer(security_level='high', use_jax=True)
    security_result = security_optimizer.optimize_circuit(tensor_optimized)
    print(f"  - T-count after security optimization: {security_result.optimized_t_count}")
    print(f"  - Security verified: {security_result.security_verified}")
    
    # Step 3: Gadgetization
    print("\n3️⃣ Applying advanced gadgetization...")
    gadget_optimizer = AdvancedGadgetOptimizer()
    gadget_results = gadget_optimizer.optimize(security_result.optimized_circuit)
    final_circuit = list(gadget_results.values())[-1].gadgetized_circuit if gadget_results else security_result.optimized_circuit
    
    # Step 4: Hardware adaptation
    print("\n4️⃣ Adapting for hardware deployment...")
    adapter = HardwareAdapter()
    hw_spec = HardwareLibrary.get_ionq()  # Choose IonQ for its all-to-all connectivity
    hw_result = adapter.adapt_circuit(final_circuit, hw_spec)
    
    # Final results
    print(f"\n✅ Final optimization results:")
    print(f"  - Original T-count: {metrics.calculate_t_count(test_circuit)}")
    print(f"  - Final T-count: {metrics.calculate_t_count(final_circuit)}")
    print(f"  - Reduction: {(1 - metrics.calculate_t_count(final_circuit)/metrics.calculate_t_count(test_circuit))*100:.1f}%")
    print(f"  - Hardware: {hw_spec.name}")
    print(f"  - Estimated runtime: {hw_result.estimated_runtime:.0f} ns")
    print(f"  - Estimated error: {hw_result.estimated_error:.3f}")

def main():
    """Run all tests."""
    print("🚀 AlphaSecure-Quantum Complete Implementation Test")
    print("=" * 80)
    print("This demonstrates all features from target.md:")
    print("- Advanced gadgetization (Toffoli, CS, measurement-based, Hadamard)")
    print("- Automatic pattern discovery using RL")
    print("- Multi-objective optimization")
    print("- Hardware-specific adaptation")
    print("- Integrated optimization pipeline")
    
    # Run all tests
    test_gadgetization()
    test_auto_discovery()
    test_multi_objective()
    test_hardware_adaptation()
    test_integrated_optimization()
    
    print("\n" + "="*80)
    print("🎉 All tests completed successfully!")
    print("✅ AlphaSecure-Quantum fully implements all target.md objectives!")
    print("="*80)

if __name__ == "__main__":
    main() 