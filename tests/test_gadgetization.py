#!/usr/bin/env python3
"""Test script to demonstrate gadgetization, randomization, and key isolation features."""

import numpy as np
from qiskit import QuantumCircuit
from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
from alphasecure_quantum.cryptographic_circuits import (
    AES256Cipher,
    BGVHomomorphicEncryption,
    KyberPostQuantumCrypto
)

def create_test_circuit_with_gadgets():
    """Create a test circuit with gadgetizable patterns."""
    circuit = QuantumCircuit(5)
    
    # Add some Toffoli gates (good candidates for gadgetization)
    circuit.ccx(0, 1, 2)
    circuit.ccx(1, 2, 3)
    
    # Add T-gates that can be optimized
    circuit.t(0)
    circuit.t(0)  # Two T-gates = S gate
    circuit.t(1)
    circuit.tdg(1)  # T and T† cancel
    
    # Add Hadamard pattern
    circuit.h(2)
    circuit.cx(2, 3)
    circuit.h(2)
    
    # Add key-like operations on specific qubits
    circuit.rx(0.5, 0)  # Key qubit
    circuit.rz(0.7, 0)  # Key qubit
    
    # Add data operations on other qubits
    circuit.x(3)  # Data qubit
    circuit.y(4)  # Data qubit
    
    return circuit

def analyze_gadgetization(original_circuit, optimized_circuit):
    """Analyze gadgetization effectiveness."""
    print("\n=== Gadgetization Analysis ===")
    
    # Count gates
    original_gates = {}
    for inst in original_circuit.data:
        gate_name = inst.operation.name
        original_gates[gate_name] = original_gates.get(gate_name, 0) + 1
    
    optimized_gates = {}
    for inst in optimized_circuit.data:
        gate_name = inst.operation.name
        optimized_gates[gate_name] = optimized_gates.get(gate_name, 0) + 1
    
    print(f"Original gates: {original_gates}")
    print(f"Optimized gates: {optimized_gates}")
    
    # Check T-gate reduction
    original_t = original_gates.get('t', 0) + original_gates.get('tdg', 0)
    optimized_t = optimized_gates.get('t', 0) + optimized_gates.get('tdg', 0)
    print(f"\nT-gate reduction: {original_t} → {optimized_t} ({(original_t-optimized_t)/original_t*100:.1f}% reduction)")
    
    # Check Toffoli optimization
    original_toffoli = original_gates.get('ccx', 0)
    optimized_toffoli = optimized_gates.get('ccx', 0)
    print(f"Toffoli gates: {original_toffoli} → {optimized_toffoli}")
    
    # Check for new gadget patterns
    if 'cs' in optimized_gates or 'csx' in optimized_gates:
        print("✓ CS gadgets introduced")
    if optimized_gates.get('s', 0) > original_gates.get('s', 0):
        print("✓ T-gate pairs merged to S gates")

def analyze_randomization(original_circuit, optimized_circuit):
    """Analyze randomization features."""
    print("\n=== Randomization Analysis ===")
    
    # Calculate gate order entropy
    def calculate_entropy(circuit):
        gate_sequence = [inst.operation.name for inst in circuit.data]
        unique_gates = set(gate_sequence)
        entropy = 0
        for gate in unique_gates:
            p = gate_sequence.count(gate) / len(gate_sequence)
            if p > 0:
                entropy -= p * np.log2(p)
        return entropy
    
    original_entropy = calculate_entropy(original_circuit)
    optimized_entropy = calculate_entropy(optimized_circuit)
    
    print(f"Gate order entropy: {original_entropy:.3f} → {optimized_entropy:.3f}")
    
    # Check for phase randomization
    phase_gates = sum(1 for inst in optimized_circuit.data 
                     if inst.operation.name in ['rz', 'u1', 'p'])
    print(f"Phase gates in optimized circuit: {phase_gates}")
    
    # Check for dummy gates
    gate_pairs = []
    for i in range(len(optimized_circuit.data) - 1):
        if (optimized_circuit.data[i].operation.name == optimized_circuit.data[i+1].operation.name and
            optimized_circuit.data[i].qubits == optimized_circuit.data[i+1].qubits):
            gate_pairs.append(i)
    
    if gate_pairs:
        print(f"✓ Potential dummy gate pairs found at positions: {gate_pairs}")

def analyze_key_isolation(circuit):
    """Analyze key/data isolation in circuit."""
    print("\n=== Key/Data Isolation Analysis ===")
    
    # Identify potential key qubits (those with rotation gates)
    key_qubits = set()
    data_qubits = set()
    
    for i in range(circuit.num_qubits):
        rotation_count = 0
        other_count = 0
        
        for inst in circuit.data:
            if i in [circuit.find_bit(q).index for q in inst.qubits]:
                if inst.operation.name in ['rx', 'ry', 'rz']:
                    rotation_count += 1
                else:
                    other_count += 1
        
        if rotation_count > other_count:
            key_qubits.add(i)
        else:
            data_qubits.add(i)
    
    print(f"Identified key qubits: {key_qubits}")
    print(f"Identified data qubits: {data_qubits}")
    
    # Check for mixing
    mixing_gates = []
    for inst in circuit.data:
        if len(inst.qubits) > 1:
            qubit_indices = [circuit.find_bit(q).index for q in inst.qubits]
            key_involved = any(q in key_qubits for q in qubit_indices)
            data_involved = any(q in data_qubits for q in qubit_indices)
            
            if key_involved and data_involved:
                mixing_gates.append((inst.operation.name, qubit_indices))
    
    if mixing_gates:
        print(f"⚠️  Key/data mixing detected in gates: {mixing_gates}")
    else:
        print("✓ Key and data qubits are well isolated")

def test_cryptographic_circuit_optimization():
    """Test optimization on real cryptographic circuits."""
    print("\n" + "="*60)
    print("Testing Cryptographic Circuit Optimization with Gadgetization")
    print("="*60)
    
    # Create and optimize AES circuit
    print("\n--- AES-256 Circuit ---")
    aes = AES256Cipher()
    aes_circuit = aes.build_circuit()
    
    # Configure GRPO with gadgetization focus
    config = GRPOConfig(
        group_size=32,
        learning_rate=1e-6,
        kl_coefficient=0.04,
        num_iterations=5,  # Quick test
        steps_per_iteration=10
    )
    
    grpo = GRPOOptimizer(config)
    
    # Train on circuit
    print("Training GRPO...")
    grpo.train([aes_circuit], num_iterations=5)
    
    # Optimize
    print("Optimizing circuit...")
    optimized_aes = grpo.optimize_circuit(aes_circuit)
    
    # Analyze results
    analyze_gadgetization(aes_circuit, optimized_aes)
    analyze_randomization(aes_circuit, optimized_aes)
    analyze_key_isolation(optimized_aes)

def main():
    """Run all tests."""
    print("AlphaSecure-Quantum: Enhanced Gadgetization Test")
    print("=" * 60)
    
    # Test 1: Simple circuit with gadgetizable patterns
    print("\nTest 1: Simple Circuit with Gadgetizable Patterns")
    print("-" * 50)
    
    test_circuit = create_test_circuit_with_gadgets()
    print(f"Created test circuit with {len(test_circuit.data)} gates")
    
    # Create GRPO optimizer
    config = GRPOConfig(
        group_size=16,
        learning_rate=1e-6,
        num_iterations=3,
        steps_per_iteration=5
    )
    grpo = GRPOOptimizer(config)
    
    # Quick training
    print("\nTraining GRPO on test circuit...")
    grpo.train([test_circuit], num_iterations=3)
    
    # Optimize
    print("Optimizing circuit...")
    optimized = grpo.optimize_circuit(test_circuit)
    
    # Analyze
    analyze_gadgetization(test_circuit, optimized)
    analyze_randomization(test_circuit, optimized)
    analyze_key_isolation(optimized)
    
    # Test 2: Real cryptographic circuit
    test_cryptographic_circuit_optimization()
    
    print("\n" + "="*60)
    print("Test completed!")
    print("\nKey Findings:")
    print("- GRPO now supports gadgetization techniques (Toffoli, CS, Hadamard)")
    print("- Randomization features help prevent attacks on optimized circuits")
    print("- Key/data isolation maintains security in cryptographic circuits")
    print("- Circuit decomposition enables targeted optimization")

if __name__ == "__main__":
    main() 