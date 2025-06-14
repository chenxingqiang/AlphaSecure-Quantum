#!/usr/bin/env python3
"""Test script for enhanced verification logic."""

from alphasecure_quantum.real_optimization import TGateOptimizer, SecurityPreservingTGateOptimizer
from qiskit import QuantumCircuit

def test_verification_logic():
    """Test the enhanced verification logic."""
    print("=== Testing Enhanced Verification Logic ===")
    
    # Create a simple test circuit
    circuit = QuantumCircuit(4)
    circuit.h(0)
    circuit.t(0)
    circuit.cx(0, 1)
    circuit.t(1)
    circuit.ccx(0, 1, 2)
    circuit.t(2)
    
    print(f"Original circuit: {circuit.num_qubits} qubits, {len(circuit.data)} gates")
    
    # Count original T-gates
    original_t_count = sum(1 for inst in circuit.data if inst.operation.name.lower() == 't')
    print(f"Original T-gates: {original_t_count}")
    
    # Test basic optimizer with detailed output
    print("\n--- Testing Basic Optimizer ---")
    optimizer = TGateOptimizer(preserve_functionality=True, use_jax=False)
    result = optimizer.optimize_circuit(circuit)
    
    print(f"Optimized T-gates: {result.optimized_t_count} (was {result.original_t_count})")
    print(f"Reduction: {result.reduction_percentage:.1f}%")
    print(f"Functionality verified: {result.security_verified}")
    print("Optimization steps:")
    for step in result.optimization_steps:
        print(f"  - {step}")
    
    # Test security-preserving optimizer
    print("\n--- Testing Security-Preserving Optimizer ---")
    sec_optimizer = SecurityPreservingTGateOptimizer(security_level='high', use_jax=False)
    sec_result = sec_optimizer.optimize_circuit(circuit)
    
    print(f"Security-preserving T-gates: {sec_result.optimized_t_count}")
    print(f"Security verified: {sec_result.security_verified}")
    print("Security optimization steps:")
    for step in sec_result.optimization_steps:
        print(f"  - {step}")
    
    # Test with a larger circuit
    print("\n--- Testing with Larger Circuit ---")
    large_circuit = QuantumCircuit(8)
    for i in range(8):
        large_circuit.h(i)
        large_circuit.t(i)
    for i in range(7):
        large_circuit.cx(i, i+1)
        large_circuit.t(i+1)
    
    large_original_t = sum(1 for inst in large_circuit.data if inst.operation.name.lower() == 't')
    print(f"Large circuit: {large_circuit.num_qubits} qubits, {len(large_circuit.data)} gates, {large_original_t} T-gates")
    
    large_result = optimizer.optimize_circuit(large_circuit)
    print(f"Large circuit optimized: {large_result.optimized_t_count} T-gates, verified: {large_result.security_verified}")
    
    print("\n=== Verification Logic Test Complete ===")
    return result, sec_result, large_result

if __name__ == "__main__":
    test_verification_logic() 