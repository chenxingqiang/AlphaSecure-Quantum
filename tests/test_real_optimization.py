#!/usr/bin/env python3
"""Test script for real T-gate optimization."""

import sys
sys.path.append('.')

from qiskit import QuantumCircuit, QuantumRegister
from alphasecure_quantum.real_optimization import TGateOptimizer, SecurityPreservingTGateOptimizer

def create_test_circuit():
    """Create a simple test circuit with T gates."""
    qreg = QuantumRegister(3, 'q')
    circuit = QuantumCircuit(qreg)
    
    # Add some T gates
    circuit.t(qreg[0])
    circuit.t(qreg[0])  # Adjacent T gates - should merge to S
    circuit.cx(qreg[0], qreg[1])
    circuit.t(qreg[1])
    circuit.t(qreg[1])
    circuit.t(qreg[1])
    circuit.t(qreg[1])  # 4 T gates - should become Z
    circuit.h(qreg[2])
    circuit.t(qreg[2])
    
    return circuit

def test_basic_optimization():
    """Test basic T-gate optimization."""
    print("=== Testing Basic T-Gate Optimization ===")
    
    # Create test circuit
    circuit = create_test_circuit()
    print(f"Original circuit:")
    print(f"  - Qubits: {circuit.num_qubits}")
    print(f"  - Gates: {len(circuit.data)}")
    print(f"  - T-gates: {sum(1 for inst in circuit.data if inst.operation.name.lower() in ['t', 'tdg'])}")
    
    # Apply optimization
    optimizer = TGateOptimizer()
    result = optimizer.optimize_circuit(circuit)
    
    print(f"\nOptimized circuit:")
    print(f"  - T-gates: {result.optimized_t_count}")
    print(f"  - Reduction: {result.reduction_percentage:.1f}%")
    print(f"  - Time: {result.optimization_time:.3f}s")
    print(f"  - Verified: {result.security_verified}")
    
    print(f"\nOptimization steps:")
    for step in result.optimization_steps:
        print(f"  - {step}")
    
    return result

def test_security_preserving_optimization():
    """Test security-preserving T-gate optimization."""
    print("\n=== Testing Security-Preserving Optimization ===")
    
    # Create test circuit
    circuit = create_test_circuit()
    
    # Apply security-preserving optimization
    optimizer = SecurityPreservingTGateOptimizer(security_level='high')
    result = optimizer.optimize_circuit(circuit)
    
    print(f"Security-preserving optimization:")
    print(f"  - T-gates: {result.optimized_t_count}")
    print(f"  - Reduction: {result.reduction_percentage:.1f}%")
    print(f"  - Security verified: {result.security_verified}")
    
    return result

def test_larger_circuit():
    """Test on a larger circuit."""
    print("\n=== Testing Larger Circuit ===")
    
    # Create larger circuit
    qreg = QuantumRegister(10, 'q')
    circuit = QuantumCircuit(qreg)
    
    # Add many T gates with patterns
    for i in range(10):
        circuit.h(qreg[i])
        for j in range(i % 4 + 1):
            circuit.t(qreg[i])
        
    # Add some CNOTs
    for i in range(9):
        circuit.cx(qreg[i], qreg[i+1])
        circuit.t(qreg[i+1])
    
    print(f"Large circuit:")
    print(f"  - Qubits: {circuit.num_qubits}")
    print(f"  - Gates: {len(circuit.data)}")
    print(f"  - T-gates: {sum(1 for inst in circuit.data if inst.operation.name.lower() in ['t', 'tdg'])}")
    
    # Apply optimization
    optimizer = TGateOptimizer()
    result = optimizer.optimize_circuit(circuit)
    
    print(f"\nOptimized:")
    print(f"  - T-gates: {result.optimized_t_count}")
    print(f"  - Reduction: {result.reduction_percentage:.1f}%")
    print(f"  - Time: {result.optimization_time:.3f}s")
    
    return result

if __name__ == "__main__":
    print("AlphaSecure-Quantum: Real T-Gate Optimization Test")
    print("=" * 50)
    
    try:
        # Run tests
        test_basic_optimization()
        test_security_preserving_optimization()
        test_larger_circuit()
        
        print("\n✓ All tests completed successfully!")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc() 