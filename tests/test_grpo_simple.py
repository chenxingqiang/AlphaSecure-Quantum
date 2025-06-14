#!/usr/bin/env python3
"""使用简单电路测试 GRPO 优化器"""

from qiskit import QuantumCircuit
from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig

def create_test_circuit():
    """创建一个包含可优化 T 门的测试电路"""
    circuit = QuantumCircuit(3)
    
    # 添加一些 H 门
    circuit.h(0)
    circuit.h(1)
    
    # 添加可以合并的 T 门
    circuit.t(0)
    circuit.t(0)  # 两个 T 门可以合并为一个 S 门
    
    # 添加可以抵消的 T 门对
    circuit.t(1)
    circuit.tdg(1)  # T 和 T† 可以抵消
    
    # 添加一些 CNOT 门
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    
    # 添加更多可优化的 T 门
    circuit.t(2)
    circuit.t(2)
    circuit.t(2)
    circuit.t(2)  # 四个 T 门可以合并为一个 Z 门
    
    return circuit

def test_grpo_on_simple_circuit():
    """在简单电路上测试 GRPO 优化器"""
    print("🧪 测试 GRPO 优化器 - 简单电路")
    print("=" * 50)
    
    # 创建测试电路
    circuit = create_test_circuit()
    
    print("原始电路:")
    print(circuit)
    
    original_t_count = sum(1 for inst in circuit.data if inst.operation.name.lower() in ['t', 'tdg'])
    print(f'原始 T 门数: {original_t_count}')
    
    # 使用 GRPO 优化
    config = GRPOConfig(group_size=4, num_iterations=1, steps_per_iteration=1, batch_size=1)
    optimizer = GRPOOptimizer(config)
    optimized_circuit = optimizer.optimize_circuit(circuit)
    
    print("\n优化后电路:")
    print(optimized_circuit)
    
    optimized_t_count = sum(1 for inst in optimized_circuit.data if inst.operation.name.lower() in ['t', 'tdg'])
    reduction = ((original_t_count - optimized_t_count) / max(original_t_count, 1)) * 100
    
    print(f'优化后 T 门数: {optimized_t_count}')
    print(f'减少: {reduction:.1f}%')
    
    if reduction > 0:
        print("✅ GRPO 优化器工作正常！")
        return True
    else:
        print("❌ GRPO 优化器仍需改进")
        return False

def test_direct_optimization():
    """测试直接优化方法"""
    print("\n🔧 测试直接优化方法")
    print("=" * 50)
    
    circuit = create_test_circuit()
    original_t_count = sum(1 for inst in circuit.data if inst.operation.name.lower() in ['t', 'tdg'])
    print(f'原始 T 门数: {original_t_count}')
    
    # 直接应用优化
    optimizer = GRPOOptimizer()
    test_circuit = circuit.copy()
    optimizer._apply_direct_t_gate_optimization(test_circuit)
    
    optimized_t_count = sum(1 for inst in test_circuit.data if inst.operation.name.lower() in ['t', 'tdg'])
    reduction = ((original_t_count - optimized_t_count) / max(original_t_count, 1)) * 100
    
    print(f'优化后 T 门数: {optimized_t_count}')
    print(f'减少: {reduction:.1f}%')
    
    return reduction > 0

if __name__ == "__main__":
    success1 = test_grpo_on_simple_circuit()
    success2 = test_direct_optimization()
    
    if success1 or success2:
        print("\n🎉 至少一种优化方法有效！")
    else:
        print("\n❌ 需要进一步调试优化方法") 