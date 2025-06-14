#!/usr/bin/env python3
"""调试 GRPO 优化器的问题。"""

from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
from qiskit import QuantumCircuit

def main():
    print("🔍 调试 GRPO 优化器问题")
    print("=" * 50)
    
    # 创建一个简单的包含 T 门的电路
    circuit = QuantumCircuit(2, name="test_circuit")
    circuit.h(0)
    circuit.t(0)
    circuit.t(0)  # 两个 T 门应该可以合并为 S 门
    circuit.cx(0, 1)
    circuit.t(1)
    circuit.tdg(1)  # T + T† = I，应该可以消除
    
    print('原始电路:')
    print(circuit)
    original_t_count = sum(1 for inst in circuit.data if inst.operation.name in ["t", "tdg"])
    print(f'原始 T 门数: {original_t_count}')
    
    # 创建 GRPO 优化器
    config = GRPOConfig(group_size=4, num_iterations=1, steps_per_iteration=1, batch_size=1)
    optimizer = GRPOOptimizer(config)
    
    # 测试优化
    print("\n🔧 测试优化...")
    optimized = optimizer.optimize_circuit(circuit)
    optimized_t_count = sum(1 for inst in optimized.data if inst.operation.name in ["t", "tdg"])
    print(f'优化后 T 门数: {optimized_t_count}')
    print(f'减少: {original_t_count - optimized_t_count} ({((original_t_count - optimized_t_count) / max(original_t_count, 1)) * 100:.1f}%)')
    
    # 检查优化方法实现
    print('\n🔍 检查优化方法实现:')
    print(f'_find_t_gate_pairs 返回: {optimizer._find_t_gate_pairs(circuit)}')
    print(f'_find_commutable_gates 返回: {optimizer._find_commutable_gates(circuit)}')
    print(f'_find_clifford_sequences 返回: {optimizer._find_clifford_sequences(circuit)}')
    print(f'_find_hadamard_patterns 返回: {optimizer._find_hadamard_patterns(circuit)}')
    print(f'_find_t_gate_sequences 返回: {optimizer._find_t_gate_sequences(circuit)}')
    
    # 测试单个优化动作
    print('\n🧪 测试单个优化动作:')
    for action in [0, 5, 10, 15, 100, 105, 110]:
        test_circuit = circuit.copy()
        original_t = sum(1 for inst in test_circuit.data if inst.operation.name in ["t", "tdg"])
        
        optimized_test = optimizer._apply_optimization_action(test_circuit, action)
        optimized_t = sum(1 for inst in optimized_test.data if inst.operation.name in ["t", "tdg"])
        
        print(f'  动作 {action}: {original_t} → {optimized_t} (减少 {original_t - optimized_t})')
    
    print('\n📊 问题分析:')
    print('1. 大部分优化方法返回空列表或 False')
    print('2. 优化动作的具体实现大多是 pass（空实现）')
    print('3. 这导致 GRPO 无法实际优化电路')
    print('4. 需要实现真正的 T 门优化逻辑')

if __name__ == "__main__":
    main() 