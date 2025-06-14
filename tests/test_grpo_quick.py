#!/usr/bin/env python3
"""快速测试改进后的 GRPO 优化器"""

from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
from alphasecure_quantum.cryptographic_circuits import CryptographicCircuitFactory

def test_grpo_improvement():
    """测试 GRPO 优化器的改进效果"""
    print("🧪 测试改进后的 GRPO 优化器")
    print("=" * 50)
    
    # 创建一个小型测试电路
    factory = CryptographicCircuitFactory()
    circuit_obj = factory.create_circuit('bgv', poly_degree=512, modulus_bits=64)
    circuit = circuit_obj.build_circuit()
    
    print(f'原始电路: {circuit.num_qubits} 量子比特')
    original_t_count = sum(1 for inst in circuit.data if inst.operation.name.lower() in ['t', 'tdg'])
    print(f'原始 T 门数: {original_t_count}')
    
    # 使用 GRPO 优化
    config = GRPOConfig(group_size=4, num_iterations=1, steps_per_iteration=1, batch_size=1)
    optimizer = GRPOOptimizer(config)
    optimized_circuit = optimizer.optimize_circuit(circuit)
    
    optimized_t_count = sum(1 for inst in optimized_circuit.data if inst.operation.name.lower() in ['t', 'tdg'])
    reduction = ((original_t_count - optimized_t_count) / max(original_t_count, 1)) * 100
    
    print(f'优化后 T 门数: {optimized_t_count}')
    print(f'减少: {reduction:.1f}%')
    
    if reduction > 0:
        print("✅ GRPO 优化器工作正常！")
    else:
        print("❌ GRPO 优化器仍需改进")
    
    return reduction > 0

if __name__ == "__main__":
    test_grpo_improvement() 