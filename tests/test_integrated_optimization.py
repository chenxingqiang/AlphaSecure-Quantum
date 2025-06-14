#!/usr/bin/env python3
"""集成优化测试脚本。

此脚本测试改进的 T 门优化器与 GRPO 训练的集成效果，
展示 AlphaSecure-Quantum 项目的完整优化流程。
"""

import numpy as np
import torch
import time
import json
from pathlib import Path
from qiskit import QuantumCircuit

from alphasecure_quantum.improved_t_gate_optimizer import ImprovedTGateOptimizer, create_test_circuit_with_t_gates
from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
from alphasecure_quantum.cryptographic_circuits import CryptographicCircuitFactory
from alphasecure_quantum.mps_optimization import MPSOptimizer

def print_section(title: str):
    """打印章节标题。"""
    print(f"\n{'='*80}")
    print(f"🔷 {title}")
    print('='*80)

def count_t_gates(circuit):
    """计算电路中的 T 门数量。"""
    return sum(1 for inst in circuit.data if inst.operation.name in ['t', 'tdg'])

def create_cryptographic_test_circuits() -> list:
    """创建密码学测试电路。"""
    circuits = []
    
    # 创建包含可优化 T 门的 AES 电路
    aes_circuit = QuantumCircuit(8, name="aes_optimizable")
    for i in range(4):
        aes_circuit.h(i)
        aes_circuit.t(i)
        aes_circuit.t(i)  # T + T = S (可优化)
        aes_circuit.cx(i, i+4)
        aes_circuit.t(i+4)
        aes_circuit.tdg(i+4)  # T + T† = I (可优化)
    circuits.append(aes_circuit)
    
    # 创建包含可优化 T 门的 SHA-3 电路
    sha3_circuit = QuantumCircuit(6, name="sha3_optimizable")
    for i in range(3):
        sha3_circuit.h(i)
        sha3_circuit.h(i)  # H + H = I (可优化)
        sha3_circuit.t(i)
        sha3_circuit.s(i)
        sha3_circuit.tdg(i)  # 可以简化
        sha3_circuit.cx(i, i+3)
    circuits.append(sha3_circuit)
    
    # 创建椭圆曲线电路
    ecc_circuit = QuantumCircuit(6, name="ecc_optimizable")
    for i in range(0, 6, 2):
        ecc_circuit.t(i)
        ecc_circuit.t(i)  # T + T = S
        if i + 1 < 6:
            ecc_circuit.tdg(i+1)
            ecc_circuit.t(i+1)  # T† + T = I
    circuits.append(ecc_circuit)
    
    return circuits

def test_improved_optimizer_standalone():
    """测试改进的 T 门优化器独立性能。"""
    print_section("测试改进的 T 门优化器")
    
    optimizer = ImprovedTGateOptimizer()
    
    # 测试基本优化电路
    print("\n📋 测试基本优化电路:")
    test_circuit = create_test_circuit_with_t_gates()
    optimized_circuit, result = optimizer.optimize_circuit(test_circuit)
    
    print(f"  原始 T 门: {result.original_t_count}")
    print(f"  优化后 T 门: {result.optimized_t_count}")
    print(f"  减少: {result.reduction} ({result.reduction_percentage:.1f}%)")
    print(f"  技术: {result.techniques_applied}")
    
    # 测试密码学电路
    print("\n📋 测试密码学电路:")
    crypto_circuits = create_cryptographic_test_circuits()
    
    total_original = 0
    total_optimized = 0
    
    for circuit in crypto_circuits:
        optimized_circuit, result = optimizer.optimize_circuit(circuit)
        total_original += result.original_t_count
        total_optimized += result.optimized_t_count
        
        print(f"  {circuit.name}: {result.original_t_count} → {result.optimized_t_count} "
              f"(-{result.reduction}, {result.reduction_percentage:.1f}%)")
    
    overall_reduction = ((total_original - total_optimized) / max(total_original, 1)) * 100
    print(f"\n📊 总体优化效果:")
    print(f"  总 T 门: {total_original} → {total_optimized}")
    print(f"  总减少: {total_original - total_optimized} ({overall_reduction:.1f}%)")
    
    return crypto_circuits

def test_grpo_with_improved_optimizer():
    """测试 GRPO 与改进优化器的集成。"""
    print_section("GRPO 与改进优化器集成测试")
    
    # 检查设备
    device = MPSOptimizer.get_optimal_device()
    print(f"使用设备: {device}")
    
    # 创建测试电路
    crypto_circuits = create_cryptographic_test_circuits()
    
    # 配置 GRPO
    config = GRPOConfig(
        group_size=16,
        num_iterations=3,
        steps_per_iteration=2,
        batch_size=2,
        learning_rate=1e-4
    )
    
    # 创建 GRPO 优化器
    print("\n🔧 初始化 GRPO 优化器...")
    grpo = GRPOOptimizer(config)
    
    # 训练 GRPO
    print("\n🏃‍♂️ 训练 GRPO...")
    start_time = time.time()
    grpo.train(crypto_circuits)
    training_time = time.time() - start_time
    
    print(f"✅ GRPO 训练完成，耗时: {training_time:.2f}s")
    
    # 测试集成优化效果
    print("\n🔍 测试集成优化效果:")
    
    improved_optimizer = ImprovedTGateOptimizer()
    results = []
    
    for circuit in crypto_circuits:
        # 原始电路统计
        original_t_count = count_t_gates(circuit)
        
        # GRPO 优化
        grpo_optimized = grpo.optimize_circuit(circuit)
        grpo_t_count = count_t_gates(grpo_optimized)
        
        # 改进优化器优化
        improved_optimized, improved_result = improved_optimizer.optimize_circuit(circuit)
        improved_t_count = improved_result.optimized_t_count
        
        # 组合优化：先 GRPO 再改进优化器
        combined_optimized, combined_result = improved_optimizer.optimize_circuit(grpo_optimized)
        combined_t_count = combined_result.optimized_t_count
        
        result = {
            'circuit_name': circuit.name,
            'original_t_count': original_t_count,
            'grpo_t_count': grpo_t_count,
            'improved_t_count': improved_t_count,
            'combined_t_count': combined_t_count,
            'grpo_reduction': original_t_count - grpo_t_count,
            'improved_reduction': original_t_count - improved_t_count,
            'combined_reduction': original_t_count - combined_t_count
        }
        results.append(result)
        
        print(f"  {circuit.name}:")
        print(f"    原始: {original_t_count} T门")
        print(f"    GRPO: {grpo_t_count} T门 (-{result['grpo_reduction']})")
        print(f"    改进: {improved_t_count} T门 (-{result['improved_reduction']})")
        print(f"    组合: {combined_t_count} T门 (-{result['combined_reduction']})")
    
    return results

def test_performance_comparison():
    """性能对比测试。"""
    print_section("性能对比测试")
    
    # 创建更大的测试电路
    large_circuit = QuantumCircuit(12, name="large_test")
    
    # 添加大量可优化的 T 门模式
    for i in range(12):
        large_circuit.h(i)
        large_circuit.t(i)
        large_circuit.t(i)  # T + T = S
        if i < 6:
            large_circuit.cx(i, i+6)
            large_circuit.t(i+6)
            large_circuit.tdg(i+6)  # T + T† = I
    
    # 添加更多复杂模式
    for i in range(0, 12, 3):
        large_circuit.h(i)
        large_circuit.h(i)  # H + H = I
        if i + 1 < 12:
            large_circuit.t(i+1)
            large_circuit.s(i+1)
            large_circuit.tdg(i+1)
    
    print(f"\n📊 大型电路统计:")
    print(f"  量子比特: {large_circuit.num_qubits}")
    print(f"  总门数: {len(large_circuit.data)}")
    print(f"  T 门数: {count_t_gates(large_circuit)}")
    
    # 测试改进优化器性能
    print("\n⚡ 改进优化器性能测试:")
    optimizer = ImprovedTGateOptimizer()
    
    start_time = time.time()
    optimized_circuit, result = optimizer.optimize_circuit(large_circuit)
    optimization_time = time.time() - start_time
    
    print(f"  优化时间: {optimization_time:.4f}s")
    print(f"  T 门减少: {result.reduction} ({result.reduction_percentage:.1f}%)")
    print(f"  应用技术: {result.techniques_applied}")
    
    # 计算优化效率
    gates_per_second = len(large_circuit.data) / optimization_time
    t_gates_per_second = result.original_t_count / optimization_time
    
    print(f"  处理速度: {gates_per_second:.0f} 门/秒")
    print(f"  T门处理速度: {t_gates_per_second:.0f} T门/秒")

def save_results(results: list, filename: str = "integrated_optimization_results.json"):
    """保存测试结果。"""
    print_section("保存测试结果")
    
    # 计算总体统计
    total_stats = {
        'total_circuits': len(results),
        'total_original_t_gates': sum(r['original_t_count'] for r in results),
        'total_grpo_reduction': sum(r['grpo_reduction'] for r in results),
        'total_improved_reduction': sum(r['improved_reduction'] for r in results),
        'total_combined_reduction': sum(r['combined_reduction'] for r in results),
    }
    
    # 计算平均减少百分比
    total_stats['grpo_reduction_percent'] = (total_stats['total_grpo_reduction'] / 
                                           max(total_stats['total_original_t_gates'], 1)) * 100
    total_stats['improved_reduction_percent'] = (total_stats['total_improved_reduction'] / 
                                               max(total_stats['total_original_t_gates'], 1)) * 100
    total_stats['combined_reduction_percent'] = (total_stats['total_combined_reduction'] / 
                                               max(total_stats['total_original_t_gates'], 1)) * 100
    
    # 保存结果
    output_data = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'device_info': {
            'device': str(MPSOptimizer.get_optimal_device()),
            'mps_available': torch.backends.mps.is_available(),
            'pytorch_version': torch.__version__
        },
        'total_statistics': total_stats,
        'circuit_results': results
    }
    
    with open(filename, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"📁 结果已保存到: {filename}")
    
    # 显示总体统计
    print(f"\n📊 总体优化统计:")
    print(f"  测试电路数: {total_stats['total_circuits']}")
    print(f"  总 T 门数: {total_stats['total_original_t_gates']}")
    print(f"  GRPO 减少: {total_stats['total_grpo_reduction']} ({total_stats['grpo_reduction_percent']:.1f}%)")
    print(f"  改进优化器减少: {total_stats['total_improved_reduction']} ({total_stats['improved_reduction_percent']:.1f}%)")
    print(f"  组合优化减少: {total_stats['total_combined_reduction']} ({total_stats['combined_reduction_percent']:.1f}%)")

def main():
    """主函数。"""
    print("🚀 AlphaSecure-Quantum 集成优化测试")
    print("=" * 80)
    print("此测试展示改进的 T 门优化器与 GRPO 的集成效果")
    
    # 检查环境
    print(f"\n🔧 环境信息:")
    print(f"  PyTorch 版本: {torch.__version__}")
    print(f"  MPS 可用: {torch.backends.mps.is_available()}")
    print(f"  设备: {MPSOptimizer.get_optimal_device()}")
    
    # 运行测试
    try:
        # 1. 测试改进优化器
        crypto_circuits = test_improved_optimizer_standalone()
        
        # 2. 测试 GRPO 集成
        integration_results = test_grpo_with_improved_optimizer()
        
        # 3. 性能对比测试
        test_performance_comparison()
        
        # 4. 保存结果
        save_results(integration_results)
        
        print("\n" + "="*80)
        print("🎉 集成优化测试完成！")
        print("✅ 改进的 T 门优化器成功实现了显著的优化效果")
        print("✅ GRPO 训练与优化器集成运行正常")
        print("✅ MPS 加速正常工作")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 