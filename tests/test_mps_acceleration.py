#!/usr/bin/env python3
"""测试 Mac Metal Performance Shaders (MPS) 加速性能.

此脚本测试 GRPO 训练在 MPS 加速下的性能表现。
"""

import torch
import time
import numpy as np
from qiskit import QuantumCircuit
from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
from alphasecure_quantum.mps_optimization import MPSOptimizer

def create_test_circuits(num_circuits: int = 5) -> list:
    """创建测试用的量子电路."""
    circuits = []
    
    for i in range(num_circuits):
        # 创建不同大小的测试电路
        num_qubits = 8 + i * 2
        circuit = QuantumCircuit(num_qubits)
        
        # 添加各种门
        for j in range(num_qubits):
            circuit.h(j)
            if j < num_qubits - 1:
                circuit.cx(j, j + 1)
        
        # 添加 T 门
        for j in range(0, num_qubits, 2):
            circuit.t(j)
            if j + 1 < num_qubits:
                circuit.tdg(j + 1)
        
        # 添加 Toffoli 门
        if num_qubits >= 3:
            circuit.ccx(0, 1, 2)
        
        circuits.append(circuit)
    
    return circuits

def benchmark_device_performance():
    """基准测试设备性能."""
    print("🔬 设备性能基准测试")
    print("=" * 50)
    
    # 测试不同设备
    devices_to_test = []
    
    if torch.backends.mps.is_available():
        devices_to_test.append(torch.device("mps"))
    if torch.cuda.is_available():
        devices_to_test.append(torch.device("cuda"))
    devices_to_test.append(torch.device("cpu"))
    
    results = {}
    
    for device in devices_to_test:
        print(f"\n📱 测试设备: {device}")
        
        # 创建测试张量
        size = (1000, 1000)
        a = torch.randn(size, device=device)
        b = torch.randn(size, device=device)
        
        # 预热
        for _ in range(5):
            _ = torch.matmul(a, b)
        
        # 同步设备
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elif device.type == 'mps':
            torch.mps.synchronize()
        
        # 基准测试
        iterations = 50
        start_time = time.time()
        
        for _ in range(iterations):
            result = torch.matmul(a, b)
        
        # 同步设备
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elif device.type == 'mps':
            torch.mps.synchronize()
        
        end_time = time.time()
        
        total_time = end_time - start_time
        avg_time = total_time / iterations
        
        results[str(device)] = {
            'total_time': total_time,
            'avg_time': avg_time,
            'ops_per_second': 1.0 / avg_time
        }
        
        print(f"   总时间: {total_time:.3f}s")
        print(f"   平均时间: {avg_time:.4f}s")
        print(f"   操作/秒: {1.0/avg_time:.1f}")
    
    return results

def test_grpo_with_mps():
    """测试 GRPO 在 MPS 加速下的训练."""
    print("\n🚀 GRPO MPS 加速训练测试")
    print("=" * 50)
    
    # 检查 MPS 可用性
    if not torch.backends.mps.is_available():
        print("⚠️  MPS 不可用，使用 CPU 训练")
    else:
        print("✅ MPS 可用，启用 Metal 加速")
    
    # 创建测试电路
    print("\n📋 创建测试电路...")
    circuits = create_test_circuits(3)  # 减少电路数量以加快测试
    
    for i, circuit in enumerate(circuits):
        print(f"   电路 {i+1}: {circuit.num_qubits} 量子比特, {len(circuit.data)} 门")
    
    # 配置 GRPO
    config = GRPOConfig(
        group_size=16,  # 减少组大小以加快测试
        num_iterations=3,  # 减少迭代次数
        steps_per_iteration=2,  # 减少步数
        batch_size=2
    )
    
    # 创建优化器
    print("\n🔧 初始化 GRPO 优化器...")
    optimizer = GRPOOptimizer(config)
    
    # 显示设备信息
    print(f"   使用设备: {optimizer.device}")
    
    # 获取内存信息
    memory_info = MPSOptimizer.get_memory_info()
    print(f"   设备类型: {memory_info.get('device', 'unknown')}")
    
    # 开始训练
    print("\n🏃‍♂️ 开始训练...")
    start_time = time.time()
    
    try:
        optimizer.train(circuits)
        training_success = True
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        training_success = False
    
    end_time = time.time()
    training_time = end_time - start_time
    
    print(f"\n📊 训练结果:")
    print(f"   训练时间: {training_time:.2f}s")
    print(f"   训练状态: {'✅ 成功' if training_success else '❌ 失败'}")
    
    # 测试单个电路优化
    if training_success:
        print("\n🔍 测试单个电路优化...")
        test_circuit = circuits[0]
        
        start_time = time.time()
        optimized_circuit = optimizer.optimize_circuit(test_circuit)
        optimization_time = time.time() - start_time
        
        original_t_count = sum(1 for inst in test_circuit.data if inst.operation.name in ['t', 'tdg'])
        optimized_t_count = sum(1 for inst in optimized_circuit.data if inst.operation.name in ['t', 'tdg'])
        
        print(f"   原始 T 门数量: {original_t_count}")
        print(f"   优化后 T 门数量: {optimized_t_count}")
        print(f"   T 门减少: {original_t_count - optimized_t_count}")
        print(f"   优化时间: {optimization_time:.3f}s")
    
    return training_success, training_time

def main():
    """主函数."""
    print("🍎 AlphaSecure-Quantum MPS 加速测试")
    print("=" * 60)
    
    # 检查 PyTorch 和 MPS 版本
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"MPS 可用: {torch.backends.mps.is_available()}")
    
    if torch.backends.mps.is_available():
        print("✅ Mac Metal Performance Shaders 已启用")
    else:
        print("⚠️  MPS 不可用，可能的原因:")
        print("   - 不是 Apple Silicon Mac")
        print("   - PyTorch 版本不支持 MPS")
        print("   - macOS 版本过低")
    
    # 基准测试
    device_results = benchmark_device_performance()
    
    # GRPO 训练测试
    training_success, training_time = test_grpo_with_mps()
    
    # 总结
    print("\n📋 测试总结")
    print("=" * 50)
    
    if torch.backends.mps.is_available():
        mps_time = device_results.get('mps', {}).get('avg_time', 0)
        cpu_time = device_results.get('cpu', {}).get('avg_time', 0)
        
        if mps_time > 0 and cpu_time > 0:
            speedup = cpu_time / mps_time
            print(f"🚀 MPS 相对 CPU 加速比: {speedup:.1f}x")
        
        print(f"✅ GRPO 训练: {'成功' if training_success else '失败'}")
        print(f"⏱️  训练时间: {training_time:.2f}s")
        
        print("\n🎯 建议:")
        if speedup > 2:
            print("   - MPS 加速效果显著，建议用于大规模训练")
        elif speedup > 1.2:
            print("   - MPS 有一定加速效果，适合中等规模训练")
        else:
            print("   - MPS 加速效果有限，可能受限于模型大小或数据传输")
    else:
        print("⚠️  无法测试 MPS 加速")
    
    print("\n🔧 优化建议:")
    print("   - 使用批处理以充分利用并行计算")
    print("   - 定期清理内存缓存")
    print("   - 调整批大小以平衡内存和性能")

if __name__ == "__main__":
    main() 