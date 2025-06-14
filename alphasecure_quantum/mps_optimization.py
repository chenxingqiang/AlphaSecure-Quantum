"""Mac Metal Performance Shaders (MPS) 优化配置模块.

此模块提供针对 Mac Metal 的优化配置和工具函数。
"""

import torch
import numpy as np
from typing import Optional, Union, List
import gc

class MPSOptimizer:
    """Mac Metal Performance Shaders 优化器."""
    
    @staticmethod
    def is_available() -> bool:
        """检查 MPS 是否可用."""
        return torch.backends.mps.is_available()
    
    @staticmethod
    def get_optimal_device() -> torch.device:
        """获取最优设备配置."""
        if torch.backends.mps.is_available():
            print("🚀 Using Mac Metal Performance Shaders (MPS) acceleration")
            return torch.device("mps")
        elif torch.cuda.is_available():
            print("🚀 Using CUDA acceleration")
            return torch.device("cuda")
        else:
            print("⚠️  Using CPU (no hardware acceleration available)")
            return torch.device("cpu")
    
    @staticmethod
    def optimize_memory():
        """优化内存使用."""
        if torch.backends.mps.is_available():
            # MPS 没有 empty_cache 方法，使用 gc 替代
            import gc
            gc.collect()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    @staticmethod
    def create_tensor_optimized(data: Union[List, np.ndarray], 
                               dtype: torch.dtype = torch.float32,
                               device: Optional[torch.device] = None) -> torch.Tensor:
        """创建优化的张量，避免性能警告."""
        if device is None:
            device = MPSOptimizer.get_optimal_device()
            
        # 转换为numpy数组以避免警告
        if isinstance(data, list):
            if len(data) > 0 and isinstance(data[0], np.ndarray):
                # 处理numpy数组列表
                data = np.array(data, dtype=dtype.numpy_dtype if hasattr(dtype, 'numpy_dtype') else np.float32)
            else:
                data = np.array(data)
        
        # 从numpy创建张量
        if isinstance(data, np.ndarray):
            tensor = torch.from_numpy(data.astype(
                dtype.numpy_dtype if hasattr(dtype, 'numpy_dtype') else np.float32
            ))
        else:
            tensor = torch.tensor(data, dtype=dtype)
            
        return tensor.to(device)
    
    @staticmethod
    def configure_training_optimizations():
        """配置训练优化设置."""
        if torch.backends.mps.is_available():
            # MPS 特定优化
            # 注意：MPS 没有 empty_cache 方法，使用 gc 替代
            import gc
            gc.collect()
            
            # 设置 MPS 内存分配策略
            # 这些是 MPS 支持的优化设置
            pass
        elif torch.cuda.is_available():
            # CUDA 优化
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
        
        # 通用优化
        torch.set_num_threads(4)  # 限制 CPU 线程数
    
    @staticmethod
    def get_memory_info() -> dict:
        """获取内存使用信息."""
        info = {}
        
        if torch.backends.mps.is_available():
            # MPS 内存信息（简化版，因为MPS API有限）
            info['device'] = 'mps'
            info['available'] = True
        elif torch.cuda.is_available():
            info['device'] = 'cuda'
            info['memory_allocated'] = torch.cuda.memory_allocated()
            info['memory_reserved'] = torch.cuda.memory_reserved()
            info['max_memory_allocated'] = torch.cuda.max_memory_allocated()
        else:
            info['device'] = 'cpu'
            
        return info
    
    @staticmethod
    def benchmark_device_performance(tensor_size: tuple = (1000, 1000), 
                                   iterations: int = 100) -> dict:
        """基准测试设备性能."""
        import time
        
        device = MPSOptimizer.get_optimal_device()
        
        # 创建测试张量
        a = torch.randn(tensor_size, device=device)
        b = torch.randn(tensor_size, device=device)
        
        # 预热
        for _ in range(10):
            _ = torch.matmul(a, b)
        
        # 同步设备
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elif device.type == 'mps':
            torch.mps.synchronize()
        
        # 基准测试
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
        
        return {
            'device': str(device),
            'tensor_size': tensor_size,
            'iterations': iterations,
            'total_time': total_time,
            'avg_time_per_operation': avg_time,
            'operations_per_second': 1.0 / avg_time
        }

# 便捷函数
def get_optimal_device() -> torch.device:
    """获取最优设备."""
    return MPSOptimizer.get_optimal_device()

def create_tensor(data, dtype=torch.float32, device=None) -> torch.Tensor:
    """创建优化张量."""
    return MPSOptimizer.create_tensor_optimized(data, dtype, device)

def optimize_memory():
    """优化内存."""
    MPSOptimizer.optimize_memory()

def configure_training():
    """配置训练优化."""
    MPSOptimizer.configure_training_optimizations() 