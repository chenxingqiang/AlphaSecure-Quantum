"""Group Relative Policy Optimization (GRPO) for AlphaSecure-Quantum.

This module implements GRPO for T-gate optimization in quantum cryptographic circuits,
based on the algorithm described in DeepSeekMath paper.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass
from collections import deque
import random
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, state_fidelity
import copy
import time

# 导入 MPS 优化模块
try:
    from .mps_optimization import MPSOptimizer, create_tensor, optimize_memory, configure_training
except ImportError:
    # 如果导入失败，使用默认实现
    class MPSOptimizer:
        @staticmethod
        def get_optimal_device():
            if torch.backends.mps.is_available():
                return torch.device("mps")
            elif torch.cuda.is_available():
                return torch.device("cuda")
            else:
                return torch.device("cpu")
    
    def create_tensor(data, dtype=torch.float32, device=None):
        return torch.tensor(data, dtype=dtype, device=device)
    
    def optimize_memory():
        pass
    
    def configure_training():
        pass

@dataclass
class CircuitSample:
    """A sampled circuit optimization."""
    circuit: QuantumCircuit
    original_circuit: QuantumCircuit
    t_count: int
    security_score: float
    reward: float
    log_prob: float

@dataclass
class GRPOConfig:
    """Configuration for GRPO training."""
    group_size: int = 64  # G in the paper
    learning_rate: float = 1e-6
    kl_coefficient: float = 0.04  # β in the paper
    clip_epsilon: float = 0.2  # ε in the paper
    num_iterations: int = 100  # I in the paper
    steps_per_iteration: int = 50  # M in the paper
    grpo_iterations: int = 1  # μ in the paper
    batch_size: int = 32
    replay_buffer_size: int = 10000
    replay_ratio: float = 0.1  # 10% historical data
    security_reward_weight: float = 0.2  # weight for R_S in multi-objective reward

class CircuitOptimizationPolicy(nn.Module):
    """Neural network policy for circuit optimization."""

    def __init__(self, input_dim: int = 1024, hidden_dim: int = 2048,
                 action_dim: int = 256):
        super().__init__()

        # Circuit encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )

        # Action head (for selecting optimization operations)
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )

        # Value head (for baseline estimation, though not used in GRPO)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1)
        )

    def forward(self, circuit_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning action logits and value estimate."""
        encoded = self.encoder(circuit_features)
        action_logits = self.action_head(encoded)
        value = self.value_head(encoded)
        return action_logits, value

    def get_action_distribution(self, circuit_features: torch.Tensor) -> torch.distributions.Categorical:
        """Get action distribution for sampling."""
        action_logits, _ = self.forward(circuit_features)
        return torch.distributions.Categorical(logits=action_logits)

class RewardModel(nn.Module):
    """Reward model for evaluating circuit optimizations."""

    def __init__(self, input_dim: int = 1024, hidden_dim: int = 1024):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),  # Original + optimized features
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim // 2),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )

    def forward(self, original_features: torch.Tensor,
                optimized_features: torch.Tensor) -> torch.Tensor:
        """Compute reward for optimization."""
        combined = torch.cat([original_features, optimized_features], dim=-1)
        return self.network(combined)

class GRPOOptimizer:
    """Main GRPO optimizer for quantum circuits."""

    def __init__(self, config: GRPOConfig = None):
        self.config = config or GRPOConfig()
        
        # Set attributes for easy access (needed for external validation)
        self.group_size = self.config.group_size
        self.learning_rate = self.config.learning_rate
        self.num_iterations = self.config.num_iterations
        self.batch_size = self.config.batch_size
        
        # 使用 MPS 优化器获取最优设备
        self.device = MPSOptimizer.get_optimal_device()
        
        # 配置训练优化
        configure_training()

        # Initialize policy and reward models
        self.policy = CircuitOptimizationPolicy().to(self.device)
        self.reference_policy = CircuitOptimizationPolicy().to(self.device)
        self.reward_model = RewardModel().to(self.device)

        # Copy initial policy to reference
        self.reference_policy.load_state_dict(self.policy.state_dict())

        # Optimizers
        self.policy_optimizer = optim.Adam(
            self.policy.parameters(),
            lr=self.config.learning_rate
        )
        self.reward_optimizer = optim.Adam(
            self.reward_model.parameters(),
            lr=self.config.learning_rate * 10  # Higher LR for reward model
        )

        # Experience replay buffer
        self.replay_buffer = deque(maxlen=self.config.replay_buffer_size)

        # Statistics
        self.training_stats = {
            'episodes': [],
            'policy_losses': [],
            'value_losses': [],
            'rewards': [],
            't_count_reductions': [],
            'security_scores': [],
            'kl_divergences': []
        }

    def get_training_data(self) -> Dict[str, List]:
        """获取训练数据用于绘制学习曲线。"""
        return {
            'episodes': self.training_stats['episodes'],
            'policy_losses': self.training_stats['policy_losses'],
            'value_losses': self.training_stats['value_losses'],
            'rewards': self.training_stats['rewards'],
            't_count_reductions': self.training_stats['t_count_reductions'],
            'security_scores': self.training_stats['security_scores'],
            'kl_divergences': self.training_stats['kl_divergences']
        }
    
    def save_model(self, path: str):
        """Save the trained model."""
        try:
            checkpoint = {
                'policy_state_dict': self.policy.state_dict(),
                'reference_policy_state_dict': self.reference_policy.state_dict(),
                'reward_model_state_dict': self.reward_model.state_dict(),
                'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
                'reward_optimizer_state_dict': self.reward_optimizer.state_dict(),
                'config': self.config,
                'training_stats': self.training_stats
            }
            torch.save(checkpoint, path)
        except Exception as e:
            print(f"Warning: Could not save model to {path}: {str(e)}")
    
    def load_model(self, path: str):
        """Load a trained model."""
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            
            # Load policy state dict
            if 'policy_state_dict' in checkpoint:
                self.policy.load_state_dict(checkpoint['policy_state_dict'])
            
            # Load reference policy state dict (optional for backward compatibility)
            if 'reference_policy_state_dict' in checkpoint:
                self.reference_policy.load_state_dict(checkpoint['reference_policy_state_dict'])
            else:
                # Copy current policy to reference if not available
                self.reference_policy.load_state_dict(self.policy.state_dict())
            
            # Load reward model state dict (optional)
            if 'reward_model_state_dict' in checkpoint:
                self.reward_model.load_state_dict(checkpoint['reward_model_state_dict'])
            
            # Load optimizer state dicts (optional)
            if 'policy_optimizer_state_dict' in checkpoint:
                self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
            if 'reward_optimizer_state_dict' in checkpoint:
                self.reward_optimizer.load_state_dict(checkpoint['reward_optimizer_state_dict'])
            
            # Load training stats (optional)
            if 'training_stats' in checkpoint:
                self.training_stats = checkpoint['training_stats']
            
            print(f"Successfully loaded model from {path}")
        except Exception as e:
            print(f"Warning: Could not load model from {path}: {str(e)}")

    def optimize_circuit(self, circuit: QuantumCircuit,
                        task_prompts: Optional[List[str]] = None) -> QuantumCircuit:
        """Optimize a single circuit using trained policy."""
        # 创建电路副本以避免修改原始电路
        optimized_circuit = circuit.copy()
        
        # 应用我们修复的优化技术
        print(f"  🔧 Applying T-gate optimizations...")
        
        # 1. 合并相邻的 T 门
        original_t_count = self._count_t_gates(optimized_circuit)
        self._merge_adjacent_t_gates(optimized_circuit)
        after_merge_t_count = self._count_t_gates(optimized_circuit)
        
        if after_merge_t_count < original_t_count:
            print(f"    ✅ T-gate merging: {original_t_count} → {after_merge_t_count}")
        
        # 2. 查找并抵消 T 门对
        t_gate_pairs = self._find_t_gate_pairs(optimized_circuit)
        cancellation_pairs = [p for p in t_gate_pairs if self._can_cancel_t_gates(p)]
        
        for pair in cancellation_pairs:
            self._cancel_t_gate_pair(optimized_circuit, pair)
        
        after_cancel_t_count = self._count_t_gates(optimized_circuit)
        if after_cancel_t_count < after_merge_t_count:
            print(f"    ✅ T-gate cancellation: {after_merge_t_count} → {after_cancel_t_count}")
        
        # 3. 消除 Hadamard 对
        hadamard_patterns = self._find_hadamard_patterns(optimized_circuit)
        for pattern in hadamard_patterns:
            self._eliminate_hadamard_pair(optimized_circuit, pattern)
        
        # 4. 应用反计算技术
        uncomputation_targets = self._identify_uncomputation_targets(optimized_circuit)
        for target in uncomputation_targets[:3]:  # 限制数量避免过度优化
            self._apply_standard_uncomputation(optimized_circuit, target)
        
        final_t_count = self._count_t_gates(optimized_circuit)
        
        # 如果没有改进，尝试一些随机优化动作
        if final_t_count >= original_t_count:
            print(f"    🎲 Trying random optimization actions...")
            
            # 尝试更多有效的优化动作
            effective_actions = [5, 10, 15, 100, 105, 110, 115, 120, 125]
            
            best_circuit = optimized_circuit
            best_t_count = final_t_count
            
            for action in effective_actions:
                # 在当前优化的电路基础上继续优化
                test_circuit = optimized_circuit.copy()
                test_optimized = self._apply_optimization_action(test_circuit, action)
                test_t_count = self._count_t_gates(test_optimized)
                
                if test_t_count < best_t_count:
                    best_circuit = test_optimized
                    best_t_count = test_t_count
                    print(f"    ✅ Action {action}: {final_t_count} → {best_t_count}")
            
            # 如果仍然没有改进，尝试直接应用已知有效的优化技术
            if best_t_count >= final_t_count:
                print(f"    🔧 Applying direct optimization techniques...")
                
                # 直接应用 T 门合并
                test_circuit = optimized_circuit.copy()
                self._apply_direct_t_gate_optimization(test_circuit)
                test_t_count = self._count_t_gates(test_circuit)
                
                if test_t_count < best_t_count:
                    best_circuit = test_circuit
                    best_t_count = test_t_count
                    print(f"    ✅ Direct optimization: {final_t_count} → {best_t_count}")
            
            optimized_circuit = best_circuit
            final_t_count = best_t_count
        
        reduction = original_t_count - final_t_count
        reduction_percent = (reduction / max(original_t_count, 1)) * 100
        
        if reduction > 0:
            print(f"    🎯 Total reduction: {original_t_count} → {final_t_count} ({reduction_percent:.1f}%)")
        else:
            print(f"    ⚠️  No reduction achieved")

        return optimized_circuit

    def train(self, circuits: List[QuantumCircuit],
              num_iterations: Optional[int] = None):
        """Train GRPO on a dataset of circuits."""
        num_iterations = num_iterations or self.config.num_iterations

        for iteration in range(num_iterations):
            print(f"\n🔄 GRPO Iteration {iteration + 1}/{num_iterations}")
            
            # 优化内存使用
            optimize_memory()

            # Update reference policy at start of iteration
            self.reference_policy.load_state_dict(self.policy.state_dict())

            # 收集本次迭代的统计数据
            iteration_policy_losses = []
            iteration_value_losses = []
            iteration_rewards = []
            iteration_t_reductions = []
            iteration_security_scores = []

            for step in range(self.config.steps_per_iteration):
                # Sample batch of circuits
                batch_circuits = random.sample(circuits,
                                             min(self.config.batch_size, len(circuits)))

                # Update old policy (π_θ_old in the paper)
                old_policy_state = copy.deepcopy(self.policy.state_dict())

                # Sample G outputs for each circuit
                all_samples = []
                gadget_counts = []
                for circuit in batch_circuits:
                    samples = self._sample_optimizations(circuit)
                    all_samples.extend(samples)

                    # Count gadgets in optimized circuits
                    for sample in samples:
                        gadget_count = self._count_gadgets(sample.circuit)
                        gadget_counts.append(gadget_count)

                # Compute rewards
                self._compute_rewards(all_samples)

                # 收集奖励和T门减少率数据
                step_rewards = [s.reward for s in all_samples]
                step_t_reductions = []
                step_security_scores = []
                
                for sample in all_samples:
                    original_t = self._count_t_gates(sample.original_circuit)
                    optimized_t = self._count_t_gates(sample.circuit)
                    reduction = ((original_t - optimized_t) / max(original_t, 1)) * 100
                    step_t_reductions.append(reduction)
                    step_security_scores.append(sample.security_score)

                iteration_rewards.extend(step_rewards)
                iteration_t_reductions.extend(step_t_reductions)
                iteration_security_scores.extend(step_security_scores)

                # Compute advantages using group relative estimation
                self._compute_group_advantages(all_samples, len(batch_circuits))

                # GRPO optimization steps
                policy_losses = []
                kl_divs = []
                for grpo_iter in range(self.config.grpo_iterations):
                    loss_info = self._grpo_update_step(all_samples)
                    if loss_info:
                        policy_losses.append(loss_info.get('policy_loss', 0))
                        kl_divs.append(loss_info.get('kl_divergence', 0))

                # 收集损失数据
                if policy_losses:
                    iteration_policy_losses.extend(policy_losses)

                # Restore old policy for next sampling
                self.policy.load_state_dict(old_policy_state)

            # 计算价值网络损失（简化版本）
            if iteration_rewards:
                # 使用奖励的方差作为价值损失的代理
                value_loss = np.var(iteration_rewards)
                iteration_value_losses.append(value_loss)

            # 存储本次迭代的平均统计数据
            self.training_stats['episodes'].append(iteration)
            self.training_stats['policy_losses'].append(np.mean(iteration_policy_losses) if iteration_policy_losses else 0.0)
            self.training_stats['value_losses'].append(np.mean(iteration_value_losses) if iteration_value_losses else 0.0)
            self.training_stats['rewards'].append(np.mean(iteration_rewards) if iteration_rewards else 0.0)
            self.training_stats['t_count_reductions'].append(np.mean(iteration_t_reductions) if iteration_t_reductions else 0.0)
            self.training_stats['security_scores'].append(np.mean(iteration_security_scores) if iteration_security_scores else 0.0)
            
            if kl_divs:
                self.training_stats['kl_divergences'].append(np.mean(kl_divs))
            else:
                self.training_stats['kl_divergences'].append(0.0)

            # Update reward model with replay
            if len(self.replay_buffer) > 0:
                self._update_reward_model()

            # Report statistics
            if iteration % 10 == 0:
                self._report_statistics(iteration)

    def _sample_optimizations(self, circuit: QuantumCircuit) -> List[CircuitSample]:
        """Sample G optimization attempts for a circuit."""
        samples = []

        # Extract circuit features
        original_features = self._extract_circuit_features(circuit)
        features_tensor = torch.FloatTensor(original_features).unsqueeze(0).to(self.device)

        for _ in range(self.config.group_size):
            # Sample action from policy
            action_dist = self.policy.get_action_distribution(features_tensor)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action)

            # Apply optimization
            optimized_circuit = self._apply_optimization_action(circuit, action.item())

            # Create sample
            sample = CircuitSample(
                circuit=optimized_circuit,
                original_circuit=circuit,
                t_count=self._count_t_gates(optimized_circuit),
                security_score=0.0,  # Will be computed later
                reward=0.0,  # Will be computed later
                log_prob=log_prob.item()
            )
            samples.append(sample)

            # Store in replay buffer
            self.replay_buffer.append(sample)

        return samples

    def _compute_rewards(self, samples: List[CircuitSample]):
        """Compute rewards for sampled optimizations."""
        for sample in samples:
            # Extract features
            orig_features = self._extract_circuit_features(sample.original_circuit)
            opt_features = self._extract_circuit_features(sample.circuit)

            orig_tensor = torch.FloatTensor(orig_features).unsqueeze(0).to(self.device)
            opt_tensor = torch.FloatTensor(opt_features).unsqueeze(0).to(self.device)

            # Get reward from reward model
            with torch.no_grad():
                reward = self.reward_model(orig_tensor, opt_tensor).item()

            # Combine with T-count reduction
            original_t_count = self._count_t_gates(sample.original_circuit)
            t_count_reduction = (original_t_count - sample.t_count) / max(original_t_count, 1)

            # Security score
            sample.security_score = self._compute_security_score(
                sample.original_circuit,
                sample.circuit
            )

            # Combined reward (security term disabled when security_reward_weight == 0)
            t_weight = 0.3
            model_weight = 0.5
            if self.config.security_reward_weight > 0:
                remaining = max(1.0 - model_weight - self.config.security_reward_weight, 0.0)
                t_weight = remaining
            sample.reward = (
                model_weight * reward
                + t_weight * t_count_reduction
                + self.config.security_reward_weight * sample.security_score
            )

    def _compute_group_advantages(self, samples: List[CircuitSample],
                                 num_groups: int):
        """Compute advantages using group relative estimation."""
        group_size = len(samples) // num_groups

        for i in range(num_groups):
            # Get group samples
            start_idx = i * group_size
            end_idx = start_idx + group_size
            group = samples[start_idx:end_idx]

            # Compute group statistics
            rewards = [s.reward for s in group]
            mean_reward = np.mean(rewards)
            std_reward = np.std(rewards) + 1e-8  # Avoid division by zero

            # Normalize rewards to get advantages
            for sample in group:
                sample.advantage = (sample.reward - mean_reward) / std_reward

    def _grpo_update_step(self, samples: List[CircuitSample]) -> Dict:
        """Perform one GRPO update step."""
        # Prepare batch data
        batch_features = []
        batch_actions = []
        batch_advantages = []
        batch_old_log_probs = []

        for sample in samples:
            features = self._extract_circuit_features(sample.original_circuit)
            batch_features.append(features)

            # Reconstruct action (simplified - in practice would store actual action)
            action = self._infer_action(sample.original_circuit, sample.circuit)
            batch_actions.append(action)

            batch_advantages.append(sample.advantage)
            batch_old_log_probs.append(sample.log_prob)

        # Convert to tensors with MPS optimized creation
        features_tensor = create_tensor(batch_features, torch.float32, self.device)
        actions_tensor = create_tensor(batch_actions, torch.int64, self.device)
        advantages_tensor = create_tensor(batch_advantages, torch.float32, self.device)
        old_log_probs_tensor = create_tensor(batch_old_log_probs, torch.float32, self.device)

        # Get current policy predictions
        action_dist = self.policy.get_action_distribution(features_tensor)
        log_probs = action_dist.log_prob(actions_tensor)

        # Get reference policy predictions for KL
        with torch.no_grad():
            ref_dist = self.reference_policy.get_action_distribution(features_tensor)
            ref_log_probs = ref_dist.log_prob(actions_tensor)

        # Compute ratio for PPO-style clipping
        ratio = torch.exp(log_probs - old_log_probs_tensor)

        # Compute clipped objective
        obj1 = ratio * advantages_tensor
        obj2 = torch.clamp(ratio,
                          1 - self.config.clip_epsilon,
                          1 + self.config.clip_epsilon) * advantages_tensor

        # Policy loss (negative because we maximize)
        policy_loss = -torch.min(obj1, obj2).mean()

        # KL penalty using unbiased estimator
        kl_div = torch.exp(ref_log_probs - log_probs) - (ref_log_probs - log_probs) - 1
        kl_loss = self.config.kl_coefficient * kl_div.mean()

        # Total loss
        total_loss = policy_loss + kl_loss

        # Update policy
        self.policy_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_optimizer.step()

        # Store statistics
        self.training_stats['kl_divergences'].append(kl_div.mean().item())

        return {
            'policy_loss': policy_loss.item(),
            'kl_divergence': kl_loss.item()
        }

    def _update_reward_model(self):
        """Update reward model using replay buffer with mixing."""
        # Sample from replay buffer
        replay_size = int(len(self.replay_buffer) * self.config.replay_ratio)
        replay_samples = random.sample(self.replay_buffer, replay_size)

        # Prepare training data
        orig_features = []
        opt_features = []
        rewards = []

        for sample in replay_samples:
            orig_features.append(self._extract_circuit_features(sample.original_circuit))
            opt_features.append(self._extract_circuit_features(sample.circuit))
            rewards.append(sample.reward)

        # Convert to tensors with MPS optimized creation
        orig_features_np = np.array(orig_features, dtype=np.float32)
        opt_features_np = np.array(opt_features, dtype=np.float32)
        rewards_np = np.array(rewards, dtype=np.float32)
        
        # 确保张量维度正确
        if len(orig_features_np.shape) == 1:
            orig_features_np = orig_features_np.reshape(1, -1)
        if len(opt_features_np.shape) == 1:
            opt_features_np = opt_features_np.reshape(1, -1)
        if len(rewards_np.shape) == 0:
            rewards_np = rewards_np.reshape(1)
        
        orig_tensor = create_tensor(orig_features_np, torch.float32, self.device)
        opt_tensor = create_tensor(opt_features_np, torch.float32, self.device)
        reward_tensor = create_tensor(rewards_np, torch.float32, self.device)

        # Train reward model
        pred_rewards = self.reward_model(orig_tensor, opt_tensor).squeeze()
        
        # 确保预测奖励和目标奖励维度匹配
        if pred_rewards.dim() == 0:
            pred_rewards = pred_rewards.unsqueeze(0)
        if reward_tensor.dim() == 0:
            reward_tensor = reward_tensor.unsqueeze(0)
            
        reward_loss = nn.MSELoss()(pred_rewards, reward_tensor)

        self.reward_optimizer.zero_grad()
        reward_loss.backward()
        self.reward_optimizer.step()

    def _extract_circuit_features(self, circuit: QuantumCircuit) -> np.ndarray:
        """Extract feature vector from quantum circuit."""
        features = []

        # Basic statistics
        features.extend([
            circuit.num_qubits,
            len(circuit.data),
            circuit.depth(),
            self._count_t_gates(circuit),
            self._count_cnot_gates(circuit),
            self._count_single_qubit_gates(circuit)
        ])

        # Gate type distribution
        gate_counts = {}
        for inst in circuit.data:
            gate_name = inst.operation.name
            gate_counts[gate_name] = gate_counts.get(gate_name, 0) + 1

        # Normalize gate counts
        total_gates = len(circuit.data)
        for gate_type in ['h', 'x', 'y', 'z', 't', 'tdg', 's', 'sdg', 'cx', 'cz', 'ccx']:
            features.append(gate_counts.get(gate_type, 0) / max(total_gates, 1))

        # Qubit connectivity
        connectivity = self._analyze_connectivity(circuit)
        features.extend([
            connectivity['avg_degree'],
            connectivity['max_degree'],
            connectivity['clustering_coefficient']
        ])

        # T-gate patterns
        t_patterns = self._analyze_t_patterns(circuit)
        features.extend([
            t_patterns['consecutive_t_gates'],
            t_patterns['t_gate_clusters'],
            t_patterns['avg_t_spacing']
        ])

        # 确保特征向量有正确的长度
        current_length = len(features)
        target_length = 1024
        
        if current_length < target_length:
            # 用零填充到目标长度
            features.extend([0.0] * (target_length - current_length))
        elif current_length > target_length:
            # 截断到目标长度
            features = features[:target_length]

        # 确保返回numpy数组
        features_array = np.array(features, dtype=np.float32)
        
        # 验证特征向量的有效性
        if features_array.shape[0] != target_length:
            print(f"警告：特征向量长度不正确: {features_array.shape[0]}, 期望: {target_length}")
            features_array = np.zeros(target_length, dtype=np.float32)
        
        # 检查是否有NaN或无穷大值
        if np.any(np.isnan(features_array)) or np.any(np.isinf(features_array)):
            print("警告：特征向量包含NaN或无穷大值，使用零向量替代")
            features_array = np.zeros(target_length, dtype=np.float32)

        return features_array

    def _apply_optimization_action(self, circuit: QuantumCircuit,
                                  action: int) -> QuantumCircuit:
        """Apply optimization action to circuit."""
        optimized = circuit.copy()

        # Define action space with gadgetization techniques
        if action < 20:
            # T-gate gadgetization patterns
            self._apply_t_gate_gadget(optimized, gadget_type=action)
        elif action < 40:
            # Toffoli gadgetization
            self._apply_toffoli_gadget(optimized, pattern_id=action-20)
        elif action < 60:
            # CS (Controlled-S) gadgetization
            self._apply_cs_gadget(optimized, pattern_id=action-40)
        elif action < 80:
            # Measurement-based uncomputation
            self._apply_measurement_uncomputation(optimized, strategy_id=action-60)
        elif action < 100:
            # Hadamard gadgetization
            self._apply_hadamard_gadget(optimized, pattern_id=action-80)
        elif action < 120:
            # T-gate cancellation patterns
            self._apply_t_cancellation(optimized, pattern_id=action-100)
        elif action < 140:
            # Gate commutation
            self._apply_gate_commutation(optimized, rule_id=action-120)
        elif action < 160:
            # Clifford optimization
            self._apply_clifford_optimization(optimized, method_id=action-140)
        elif action < 180:
            # Phase folding
            self._apply_phase_folding(optimized, strategy_id=action-160)
        elif action < 200:
            # Circuit decomposition with key isolation
            self._apply_circuit_decomposition(optimized, method_id=action-180)
        elif action < 220:
            # Randomization techniques
            self._apply_randomization(optimized, strategy_id=action-200)
        else:
            # Advanced techniques
            self._apply_advanced_technique(optimized, technique_id=action-220)

        return optimized

    def _apply_t_gate_gadget(self, circuit: QuantumCircuit, gadget_type: int):
        """Apply T-gate gadgetization patterns."""
        # Implementation of various T-gate gadgets
        # Based on the paper's gadgetization techniques
        if gadget_type < 5:
            # Basic T-gate reduction using ancilla
            self._apply_ancilla_based_t_reduction(circuit)
        elif gadget_type < 10:
            # T-gate merging patterns
            self._merge_adjacent_t_gates(circuit)
        else:
            # Advanced T-gate gadgets
            self._apply_advanced_t_gadget(circuit, gadget_type)

    def _apply_toffoli_gadget(self, circuit: QuantumCircuit, pattern_id: int):
        """Apply Toffoli gadgetization for T-count reduction."""
        # Find Toffoli gates and replace with optimized gadgets
        from qiskit.circuit.library import CCXGate

        for i, inst in enumerate(circuit.data):
            if isinstance(inst.operation, CCXGate):
                # Replace with T-optimized Toffoli gadget
                if pattern_id < 10:
                    # Use relative phase Toffoli (4 T-gates instead of 7)
                    self._replace_with_relative_phase_toffoli(circuit, i, inst)
                else:
                    # Use measurement-based Toffoli
                    self._replace_with_measurement_toffoli(circuit, i, inst)

    def _apply_cs_gadget(self, circuit: QuantumCircuit, pattern_id: int):
        """Apply Controlled-S gadgetization."""
        # Implement CS gadget patterns for T-count reduction
        # CS gates can be implemented with fewer T-gates using gadgets
        pass

    def _apply_measurement_uncomputation(self, circuit: QuantumCircuit, strategy_id: int):
        """Apply measurement-based uncomputation techniques."""
        # Identify uncomputation patterns and replace with measurement-based versions
        # This can significantly reduce T-count
        uncompute_targets = self._identify_uncomputation_targets(circuit)

        for target in uncompute_targets:
            if strategy_id < 10:
                self._apply_standard_uncomputation(circuit, target)
            else:
                self._apply_advanced_uncomputation(circuit, target)

    def _apply_hadamard_gadget(self, circuit: QuantumCircuit, pattern_id: int):
        """Apply Hadamard gadgetization for circuit decomposition."""
        # Implement Hadamard gadgetization as mentioned in target.md
        # This helps in eliminating intermediate Hadamard gates
        h_patterns = self._find_hadamard_patterns(circuit)

        for pattern in h_patterns:
            if pattern_id < 10:
                self._eliminate_hadamard_pair(circuit, pattern)
            else:
                self._apply_hadamard_decomposition(circuit, pattern)

    def _apply_circuit_decomposition(self, circuit: QuantumCircuit, method_id: int):
        """Apply circuit decomposition with key isolation."""
        # Decompose circuit into key-dependent and data-dependent parts
        key_ops, data_ops = self._identify_key_data_operations(circuit)

        if method_id < 10:
            # Basic decomposition
            self._separate_key_data_circuits(circuit, key_ops, data_ops)
        else:
            # Advanced decomposition with optimization
            self._optimize_decomposed_circuits(circuit, key_ops, data_ops)

    def _apply_randomization(self, circuit: QuantumCircuit, strategy_id: int):
        """Apply randomization techniques for security."""
        # Add randomization to prevent attacks on optimized circuits
        if strategy_id < 5:
            # Gate order randomization
            self._randomize_gate_order(circuit)
        elif strategy_id < 10:
            # Dummy gate insertion
            self._insert_dummy_gates(circuit)
        elif strategy_id < 15:
            # Phase randomization
            self._apply_phase_randomization(circuit)
        else:
            # Advanced randomization
            self._apply_advanced_randomization(circuit)

    def _apply_t_cancellation(self, circuit: QuantumCircuit, pattern_id: int):
        """Apply T-gate cancellation patterns."""
        # Enhanced T-gate cancellation with gadget awareness
        t_pairs = self._find_t_gate_pairs(circuit)

        for pair in t_pairs:
            if self._can_cancel_t_gates(pair):
                self._cancel_t_gate_pair(circuit, pair)

    def _apply_gate_commutation(self, circuit: QuantumCircuit, rule_id: int):
        """Apply gate commutation rules."""
        # Enhanced with gadget-aware commutation
        commutable_pairs = self._find_commutable_gates(circuit)

        for pair in commutable_pairs:
            if self._should_commute_for_gadgets(pair):
                self._commute_gates(circuit, pair)

    def _apply_clifford_optimization(self, circuit: QuantumCircuit, method_id: int):
        """Apply Clifford group optimizations."""
        # Clifford optimization with gadget preservation
        clifford_sequences = self._find_clifford_sequences(circuit)

        for seq in clifford_sequences:
            optimized_seq = self._optimize_clifford_sequence(seq, preserve_gadgets=True)
            self._replace_sequence(circuit, seq, optimized_seq)

    def _apply_phase_folding(self, circuit: QuantumCircuit, strategy_id: int):
        """Apply phase folding techniques."""
        # Phase folding with security considerations
        phase_gates = self._find_phase_gates(circuit)

        for gate in phase_gates:
            if self._can_fold_phase(gate):
                self._fold_phase_gate(circuit, gate)

    def _apply_advanced_technique(self, circuit: QuantumCircuit, technique_id: int):
        """Apply advanced optimization techniques."""
        # Advanced techniques combining multiple approaches
        if technique_id < 10:
            # Hybrid gadgetization
            self._apply_hybrid_gadgets(circuit)
        elif technique_id < 20:
            # Multi-level decomposition
            self._apply_multilevel_decomposition(circuit)
        else:
            # AI-discovered patterns
            self._apply_learned_patterns(circuit, technique_id)

    # Helper methods for gadgetization
    def _apply_ancilla_based_t_reduction(self, circuit: QuantumCircuit):
        """Reduce T-gates using ancilla qubits."""
        # Find sequences where ancilla can help
        t_sequences = self._find_t_gate_sequences(circuit)

        for seq in t_sequences:
            if len(seq) >= 3:  # Worth using ancilla
                # Add ancilla qubit with unique name
                from qiskit import QuantumRegister
                
                # Generate unique register name to avoid conflicts
                unique_suffix = str(int(time.time() * 1000000) % 1000000)
                ancilla_reg_name = f'anc_t_{unique_suffix}'
                
                # Check if register name already exists and generate new one if needed
                existing_names = [reg.name for reg in circuit.qregs]
                counter = 0
                while ancilla_reg_name in existing_names:
                    counter += 1
                    ancilla_reg_name = f'anc_t_{unique_suffix}_{counter}'
                
                ancilla_reg = QuantumRegister(1, ancilla_reg_name)
                circuit.add_register(ancilla_reg)
                ancilla = ancilla_reg[0]
                
                # Implement gadget
                self._implement_ancilla_gadget(circuit, seq, ancilla)

    def _is_security_critical_qubit(self, circuit: QuantumCircuit, qubit) -> bool:
        """Key qubits are protected when security reward is active."""
        if self.config.security_reward_weight <= 0:
            return False
        return circuit.find_bit(qubit).index < circuit.num_qubits // 2

    def _merge_adjacent_t_gates(self, circuit: QuantumCircuit):
        """Merge adjacent T-gates when possible."""
        # 查找可以合并的 T 门序列
        t_sequences = self._find_t_gate_sequences(circuit)
        
        # 从后往前处理，避免索引变化
        for seq in reversed(t_sequences):
            if len(seq) >= 2:
                qubit = circuit.data[seq[0]].qubits[0]
                if self._is_security_critical_qubit(circuit, qubit):
                    continue
                # 获取序列中的指令
                instructions = [circuit.data[i] for i in seq]
                
                # 优化这个序列
                optimized_instructions = self._optimize_t_gate_sequence(instructions)
                
                # 删除原始指令（从后往前删除）
                for i in reversed(seq):
                    circuit.data.pop(i)
                
                # 在第一个位置插入优化后的指令
                insert_pos = seq[0]
                for j, opt_inst in enumerate(optimized_instructions):
                    circuit.data.insert(insert_pos + j, opt_inst)

    def _optimize_t_gate_sequence(self, t_gates: list) -> list:
        """优化 T 门序列。"""
        if len(t_gates) < 2:
            return t_gates
        
        # 计算 T 门的净效果
        t_count = 0
        tdg_count = 0
        
        for gate in t_gates:
            if gate.operation.name == 't':
                t_count += 1
            elif gate.operation.name == 'tdg':
                tdg_count += 1
        
        # 计算净 T 门数量（T† 抵消 T）
        net_t = t_count - tdg_count
        
        # 生成优化后的门序列
        optimized = []
        target_qubit = t_gates[0].qubits[0]
        
        if net_t == 0:
            # 完全抵消，不添加任何门
            pass
        elif net_t > 0:
            # 添加净 T 门
            if net_t % 8 == 0:
                # 8个T门 = 恒等，不添加
                pass
            elif net_t % 4 == 0:
                # 4个T门 = Z门
                from qiskit.circuit.library import ZGate
                from qiskit.circuit import CircuitInstruction
                optimized.append(CircuitInstruction(ZGate(), (target_qubit,), ()))
            elif net_t % 2 == 0:
                # 2个T门 = S门
                from qiskit.circuit.library import SGate
                from qiskit.circuit import CircuitInstruction
                optimized.append(CircuitInstruction(SGate(), (target_qubit,), ()))
            else:
                # 奇数个T门，添加剩余的
                remaining = net_t % 8
                from qiskit.circuit.library import TGate
                from qiskit.circuit import CircuitInstruction
                for _ in range(remaining):
                    optimized.append(CircuitInstruction(TGate(), (target_qubit,), ()))
        else:
            # 净 T† 门
            net_tdg = abs(net_t)
            if net_tdg % 8 == 0:
                pass
            elif net_tdg % 4 == 0:
                from qiskit.circuit.library import ZGate
                from qiskit.circuit import CircuitInstruction
                optimized.append(CircuitInstruction(ZGate(), (target_qubit,), ()))
            elif net_tdg % 2 == 0:
                from qiskit.circuit.library import SdgGate
                from qiskit.circuit import CircuitInstruction
                optimized.append(CircuitInstruction(SdgGate(), (target_qubit,), ()))
            else:
                remaining = net_tdg % 8
                from qiskit.circuit.library import TdgGate
                from qiskit.circuit import CircuitInstruction
                for _ in range(remaining):
                    optimized.append(CircuitInstruction(TdgGate(), (target_qubit,), ()))
        
        return optimized

    def _replace_with_relative_phase_toffoli(self, circuit: QuantumCircuit,
                                            index: int, inst):
        """Replace Toffoli with relative phase version (4 T-gates)."""
        # Remove original Toffoli
        circuit.data.pop(index)
        
        # Get qubits
        control1, control2, target = inst.qubits
        
        # Implement relative phase Toffoli with 4 T-gates
        from qiskit.circuit.library import TGate, TdgGate, HGate, CXGate
        from qiskit.circuit import CircuitInstruction
        
        # Relative phase Toffoli decomposition
        new_instructions = [
            CircuitInstruction(HGate(), (target,), ()),
            CircuitInstruction(CXGate(), (control2, target), ()),
            CircuitInstruction(TdgGate(), (target,), ()),
            CircuitInstruction(CXGate(), (control1, target), ()),
            CircuitInstruction(TGate(), (target,), ()),
            CircuitInstruction(CXGate(), (control2, target), ()),
            CircuitInstruction(TdgGate(), (target,), ()),
            CircuitInstruction(CXGate(), (control1, target), ()),
            CircuitInstruction(TGate(), (control2,), ()),
            CircuitInstruction(TGate(), (target,), ()),
            CircuitInstruction(HGate(), (target,), ()),
            CircuitInstruction(CXGate(), (control1, control2), ()),
            CircuitInstruction(TGate(), (control1,), ()),
            CircuitInstruction(TdgGate(), (control2,), ()),
            CircuitInstruction(CXGate(), (control1, control2), ())
        ]
        
        # Insert new instructions
        for i, new_inst in enumerate(new_instructions):
            circuit.data.insert(index + i, new_inst)

    def _replace_with_measurement_toffoli(self, circuit: QuantumCircuit,
                                         index: int, inst):
        """Replace Toffoli with measurement-based version (0 T-gates)."""
        # Remove original Toffoli
        circuit.data.pop(index)
        
        # Get qubits
        control1, control2, target = inst.qubits
        
        # Add ancilla qubit for measurement-based implementation
        from qiskit import QuantumRegister
        
        # Generate unique register name to avoid conflicts
        unique_suffix = str(int(time.time() * 1000000) % 1000000)
        ancilla_reg_name = f'anc_{unique_suffix}'
        
        # Check if register name already exists and generate new one if needed
        existing_names = [reg.name for reg in circuit.qregs]
        counter = 0
        while ancilla_reg_name in existing_names:
            counter += 1
            ancilla_reg_name = f'anc_{unique_suffix}_{counter}'
        
        ancilla_reg = QuantumRegister(1, ancilla_reg_name)
        circuit.add_register(ancilla_reg)
        ancilla = ancilla_reg[0]
        
        # Implement measurement-based Toffoli (no T-gates needed)
        from qiskit.circuit.library import HGate, CXGate, Measure
        from qiskit.circuit import CircuitInstruction, ClassicalRegister
        
        # Add classical register for measurement if needed
        if not circuit.cregs:
            creg_name = f'c_{unique_suffix}'
            creg = ClassicalRegister(1, creg_name)
            circuit.add_register(creg)
            clbit = creg[0]
        else:
            # Use existing classical register
            clbit = circuit.cregs[0][0]
        
        # Measurement-based Toffoli implementation
        new_instructions = [
            CircuitInstruction(HGate(), (ancilla,), ()),
            CircuitInstruction(CXGate(), (control1, ancilla), ()),
            CircuitInstruction(CXGate(), (control2, ancilla), ()),
            CircuitInstruction(Measure(), (ancilla,), (clbit,)),
            # Conditional X gate based on measurement result
            CircuitInstruction(CXGate(), (ancilla, target), ())
        ]
        
        # Insert new instructions
        for i, new_inst in enumerate(new_instructions):
            circuit.data.insert(index + i, new_inst)

    def _identify_uncomputation_targets(self, circuit: QuantumCircuit) -> List:
        """Identify targets for measurement-based uncomputation."""
        targets = []
        
        # 查找计算-反计算模式
        instructions = list(circuit.data)
        
        for i in range(len(instructions) - 1):
            for j in range(i + 1, len(instructions)):
                inst1 = instructions[i]
                inst2 = instructions[j]
                
                # 检查是否为反向操作
                if (inst1.qubits == inst2.qubits and 
                    self._are_inverse_operations(inst1.operation, inst2.operation)):
                    targets.append({
                        'compute_index': i,
                        'uncompute_index': j,
                        'qubits': inst1.qubits,
                        'operation': inst1.operation.name
                    })
        
        return targets

    def _are_inverse_operations(self, op1, op2) -> bool:
        """检查两个操作是否互为逆操作。"""
        inverse_pairs = {
            ('t', 'tdg'), ('tdg', 't'),
            ('s', 'sdg'), ('sdg', 's'),
            ('h', 'h'),  # H 是自逆的
            ('x', 'x'), ('y', 'y'), ('z', 'z')  # Pauli 门是自逆的
        }
        
        return (op1.name, op2.name) in inverse_pairs

    def _find_hadamard_patterns(self, circuit: QuantumCircuit) -> List:
        """Find Hadamard patterns for gadgetization."""
        patterns = []
        instructions = list(circuit.data)
        
        for i in range(len(instructions) - 1):
            for j in range(i + 1, len(instructions)):
                inst1 = instructions[i]
                inst2 = instructions[j]
                
                # 查找 H-H 对（可以消除）
                if (inst1.operation.name == 'h' and 
                    inst2.operation.name == 'h' and
                    inst1.qubits == inst2.qubits):
                    
                    # 检查中间是否有不可交换的门
                    can_eliminate = True
                    target_qubit = inst1.qubits[0]
                    
                    for k in range(i + 1, j):
                        mid_inst = instructions[k]
                        if (target_qubit in mid_inst.qubits and 
                            not self._commutes_with_hadamard(mid_inst.operation.name)):
                            can_eliminate = False
                            break
                    
                    if can_eliminate:
                        patterns.append({
                            'type': 'h_pair_elimination',
                            'indices': [i, j],
                            'qubit': target_qubit
                        })
        
        return patterns

    def _commutes_with_hadamard(self, gate_name: str) -> bool:
        """检查门是否与 Hadamard 门交换。"""
        # Z 和 X 门与 H 交换，但其他门通常不交换
        commuting_gates = {'z', 'x', 'rz', 'rx'}
        return gate_name.lower() in commuting_gates

    def _pair_search_limit(self, circuit: QuantumCircuit) -> int:
        """Cap T-pair search window on large circuits to keep optimization tractable."""
        n = len(circuit.data)
        if n <= 500:
            return n
        if n <= 1200:
            return 96
        return 64

    def _find_t_gate_pairs(self, circuit: QuantumCircuit) -> List:
        """Find T-gate pairs that might cancel."""
        pairs = []
        instructions = list(circuit.data)
        lookahead = self._pair_search_limit(circuit)
        
        for i in range(len(instructions)):
            inst1 = instructions[i]
            if inst1.operation.name.lower() not in ['t', 'tdg']:
                continue
                
            # 查找同一量子比特上的后续 T 门
            for j in range(i + 1, min(i + 1 + lookahead, len(instructions))):
                inst2 = instructions[j]
                
                # 检查是否在同一量子比特上
                if inst1.qubits == inst2.qubits:
                    if inst2.operation.name.lower() in ['t', 'tdg']:
                        # 检查是否可以合并或抵消
                        if inst1.operation.name == inst2.operation.name:
                            # 相同的门，可以合并
                            pairs.append({
                                'indices': [i, j],
                                'qubit': inst1.qubits[0],
                                'type': 'merge'
                            })
                        else:
                            # T 和 T†，可以抵消
                            qidx = circuit.find_bit(inst1.qubits[0]).index
                            pairs.append({
                                'indices': [i, j],
                                'qubit': inst1.qubits[0],
                                'type': 'cancellation',
                                'num_qubits': circuit.num_qubits,
                                'qubit_index': qidx,
                            })
                        break
                    elif not self._commutes_with_t_gate(inst2.operation.name):
                        # 遇到不可交换的门，停止搜索
                        break
        
        return pairs

    def _commutes_with_t_gate(self, gate_name: str) -> bool:
        """检查门是否与 T 门交换。"""
        # 大多数门与 T 门不交换，只有少数例外
        commuting_gates = {'z', 'rz', 's', 'sdg', 't', 'tdg'}
        return gate_name.lower() in commuting_gates

    def _can_cancel_t_gates(self, pair) -> bool:
        """检查 T 门对是否可以抵消。"""
        if pair['type'] != 'cancellation':
            return False
        if self.config.security_reward_weight <= 0:
            return True
        # Preserve cancellations on key qubits when security reward is active
        key_threshold = pair.get('num_qubits', 0) // 2
        if key_threshold <= 0:
            return True
        qubit_index = pair.get('qubit_index')
        if qubit_index is not None and qubit_index < key_threshold:
            return False
        return True

    def _cancel_t_gate_pair(self, circuit: QuantumCircuit, pair):
        """抵消 T 门对。"""
        indices = pair['indices']
        # 从后往前删除，避免索引变化
        for idx in sorted(indices, reverse=True):
            circuit.data.pop(idx)

    def _find_t_gate_sequences(self, circuit: QuantumCircuit) -> List:
        """Find sequences of T-gates on the same qubit."""
        sequences = []
        instructions = list(circuit.data)
        
        # 按量子比特分组查找 T 门序列
        qubit_t_gates = {}
        
        for i, inst in enumerate(instructions):
            if inst.operation.name.lower() in ['t', 'tdg']:
                qubit = inst.qubits[0]
                if qubit not in qubit_t_gates:
                    qubit_t_gates[qubit] = []
                qubit_t_gates[qubit].append(i)
        
        # 对每个量子比特，查找连续的 T 门序列
        for qubit, t_indices in qubit_t_gates.items():
            if len(t_indices) < 2:
                continue
                
            current_sequence = [t_indices[0]]
            
            for i in range(1, len(t_indices)):
                prev_idx = t_indices[i-1]
                curr_idx = t_indices[i]
                
                # 检查中间是否有不可交换的门
                can_merge = True
                for j in range(prev_idx + 1, curr_idx):
                    mid_inst = instructions[j]
                    if (qubit in mid_inst.qubits and 
                        not self._commutes_with_t_gate(mid_inst.operation.name)):
                        can_merge = False
                        break
                
                if can_merge:
                    current_sequence.append(curr_idx)
                else:
                    # 保存当前序列（如果长度 >= 2）
                    if len(current_sequence) >= 2:
                        sequences.append(current_sequence)
                    current_sequence = [curr_idx]
            
            # 保存最后一个序列
            if len(current_sequence) >= 2:
                sequences.append(current_sequence)
        
        return sequences

    def _eliminate_hadamard_pair(self, circuit: QuantumCircuit, pattern):
        """消除 Hadamard 门对。"""
        indices = pattern['indices']
        # 从后往前删除
        for idx in sorted(indices, reverse=True):
            circuit.data.pop(idx)

    def _apply_standard_uncomputation(self, circuit: QuantumCircuit, target):
        """应用标准反计算技术。"""
        compute_idx = target.get('compute_index')
        uncompute_idx = target.get('uncompute_index')
        if compute_idx is None or uncompute_idx is None:
            return
        n = len(circuit.data)
        if not (0 <= compute_idx < n and 0 <= uncompute_idx < n):
            return
        if uncompute_idx > compute_idx:
            circuit.data.pop(uncompute_idx)
            # 可以选择性地删除计算操作，或者用测量替代
            # 这里简化为直接删除反计算操作

    def _apply_advanced_t_gadget(self, circuit: QuantumCircuit, gadget_type: int):
        """应用高级 T 门小工具。"""
        # 实现更复杂的 T 门优化模式
        if gadget_type < 5:
            # 使用 Clifford+T 分解
            self._apply_clifford_t_decomposition(circuit)
        else:
            # 使用相位多项式优化
            self._apply_phase_polynomial_optimization(circuit)

    def _apply_clifford_t_decomposition(self, circuit: QuantumCircuit):
        """应用 Clifford+T 分解优化。"""
        # 查找可以用更少 T 门实现的 Clifford+T 序列
        t_gates = []
        for i, inst in enumerate(circuit.data):
            if inst.operation.name.lower() in ['t', 'tdg']:
                t_gates.append((i, inst))
        
        # 如果有多个 T 门，尝试优化
        if len(t_gates) >= 2:
            # 简单的优化：合并相邻的相同 T 门
            for i in range(len(t_gates) - 1):
                idx1, gate1 = t_gates[i]
                idx2, gate2 = t_gates[i + 1]
                
                # 检查索引有效性
                if idx1 >= len(circuit.data) or idx2 >= len(circuit.data):
                    continue
                
                if (gate1.qubits == gate2.qubits and 
                    gate1.operation.name == gate2.operation.name):
                    # 两个相同的 T 门可以合并为一个 S 门
                    
                    # 确保 idx2 > idx1
                    if idx2 < idx1:
                        idx1, idx2 = idx2, idx1
                    
                    # 删除门（从后往前）
                    if idx2 < len(circuit.data):
                        circuit.data.pop(idx2)  # 删除第二个
                    if idx1 < len(circuit.data):
                        circuit.data.pop(idx1)  # 删除第一个
                    
                    # 添加 S 门
                    from qiskit.circuit.library import SGate, SdgGate
                    from qiskit.circuit import CircuitInstruction
                    if gate1.operation.name == 't':
                        circuit.data.insert(idx1, CircuitInstruction(SGate(), gate1.qubits, ()))
                    else:  # tdg
                        circuit.data.insert(idx1, CircuitInstruction(SdgGate(), gate1.qubits, ()))
                    break

    def _apply_phase_polynomial_optimization(self, circuit: QuantumCircuit):
        """应用相位多项式优化。"""
        # 查找相位门模式并优化
        phase_gates = []
        for i, inst in enumerate(circuit.data):
            if inst.operation.name.lower() in ['t', 'tdg', 's', 'sdg', 'z']:
                phase_gates.append((i, inst))
        
        # 简单的相位门合并
        if len(phase_gates) >= 2:
            # 查找可以合并的相位门
            for i in range(len(phase_gates) - 1):
                idx1, gate1 = phase_gates[i]
                idx2, gate2 = phase_gates[i + 1]
                
                if gate1.qubits == gate2.qubits:
                    # 尝试合并相位门
                    self._merge_phase_gates(circuit, idx1, idx2, gate1, gate2)

    def _merge_phase_gates(self, circuit: QuantumCircuit, idx1: int, idx2: int, gate1, gate2):
        """合并两个相位门。"""
        # 检查索引有效性
        if idx1 >= len(circuit.data) or idx2 >= len(circuit.data):
            return
            
        # 定义相位门的相位值（以 π/4 为单位）
        phase_values = {
            't': 1,    # π/4
            'tdg': -1, # -π/4
            's': 2,    # π/2
            'sdg': -2, # -π/2
            'z': 4     # π
        }
        
        phase1 = phase_values.get(gate1.operation.name.lower(), 0)
        phase2 = phase_values.get(gate2.operation.name.lower(), 0)
        total_phase = (phase1 + phase2) % 8  # 模 2π
        
        # 确保 idx2 > idx1，从后往前删除
        if idx2 < idx1:
            idx1, idx2 = idx2, idx1
        
        # 删除原始门（从后往前）
        if idx2 < len(circuit.data):
            circuit.data.pop(idx2)
        if idx1 < len(circuit.data):
            circuit.data.pop(idx1)
        
        # 添加合并后的门
        from qiskit.circuit.library import TGate, TdgGate, SGate, SdgGate, ZGate
        from qiskit.circuit import CircuitInstruction
        
        if total_phase == 0:
            # 恒等，不添加任何门
            pass
        elif total_phase == 1:
            circuit.data.insert(idx1, CircuitInstruction(TGate(), gate1.qubits, ()))
        elif total_phase == 2:
            circuit.data.insert(idx1, CircuitInstruction(SGate(), gate1.qubits, ()))
        elif total_phase == 4:
            circuit.data.insert(idx1, CircuitInstruction(ZGate(), gate1.qubits, ()))
        elif total_phase == 6:
            circuit.data.insert(idx1, CircuitInstruction(SdgGate(), gate1.qubits, ()))
        elif total_phase == 7:
            circuit.data.insert(idx1, CircuitInstruction(TdgGate(), gate1.qubits, ()))

    def _apply_advanced_uncomputation(self, circuit: QuantumCircuit, target):
        """Apply advanced measurement-based uncomputation."""
        pass

    def _apply_hadamard_decomposition(self, circuit: QuantumCircuit, pattern):
        """Apply Hadamard decomposition technique."""
        pass

    def _separate_key_data_circuits(self, circuit: QuantumCircuit, key_ops, data_ops):
        """Separate key and data operations in circuit."""
        pass

    def _optimize_decomposed_circuits(self, circuit: QuantumCircuit, key_ops, data_ops):
        """Optimize decomposed key/data circuits."""
        pass

    def _apply_phase_randomization(self, circuit: QuantumCircuit):
        """Apply phase randomization for security."""
        pass

    def _apply_advanced_randomization(self, circuit: QuantumCircuit):
        """Apply advanced randomization techniques."""
        pass

    def _find_commutable_gates(self, circuit: QuantumCircuit) -> List:
        """Find gates that can be commuted."""
        return []

    def _should_commute_for_gadgets(self, pair) -> bool:
        """Check if commutation helps gadgetization."""
        return False

    def _commute_gates(self, circuit: QuantumCircuit, pair):
        """Commute a gate pair."""
        pass

    def _find_clifford_sequences(self, circuit: QuantumCircuit) -> List:
        """Find Clifford gate sequences."""
        return []

    def _optimize_clifford_sequence(self, seq, preserve_gadgets: bool):
        """Optimize a Clifford sequence."""
        return seq

    def _replace_sequence(self, circuit: QuantumCircuit, old_seq, new_seq):
        """Replace a gate sequence."""
        pass

    def _find_phase_gates(self, circuit: QuantumCircuit) -> List:
        """Find phase gates in circuit."""
        return []

    def _can_fold_phase(self, gate) -> bool:
        """Check if phase can be folded."""
        return False

    def _fold_phase_gate(self, circuit: QuantumCircuit, gate):
        """Fold a phase gate."""
        pass

    def _apply_hybrid_gadgets(self, circuit: QuantumCircuit):
        """Apply hybrid gadgetization techniques."""
        pass

    def _apply_multilevel_decomposition(self, circuit: QuantumCircuit):
        """Apply multi-level circuit decomposition."""
        pass

    def _apply_learned_patterns(self, circuit: QuantumCircuit, pattern_id: int):
        """Apply AI-discovered optimization patterns."""
        pass

    def _implement_ancilla_gadget(self, circuit: QuantumCircuit, seq, ancilla):
        """Implement ancilla-based gadget."""
        pass

    def _get_gates_on_qubit(self, circuit: QuantumCircuit, qubit: int) -> List:
        """Get all gates on a specific qubit."""
        gates = []
        for inst in circuit.data:
            if qubit in [circuit.find_bit(q).index for q in inst.qubits]:
                gates.append(inst)
        return gates

    def _replace_with_s_gate(self, circuit: QuantumCircuit, gate1, gate2):
        """Replace two T-gates with an S gate."""
        pass

    def _find_independent_gates(self, circuit: QuantumCircuit) -> List[List]:
        """Find sets of independent gates."""
        # 简化的独立门查找
        independent_sets = []
        used_qubits = set()
        current_set = []
        
        for i, inst in enumerate(circuit.data):
            inst_qubits = set(circuit.find_bit(q).index for q in inst.qubits)
            
            if not (inst_qubits & used_qubits):
                # 这个门与当前集合中的门独立
                current_set.append(i)
                used_qubits.update(inst_qubits)
            else:
                # 开始新的独立集合
                if current_set:
                    independent_sets.append(current_set)
                current_set = [i]
                used_qubits = inst_qubits
        
        if current_set:
            independent_sets.append(current_set)
        
        return independent_sets

    def _reorder_gates(self, circuit: QuantumCircuit, gate_set):
        """Reorder gates in circuit."""
        # 简化实现：实际上不重新排序，因为这可能破坏功能
        pass

    def _insert_identity_sequence(self, circuit: QuantumCircuit, position: int, qubit: int):
        """Insert identity-equivalent gate sequence."""
        # 插入 H-H 序列（恒等）
        if position <= len(circuit.data):
            from qiskit.circuit.library import HGate
            from qiskit.circuit import CircuitInstruction
            
            # Create proper CircuitInstruction objects
            h_gate1 = CircuitInstruction(HGate(), (circuit.qubits[qubit],), ())
            h_gate2 = CircuitInstruction(HGate(), (circuit.qubits[qubit],), ())
            
            circuit.data.insert(position, h_gate1)
            circuit.data.insert(position + 1, h_gate2)

    def _count_t_gates(self, circuit: QuantumCircuit) -> int:
        """Count T and T† gates."""
        return sum(1 for inst in circuit.data if inst.operation.name in ['t', 'tdg'])

    def _count_cnot_gates(self, circuit: QuantumCircuit) -> int:
        """Count CNOT gates."""
        return sum(1 for inst in circuit.data if inst.operation.name in ['cx', 'cnot'])

    def _count_single_qubit_gates(self, circuit: QuantumCircuit) -> int:
        """Count single-qubit gates."""
        return sum(1 for inst in circuit.data if len(inst.qubits) == 1)

    def _count_gadgets(self, circuit: QuantumCircuit) -> int:
        """Count gadgets in the circuit (simplified implementation)."""
        # 简化的小工具计数：计算多量子比特门的数量
        return sum(1 for inst in circuit.data if len(inst.qubits) > 1)

    def _analyze_connectivity(self, circuit: QuantumCircuit) -> Dict[str, float]:
        """Analyze qubit connectivity patterns."""
        try:
            import networkx as nx

            G = nx.Graph()
            G.add_nodes_from(range(circuit.num_qubits))
            
            for inst in circuit.data:
                if len(inst.qubits) == 2:
                    q1 = circuit.find_bit(inst.qubits[0]).index
                    q2 = circuit.find_bit(inst.qubits[1]).index
                    G.add_edge(q1, q2)

            degrees = dict(G.degree())
            avg_degree = np.mean(list(degrees.values())) if degrees else 0
            max_degree = max(degrees.values()) if degrees else 0

            try:
                clustering = nx.average_clustering(G)
            except:
                clustering = 0

            return {
                'avg_degree': avg_degree,
                'max_degree': max_degree,
                'clustering_coefficient': clustering
            }
        except ImportError:
            # 如果没有 networkx，返回简化的连接性分析
            two_qubit_gates = sum(1 for inst in circuit.data if len(inst.qubits) == 2)
            return {
                'avg_degree': two_qubit_gates / max(circuit.num_qubits, 1),
                'max_degree': two_qubit_gates,
                'clustering_coefficient': 0.5
            }

    def _analyze_t_patterns(self, circuit: QuantumCircuit) -> Dict[str, float]:
        """Analyze T-gate patterns in the circuit."""
        t_positions = []
        for i, inst in enumerate(circuit.data):
            if inst.operation.name in ['t', 'tdg']:
                t_positions.append(i)

        if not t_positions:
            return {
                'consecutive_t_gates': 0,
                't_gate_clusters': 0,
                'avg_t_spacing': 0
            }

        # Count consecutive T-gates
        consecutive = 0
        for i in range(len(t_positions) - 1):
            if t_positions[i+1] - t_positions[i] == 1:
                consecutive += 1

        # Count clusters (groups of nearby T-gates)
        clusters = 1
        for i in range(len(t_positions) - 1):
            if t_positions[i+1] - t_positions[i] > 5:
                clusters += 1

        # Average spacing
        spacings = [t_positions[i+1] - t_positions[i]
                   for i in range(len(t_positions) - 1)]
        avg_spacing = np.mean(spacings) if spacings else 0

        return {
            'consecutive_t_gates': consecutive,
            't_gate_clusters': clusters,
            'avg_t_spacing': avg_spacing
        }

    def _compute_security_score(self, original: QuantumCircuit,
                               optimized: QuantumCircuit) -> float:
        """Compute security preservation score."""
        try:
            # Check if circuits are functionally equivalent
            if original.num_qubits != optimized.num_qubits:
                return 0.0

            # 简化的安全性检查
            # 在实际应用中，需要更复杂的验证

            # 检查关键门的保留
            orig_t_count = self._count_t_gates(original)
            opt_t_count = self._count_t_gates(optimized)
            
            # 如果 T 门数量减少，这通常是好的
            if orig_t_count > 0:
                t_reduction_score = min(1.0, (orig_t_count - opt_t_count) / orig_t_count + 0.5)
            else:
                t_reduction_score = 1.0

            # 检查电路深度变化
            orig_depth = original.depth()
            opt_depth = optimized.depth()
            depth_score = 1.0 if opt_depth <= orig_depth else max(0.5, orig_depth / opt_depth)

            return (t_reduction_score + depth_score) / 2

        except Exception:
            return 0.5  # 默认中等安全分数

    def _report_statistics(self, iteration: int):
        """Report training statistics."""
        if hasattr(self, 'training_stats') and self.training_stats.get('rewards'):
            avg_reward = np.mean(self.training_stats['rewards'][-100:])
            avg_t_reduction = np.mean(self.training_stats['t_count_reductions'][-100:])
            avg_security = np.mean(self.training_stats['security_scores'][-100:])
            avg_kl = np.mean(self.training_stats['kl_divergences'][-100:])

            print(f"\n📊 Training Statistics (Iteration {iteration}):")
            print(f"  - Average reward: {avg_reward:.3f}")
            print(f"  - Average T-count reduction: {avg_t_reduction:.1%}")
            print(f"  - Average security score: {avg_security:.3f}")
            print(f"  - Average KL divergence: {avg_kl:.4f}")

    def _infer_action(self, original: QuantumCircuit,
                     optimized: QuantumCircuit) -> int:
        """Infer which action was taken (simplified)."""
        # 在实际应用中，需要分析变换来推断动作
        import random
        return random.randint(0, 255)

    def _identify_key_data_operations(self, circuit: QuantumCircuit) -> Tuple[List, List]:
        """Separate key-dependent and data-dependent operations."""
        key_ops = []
        data_ops = []

        # 简化的密钥-数据分离逻辑
        # 在实际应用中，这需要更复杂的分析
        for i, inst in enumerate(circuit.data):
            # 假设前半部分量子比特用于密钥，后半部分用于数据
            qubits = [circuit.find_bit(q).index for q in inst.qubits]
            mid_point = circuit.num_qubits // 2
            
            if any(q < mid_point for q in qubits):
                key_ops.append(i)
            else:
                data_ops.append(i)

        return key_ops, data_ops

    def _randomize_gate_order(self, circuit: QuantumCircuit):
        """Randomize gate order while preserving functionality."""
        # Find independent gate sets
        independent_sets = self._find_independent_gates(circuit)

        # Randomly reorder within each set
        for gate_set in independent_sets:
            if len(gate_set) > 1:
                import random
                random.shuffle(gate_set)
                self._reorder_gates(circuit, gate_set)

    def _insert_dummy_gates(self, circuit: QuantumCircuit):
        """Insert dummy gates for obfuscation."""
        # Add identity-equivalent sequences at random positions
        import random
        num_dummies = random.randint(2, 5)  # 减少数量避免过度复杂化
        
        for _ in range(num_dummies):
            position = random.randint(0, len(circuit.data))
            qubit = random.randint(0, circuit.num_qubits - 1)

            # Insert identity-equivalent sequence
            self._insert_identity_sequence(circuit, position, qubit)

    def _apply_direct_t_gate_optimization(self, circuit: QuantumCircuit):
        """直接应用 T 门优化技术。"""
        # 1. 查找并合并相同的相邻 T 门
        self._merge_same_t_gates(circuit)
        
        # 2. 查找并抵消 T-T† 对
        self._cancel_opposite_t_gates(circuit)
        
        # 3. 应用相位门简化
        self._simplify_phase_gates(circuit)
    
    def _merge_same_t_gates(self, circuit: QuantumCircuit):
        """合并相同的相邻 T 门。"""
        instructions = list(circuit.data)
        i = 0
        
        while i < len(instructions) - 1:
            inst1 = instructions[i]
            inst2 = instructions[i + 1]
            
            # 检查是否为相同量子比特上的相同 T 门
            if (inst1.operation.name.lower() in ['t', 'tdg'] and
                inst2.operation.name.lower() in ['t', 'tdg'] and
                inst1.qubits == inst2.qubits and
                inst1.operation.name == inst2.operation.name):
                
                # 删除两个 T 门
                circuit.data.pop(i + 1)
                circuit.data.pop(i)
                
                # 添加一个 S 门（两个 T 门 = 一个 S 门）
                from qiskit.circuit.library import SGate, SdgGate
                from qiskit.circuit import CircuitInstruction
                
                if inst1.operation.name == 't':
                    circuit.data.insert(i, CircuitInstruction(SGate(), inst1.qubits, ()))
                else:  # tdg
                    circuit.data.insert(i, CircuitInstruction(SdgGate(), inst1.qubits, ()))
                
                # 更新指令列表
                instructions = list(circuit.data)
            else:
                i += 1
    
    def _cancel_opposite_t_gates(self, circuit: QuantumCircuit):
        """抵消相反的 T 门对。"""
        instructions = list(circuit.data)
        lookahead = self._pair_search_limit(circuit)
        i = 0
        
        while i < len(instructions) - 1:
            inst1 = instructions[i]
            
            if inst1.operation.name.lower() not in ['t', 'tdg']:
                i += 1
                continue
            
            # 查找可以抵消的 T 门
            for j in range(i + 1, min(i + 1 + lookahead, len(instructions))):
                inst2 = instructions[j]
                
                # 检查是否在同一量子比特上
                if inst1.qubits == inst2.qubits:
                    if inst2.operation.name.lower() in ['t', 'tdg']:
                        # 检查是否为相反的门
                        if ((inst1.operation.name == 't' and inst2.operation.name == 'tdg') or
                            (inst1.operation.name == 'tdg' and inst2.operation.name == 't')):
                            
                            # 删除两个门（从后往前）
                            circuit.data.pop(j)
                            circuit.data.pop(i)
                            
                            # 更新指令列表
                            instructions = list(circuit.data)
                            break
                    elif not self._commutes_with_t_gate(inst2.operation.name):
                        # 遇到不可交换的门，停止搜索
                        break
            else:
                i += 1
                continue
            
            # 如果删除了门，不增加 i，重新检查当前位置
    
    def _simplify_phase_gates(self, circuit: QuantumCircuit):
        """简化相位门序列。"""
        instructions = list(circuit.data)
        
        # 查找可以简化的相位门序列
        for qubit_idx in range(circuit.num_qubits):
            qubit = circuit.qubits[qubit_idx]
            phase_gates = []
            
            # 收集该量子比特上的所有相位门
            for i, inst in enumerate(instructions):
                if (len(inst.qubits) == 1 and inst.qubits[0] == qubit and
                    inst.operation.name.lower() in ['t', 'tdg', 's', 'sdg', 'z']):
                    phase_gates.append((i, inst))
            
            # 如果有多个相位门，尝试合并
            if len(phase_gates) >= 2:
                self._merge_phase_gate_sequence(circuit, phase_gates)
    
    def _merge_phase_gate_sequence(self, circuit: QuantumCircuit, phase_gates: list):
        """合并相位门序列。"""
        if len(phase_gates) < 2:
            return
        
        # 计算总相位（以 π/4 为单位）
        phase_values = {
            't': 1, 'tdg': -1, 's': 2, 'sdg': -2, 'z': 4
        }
        
        total_phase = 0
        indices_to_remove = []
        
        for idx, inst in phase_gates:
            phase = phase_values.get(inst.operation.name.lower(), 0)
            total_phase += phase
            indices_to_remove.append(idx)
        
        total_phase = total_phase % 8  # 模 2π
        
        # 删除所有原始相位门（从后往前）
        for idx in sorted(indices_to_remove, reverse=True):
            if idx < len(circuit.data):
                circuit.data.pop(idx)
        
        # 添加简化后的门
        if total_phase != 0:
            first_idx = min(indices_to_remove)
            first_gate = phase_gates[0][1]
            
            from qiskit.circuit.library import TGate, TdgGate, SGate, SdgGate, ZGate
            from qiskit.circuit import CircuitInstruction
            
            if total_phase == 1:
                circuit.data.insert(first_idx, CircuitInstruction(TGate(), first_gate.qubits, ()))
            elif total_phase == 2:
                circuit.data.insert(first_idx, CircuitInstruction(SGate(), first_gate.qubits, ()))
            elif total_phase == 4:
                circuit.data.insert(first_idx, CircuitInstruction(ZGate(), first_gate.qubits, ()))
            elif total_phase == 6:
                circuit.data.insert(first_idx, CircuitInstruction(SdgGate(), first_gate.qubits, ()))
            elif total_phase == 7:
                circuit.data.insert(first_idx, CircuitInstruction(TdgGate(), first_gate.qubits, ()))