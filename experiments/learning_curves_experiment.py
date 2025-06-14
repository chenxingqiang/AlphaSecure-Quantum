#!/usr/bin/env python3
"""Learning curves experiment for AlphaSecure-Quantum with GRPO.

This script tracks the GRPO training process and generates learning curves.
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import time

from alphasecure_quantum.grpo_optimization import (
    GRPOOptimizer,
    GRPOConfig
)
from alphasecure_quantum.cryptographic_circuits import (
    CryptographicCircuitFactory,
    AES256Cipher,
    BGVHomomorphicEncryption,
    KyberPostQuantumCrypto
)


class LearningCurvesExperiment:
    """Track learning curves during GRPO training."""
    
    def __init__(self, output_dir: str = "experiment_results"):
        """Initialize experiment."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
    def create_training_config(self) -> GRPOConfig:
        """Create GRPO training configuration."""
        return GRPOConfig(
            group_size=64,
            learning_rate=1e-6,
            kl_coefficient=0.04,
            clip_epsilon=0.2,
            num_iterations=100,
            steps_per_iteration=50,
            batch_size=32,
            replay_ratio=0.1
        )
    
    def create_training_circuits(self) -> List:
        """Create diverse training circuits."""
        circuits = []
        
        # Small circuits for quick iteration
        circuits.append(AES256Cipher().build_circuit())
        circuits.append(BGVHomomorphicEncryption(poly_degree=256, modulus_bits=32).build_circuit())
        
        # Medium circuits
        circuits.append(KyberPostQuantumCrypto(security_parameter=512).build_circuit())
        
        # Get some benchmark circuits
        factory_circuits = CryptographicCircuitFactory.get_benchmark_circuits()
        for name in ['CKKS', 'zk-SNARK']:
            if name in factory_circuits:
                circuits.append(factory_circuits[name].build_circuit())
        
        print(f"Created {len(circuits)} training circuits")
        return circuits
    
    def run_training_experiment(self, circuit_type: str = 'mixed') -> Dict:
        """Run a complete GRPO training experiment."""
        print(f"=== GRPO Learning Curves Experiment ===")
        print(f"Timestamp: {self.timestamp}")
        
        # Create training circuits
        circuits = self.create_training_circuits()
        
        # Create GRPO optimizer
        config = self.create_training_config()
        grpo = GRPOOptimizer(config)
        
        # Training metrics storage
        metrics = {
            'iterations': [],
            'policy_losses': [],
            'kl_divergences': [],
            'rewards': [],
            't_count_reductions': [],
            'group_advantages': [],
            'learning_rates': [],
            'training_times': [],
            'gadget_usage': [],        # New: Track gadget usage
            'decomposition_depth': [],  # New: Track circuit decomposition
            'security_scores': []       # New: Track security preservation
        }
        
        # Track metrics during training
        print("\nStarting GRPO training...")
        
        for iteration in range(config.num_iterations):
            start_time = time.time()
            
            # Train one iteration
            iteration_metrics = grpo.train_iteration(circuits)
            
            # Record metrics
            metrics['iterations'].append(iteration)
            metrics['policy_losses'].append(iteration_metrics.get('policy_loss', 0))
            metrics['kl_divergences'].append(iteration_metrics.get('kl_divergence', 0))
            metrics['rewards'].append(iteration_metrics.get('avg_reward', 0))
            metrics['t_count_reductions'].append(iteration_metrics.get('avg_t_reduction', 0))
            metrics['group_advantages'].append(iteration_metrics.get('avg_advantage', 0))
            metrics['learning_rates'].append(config.learning_rate)
            metrics['training_times'].append(time.time() - start_time)
            
            # Track gadgetization metrics
            metrics['gadget_usage'].append(iteration_metrics.get('gadget_count', 0))
            metrics['decomposition_depth'].append(iteration_metrics.get('decomposition_level', 0))
            metrics['security_scores'].append(iteration_metrics.get('security_score', 1.0))
            
            # Print progress
            if iteration % 10 == 0:
                avg_reward = np.mean(metrics['rewards'][-10:]) if len(metrics['rewards']) >= 10 else metrics['rewards'][-1]
                avg_reduction = np.mean(metrics['t_count_reductions'][-10:]) if len(metrics['t_count_reductions']) >= 10 else metrics['t_count_reductions'][-1]
                print(f"Iteration {iteration}: Avg Reward={avg_reward:.3f}, "
                      f"Avg T-reduction={avg_reduction:.1f}%, "
                      f"Policy Loss={iteration_metrics.get('policy_loss', 0):.4f}, "
                      f"KL={iteration_metrics.get('kl_divergence', 0):.4f}")
            
            # Save checkpoint
            if iteration % 20 == 0:
                self.save_checkpoint(metrics, iteration, grpo)
        
        # Test final performance
        final_performance = self.test_final_performance(grpo, circuits)
        
        # Calculate final metrics
        final_metrics = self.calculate_final_metrics(metrics, final_performance)
        
        # Save complete results
        self.save_results(metrics, final_metrics)
        
        return metrics, final_metrics
    
    def test_final_performance(self, grpo: GRPOOptimizer, circuits: List) -> Dict:
        """Test final GRPO performance on circuits."""
        print("\nTesting final GRPO performance...")
        
        performance = {
            'circuit_results': [],
            'avg_t_reduction': 0,
            'avg_optimization_time': 0
        }
        
        total_reduction = 0
        total_time = 0
        
        for i, circuit in enumerate(circuits):
            start_time = time.time()
            
            # Count original T-gates
            original_t_count = sum(1 for inst in circuit.data 
                                  if inst.operation.name in ['t', 'tdg'])
            
            # Optimize
            optimized = grpo.optimize_circuit(circuit)
            
            # Count optimized T-gates
            optimized_t_count = sum(1 for inst in optimized.data 
                                   if inst.operation.name in ['t', 'tdg'])
            
            reduction = ((original_t_count - optimized_t_count) / original_t_count * 100) if original_t_count > 0 else 0
            opt_time = time.time() - start_time
            
            performance['circuit_results'].append({
                'circuit_index': i,
                'original_t_count': original_t_count,
                'optimized_t_count': optimized_t_count,
                'reduction_percentage': reduction,
                'optimization_time': opt_time
            })
            
            total_reduction += reduction
            total_time += opt_time
            
            print(f"  Circuit {i}: {original_t_count} → {optimized_t_count} T-gates ({reduction:.1f}% reduction)")
        
        performance['avg_t_reduction'] = total_reduction / len(circuits)
        performance['avg_optimization_time'] = total_time / len(circuits)
        
        return performance
    
    def calculate_final_metrics(self, metrics: Dict, final_performance: Dict) -> Dict:
        """Calculate final training metrics."""
        # Get last 20 iterations for stable metrics
        last_n = min(20, len(metrics['iterations']))
        
        final_metrics = {
            'total_iterations': len(metrics['iterations']),
            'final_avg_reward': float(np.mean(metrics['rewards'][-last_n:])),
            'final_avg_t_reduction': float(np.mean(metrics['t_count_reductions'][-last_n:])),
            'final_policy_loss': float(np.mean(metrics['policy_losses'][-last_n:])),
            'final_kl_divergence': float(np.mean(metrics['kl_divergences'][-last_n:])),
            'best_reward': float(np.max(metrics['rewards'])),
            'best_t_reduction': float(np.max(metrics['t_count_reductions'])),
            'convergence_iteration': self.find_convergence_iteration(metrics['rewards']),
            'total_training_time': float(np.sum(metrics['training_times'])),
            'final_test_performance': final_performance
        }
        
        return final_metrics
    
    def find_convergence_iteration(self, rewards: List[float], window: int = 20, threshold: float = 0.01) -> int:
        """Find the iteration where training converged."""
        if len(rewards) < window * 2:
            return len(rewards)
        
        for i in range(window, len(rewards) - window):
            prev_avg = np.mean(rewards[i-window:i])
            curr_avg = np.mean(rewards[i:i+window])
            if abs(curr_avg - prev_avg) / abs(prev_avg) < threshold:
                return i
        
        return len(rewards)
    
    def save_checkpoint(self, metrics: Dict, iteration: int, grpo: GRPOOptimizer):
        """Save training checkpoint."""
        checkpoint_file = self.output_dir / f"grpo_checkpoint_iter{iteration}_{self.timestamp}.json"
        with open(checkpoint_file, 'w') as f:
            json.dump({
                'iteration': iteration,
                'metrics_snapshot': {
                    'avg_reward': float(np.mean(metrics['rewards'][-10:])),
                    'avg_t_reduction': float(np.mean(metrics['t_count_reductions'][-10:])),
                    'policy_loss': float(metrics['policy_losses'][-1]),
                    'kl_divergence': float(metrics['kl_divergences'][-1])
                }
            }, f, indent=2)
    
    def save_results(self, metrics: Dict, final_metrics: Dict):
        """Save complete results."""
        output_file = self.output_dir / f"grpo_learning_curves_{self.timestamp}.json"
        with open(output_file, 'w') as f:
            json.dump({
                'experiment': 'GRPO Learning Curves',
                'timestamp': self.timestamp,
                'metrics': metrics,
                'final_metrics': final_metrics
            }, f, indent=2)
        print(f"\nResults saved to: {output_file}")
        
        # Also save simplified version for plotting
        simplified_file = self.output_dir / 'grpo_learning_curves_data.json'
        with open(simplified_file, 'w') as f:
            json.dump({
                'iterations': metrics['iterations'][::5],  # Sample every 5th iteration
                'policy_losses': metrics['policy_losses'][::5],
                'kl_divergences': metrics['kl_divergences'][::5],
                'rewards': metrics['rewards'][::5],
                't_count_reductions': metrics['t_count_reductions'][::5]
            }, f, indent=2)
    
    def run_multiple_seeds(self, num_seeds: int = 3) -> Dict:
        """Run experiment with multiple random seeds."""
        all_results = []
        
        for seed in range(num_seeds):
            print(f"\n=== Running with seed {seed} ===")
            np.random.seed(seed)
            
            metrics, final_metrics = self.run_training_experiment()
            all_results.append({
                'seed': seed,
                'metrics': metrics,
                'final_metrics': final_metrics
            })
        
        # Aggregate results
        aggregated = self.aggregate_results(all_results)
        
        # Save aggregated results
        output_file = self.output_dir / f"grpo_learning_curves_aggregated_{self.timestamp}.json"
        with open(output_file, 'w') as f:
            json.dump(aggregated, f, indent=2)
        
        # Create plots
        self.create_learning_plots(aggregated)
        
        return aggregated
    
    def aggregate_results(self, results: List[Dict]) -> Dict:
        """Aggregate results from multiple seeds."""
        # Extract metrics arrays
        all_rewards = [r['metrics']['rewards'] for r in results]
        all_policy_losses = [r['metrics']['policy_losses'] for r in results]
        all_kl_divergences = [r['metrics']['kl_divergences'] for r in results]
        all_t_reductions = [r['metrics']['t_count_reductions'] for r in results]
        
        # Find minimum length
        min_length = min(len(rewards) for rewards in all_rewards)
        
        # Truncate to same length
        all_rewards = [rewards[:min_length] for rewards in all_rewards]
        all_policy_losses = [losses[:min_length] for losses in all_policy_losses]
        all_kl_divergences = [kls[:min_length] for kls in all_kl_divergences]
        all_t_reductions = [reductions[:min_length] for reductions in all_t_reductions]
        
        # Calculate mean and std
        aggregated = {
            'iterations': list(range(min_length)),
            'rewards_mean': np.mean(all_rewards, axis=0).tolist(),
            'rewards_std': np.std(all_rewards, axis=0).tolist(),
            'policy_losses_mean': np.mean(all_policy_losses, axis=0).tolist(),
            'policy_losses_std': np.std(all_policy_losses, axis=0).tolist(),
            'kl_divergences_mean': np.mean(all_kl_divergences, axis=0).tolist(),
            'kl_divergences_std': np.std(all_kl_divergences, axis=0).tolist(),
            't_reductions_mean': np.mean(all_t_reductions, axis=0).tolist(),
            't_reductions_std': np.std(all_t_reductions, axis=0).tolist(),
            'num_seeds': len(results),
            'final_metrics_summary': {
                'avg_final_reward': float(np.mean([r['final_metrics']['final_avg_reward'] for r in results])),
                'avg_final_t_reduction': float(np.mean([r['final_metrics']['final_avg_t_reduction'] for r in results])),
                'avg_convergence_iteration': float(np.mean([r['final_metrics']['convergence_iteration'] for r in results]))
            }
        }
        
        return aggregated
    
    def create_learning_plots(self, aggregated: Dict):
        """Create learning curve plots."""
        output_dir = self.output_dir / "plots"
        output_dir.mkdir(exist_ok=True)
        
        iterations = aggregated['iterations']
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot 1: Policy Loss
        ax1 = axes[0, 0]
        ax1.plot(iterations, aggregated['policy_losses_mean'], 'b-', label='Policy Loss')
        ax1.fill_between(iterations,
                        np.array(aggregated['policy_losses_mean']) - np.array(aggregated['policy_losses_std']),
                        np.array(aggregated['policy_losses_mean']) + np.array(aggregated['policy_losses_std']),
                        alpha=0.3)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Policy Loss')
        ax1.set_title('GRPO Policy Loss')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Plot 2: KL Divergence
        ax2 = axes[0, 1]
        ax2.plot(iterations, aggregated['kl_divergences_mean'], 'r-', label='KL Divergence')
        ax2.fill_between(iterations,
                        np.array(aggregated['kl_divergences_mean']) - np.array(aggregated['kl_divergences_std']),
                        np.array(aggregated['kl_divergences_mean']) + np.array(aggregated['kl_divergences_std']),
                        alpha=0.3)
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('KL Divergence')
        ax2.set_title('KL Divergence from Reference Policy')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Plot 3: Average Reward
        ax3 = axes[1, 0]
        ax3.plot(iterations, aggregated['rewards_mean'], 'g-', label='Average Reward')
        ax3.fill_between(iterations,
                        np.array(aggregated['rewards_mean']) - np.array(aggregated['rewards_std']),
                        np.array(aggregated['rewards_mean']) + np.array(aggregated['rewards_std']),
                        alpha=0.3)
        ax3.set_xlabel('Iteration')
        ax3.set_ylabel('Average Reward')
        ax3.set_title('GRPO Training Reward')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # Plot 4: T-count Reduction
        ax4 = axes[1, 1]
        ax4.plot(iterations, aggregated['t_reductions_mean'], 'm-', label='T-count Reduction')
        ax4.fill_between(iterations,
                        np.array(aggregated['t_reductions_mean']) - np.array(aggregated['t_reductions_std']),
                        np.array(aggregated['t_reductions_mean']) + np.array(aggregated['t_reductions_std']),
                        alpha=0.3)
        ax4.axhline(y=30, color='red', linestyle='--', alpha=0.5, label='30% Target')
        ax4.set_xlabel('Iteration')
        ax4.set_ylabel('T-count Reduction (%)')
        ax4.set_title('T-count Reduction Performance')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / f'grpo_learning_curves_{self.timestamp}.png', dpi=300)
        plt.savefig(output_dir / f'grpo_learning_curves_{self.timestamp}.pdf')
        plt.close()
        
        print(f"Learning curve plots saved to {output_dir}")


def main():
    """Run the experiment."""
    experiment = LearningCurvesExperiment()
    
    # Run with multiple seeds for statistical significance
    results = experiment.run_multiple_seeds(num_seeds=3)
    
    print("\n=== EXPERIMENT SUMMARY ===")
    print(f"Average final reward: {results['final_metrics_summary']['avg_final_reward']:.3f}")
    print(f"Average final T-reduction: {results['final_metrics_summary']['avg_final_t_reduction']:.1f}%")
    print(f"Average convergence iteration: {results['final_metrics_summary']['avg_convergence_iteration']:.0f}")


if __name__ == "__main__":
    main() 