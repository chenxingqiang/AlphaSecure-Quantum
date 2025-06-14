#!/usr/bin/env python3
"""Run real T-gate optimization experiments for AlphaSecure-Quantum.

This script coordinates running actual optimization experiments
without using simulated data.
"""

import sys
import time
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.append('.')

# Import experiment modules
from experiments.real_t_gate_optimization_experiment import RealTGateOptimizationExperiment
from alphasecure_quantum.paper_figures import AlphaTensorStyleFigures

# Check if JAX is available
try:
    import jax
    JAX_AVAILABLE = True
    print(f"JAX version {jax.__version__} is available for acceleration.")
    print(f"JAX devices: {jax.devices()}")
except ImportError:
    JAX_AVAILABLE = False
    print("JAX is not available. Will run without acceleration.")


def run_real_experiments(use_jax=True, circuits=None, output_dir="experiments_output"):
    """Run all real experiments and generate figures."""
    print("=" * 80)
    print("AlphaSecure-Quantum: Real T-Gate Optimization Experiments")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"JAX acceleration: {'Enabled' if use_jax and JAX_AVAILABLE else 'Disabled'}")
    print()
    
    # Create output directories
    results_dir = Path(output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    figures_dir = Path("paper_figures_alphatensor")
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Run real T-gate optimization experiment
    print("\n" + "="*60)
    print("EXPERIMENT: Real T-Gate Optimization")
    print("="*60)
    
    try:
        # Initialize experiment without use_jax parameter
        experiment = RealTGateOptimizationExperiment(output_dir=str(results_dir))
        results, comparative = experiment.run_experiment(circuit_names=circuits)
        print("✓ Real T-gate optimization experiment completed successfully")
        
        # Generate paper figures from real data
        print("\n" + "="*60)
        print("FIGURE GENERATION")
        print("="*60)
        
        # Load the real optimization data
        real_data_file = results_dir / f'experiment_results_{experiment.timestamp}.json'
        if real_data_file.exists():
            import json
            with open(real_data_file, 'r') as f:
                real_data = json.load(f)
            
            # Create figure generator
            fig_generator = AlphaTensorStyleFigures(output_dir=str(figures_dir))
            
            # Generate main results figure with real data
            print("  - Generating main results figure with real data...")
            main_fig = fig_generator.create_main_results_figure(real_data)
            print(f"    ✅ Generated: {main_fig}")
            
            # Generate optimization process figure
            print("  - Generating optimization process figure...")
            process_data = {
                'steps': [
                    'Cryptographic\nCircuit',
                    'T-Gate\nClustering',
                    'Gate\nMerging',
                    'Phase\nOptimization',
                    'Security\nVerification',
                    'Optimized\nCircuit'
                ],
                'connections': [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
                'feedback_loops': [(4, 3)]  # Security feedback
            }
            process_fig = fig_generator.create_optimization_process_figure(process_data)
            print(f"    ✅ Generated: {process_fig}")
            
            # Generate JAX acceleration comparison if JAX was used
            if use_jax and JAX_AVAILABLE and 'jax_comparison' in comparative:
                print("  - Generating JAX acceleration comparison figure...")
                jax_fig = fig_generator.create_performance_comparison_figure(
                    comparative['jax_comparison'],
                    title="JAX Acceleration Performance Comparison",
                    x_label="Circuit Type",
                    y_label="Execution Time (s)",
                    series_labels=["With JAX", "Without JAX"]
                )
                print(f"    ✅ Generated: {jax_fig}")
            
            print(f"\n✓ All figures generated in: {figures_dir}")
        else:
            print(f"✗ Real optimization data not found at: {real_data_file}")
            
    except Exception as e:
        print(f"✗ Real T-gate optimization experiment failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE")
    print("="*80)
    print(f"Results directory: {results_dir}")
    print(f"Figures directory: {figures_dir}")
    
    # Print summary of real results
    try:
        if real_data_file.exists():
            with open(real_data_file, 'r') as f:
                data = json.load(f)
            
            print("\n=== REAL OPTIMIZATION RESULTS SUMMARY ===")
            if 't_gate_optimization' in data:
                results_list = data['t_gate_optimization']
                total_original = sum(r['original_t_count'] for r in results_list)
                total_optimized = sum(r['optimized_t_count'] for r in results_list)
                avg_reduction = sum(r['reduction_percentage'] for r in results_list) / len(results_list)
                
                print(f"Total circuits optimized: {len(results_list)}")
                print(f"Total T-gates: {total_original} → {total_optimized}")
                print(f"Average reduction: {avg_reduction:.1f}%")
                print(f"All security preserved: {all(r['security_verified'] for r in results_list)}")
            
            if use_jax and JAX_AVAILABLE and 'jax_comparison' in comparative:
                jax_data = comparative['jax_comparison']
                avg_speedup = jax_data.get('average_speedup', 0)
                max_speedup = jax_data.get('max_speedup', 0)
                print(f"\n=== JAX ACCELERATION PERFORMANCE ===")
                print(f"Average speedup: {avg_speedup:.2f}x")
                print(f"Maximum speedup: {max_speedup:.2f}x")
    except Exception as e:
        print(f"Error printing summary: {e}")
    
    print("\n✓ All real experiments completed successfully!")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run real AlphaSecure-Quantum experiments')
    parser.add_argument('--circuits', nargs='+', help='Specific circuits to test')
    parser.add_argument('--output-dir', default='experiments/experiment_results', 
                       help='Output directory for results')
    parser.add_argument('--no-jax', action='store_true', 
                       help='Disable JAX acceleration')
    parser.add_argument('--run-jax-benchmark', action='store_true',
                       help='Run JAX acceleration benchmark comparison')
    
    args = parser.parse_args()
    
    # Run JAX benchmark if requested
    if args.run_jax_benchmark:
        print("Running JAX acceleration benchmark...")
        from experiments.jax_acceleration_comparison import main as run_jax_benchmark
        run_jax_benchmark()
        return
    
    # Run experiments
    run_real_experiments(
        use_jax=not args.no_jax,
        circuits=args.circuits,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main() 