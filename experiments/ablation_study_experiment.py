#!/usr/bin/env python3
"""Ablation study experiment for AlphaSecure-Quantum.

This script runs ablation studies to evaluate the contribution of each component
in the AlphaSecure-Quantum framework to the overall performance.
"""

import json
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt

# JAX is required for GRPO
import jax
import jax.numpy as jnp

# Import necessary modules from the AlphaSecure-Quantum framework
from alphasecure_quantum.optimization import GRPO
from alphasecure_quantum.circuits import QuantumCircuit
from alphasecure_quantum.security import SecurityAnalyzer
from alphasecure_quantum.gadgetization import Gadgetizer
from alphasecure_quantum.randomization import RandomizationTechnique
from alphasecure_quantum.isolation import KeyDataIsolator


class AblationStudyExperiment:
    """Run ablation studies for AlphaSecure-Quantum components."""

    def __init__(self, output_dir: str = "experiment_results/ablation_study"):
        """Initialize the ablation study experiment.
        
        Args:
            output_dir: Directory to save experiment results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Standard test circuit for consistency across configurations
        self.test_circuit = "AES-256"  # Use AES-256 as the standard test circuit
        
        # Security analyzer for verification
        self.security_analyzer = SecurityAnalyzer()
        
        # Components to ablate
        self.gadgetizer = Gadgetizer()
        self.randomization = RandomizationTechnique()
        self.key_data_isolator = KeyDataIsolator()
        
        # Results storage
        self.results = []

    def run_baseline(self) -> Dict:
        """Run baseline with no optimization.
        
        Returns:
            Dict containing baseline results
        """
        print(f"Running baseline (no optimization) on {self.test_circuit}...")
        
        # Load the circuit
        circuit = QuantumCircuit.load(self.test_circuit)
        
        # Measure original T-count
        original_t_count = circuit.t_count()
        
        # Measure security score
        security_score = self.security_analyzer.analyze(circuit)
        
        return {
            "configuration": "Baseline (no optimization)",
            "t_count": original_t_count,
            "optimized_t_count": original_t_count,
            "reduction_percentage": 0.0,
            "security_score": security_score,
            "security_percentage": 100.0,
            "training_time_hours": 0.0
        }

    def run_grpo_only(self) -> Dict:
        """Run with only GRPO optimization.
        
        Returns:
            Dict containing GRPO-only results
        """
        print(f"Running GRPO-only configuration on {self.test_circuit}...")
        
        # Load the circuit
        circuit = QuantumCircuit.load(self.test_circuit)
        original_t_count = circuit.t_count()
        
        # Initialize GRPO without additional components
        grpo = GRPO(use_gadgetization=False, 
                   use_randomization=False,
                   use_key_data_isolation=False)
        
        # Start timer
        start_time = time.time()
        
        # Run optimization
        optimized_circuit = grpo.optimize(circuit)
        
        # End timer
        end_time = time.time()
        training_time_hours = (end_time - start_time) / 3600.0
        
        # Measure optimized T-count
        optimized_t_count = optimized_circuit.t_count()
        reduction_percentage = ((original_t_count - optimized_t_count) / original_t_count) * 100.0
        
        # Measure security score
        security_score = self.security_analyzer.analyze(optimized_circuit)
        security_percentage = (security_score / self.security_analyzer.analyze(circuit)) * 100.0
        
        return {
            "configuration": "GRPO only",
            "t_count": original_t_count,
            "optimized_t_count": optimized_t_count,
            "reduction_percentage": reduction_percentage,
            "security_score": security_score,
            "security_percentage": security_percentage,
            "training_time_hours": training_time_hours
        }

    def run_grpo_with_gadgetization(self) -> Dict:
        """Run GRPO with gadgetization.
        
        Returns:
            Dict containing results for GRPO with gadgetization
        """
        print(f"Running GRPO + Gadgetization on {self.test_circuit}...")
        
        # Load the circuit
        circuit = QuantumCircuit.load(self.test_circuit)
        original_t_count = circuit.t_count()
        
        # Initialize GRPO with gadgetization
        grpo = GRPO(use_gadgetization=True, 
                   use_randomization=False,
                   use_key_data_isolation=False)
        
        # Start timer
        start_time = time.time()
        
        # Run optimization
        optimized_circuit = grpo.optimize(circuit)
        
        # End timer
        end_time = time.time()
        training_time_hours = (end_time - start_time) / 3600.0
        
        # Measure optimized T-count
        optimized_t_count = optimized_circuit.t_count()
        reduction_percentage = ((original_t_count - optimized_t_count) / original_t_count) * 100.0
        
        # Measure security score
        security_score = self.security_analyzer.analyze(optimized_circuit)
        security_percentage = (security_score / self.security_analyzer.analyze(circuit)) * 100.0
        
        return {
            "configuration": "+ Gadgetization",
            "t_count": original_t_count,
            "optimized_t_count": optimized_t_count,
            "reduction_percentage": reduction_percentage,
            "security_score": security_score,
            "security_percentage": security_percentage,
            "training_time_hours": training_time_hours
        }

    def run_grpo_with_gadgetization_randomization(self) -> Dict:
        """Run GRPO with gadgetization and randomization.
        
        Returns:
            Dict containing results for GRPO with gadgetization and randomization
        """
        print(f"Running GRPO + Gadgetization + Randomization on {self.test_circuit}...")
        
        # Load the circuit
        circuit = QuantumCircuit.load(self.test_circuit)
        original_t_count = circuit.t_count()
        
        # Initialize GRPO with gadgetization and randomization
        grpo = GRPO(use_gadgetization=True, 
                   use_randomization=True,
                   use_key_data_isolation=False)
        
        # Start timer
        start_time = time.time()
        
        # Run optimization
        optimized_circuit = grpo.optimize(circuit)
        
        # End timer
        end_time = time.time()
        training_time_hours = (end_time - start_time) / 3600.0
        
        # Measure optimized T-count
        optimized_t_count = optimized_circuit.t_count()
        reduction_percentage = ((original_t_count - optimized_t_count) / original_t_count) * 100.0
        
        # Measure security score
        security_score = self.security_analyzer.analyze(optimized_circuit)
        security_percentage = (security_score / self.security_analyzer.analyze(circuit)) * 100.0
        
        return {
            "configuration": "+ Randomization",
            "t_count": original_t_count,
            "optimized_t_count": optimized_t_count,
            "reduction_percentage": reduction_percentage,
            "security_score": security_score,
            "security_percentage": security_percentage,
            "training_time_hours": training_time_hours
        }

    def run_full_alphasecure_quantum(self) -> Dict:
        """Run full AlphaSecure-Quantum framework.
        
        Returns:
            Dict containing results for the full framework
        """
        print(f"Running Full AlphaSecure-Quantum on {self.test_circuit}...")
        
        # Load the circuit
        circuit = QuantumCircuit.load(self.test_circuit)
        original_t_count = circuit.t_count()
        
        # Initialize GRPO with all components
        grpo = GRPO(use_gadgetization=True, 
                   use_randomization=True,
                   use_key_data_isolation=True)
        
        # Start timer
        start_time = time.time()
        
        # Run optimization
        optimized_circuit = grpo.optimize(circuit)
        
        # End timer
        end_time = time.time()
        training_time_hours = (end_time - start_time) / 3600.0
        
        # Measure optimized T-count
        optimized_t_count = optimized_circuit.t_count()
        reduction_percentage = ((original_t_count - optimized_t_count) / original_t_count) * 100.0
        
        # Measure security score
        security_score = self.security_analyzer.analyze(optimized_circuit)
        security_percentage = (security_score / self.security_analyzer.analyze(circuit)) * 100.0
        
        return {
            "configuration": "+ Key/Data Isolation",
            "t_count": original_t_count,
            "optimized_t_count": optimized_t_count,
            "reduction_percentage": reduction_percentage,
            "security_score": security_score,
            "security_percentage": security_percentage,
            "training_time_hours": training_time_hours
        }

    def run_experiment(self) -> Tuple[List[Dict], Dict]:
        """Run the complete ablation study experiment.
        
        Returns:
            Tuple containing:
                - List of results for each configuration
                - Dict with summary statistics
        """
        print("Starting ablation study experiment...")
        
        # Run all configurations
        baseline_results = self.run_baseline()
        self.results.append(baseline_results)
        
        grpo_only_results = self.run_grpo_only()
        self.results.append(grpo_only_results)
        
        grpo_gadgetization_results = self.run_grpo_with_gadgetization()
        self.results.append(grpo_gadgetization_results)
        
        grpo_gadgetization_randomization_results = self.run_grpo_with_gadgetization_randomization()
        self.results.append(grpo_gadgetization_randomization_results)
        
        full_framework_results = self.run_full_alphasecure_quantum()
        self.results.append(full_framework_results)
        
        # Save results to JSON file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.output_dir / f"ablation_study_results_{timestamp}.json"
        with open(output_file, 'w') as f:
            json.dump({"ablation_study": self.results}, f, indent=2)
        
        print(f"Ablation study results saved to {output_file}")
        
        # Create summary statistics
        summary = {
            "configurations": [r["configuration"] for r in self.results],
            "reduction_percentages": [r["reduction_percentage"] for r in self.results],
            "security_percentages": [r["security_percentage"] for r in self.results],
            "training_times": [r["training_time_hours"] for r in self.results]
        }
        
        return self.results, summary


# Run as standalone script
if __name__ == "__main__":
    experiment = AblationStudyExperiment()
    results, summary = experiment.run_experiment()
    
    # Print summary
    print("\nAblation Study Summary:")
    print("-" * 80)
    print(f"{'Configuration':<25} {'T-count Reduction':<20} {'Security':<15} {'Time (h)':<10}")
    print("-" * 80)
    
    for i, config in enumerate(summary["configurations"]):
        reduction = summary["reduction_percentages"][i]
        security = summary["security_percentages"][i]
        time_h = summary["training_times"][i]
        print(f"{config:<25} {reduction:>6.1f}%{'':<13} {security:>5.1f}%{'':<9} {time_h:>6.1f}")
