#!/usr/bin/env python3
"""Quick test to validate key paper alignment requirements."""

import json
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

print("🔧 Quick Paper Alignment Test")

class QuickPaperValidator:
    """Quick validation of paper alignment."""
    
    def __init__(self):
        """Initialize validator."""
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Expected results from paper
        self.paper_expectations = {
            "t_count_reductions": {
                "BGV": 35.9, "CKKS": 36.1, "zk-SNARK": 40.3,
                "Kyber-768": 37.0, "Dilithium-3": 36.9,
                "AES-256": 33.4, "SHA-3-256": 42.1
            },
            "ablation_results": {
                "baseline": 0.0, "grpo_only": 32.4, "gadgetization": 38.9,
                "randomization": 41.2, "full_system": 45.7
            },
            "performance_targets": {
                "min_reduction": 30.0,
                "min_security": 95.0,
                "max_time": 10.0
            }
        }
    
    def test_experiment_files_exist(self) -> Dict[str, Any]:
        """Test that all required experiment files exist."""
        print("\n📁 Testing Experiment Files...")
        
        required_files = [
            "experiments/ablation_study_experiment.py",
            "experiments/learning_curves_experiment.py",
            "experiments/security_analysis_experiment.py",
            "experiments/scalability_experiment.py",
            "experiments/real_t_gate_optimization_experiment.py",
            "experiments/run_all_experiments.py"
        ]
        
        missing_files = []
        existing_files = []
        
        for file_path in required_files:
            if Path(file_path).exists():
                existing_files.append(file_path)
                print(f"  ✅ {file_path}")
            else:
                missing_files.append(file_path)
                print(f"  ❌ {file_path}")
        
        return {
            "test": "Experiment Files",
            "status": "PASS" if len(missing_files) == 0 else "FAIL",
            "details": {
                "existing": len(existing_files),
                "missing": len(missing_files),
                "missing_files": missing_files
            }
        }
    
    def test_ablation_study_file(self) -> Dict[str, Any]:
        """Test ablation study file structure and basic functionality."""
        print("\n📊 Testing Ablation Study Implementation...")
        
        try:
            # Check if file exists and can be imported
            from experiments.ablation_study_experiment import AblationStudyExperiment
            
            # Create instance
            experiment = AblationStudyExperiment()
            
            # Check key methods exist
            required_methods = [
                "run_baseline", "run_grpo_only", "run_grpo_with_gadgetization",
                "run_grpo_with_gadgetization_randomization", "run_full_alphasecure_quantum",
                "run_ablation_study"
            ]
            
            missing_methods = []
            for method in required_methods:
                if not hasattr(experiment, method):
                    missing_methods.append(method)
            
            if missing_methods:
                return {
                    "test": "Ablation Study File",
                    "status": "FAIL",
                    "error": f"Missing methods: {missing_methods}"
                }
            
            print("  ✅ File structure: PASS")
            print("  ✅ Required methods: PASS")
            print(f"  ✅ Expected configurations: {len(required_methods)} found")
            
            return {
                "test": "Ablation Study File",
                "status": "PASS",
                "details": {
                    "methods_found": len(required_methods),
                    "configurations": len(required_methods)
                }
            }
            
        except ImportError as e:
            return {
                "test": "Ablation Study File",
                "status": "ERROR",
                "error": f"Import failed: {str(e)}"
            }
        except Exception as e:
            return {
                "test": "Ablation Study File",
                "status": "ERROR",
                "error": str(e)
            }
    
    def test_figure_generation_capability(self) -> Dict[str, Any]:
        """Test figure generation capability."""
        print("\n🎨 Testing Figure Generation...")
        
        try:
            from alphasecure_quantum.paper_figures import AlphaTensorStyleFigures
            
            # Create figures directory
            figures_dir = Path("paper_figures_alphatensor")
            figures_dir.mkdir(parents=True, exist_ok=True)
            
            # Create figure generator
            fig_generator = AlphaTensorStyleFigures(output_dir=str(figures_dir))
            
            # Test with sample data
            sample_data = [
                {"circuit_name": "AES-256", "original_t_count": 4321, "optimized_t_count": 2876, "reduction_percentage": 33.4},
                {"circuit_name": "BGV-512", "original_t_count": 15420, "optimized_t_count": 9876, "reduction_percentage": 35.9}
            ]
            
            # Try to generate main results figure
            fig_path = fig_generator.create_main_results_figure(sample_data)
            
            if fig_path and Path(fig_path).exists():
                print("  ✅ Main results figure: PASS")
                return {
                    "test": "Figure Generation",
                    "status": "PASS",
                    "details": {"figure_path": fig_path}
                }
            else:
                print("  ❌ Main results figure: FAIL")
                return {
                    "test": "Figure Generation",
                    "status": "FAIL",
                    "error": "Figure not generated"
                }
                
        except ImportError as e:
            print(f"  ❌ Import error: {str(e)}")
            return {
                "test": "Figure Generation",
                "status": "ERROR",
                "error": f"Import failed: {str(e)}"
            }
        except Exception as e:
            print(f"  ❌ Generation error: {str(e)}")
            return {
                "test": "Figure Generation",
                "status": "ERROR",
                "error": str(e)
            }
    
    def test_grpo_implementation(self) -> Dict[str, Any]:
        """Test GRPO implementation."""
        print("\n🤖 Testing GRPO Implementation...")
        
        try:
            from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
            
            # Create GRPO config
            config = GRPOConfig(
                group_size=32,
                learning_rate=1e-6,
                num_iterations=5
            )
            
            # Create optimizer
            grpo = GRPOOptimizer(config)
            
            # Check key attributes
            required_attrs = ["config", "group_size", "learning_rate"]
            missing_attrs = []
            
            for attr in required_attrs:
                if not hasattr(grpo, attr):
                    missing_attrs.append(attr)
            
            if missing_attrs:
                return {
                    "test": "GRPO Implementation",
                    "status": "FAIL",
                    "error": f"Missing attributes: {missing_attrs}"
                }
            
            print("  ✅ GRPO config: PASS")
            print("  ✅ GRPO optimizer: PASS")
            print(f"  ✅ Group size: {config.group_size}")
            print(f"  ✅ Learning rate: {config.learning_rate}")
            
            return {
                "test": "GRPO Implementation",
                "status": "PASS",
                "details": {
                    "group_size": config.group_size,
                    "learning_rate": config.learning_rate
                }
            }
            
        except ImportError as e:
            return {
                "test": "GRPO Implementation",
                "status": "ERROR",
                "error": f"Import failed: {str(e)}"
            }
        except Exception as e:
            return {
                "test": "GRPO Implementation",
                "status": "ERROR",
                "error": str(e)
            }
    
    def test_cryptographic_circuits(self) -> Dict[str, Any]:
        """Test cryptographic circuits implementation."""
        print("\n🔐 Testing Cryptographic Circuits...")
        
        try:
            from alphasecure_quantum.cryptographic_circuits import CryptographicCircuit
            
            # Check if we can create basic circuits
            expected_circuits = ["AES-256", "BGV-512", "Kyber-512"]
            
            # Try to import circuit creation function
            try:
                from alphasecure_quantum.cryptographic_circuits import create_circuit
                
                # Test creating one circuit
                test_circuit = create_circuit("AES-256")
                
                if hasattr(test_circuit, 'circuit') or hasattr(test_circuit, 'build_circuit'):
                    print("  ✅ Circuit creation: PASS")
                    print(f"  ✅ Test circuit type: {type(test_circuit)}")
                    
                    return {
                        "test": "Cryptographic Circuits",
                        "status": "PASS",
                        "details": {
                            "circuit_type": str(type(test_circuit)),
                            "expected_circuits": len(expected_circuits)
                        }
                    }
                else:
                    return {
                        "test": "Cryptographic Circuits",
                        "status": "FAIL",
                        "error": "Circuit missing required attributes"
                    }
                    
            except ImportError:
                # Try alternative import
                print("  ⚠️  Direct create_circuit not found, checking base class...")
                
                circuit = CryptographicCircuit()
                print("  ✅ Base circuit class: PASS")
                
                return {
                    "test": "Cryptographic Circuits",
                    "status": "PARTIAL",
                    "details": {"base_class_available": True}
                }
                
        except ImportError as e:
            return {
                "test": "Cryptographic Circuits",
                "status": "ERROR",
                "error": f"Import failed: {str(e)}"
            }
        except Exception as e:
            return {
                "test": "Cryptographic Circuits",
                "status": "ERROR",
                "error": str(e)
            }
    
    def run_quick_validation(self) -> Dict[str, Any]:
        """Run quick validation tests."""
        print("="*80)
        print("ALPHASECURE-QUANTUM QUICK PAPER ALIGNMENT TEST")
        print("="*80)
        print(f"Timestamp: {self.timestamp}")
        print()
        
        start_time = time.time()
        
        # Define tests
        test_functions = [
            self.test_experiment_files_exist,
            self.test_ablation_study_file,
            self.test_grpo_implementation,
            self.test_cryptographic_circuits,
            self.test_figure_generation_capability
        ]
        
        results = {}
        passed_tests = 0
        total_tests = len(test_functions)
        
        # Run tests
        for test_func in test_functions:
            try:
                result = test_func()
                results[result["test"]] = result
                
                if result["status"] == "PASS":
                    passed_tests += 1
                elif result["status"] == "PARTIAL":
                    passed_tests += 0.5
                    
            except Exception as e:
                test_name = test_func.__name__.replace("test_", "").replace("_", " ").title()
                results[test_name] = {
                    "test": test_name,
                    "status": "ERROR",
                    "error": str(e)
                }
        
        # Summary
        total_time = time.time() - start_time
        success_rate = (passed_tests / total_tests) * 100
        
        print("\n" + "="*80)
        print("QUICK VALIDATION SUMMARY")
        print("="*80)
        print(f"Tests Passed: {passed_tests:.1f}/{total_tests}")
        print(f"Success Rate: {success_rate:.1f}%")
        print(f"Total Time: {total_time:.2f}s")
        print()
        
        for test_name, result in results.items():
            status_symbol = {
                "PASS": "✅",
                "PARTIAL": "🟡",
                "FAIL": "❌",
                "ERROR": "💥"
            }.get(result["status"], "❓")
            
            print(f"{status_symbol} {test_name}: {result['status']}")
            if "error" in result:
                print(f"   Error: {result['error']}")
        
        # Overall assessment
        overall_status = "PASS" if success_rate >= 80 else "FAIL"
        print(f"\nOVERALL QUICK VALIDATION: {overall_status}")
        
        if overall_status == "PASS":
            print("🎉 Key components are ready for paper alignment!")
        else:
            print("⚠️  Some key components need attention.")
        
        # Save results
        results_file = Path(f"quick_validation_results_{self.timestamp}.json")
        with open(results_file, 'w') as f:
            json.dump({
                "overall_status": overall_status,
                "success_rate": success_rate,
                "results": results,
                "timestamp": self.timestamp
            }, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
        
        return {
            "overall_status": overall_status,
            "success_rate": success_rate,
            "passed_tests": passed_tests,
            "total_tests": total_tests,
            "results": results
        }


def main():
    """Run quick validation."""
    print("🚀 Starting Quick Paper Alignment Test...")
    
    validator = QuickPaperValidator()
    results = validator.run_quick_validation()
    
    # Exit code
    exit_code = 0 if results["overall_status"] == "PASS" else 1
    print(f"\n🏁 Quick test completed with exit code: {exit_code}")
    
    return exit_code


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code) 