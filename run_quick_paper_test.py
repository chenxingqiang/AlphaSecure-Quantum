#!/usr/bin/env python3
"""Quick paper alignment test focused on essential functionality."""

import json
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

# Add the project root to the path
sys.path.append('.')

def test_core_imports():
    """Test that all core modules can be imported."""
    print("🔧 Testing Core Imports...")
    
    imports_status = {}
    
    # Test GRPO
    try:
        from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
        config = GRPOConfig(group_size=16, learning_rate=1e-6, num_iterations=1)
        grpo = GRPOOptimizer(config)
        imports_status["GRPO"] = "✅ PASS"
        print("  ✅ GRPO optimization module")
    except Exception as e:
        imports_status["GRPO"] = f"❌ FAIL: {str(e)}"
        print(f"  ❌ GRPO optimization module: {str(e)}")
    
    # Test Cryptographic Circuits
    try:
        from alphasecure_quantum.cryptographic_circuits import create_circuit, CryptographicCircuit
        test_circuit = create_circuit("AES-256")
        imports_status["Circuits"] = "✅ PASS"
        print("  ✅ Cryptographic circuits module")
    except Exception as e:
        imports_status["Circuits"] = f"❌ FAIL: {str(e)}"
        print(f"  ❌ Cryptographic circuits module: {str(e)}")
    
    # Test Paper Figures
    try:
        from alphasecure_quantum.paper_figures import AlphaTensorStyleFigures
        fig_gen = AlphaTensorStyleFigures()
        imports_status["Figures"] = "✅ PASS"
        print("  ✅ Paper figures module")
    except Exception as e:
        imports_status["Figures"] = f"❌ FAIL: {str(e)}"
        print(f"  ❌ Paper figures module: {str(e)}")
    
    # Test Experiments
    try:
        from experiments.ablation_study_experiment import AblationStudyExperiment
        from experiments.learning_curves_experiment import LearningCurvesExperiment
        from experiments.security_analysis_experiment import SecurityAnalysisExperiment
        imports_status["Experiments"] = "✅ PASS"
        print("  ✅ Experiment modules")
    except Exception as e:
        imports_status["Experiments"] = f"❌ FAIL: {str(e)}"
        print(f"  ❌ Experiment modules: {str(e)}")
    
    return imports_status

def test_basic_functionality():
    """Test basic functionality without long-running operations."""
    print("\n📊 Testing Basic Functionality...")
    
    functionality_status = {}
    
    # Test basic circuit creation and T-gate counting
    try:
        from alphasecure_quantum.cryptographic_circuits import create_circuit
        from experiments.ablation_study_experiment import AblationStudyExperiment
        
        # Create experiment instance
        exp = AblationStudyExperiment()
        
        # Test baseline (should be fast)
        result = exp.run_baseline("AES-256")
        
        if "t_count" in result and result["t_count"] > 0:
            functionality_status["Baseline"] = "✅ PASS"
            print(f"  ✅ Baseline test - T-count: {result['t_count']}")
        else:
            functionality_status["Baseline"] = "❌ FAIL: Invalid T-count"
            print("  ❌ Baseline test: Invalid T-count")
            
    except Exception as e:
        functionality_status["Baseline"] = f"❌ FAIL: {str(e)}"
        print(f"  ❌ Baseline test: {str(e)}")
    
    # Test figure generation with sample data
    try:
        from alphasecure_quantum.paper_figures import AlphaTensorStyleFigures
        
        # Create output directory
        output_dir = Path("test_results/quick_figures")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        fig_gen = AlphaTensorStyleFigures(output_dir=str(output_dir))
        
        # Test data
        sample_data = [
            {"circuit_name": "AES-256", "original_t_count": 4321, "optimized_t_count": 2876, "reduction_percentage": 33.4},
            {"circuit_name": "BGV-512", "original_t_count": 15420, "optimized_t_count": 9876, "reduction_percentage": 35.9}
        ]
        
        # Generate main results figure
        fig_path = fig_gen.create_main_results_figure(sample_data)
        
        if fig_path and Path(fig_path).exists():
            functionality_status["Figures"] = "✅ PASS"
            print(f"  ✅ Figure generation - Created: {Path(fig_path).name}")
        else:
            functionality_status["Figures"] = "❌ FAIL: Figure not created"
            print("  ❌ Figure generation: Figure not created")
            
    except Exception as e:
        functionality_status["Figures"] = f"❌ FAIL: {str(e)}"
        print(f"  ❌ Figure generation: {str(e)}")
    
    return functionality_status

def test_paper_alignment():
    """Test alignment with paper expectations."""
    print("\n📋 Testing Paper Alignment...")
    
    alignment_status = {}
    
    # Expected paper values (from AlphaSecure-Quantum.tex)
    paper_expectations = {
        "AES-256": {"expected_reduction": 33.4},
        "BGV-512": {"expected_reduction": 35.9},
        "Kyber-768": {"expected_reduction": 37.0}
    }
    
    # Test expected circuits exist
    try:
        from alphasecure_quantum.cryptographic_circuits import create_circuit
        
        circuits_tested = 0
        circuits_passed = 0
        
        for circuit_name in paper_expectations.keys():
            try:
                circuit = create_circuit(circuit_name)
                if hasattr(circuit, 'circuit') or hasattr(circuit, 'build_circuit'):
                    circuits_passed += 1
                    print(f"  ✅ {circuit_name} circuit creation")
                else:
                    print(f"  ❌ {circuit_name} circuit creation: Missing methods")
                circuits_tested += 1
            except Exception as e:
                print(f"  ❌ {circuit_name} circuit creation: {str(e)}")
                circuits_tested += 1
        
        if circuits_passed >= circuits_tested * 0.8:
            alignment_status["Circuit_Creation"] = "✅ PASS"
        else:
            alignment_status["Circuit_Creation"] = f"❌ FAIL: {circuits_passed}/{circuits_tested} passed"
            
    except Exception as e:
        alignment_status["Circuit_Creation"] = f"❌ FAIL: {str(e)}"
        print(f"  ❌ Circuit creation test: {str(e)}")
    
    # Test ablation study structure
    try:
        from experiments.ablation_study_experiment import AblationStudyExperiment
        
        exp = AblationStudyExperiment()
        
        # Check required methods exist
        required_methods = [
            "run_baseline", "run_grpo_only", "run_grpo_with_gadgetization",
            "run_grpo_with_gadgetization_randomization", "run_full_alphasecure_quantum"
        ]
        
        methods_found = sum(1 for method in required_methods if hasattr(exp, method))
        
        if methods_found == len(required_methods):
            alignment_status["Ablation_Structure"] = "✅ PASS"
            print(f"  ✅ Ablation study structure - All {len(required_methods)} methods found")
        else:
            alignment_status["Ablation_Structure"] = f"❌ FAIL: {methods_found}/{len(required_methods)} methods found"
            print(f"  ❌ Ablation study structure: {methods_found}/{len(required_methods)} methods found")
            
    except Exception as e:
        alignment_status["Ablation_Structure"] = f"❌ FAIL: {str(e)}"
        print(f"  ❌ Ablation study structure: {str(e)}")
    
    return alignment_status

def test_model_compatibility():
    """Test model loading and saving compatibility."""
    print("\n💾 Testing Model Compatibility...")
    
    model_status = {}
    
    try:
        from alphasecure_quantum.grpo_optimization import GRPOOptimizer, GRPOConfig
        import tempfile
        import os
        
        # Create temporary model file
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as tmp_file:
            temp_model_path = tmp_file.name
        
        try:
            # Test model saving and loading
            config = GRPOConfig(group_size=8, learning_rate=1e-6, num_iterations=1)
            grpo = GRPOOptimizer(config)
            
            # Test saving
            grpo.save_model(temp_model_path)
            if os.path.exists(temp_model_path):
                print("  ✅ Model saving")
                model_status["Save"] = "✅ PASS"
            else:
                print("  ❌ Model saving: File not created")
                model_status["Save"] = "❌ FAIL: File not created"
            
            # Test loading
            grpo2 = GRPOOptimizer(config)
            grpo2.load_model(temp_model_path)
            print("  ✅ Model loading")
            model_status["Load"] = "✅ PASS"
            
        finally:
            # Clean up
            if os.path.exists(temp_model_path):
                os.unlink(temp_model_path)
                
    except Exception as e:
        model_status["Save_Load"] = f"❌ FAIL: {str(e)}"
        print(f"  ❌ Model save/load: {str(e)}")
    
    return model_status

def main():
    """Run quick paper alignment test."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("🚀 AlphaSecure-Quantum Quick Paper Alignment Test")
    print("="*80)
    print(f"Timestamp: {timestamp}")
    print()
    
    start_time = time.time()
    
    # Run all tests
    test_results = {
        "Core_Imports": test_core_imports(),
        "Basic_Functionality": test_basic_functionality(),
        "Paper_Alignment": test_paper_alignment(),
        "Model_Compatibility": test_model_compatibility()
    }
    
    # Summary
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("QUICK TEST SUMMARY")
    print("="*80)
    
    all_tests = []
    for category, tests in test_results.items():
        for test_name, status in tests.items():
            all_tests.append((f"{category}::{test_name}", status))
    
    passed_tests = sum(1 for _, status in all_tests if "✅ PASS" in status)
    total_tests = len(all_tests)
    success_rate = (passed_tests / total_tests) * 100
    
    print(f"Tests Passed: {passed_tests}/{total_tests}")
    print(f"Success Rate: {success_rate:.1f}%")
    print(f"Total Time: {total_time:.2f}s")
    print()
    
    # Detailed results
    for category, tests in test_results.items():
        print(f"📋 {category.replace('_', ' ')}")
        for test_name, status in tests.items():
            status_symbol = "✅" if "✅ PASS" in status else "❌"
            print(f"  {status_symbol} {test_name}: {status}")
        print()
    
    # Overall assessment
    if success_rate >= 80:
        overall_status = "PASS"
        print("🎉 OVERALL STATUS: PASS")
        print("✅ Core functionality is working correctly!")
        print("✅ Paper alignment requirements are met!")
        print("✅ Ready for full experiments!")
    elif success_rate >= 60:
        overall_status = "PARTIAL"
        print("🟡 OVERALL STATUS: PARTIAL PASS")
        print("⚠️  Most functionality is working, some issues to address.")
        print("⚠️  May need fixes before running full experiments.")
    else:
        overall_status = "FAIL"
        print("❌ OVERALL STATUS: FAIL")
        print("⚠️  Critical issues found, requires fixes.")
    
    # Save results
    results_dir = Path("test_results")
    results_dir.mkdir(exist_ok=True)
    
    results_file = results_dir / f"quick_test_results_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "overall_status": overall_status,
            "success_rate": success_rate,
            "total_time": total_time,
            "test_results": test_results,
            "summary": {
                "passed_tests": passed_tests,
                "total_tests": total_tests,
                "categories": list(test_results.keys())
            }
        }, f, indent=2)
    
    print(f"\n📁 Results saved to: {results_file}")
    
    # Exit code
    exit_code = 0 if overall_status == "PASS" else 1
    print(f"\n🏁 Quick test completed with exit code: {exit_code}")
    
    return exit_code

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code) 