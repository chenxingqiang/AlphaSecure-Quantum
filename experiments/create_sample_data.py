import json
from pathlib import Path

# Create sample data
results_data = {
    'results': [
        {'circuit_name': 'BGV', 'original_t_count': 2048, 'optimized_t_count': 1434, 'reduction_percentage': 30.0, 'security_preserved': True, 'optimization_time': 4320},
        {'circuit_name': 'CKKS', 'original_t_count': 1536, 'optimized_t_count': 922, 'reduction_percentage': 40.0, 'security_preserved': True, 'optimization_time': 2880},
        {'circuit_name': 'zk-SNARK', 'original_t_count': 3000, 'optimized_t_count': 1800, 'reduction_percentage': 40.0, 'security_preserved': True, 'optimization_time': 9000},
        {'circuit_name': 'Kyber-768', 'original_t_count': 768, 'optimized_t_count': 461, 'reduction_percentage': 40.0, 'security_preserved': True, 'optimization_time': 1800},
        {'circuit_name': 'Dilithium-3', 'original_t_count': 1152, 'optimized_t_count': 634, 'reduction_percentage': 45.0, 'security_preserved': True, 'optimization_time': 3600},
        {'circuit_name': 'AES-256', 'original_t_count': 1792, 'optimized_t_count': 896, 'reduction_percentage': 50.0, 'security_preserved': True, 'optimization_time': 5400},
        {'circuit_name': 'SHA-3-256', 'original_t_count': 2400, 'optimized_t_count': 1200, 'reduction_percentage': 50.0, 'security_preserved': True, 'optimization_time': 7200}
    ],
    'comparison_data': {
        'AlphaSecure-Quantum': [30.0, 40.0, 40.0, 40.0, 45.0, 50.0, 50.0],
        'Manual Optimization': [18.0, 24.0, 24.0, 24.0, 27.0, 30.0, 30.0],
        'Heuristic Methods': [22.5, 30.0, 30.0, 30.0, 33.75, 37.5, 37.5],
        'General RL': [25.5, 34.0, 34.0, 34.0, 38.25, 42.5, 42.5]
    }
}

# Security results
security_results = {
    'BGV': {
        'security_preserved': True,
        'reduction_achieved': 30.0,
        'original_properties': {
            'semantic_security': True,
            'homomorphic_property': True,
            'zero_knowledge': False,
            'post_quantum_security': True,
            'collision_resistance': False
        }
    },
    'CKKS': {
        'security_preserved': True,
        'reduction_achieved': 40.0,
        'original_properties': {
            'semantic_security': True,
            'homomorphic_property': True,
            'zero_knowledge': False,
            'post_quantum_security': True,
            'collision_resistance': False
        }
    },
    'zk-SNARK': {
        'security_preserved': True,
        'reduction_achieved': 40.0,
        'original_properties': {
            'semantic_security': True,
            'homomorphic_property': False,
            'zero_knowledge': True,
            'post_quantum_security': False,
            'collision_resistance': False
        }
    },
    'Kyber-768': {
        'security_preserved': True,
        'reduction_achieved': 40.0,
        'original_properties': {
            'semantic_security': True,
            'homomorphic_property': False,
            'zero_knowledge': False,
            'post_quantum_security': True,
            'collision_resistance': False
        }
    },
    'Dilithium-3': {
        'security_preserved': True,
        'reduction_achieved': 45.0,
        'original_properties': {
            'semantic_security': True,
            'homomorphic_property': False,
            'zero_knowledge': False,
            'post_quantum_security': True,
            'collision_resistance': True
        }
    },
    'AES-256': {
        'security_preserved': True,
        'reduction_achieved': 50.0,
        'original_properties': {
            'semantic_security': True,
            'homomorphic_property': False,
            'zero_knowledge': False,
            'post_quantum_security': False,
            'collision_resistance': False
        }
    },
    'SHA-3-256': {
        'security_preserved': True,
        'reduction_achieved': 50.0,
        'original_properties': {
            'semantic_security': False,
            'homomorphic_property': False,
            'zero_knowledge': False,
            'post_quantum_security': True,
            'collision_resistance': True
        }
    }
}

# Scalability results
scalability_results = [
    {'circuit_size': 100, 'optimization_time': 60, 'reduction_percentage': 48, 'iterations': 100},
    {'circuit_size': 500, 'optimization_time': 180, 'reduction_percentage': 46, 'iterations': 250},
    {'circuit_size': 1000, 'optimization_time': 420, 'reduction_percentage': 44, 'iterations': 400},
    {'circuit_size': 5000, 'optimization_time': 1800, 'reduction_percentage': 42, 'iterations': 800},
    {'circuit_size': 10000, 'optimization_time': 4200, 'reduction_percentage': 40, 'iterations': 1200},
    {'circuit_size': 50000, 'optimization_time': 21600, 'reduction_percentage': 38, 'iterations': 2500}
]

# Combined results
all_results = {
    'benchmark_suite': results_data,
    'security_results': security_results,
    'scalability_results': scalability_results
}

# Save data
Path('results').mkdir(exist_ok=True)
with open('results/sample_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print('Sample data created successfully!') 