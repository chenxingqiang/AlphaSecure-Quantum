"""Tests for cryptographic circuit implementations."""

import pytest
import numpy as np
from alphasecure_quantum.cryptographic_circuits import (
    CryptographicCircuitFactory,
    BGVHomomorphicEncryption,
    CKKSHomomorphicEncryption,
    ZKSNARKCircuit,
    KyberPostQuantumCrypto,
    DilithiumDigitalSignature,
    AES256Cipher,
    SHA3Hash,
    analyze_circuit_properties
)


class TestCryptographicCircuits:
    """Test suite for cryptographic circuit implementations."""

    def test_bgv_circuit_creation(self):
        """Test BGV homomorphic encryption circuit creation."""
        circuit = BGVHomomorphicEncryption(poly_degree=1024, modulus_bits=128)
        circuit.build_circuit()

        assert circuit.circuit is not None
        assert circuit.circuit.num_qubits > 0
        assert circuit.get_t_count() > 0
        assert circuit.security_level == 128

    def test_ckks_circuit_creation(self):
        """Test CKKS homomorphic encryption circuit creation."""
        circuit = CKKSHomomorphicEncryption(slots=512, precision_bits=40)
        circuit.build_circuit()

        assert circuit.circuit is not None
        assert circuit.circuit.num_qubits > 0
        assert circuit.get_t_count() > 0

    def test_zksnark_circuit_creation(self):
        """Test zk-SNARK circuit creation."""
        circuit = ZKSNARKCircuit(constraint_count=100, variable_count=10)
        circuit.build_circuit()

        assert circuit.circuit is not None
        assert circuit.circuit.num_qubits >= circuit.variable_count

    def test_kyber_circuit_creation(self):
        """Test Kyber post-quantum crypto circuit creation."""
        circuit = KyberPostQuantumCrypto(security_parameter=768)
        circuit.build_circuit()

        assert circuit.circuit is not None
        assert circuit.circuit.num_qubits == 1536

    def test_dilithium_circuit_creation(self):
        """Test Dilithium digital signature circuit creation."""
        circuit = DilithiumDigitalSignature(security_level=3)
        circuit.build_circuit()

        assert circuit.circuit is not None
        assert circuit.circuit.num_qubits == 768  # For level 3

    def test_aes256_circuit_creation(self):
        """Test AES-256 cipher circuit creation."""
        circuit = AES256Cipher()
        circuit.build_circuit()

        assert circuit.circuit is not None
        assert circuit.security_level == 256

    def test_sha3_circuit_creation(self):
        """Test SHA-3 hash circuit creation."""
        circuit = SHA3Hash(output_bits=256)
        circuit.build_circuit()

        assert circuit.circuit is not None
        assert circuit.circuit.num_qubits == 3200  # Keccak state size

    def test_circuit_factory(self):
        """Test circuit factory creation methods."""
        # Test valid circuit types
        for circuit_type in ['bgv', 'ckks', 'zksnark', 'kyber', 'dilithium', 'aes256', 'sha3']:
            circuit = CryptographicCircuitFactory.create_circuit(circuit_type)
            assert circuit is not None

        # Test invalid circuit type
        with pytest.raises(ValueError):
            CryptographicCircuitFactory.create_circuit('invalid_type')

    def test_security_properties(self):
        """Test security property verification."""
        circuit = BGVHomomorphicEncryption()
        properties = circuit.verify_security_properties()

        assert isinstance(properties, dict)
        assert 'semantic_security' in properties
        assert 'homomorphic_property' in properties
        assert all(isinstance(v, bool) for v in properties.values())

    def test_analyze_circuit_properties(self):
        """Test circuit property analysis."""
        circuit = AES256Cipher()
        properties = analyze_circuit_properties(circuit)

        assert 'name' in properties
        assert 'security_level' in properties
        assert 'qubit_count' in properties
        assert 't_count' in properties
        assert 'gate_count' in properties
        assert 'depth' in properties
        assert 'security_properties' in properties

        assert properties['name'] == 'AES-256'
        assert properties['security_level'] == 256
        assert properties['t_count'] >= 0

    def test_benchmark_circuits(self):
        """Test benchmark circuit generation."""
        circuits = CryptographicCircuitFactory.get_benchmark_circuits()

        expected_circuits = [
            'BGV', 'CKKS', 'zk-SNARK', 'Kyber-768',
            'Dilithium-3', 'AES-256', 'SHA-3-256'
        ]

        assert len(circuits) == len(expected_circuits)
        for name in expected_circuits:
            assert name in circuits
            assert circuits[name] is not None

    def test_t_count_calculation(self):
        """Test T-gate counting functionality."""
        circuit = BGVHomomorphicEncryption(poly_degree=512, modulus_bits=64)

        # Before building, T-count should trigger build
        t_count = circuit.get_t_count()
        assert t_count >= 0
        assert circuit.circuit is not None

        # Count should be consistent
        assert circuit.get_t_count() == t_count

    @pytest.mark.parametrize("circuit_class,kwargs", [
        (BGVHomomorphicEncryption, {'poly_degree': 512, 'modulus_bits': 64}),
        (CKKSHomomorphicEncryption, {'slots': 256, 'precision_bits': 20}),
        (ZKSNARKCircuit, {'constraint_count': 50, 'variable_count': 5}),
        (KyberPostQuantumCrypto, {'security_parameter': 512}),
        (DilithiumDigitalSignature, {'security_level': 2}),
        (AES256Cipher, {}),
        (SHA3Hash, {'output_bits': 512}),
    ])
    def test_circuit_variations(self, circuit_class, kwargs):
        """Test different parameter variations for circuits."""
        circuit = circuit_class(**kwargs)
        circuit.build_circuit()

        assert circuit.circuit is not None
        assert circuit.get_t_count() >= 0
        assert circuit.verify_security_properties() is not None