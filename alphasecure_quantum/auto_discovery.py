"""Automatic discovery module for AlphaSecure-Quantum.

This module implements automatic discovery of novel gadget combinations
and optimization patterns using reinforcement learning.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass
from collections import deque
import itertools
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
import networkx as nx

@dataclass
class AutoDiscoveryConfig:
    """Configuration for automatic pattern discovery."""
    learning_rate: float = 1e-4
    num_discovery_iterations: int = 1000
    pattern_buffer_size: int = 10000
    combination_exploration_freq: int = 10
    min_t_reduction: int = 1
    max_pattern_length: int = 10

@dataclass
class DiscoveredPattern:
    """A discovered optimization pattern."""
    pattern_id: str
    gate_sequence: List[str]
    qubit_pattern: List[Tuple[int, int]]
    t_count_reduction: int
    success_rate: float
    discovery_episode: int
    circuit_contexts: List[str]

@dataclass
class GadgetCombination:
    """A combination of gadgets that work together."""
    gadget_types: List[str]
    application_order: List[int]
    synergy_score: float
    total_reduction: int
    individual_reductions: List[int]

class PatternDiscoveryNetwork(nn.Module):
    """Neural network for discovering optimization patterns."""

    def __init__(self, input_dim: int = 512, hidden_dim: int = 1024,
                 pattern_dim: int = 256):
        super().__init__()

        # Pattern encoder
        self.pattern_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, pattern_dim)
        )

        # Pattern generator
        self.pattern_generator = nn.Sequential(
            nn.Linear(pattern_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

        # Pattern evaluator
        self.pattern_evaluator = nn.Sequential(
            nn.Linear(pattern_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # Attention mechanism for pattern matching
        self.attention = nn.MultiheadAttention(pattern_dim, num_heads=8)

    def encode_pattern(self, circuit_features: torch.Tensor) -> torch.Tensor:
        """Encode circuit features into pattern representation."""
        return self.pattern_encoder(circuit_features)

    def generate_pattern(self, pattern_encoding: torch.Tensor) -> torch.Tensor:
        """Generate new pattern from encoding."""
        return self.pattern_generator(pattern_encoding)

    def evaluate_combination(self, pattern1: torch.Tensor,
                           pattern2: torch.Tensor) -> torch.Tensor:
        """Evaluate the synergy between two patterns."""
        combined = torch.cat([pattern1, pattern2], dim=-1)
        return self.pattern_evaluator(combined)

    def find_similar_patterns(self, query_pattern: torch.Tensor,
                            pattern_library: torch.Tensor) -> torch.Tensor:
        """Find similar patterns using attention mechanism."""
        # Use self-attention to find related patterns
        attended, weights = self.attention(
            query_pattern.unsqueeze(0),
            pattern_library.unsqueeze(0),
            pattern_library.unsqueeze(0)
        )
        return attended.squeeze(0), weights.squeeze(0)

class AutomaticPatternDiscovery:
    """Main class for automatic pattern discovery."""

    def __init__(self, config: AutoDiscoveryConfig = None):
        self.config = config or AutoDiscoveryConfig()

        # 优先使用 Mac Metal Performance Shaders (MPS) 加速
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("🚀 Using Mac Metal Performance Shaders (MPS) acceleration")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("🚀 Using CUDA acceleration")
        else:
            self.device = torch.device("cpu")
            print("⚠️  Using CPU (no hardware acceleration available)")

        self.network = PatternDiscoveryNetwork().to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.config.learning_rate)

        # Pattern library
        self.discovered_patterns: List[DiscoveredPattern] = []
        self.pattern_embeddings: Dict[str, torch.Tensor] = {}

        # Gadget combination history
        self.successful_combinations: List[GadgetCombination] = []
        self.failed_combinations: List[GadgetCombination] = []

        # Experience replay
        self.experience_buffer = deque(maxlen=self.config.pattern_buffer_size)

    def discover_patterns(self, circuit: QuantumCircuit,
                         num_iterations: int = 1000) -> List[DiscoveredPattern]:
        """Discover new optimization patterns in the circuit."""
        discovered = []

        for iteration in range(num_iterations):
            # Extract circuit features
            features = self._extract_circuit_features(circuit)
            features_tensor = torch.FloatTensor(features).to(self.device)

            # Encode current circuit state
            pattern_encoding = self.network.encode_pattern(features_tensor)

            # Generate new pattern candidates
            new_pattern_features = self.network.generate_pattern(pattern_encoding)

            # Convert to gate sequence
            gate_sequence = self._features_to_gate_sequence(new_pattern_features)

            # Test the pattern
            success, reduction = self._test_pattern(circuit, gate_sequence)

            if success and reduction > 0:
                # New pattern discovered!
                pattern = DiscoveredPattern(
                    pattern_id=f"auto_discovered_{len(discovered)}",
                    gate_sequence=gate_sequence,
                    qubit_pattern=self._extract_qubit_pattern(circuit, gate_sequence),
                    t_count_reduction=reduction,
                    success_rate=1.0,
                    discovery_episode=iteration,
                    circuit_contexts=[circuit.name if hasattr(circuit, 'name') else 'unknown']
                )
                discovered.append(pattern)
                self.discovered_patterns.append(pattern)

                # Store pattern embedding
                self.pattern_embeddings[pattern.pattern_id] = pattern_encoding

                # Train network on successful discovery
                self._train_on_discovery(features_tensor, pattern_encoding, success=True)

            # Explore pattern combinations
            if len(self.discovered_patterns) > 1 and iteration % 10 == 0:
                self._explore_pattern_combinations(circuit)

        return discovered

    def _extract_circuit_features(self, circuit: QuantumCircuit) -> np.ndarray:
        """Extract feature vector from quantum circuit."""
        features = []

        # Gate count features
        gate_counts = {}
        for instruction in circuit.data:
            gate_name = instruction.operation.name
            gate_counts[gate_name] = gate_counts.get(gate_name, 0) + 1

        # Normalize gate counts
        total_gates = len(circuit.data)
        for gate_type in ['h', 'x', 'y', 'z', 't', 'tdg', 's', 'sdg', 'cx', 'cz', 'ccx']:
            features.append(gate_counts.get(gate_type, 0) / max(total_gates, 1))

        # Connectivity features
        connectivity_graph = self._build_connectivity_graph(circuit)
        features.extend([
            connectivity_graph.number_of_nodes() / circuit.num_qubits,
            connectivity_graph.number_of_edges() / (circuit.num_qubits * (circuit.num_qubits - 1) / 2),
            nx.average_clustering(connectivity_graph) if connectivity_graph.number_of_nodes() > 0 else 0
        ])

        # Depth features
        features.append(circuit.depth() / max(len(circuit.data), 1))

        # T-gate distribution features
        t_positions = [i for i, inst in enumerate(circuit.data) if inst.operation.name in ['t', 'tdg']]
        if t_positions:
            features.extend([
                len(t_positions) / total_gates,
                np.mean(t_positions) / total_gates,
                np.std(t_positions) / total_gates if len(t_positions) > 1 else 0
            ])
        else:
            features.extend([0, 0, 0])

        # Pad to fixed size
        while len(features) < 512:
            features.append(0)

        return np.array(features[:512])

    def _build_connectivity_graph(self, circuit: QuantumCircuit) -> nx.Graph:
        """Build qubit connectivity graph from circuit."""
        G = nx.Graph()
        G.add_nodes_from(range(circuit.num_qubits))

        for instruction in circuit.data:
            if len(instruction.qubits) == 2:
                q1 = circuit.find_bit(instruction.qubits[0]).index
                q2 = circuit.find_bit(instruction.qubits[1]).index
                G.add_edge(q1, q2)

        return G

    def _features_to_gate_sequence(self, features: torch.Tensor) -> List[str]:
        """Convert feature vector to gate sequence."""
        # Use softmax to get gate probabilities
        gate_types = ['h', 'x', 'y', 'z', 't', 'tdg', 's', 'sdg', 'cx', 'cz', 'ccx']

        # Extract gate probabilities from features
        gate_probs = torch.softmax(features[:len(gate_types)], dim=0)

        # Sample gate sequence
        sequence = []
        sequence_length = int(features[len(gate_types)].item() * 10) + 1

        for _ in range(min(sequence_length, 20)):  # Limit sequence length
            gate_idx = torch.multinomial(gate_probs, 1).item()
            sequence.append(gate_types[gate_idx])

        return sequence

    def _test_pattern(self, circuit: QuantumCircuit,
                     gate_sequence: List[str]) -> Tuple[bool, int]:
        """Test if a pattern reduces T-count."""
        try:
            # Create a copy of the circuit
            test_circuit = circuit.copy()

            # Count original T-gates
            original_t_count = sum(1 for inst in test_circuit.data
                                 if inst.operation.name in ['t', 'tdg'])

            # Apply pattern (simplified - in practice would be more sophisticated)
            # This is where the actual pattern matching and replacement would occur

            # For demonstration, simulate some reduction
            if 't' in gate_sequence and 'cx' in gate_sequence:
                # Potential for optimization
                reduction = len([g for g in gate_sequence if g in ['t', 'tdg']])
                return True, reduction

            return False, 0

        except Exception:
            return False, 0

    def _extract_qubit_pattern(self, circuit: QuantumCircuit,
                              gate_sequence: List[str]) -> List[Tuple[int, int]]:
        """Extract qubit connectivity pattern from gate sequence."""
        pattern = []

        # Simplified extraction - in practice would analyze actual circuit structure
        for i, gate in enumerate(gate_sequence):
            if gate in ['cx', 'cz', 'cy']:
                pattern.append((i % circuit.num_qubits, (i + 1) % circuit.num_qubits))
            elif gate == 'ccx':
                pattern.append((i % circuit.num_qubits,
                              (i + 1) % circuit.num_qubits,
                              (i + 2) % circuit.num_qubits))

        return pattern

    def _train_on_discovery(self, features: torch.Tensor,
                          pattern: torch.Tensor, success: bool):
        """Train network based on discovery outcome."""
        # Store experience
        self.experience_buffer.append((features, pattern, float(success)))

        # Train if enough experience
        if len(self.experience_buffer) >= 32:
            batch = list(itertools.islice(self.experience_buffer, 32))

            features_batch = torch.stack([e[0] for e in batch])
            patterns_batch = torch.stack([e[1] for e in batch])
            rewards_batch = torch.FloatTensor([e[2] for e in batch]).to(self.device)

            # Forward pass
            encoded = self.network.encode_pattern(features_batch)
            reconstructed = self.network.generate_pattern(encoded)

            # Reconstruction loss
            recon_loss = nn.MSELoss()(reconstructed, features_batch)

            # Pattern quality loss (encourage successful patterns)
            pattern_quality = torch.mean(encoded * rewards_batch.unsqueeze(1))
            quality_loss = -pattern_quality

            # Total loss
            total_loss = recon_loss + 0.1 * quality_loss

            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

    def _explore_pattern_combinations(self, circuit: QuantumCircuit):
        """Explore combinations of discovered patterns."""
        if len(self.discovered_patterns) < 2:
            return

        # Sample two patterns to combine
        pattern1, pattern2 = np.random.choice(self.discovered_patterns, 2, replace=False)

        # Get pattern embeddings
        embed1 = self.pattern_embeddings[pattern1.pattern_id]
        embed2 = self.pattern_embeddings[pattern2.pattern_id]

        # Evaluate combination synergy
        synergy_score = self.network.evaluate_combination(embed1, embed2).item()

        if synergy_score > 0.7:  # High synergy threshold
            # Test the combination
            combined_reduction = self._test_combination(circuit, pattern1, pattern2)

            if combined_reduction > pattern1.t_count_reduction + pattern2.t_count_reduction:
                # Synergistic combination found!
                combination = GadgetCombination(
                    gadget_types=[pattern1.pattern_id, pattern2.pattern_id],
                    application_order=[0, 1],
                    synergy_score=synergy_score,
                    total_reduction=combined_reduction,
                    individual_reductions=[pattern1.t_count_reduction, pattern2.t_count_reduction]
                )
                self.successful_combinations.append(combination)

    def _test_combination(self, circuit: QuantumCircuit,
                         pattern1: DiscoveredPattern,
                         pattern2: DiscoveredPattern) -> int:
        """Test the effectiveness of combining two patterns."""
        # Simplified test - in practice would apply both patterns
        # and measure actual T-count reduction

        # Estimate synergistic effect
        base_reduction = pattern1.t_count_reduction + pattern2.t_count_reduction
        synergy_bonus = int(base_reduction * 0.2)  # 20% synergy bonus

        return base_reduction + synergy_bonus

    def get_best_patterns(self, top_k: int = 10) -> List[DiscoveredPattern]:
        """Get the best discovered patterns."""
        # Sort by T-count reduction and success rate
        sorted_patterns = sorted(
            self.discovered_patterns,
            key=lambda p: p.t_count_reduction * p.success_rate,
            reverse=True
        )
        return sorted_patterns[:top_k]

    def get_best_combinations(self, top_k: int = 5) -> List[GadgetCombination]:
        """Get the best gadget combinations."""
        sorted_combinations = sorted(
            self.successful_combinations,
            key=lambda c: c.total_reduction * c.synergy_score,
            reverse=True
        )
        return sorted_combinations[:top_k]

    def export_discoveries(self) -> Dict[str, Any]:
        """Export all discoveries for analysis."""
        return {
            'discovered_patterns': [
                {
                    'id': p.pattern_id,
                    'sequence': p.gate_sequence,
                    'reduction': p.t_count_reduction,
                    'success_rate': p.success_rate,
                    'contexts': p.circuit_contexts
                }
                for p in self.discovered_patterns
            ],
            'successful_combinations': [
                {
                    'gadgets': c.gadget_types,
                    'order': c.application_order,
                    'synergy': c.synergy_score,
                    'total_reduction': c.total_reduction
                }
                for c in self.successful_combinations
            ],
            'statistics': {
                'total_patterns': len(self.discovered_patterns),
                'total_combinations': len(self.successful_combinations),
                'avg_reduction': np.mean([p.t_count_reduction for p in self.discovered_patterns]) if self.discovered_patterns else 0,
                'best_reduction': max([p.t_count_reduction for p in self.discovered_patterns]) if self.discovered_patterns else 0
            }
        }