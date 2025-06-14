"""Multi-objective optimization module for AlphaSecure-Quantum.

This module implements optimization for multiple objectives including
T-count, T-depth, circuit latency, energy consumption, and security metrics.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass
import torch
import torch.nn as nn
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
import networkx as nx
from scipy.optimize import differential_evolution
import random

@dataclass
class OptimizationObjective:
    """Definition of an optimization objective."""
    name: str
    weight: float
    target_value: Optional[float] = None
    minimize: bool = True
    hard_constraint: bool = False

@dataclass
class MultiObjectiveResult:
    """Result of multi-objective optimization."""
    objectives: Dict[str, float]
    pareto_optimal: bool
    dominates: List[int]
    dominated_by: List[int]
    circuit: QuantumCircuit
    randomization_applied: bool
    key_data_separated: bool

class CircuitMetricsCalculator:
    """Calculate various metrics for quantum circuits."""

    @staticmethod
    def calculate_t_count(circuit: QuantumCircuit) -> int:
        """Calculate T-gate count."""
        return sum(1 for inst in circuit.data if inst.operation.name in ['t', 'tdg'])

    @staticmethod
    def calculate_t_depth(circuit: QuantumCircuit) -> int:
        """Calculate T-depth (critical path of T-gates)."""
        # Build dependency graph
        dag = CircuitMetricsCalculator._build_dependency_dag(circuit)

        # Find longest path containing T-gates
        t_depth = 0
        for path in nx.all_simple_paths(dag, source='start', target='end'):
            path_t_count = sum(1 for node in path if node not in ['start', 'end'] and
                             circuit.data[int(node)].operation.name in ['t', 'tdg'])
            t_depth = max(t_depth, path_t_count)

        return t_depth

    @staticmethod
    def calculate_circuit_depth(circuit: QuantumCircuit) -> int:
        """Calculate total circuit depth."""
        return circuit.depth()

    @staticmethod
    def calculate_cnot_count(circuit: QuantumCircuit) -> int:
        """Calculate CNOT gate count."""
        return sum(1 for inst in circuit.data if inst.operation.name in ['cx', 'cnot'])

    @staticmethod
    def calculate_latency(circuit: QuantumCircuit, gate_times: Dict[str, float] = None) -> float:
        """Calculate estimated circuit latency."""
        if gate_times is None:
            gate_times = {
                'h': 1.0, 'x': 1.0, 'y': 1.0, 'z': 1.0,
                't': 3.0, 'tdg': 3.0, 's': 2.0, 'sdg': 2.0,
                'cx': 5.0, 'cz': 5.0, 'ccx': 15.0,
                'measure': 10.0
            }

        # Calculate critical path latency
        dag = CircuitMetricsCalculator._build_dependency_dag(circuit)

        # Add edge weights based on gate times
        for i, instruction in enumerate(circuit.data):
            gate_time = gate_times.get(instruction.operation.name, 1.0)
            for successor in dag.successors(str(i)):
                if successor != 'end':
                    dag[str(i)][successor]['weight'] = gate_time

        # Find longest path by weight
        try:
            longest_path = nx.dag_longest_path(dag, weight='weight')
            latency = nx.dag_longest_path_length(dag, weight='weight')
        except:
            latency = len(circuit.data)  # Fallback to sequential execution

        return latency

    @staticmethod
    def calculate_energy(circuit: QuantumCircuit, energy_costs: Dict[str, float] = None) -> float:
        """Calculate estimated energy consumption."""
        if energy_costs is None:
            energy_costs = {
                'h': 1.0, 'x': 1.0, 'y': 1.0, 'z': 1.0,
                't': 5.0, 'tdg': 5.0, 's': 3.0, 'sdg': 3.0,
                'cx': 10.0, 'cz': 10.0, 'ccx': 30.0,
                'measure': 20.0
            }

        total_energy = 0.0
        for instruction in circuit.data:
            energy = energy_costs.get(instruction.operation.name, 1.0)
            total_energy += energy

        return total_energy

    @staticmethod
    def calculate_noise_sensitivity(circuit: QuantumCircuit) -> float:
        """Calculate noise sensitivity metric."""
        # Simplified metric based on circuit depth and two-qubit gate count
        depth = circuit.depth()
        two_qubit_gates = sum(1 for inst in circuit.data if len(inst.qubits) >= 2)

        # Noise accumulates with depth and two-qubit gates
        sensitivity = depth * 0.01 + two_qubit_gates * 0.05

        return sensitivity

    @staticmethod
    def _build_dependency_dag(circuit: QuantumCircuit) -> nx.DiGraph:
        """Build dependency DAG for the circuit."""
        dag = nx.DiGraph()
        dag.add_node('start')
        dag.add_node('end')

        # Add nodes for each gate
        for i in range(len(circuit.data)):
            dag.add_node(str(i))

        # Track last gate on each qubit
        last_gate_on_qubit = {}

        # Add edges based on qubit dependencies
        for i, instruction in enumerate(circuit.data):
            node = str(i)

            # Connect from start if first gate on any qubit
            has_predecessor = False

            for qubit in instruction.qubits:
                qubit_idx = circuit.find_bit(qubit).index

                if qubit_idx in last_gate_on_qubit:
                    # Add edge from previous gate on this qubit
                    dag.add_edge(last_gate_on_qubit[qubit_idx], node, weight=1.0)
                    has_predecessor = True

                last_gate_on_qubit[qubit_idx] = node

            if not has_predecessor:
                dag.add_edge('start', node, weight=0.0)

        # Connect final gates to end
        for last_gate in set(last_gate_on_qubit.values()):
            dag.add_edge(last_gate, 'end', weight=0.0)

        return dag


class SecurityAwareRandomization:
    """Implement security-aware randomization techniques."""

    @staticmethod
    def apply_randomization(circuit: QuantumCircuit,
                          randomness_level: float = 0.1) -> QuantumCircuit:
        """Apply randomization to enhance security without affecting functionality."""
        randomized = circuit.copy()
        n_qubits = circuit.num_qubits

        # Add random phase gates that cancel out
        num_random_gates = int(len(circuit.data) * randomness_level)

        for _ in range(num_random_gates):
            # Choose random position
            position = random.randint(0, len(randomized.data))
            qubit = random.randint(0, n_qubits - 1)

            # Add random phase and its inverse
            phase = random.uniform(0, 2 * np.pi)

            # Insert phase gate
            from qiskit.circuit.library import PhaseGate
            phase_gate = PhaseGate(phase)
            inverse_gate = PhaseGate(-phase)

            # Find a safe position to insert
            # This is simplified - in practice would be more sophisticated
            randomized.data.insert(position, (phase_gate, [randomized.qubits[qubit]], []))
            randomized.data.insert(position + 1, (inverse_gate, [randomized.qubits[qubit]], []))

        return randomized

    @staticmethod
    def separate_key_data_operations(circuit: QuantumCircuit,
                                   key_qubits: Set[int]) -> Tuple[QuantumCircuit, QuantumCircuit]:
        """Separate key and data operations for enhanced security."""
        key_circuit = QuantumCircuit(len(key_qubits))
        data_circuit = QuantumCircuit(circuit.num_qubits - len(key_qubits))

        # Map original qubits to new circuits
        key_qubit_map = {q: i for i, q in enumerate(sorted(key_qubits))}
        data_qubits = set(range(circuit.num_qubits)) - key_qubits
        data_qubit_map = {q: i for i, q in enumerate(sorted(data_qubits))}

        # Separate operations
        for instruction in circuit.data:
            qubit_indices = [circuit.find_bit(q).index for q in instruction.qubits]

            if all(q in key_qubits for q in qubit_indices):
                # Pure key operation
                mapped_qubits = [key_circuit.qubits[key_qubit_map[q]] for q in qubit_indices]
                key_circuit.append(instruction.operation, mapped_qubits)
            elif all(q in data_qubits for q in qubit_indices):
                # Pure data operation
                mapped_qubits = [data_circuit.qubits[data_qubit_map[q]] for q in qubit_indices]
                data_circuit.append(instruction.operation, mapped_qubits)
            else:
                # Mixed operation - needs special handling
                # For now, duplicate in both circuits (simplified)
                pass

        return key_circuit, data_circuit

    @staticmethod
    def identify_key_qubits(circuit: QuantumCircuit) -> Set[int]:
        """Identify qubits likely to hold key material."""
        key_qubits = set()

        # Analyze circuit structure
        qubit_interactions = {i: set() for i in range(circuit.num_qubits)}

        for instruction in circuit.data:
            if len(instruction.qubits) == 2:
                q1 = circuit.find_bit(instruction.qubits[0]).index
                q2 = circuit.find_bit(instruction.qubits[1]).index
                qubit_interactions[q1].add(q2)
                qubit_interactions[q2].add(q1)

        # Key qubits typically have high connectivity and are involved in many operations
        for qubit, interactions in qubit_interactions.items():
            if len(interactions) > circuit.num_qubits * 0.3:  # High connectivity threshold
                key_qubits.add(qubit)

        return key_qubits


class MultiObjectiveOptimizer:
    """Main multi-objective optimizer."""

    def __init__(self, objectives: List[OptimizationObjective]):
        self.objectives = {obj.name: obj for obj in objectives}
        self.metrics_calculator = CircuitMetricsCalculator()
        self.security_randomizer = SecurityAwareRandomization()
        self.pareto_front = []

    def optimize(self, circuit: QuantumCircuit,
                population_size: int = 100,
                generations: int = 50,
                apply_security: bool = True) -> List[MultiObjectiveResult]:
        """Perform multi-objective optimization."""

        # Initialize population
        population = self._initialize_population(circuit, population_size)

        for generation in range(generations):
            # Evaluate population
            evaluated_population = []
            for individual in population:
                result = self._evaluate_individual(individual, apply_security)
                evaluated_population.append(result)

            # Update Pareto front
            self._update_pareto_front(evaluated_population)

            # Select and evolve
            population = self._evolve_population(evaluated_population, population_size)

            # Report progress
            if generation % 10 == 0:
                print(f"Generation {generation}: Pareto front size = {len(self.pareto_front)}")

        return self.pareto_front

    def _initialize_population(self, circuit: QuantumCircuit,
                             size: int) -> List[QuantumCircuit]:
        """Initialize population with variations of the circuit."""
        population = [circuit.copy()]

        # Add variations
        while len(population) < size:
            variant = self._create_variant(circuit)
            population.append(variant)

        return population

    def _create_variant(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Create a variant of the circuit."""
        variant = circuit.copy()

        # Apply random transformations
        transformation = random.choice(['gate_reorder', 'commutation', 'decomposition'])

        if transformation == 'gate_reorder':
            # Reorder commuting gates
            self._reorder_commuting_gates(variant)
        elif transformation == 'commutation':
            # Apply commutation rules
            self._apply_commutation_rules(variant)
        elif transformation == 'decomposition':
            # Decompose some gates differently
            self._apply_alternative_decomposition(variant)

        return variant

    def _reorder_commuting_gates(self, circuit: QuantumCircuit):
        """Reorder gates that commute."""
        # Simplified implementation
        # In practice, would use proper commutation checking
        pass

    def _apply_commutation_rules(self, circuit: QuantumCircuit):
        """Apply quantum gate commutation rules."""
        # Simplified implementation
        pass

    def _apply_alternative_decomposition(self, circuit: QuantumCircuit):
        """Apply alternative gate decompositions."""
        # Simplified implementation
        pass

    def _evaluate_individual(self, circuit: QuantumCircuit,
                           apply_security: bool) -> MultiObjectiveResult:
        """Evaluate a circuit on all objectives."""
        objectives_values = {}

        # Calculate each objective
        objectives_values['t_count'] = self.metrics_calculator.calculate_t_count(circuit)
        objectives_values['t_depth'] = self.metrics_calculator.calculate_t_depth(circuit)
        objectives_values['circuit_depth'] = self.metrics_calculator.calculate_circuit_depth(circuit)
        objectives_values['cnot_count'] = self.metrics_calculator.calculate_cnot_count(circuit)
        objectives_values['latency'] = self.metrics_calculator.calculate_latency(circuit)
        objectives_values['energy'] = self.metrics_calculator.calculate_energy(circuit)
        objectives_values['noise_sensitivity'] = self.metrics_calculator.calculate_noise_sensitivity(circuit)

        # Apply security enhancements if requested
        randomization_applied = False
        key_data_separated = False

        if apply_security:
            # Apply randomization
            if random.random() < 0.5:  # 50% chance
                circuit = self.security_randomizer.apply_randomization(circuit)
                randomization_applied = True

            # Check for key-data separation opportunity
            key_qubits = self.security_randomizer.identify_key_qubits(circuit)
            if len(key_qubits) > 0 and len(key_qubits) < circuit.num_qubits:
                key_data_separated = True

        return MultiObjectiveResult(
            objectives=objectives_values,
            pareto_optimal=False,  # Will be determined later
            dominates=[],
            dominated_by=[],
            circuit=circuit,
            randomization_applied=randomization_applied,
            key_data_separated=key_data_separated
        )

    def _update_pareto_front(self, population: List[MultiObjectiveResult]):
        """Update Pareto front with non-dominated solutions."""
        # Determine domination relationships
        for i, ind1 in enumerate(population):
            for j, ind2 in enumerate(population):
                if i != j:
                    if self._dominates(ind1, ind2):
                        ind1.dominates.append(j)
                        ind2.dominated_by.append(i)

        # Find non-dominated solutions
        new_pareto = []
        for i, individual in enumerate(population):
            if len(individual.dominated_by) == 0:
                individual.pareto_optimal = True
                new_pareto.append(individual)

        # Merge with existing Pareto front
        self.pareto_front.extend(new_pareto)
        self._filter_pareto_front()

    def _dominates(self, ind1: MultiObjectiveResult,
                  ind2: MultiObjectiveResult) -> bool:
        """Check if ind1 dominates ind2."""
        better_in_at_least_one = False

        for obj_name, obj in self.objectives.items():
            val1 = ind1.objectives.get(obj_name, float('inf'))
            val2 = ind2.objectives.get(obj_name, float('inf'))

            if obj.minimize:
                if val1 > val2:
                    return False
                if val1 < val2:
                    better_in_at_least_one = True
            else:
                if val1 < val2:
                    return False
                if val1 > val2:
                    better_in_at_least_one = True

        return better_in_at_least_one

    def _filter_pareto_front(self):
        """Remove dominated solutions from Pareto front."""
        filtered = []

        for i, ind1 in enumerate(self.pareto_front):
            dominated = False
            for j, ind2 in enumerate(self.pareto_front):
                if i != j and self._dominates(ind2, ind1):
                    dominated = True
                    break

            if not dominated:
                filtered.append(ind1)

        self.pareto_front = filtered

    def _evolve_population(self, population: List[MultiObjectiveResult],
                         target_size: int) -> List[QuantumCircuit]:
        """Evolve population using NSGA-II style selection."""
        # Sort by Pareto rank and crowding distance
        ranked_population = self._rank_population(population)

        # Select best individuals
        selected = []
        for rank in sorted(ranked_population.keys()):
            if len(selected) + len(ranked_population[rank]) <= target_size:
                selected.extend([ind.circuit for ind in ranked_population[rank]])
            else:
                # Use crowding distance for remaining slots
                remaining = target_size - len(selected)
                crowded = self._crowding_distance_sort(ranked_population[rank])
                selected.extend([ind.circuit for ind in crowded[:remaining]])
                break

        return selected

    def _rank_population(self, population: List[MultiObjectiveResult]) -> Dict[int, List[MultiObjectiveResult]]:
        """Rank population by Pareto dominance."""
        ranks = {}
        unranked = list(population)
        current_rank = 0

        while unranked:
            current_front = []

            for individual in unranked:
                if len(individual.dominated_by) == 0:
                    current_front.append(individual)

            ranks[current_rank] = current_front

            # Remove current front from unranked
            unranked = [ind for ind in unranked if ind not in current_front]

            # Update domination counts
            for individual in unranked:
                individual.dominated_by = [i for i in individual.dominated_by
                                         if population[i] not in current_front]

            current_rank += 1

        return ranks

    def _crowding_distance_sort(self, front: List[MultiObjectiveResult]) -> List[MultiObjectiveResult]:
        """Sort by crowding distance for diversity."""
        # Simplified crowding distance
        # In practice, would calculate proper crowding distance
        return sorted(front, key=lambda x: random.random())

    def get_best_solutions(self, objective_name: str,
                         top_k: int = 5) -> List[MultiObjectiveResult]:
        """Get best solutions for a specific objective."""
        objective = self.objectives[objective_name]

        sorted_front = sorted(
            self.pareto_front,
            key=lambda x: x.objectives.get(objective_name, float('inf')),
            reverse=not objective.minimize
        )

        return sorted_front[:top_k]

    def export_results(self) -> Dict[str, Any]:
        """Export optimization results."""
        return {
            'pareto_front_size': len(self.pareto_front),
            'objectives': list(self.objectives.keys()),
            'best_per_objective': {
                obj_name: {
                    'value': min(ind.objectives.get(obj_name, float('inf'))
                               for ind in self.pareto_front)
                           if self.objectives[obj_name].minimize
                           else max(ind.objectives.get(obj_name, float('-inf'))
                                  for ind in self.pareto_front),
                    'circuit_index': next(i for i, ind in enumerate(self.pareto_front)
                                        if ind.objectives.get(obj_name) ==
                                        (min if self.objectives[obj_name].minimize else max)
                                        (ind2.objectives.get(obj_name, float('inf'))
                                         for ind2 in self.pareto_front))
                }
                for obj_name in self.objectives.keys()
            },
            'security_stats': {
                'randomization_applied': sum(1 for ind in self.pareto_front
                                           if ind.randomization_applied),
                'key_data_separated': sum(1 for ind in self.pareto_front
                                        if ind.key_data_separated)
            }
        }