# Quantum Cryptography and Circuit Optimization Literature Search

## Search Information

**Date:** 2025-05-28 12:36:12

**Number of Papers:** 8

**Research Focus:** AlphaSecure-Quantum: Reinforcement Learning for T-Gate Optimization in Quantum Cryptographic Circuits

**Search Queries:**

- "T-gate optimization" AND "quantum circuit" AND ("reinforcement learning" OR "machine learning")
- "AlphaTensor" AND "quantum" AND "tensor decomposition"
- "Clifford+T" AND "optimization" AND ("synthesis" OR "minimization")
- "quantum fault-tolerant" AND "T-count" AND "optimization"
- "magic state distillation" AND "T-gate" AND "cost"
- "quantum cryptography" AND "circuit optimization" AND "T-gate"
- "homomorphic encryption" AND "quantum circuit" AND "optimization"
- "zero-knowledge proof" AND "quantum" AND "circuit synthesis"
- "post-quantum cryptography" AND "quantum implementation" AND "optimization"
- "BGV" OR "CKKS" AND "quantum circuit" AND "T-count"
- "zk-SNARK" AND "quantum circuit" AND "optimization"
- "Kyber" OR "Dilithium" AND "quantum implementation"
- "gadgetization" AND "quantum circuit" AND "T-gate"
- "security-preserving" AND "circuit optimization" AND "quantum"
- "side-channel" AND "quantum cryptography" AND "optimization"
- "Hadamard gadget" AND "T-count" AND "optimization"
- "measurement-based" AND "quantum circuit" AND "gadget"
- "Waring decomposition" AND "quantum" AND "tensor"
- "symmetric tensor decomposition" AND "quantum circuit"
- "tensor rank" AND "quantum gate" AND "optimization"
- "multilinear algebra" AND "quantum circuit synthesis"
- "reinforcement learning" AND "quantum circuit synthesis"
- "deep learning" AND "quantum gate optimization"
- "neural network" AND "quantum circuit" AND "T-gate"
- "automated discovery" AND "quantum circuit" AND "optimization"

**Keywords and Weights:**

- T-gate optimization: 20
- quantum fault-tolerant: 18
- surface code: 15
- magic state distillation: 18
- Clifford+T circuits: 20
- T-count minimization: 20
- quantum error correction: 15
- non-Clifford gates: 18
- quantum circuit synthesis: 16
- fault-tolerant quantum computing: 18
- reinforcement learning: 15
- AlphaTensor: 20
- tensor decomposition: 18
- Waring decomposition: 20
- symmetric tensor: 16
- deep reinforcement learning: 15
- circuit optimization: 18
- automated circuit design: 16
- quantum circuit optimization: 20
- multi-objective optimization: 14
- quantum cryptography: 18
- homomorphic encryption: 16
- zero-knowledge proof: 16
- post-quantum cryptography: 18
- quantum-safe cryptography: 16
- BGV scheme: 15
- CKKS scheme: 15
- zk-SNARK: 16
- Kyber: 14
- Dilithium: 14
- lattice-based cryptography: 15
- quantum AES: 14
- quantum SHA: 14
- gadgetization: 18
- security-preserving: 16
- side-channel resistance: 14
- cryptographic security: 16
- confusion and diffusion: 14
- randomization techniques: 13
- modular decomposition: 15
- Hadamard gadget: 16
- measurement-based: 14
- adaptive partitioning: 15

## Top Relevant Papers

### 1. Discovering faster matrix multiplication algorithms with reinforcement learning

**Reference:** A Fawzi, M Balog, et al. (2022). Discovering faster matrix multiplication algorithms with reinforcement learning. A Fawzi. Retrieved from https://www.nature.com/articles/s41586-022-05172-4

**Relevance Score:** 83

**Matched Keywords:** reinforcement learning, AlphaTensor, tensor decomposition, deep reinforcement learning

**Abstract:** AbstractImproving the efficiency of algorithms for fundamental computations can have a widespread impact, as it can affect the overall speed of a large amount of computations. Matrix multiplication is one such primitive task, occurring in many systems—from neural networks to scientific computing routines. The automatic discovery of algorithms using machine learning offers the prospect of reaching beyond human intuition and outperforming the current best human-designed algorithms. However, automating the algorithm discovery procedure is intricate, as the space of possible algorithms is enormous. Here we report a deep reinforcement learning approach based on AlphaZero1 for discovering efficient and provably correct algorithms for the multiplication of arbitrary matrices. Our agent, AlphaTensor, is trained to play a single-player game where the objective is finding tensor decompositions within a finite factor space. AlphaTensor discovered algorithms that outperform the state-of-the-art complexity for many matrix sizes. Particularly relevant is the case of 4 × 4 matrices in a finite field, where AlphaTensor’s algorithm improves on Strassen’s two-level algorithm for the first time, to our knowledge, since its discovery 50 years ago2. We further showcase the flexibility of AlphaTensor through different use-cases: algorithms with state-of-the-art complexity for structured matrix multiplication and improved practical efficiency by optimizing matrix multiplication for runtime on specific hardware. Our results highlight AlphaTensor’s ability to accelerate the process of algorithmic discovery on a range of problems, and to optimize for different criteria.

**Link:** [https://www.nature.com/articles/s41586-022-05172-4](https://www.nature.com/articles/s41586-022-05172-4)

---

### 2. High Precision Fault-Tolerant Quantum Circuit Synthesis by Diagonalization using Reinforcement Learning

**Reference:** M Weiden, E Younis, J Kubiatowicz (2024). High Precision Fault-Tolerant Quantum Circuit Synthesis by Diagonalization using Reinforcement Learning. M Weiden. Retrieved from https://arxiv.org/abs/2409.00433

**Relevance Score:** 62

**Matched Keywords:** quantum circuit synthesis, reinforcement learning

**Abstract:** This paper presents an advanced control framework for robot manipulators that improves accuracy, stability, and fault tolerance in dynamic environments by utilizing reinforcement learning and recurrent neural networks. This method is a combination of backstepping adaptive control and fast non-singular terminal sliding mode control, which improves system performance to a higher level by intelligently adjusting parameters and predicting faults in real-time. Long-short term memory (LSTM) neural network is designed as a fault detector and has been able to predict the occurrence of actuators and sensors faults with 96.3% accuracy. Besides that, a reinforcement learning agent based on the Proximal Policy Optimization (PPO) algorithm is responsible for optimizing the control parameters. The simulations performed on a robot manipulator with two degrees of freedom show that the proposed method, in addition to reducing the trajectory tracking error, has improved the response time of the system in dynamic conditions and provided reliable performance even in the face of severe failures in the actuators. This hybrid approach, due to the ability to predict faults and adjust in real time, not only has the ability to expand to more complex robotic systems, but also has a significant impact in sensitive applications such as robotic surgery and self-driving vehicles. The results show that the proposed framework is an innovative step in the design of advanced control systems and has a high capacity to improve reliability and accuracy in real environments. 

**Link:** [https://arxiv.org/abs/2409.00433](https://arxiv.org/abs/2409.00433)

---

### 3. Tensor Decompositions and Adiabatic Quantum Computing for Discovering Practical Matrix Multiplication Algorithms

**Reference:** V Uotila (2024). Tensor Decompositions and Adiabatic Quantum Computing for Discovering Practical Matrix Multiplication Algorithms. V Uotila - 2024 IEEE International Conference on Quantum …. Retrieved from https://ieeexplore.ieee.org/abstract/document/10821361/

**Relevance Score:** 56

**Matched Keywords:** AlphaTensor, tensor decomposition

**Abstract:** … We focus on tensor decomposition to find practical matrix multiplication algorithms. We … Interestingly, AlphaTensor did not rediscover exactly the same tensor decomposition for the …

**Link:** [https://ieeexplore.ieee.org/abstract/document/10821361/](https://ieeexplore.ieee.org/abstract/document/10821361/)

---

### 4. Quantum Fault-Tolerant Implementation of a Majority-Based 4-Bit BCD Adder

**Reference:** L Biswal, NP Maity, H Rahaman (2022). Quantum Fault-Tolerant Implementation of a Majority-Based 4-Bit BCD Adder. L Biswal. Retrieved from https://link.springer.com/chapter/10.1007/978-981-99-0055-8_4

**Relevance Score:** 36

**Matched Keywords:** quantum fault-tolerant

**Abstract:** … Due to the high latency and hardware cost of the non-Clifford T-gate, the T-count and T-… with increasing quibit-count which insists optimization of qubit size. Furthermore the garbage …

**Link:** [https://link.springer.com/chapter/10.1007/978-981-99-0055-8_4](https://link.springer.com/chapter/10.1007/978-981-99-0055-8_4)

---

### 5. Finding matrix multiplication algorithms with classical planning

**Reference:** D Speck, P Höft, et al. (2023). Finding matrix multiplication algorithms with classical planning. D Speck. Retrieved from https://ojs.aaai.org/index.php/ICAPS/article/view/27220

**Relevance Score:** 35

**Matched Keywords:** reinforcement learning, AlphaTensor

**Abstract:** Matrix multiplication is a fundamental operation of linear algebra, with applications ranging from quantum physics to artificial intelligence. Given its importance, enormous resources have been invested in the search for faster matrix multiplication algorithms. Recently, this search has been cast as a single-player game. By learning how to play this game efficiently, the newly-introduced AlphaTensor reinforcement learning agent is able to discover many new faster algorithms. In this paper, we show that finding matrix multiplication algorithms can also be cast as a classical planning problem. Based on this observation, we introduce a challenging benchmark suite for classical planning and evaluate state-of-the-art planning techniques on it. We analyze the strengths and limitations of different planning approaches in this domain and show that we can use classical planning to find lower bounds and concrete algorithms for matrix multiplication.

**Link:** [https://ojs.aaai.org/index.php/ICAPS/article/view/27220](https://ojs.aaai.org/index.php/ICAPS/article/view/27220)

---

### 6. Quantum circuit synthesis and compilation optimization: Overview and prospects

**Reference:** Y Ge, W Wenjie, et al. (2024). Quantum circuit synthesis and compilation optimization: Overview and prospects. Y Ge. Retrieved from https://arxiv.org/abs/2407.00736

**Relevance Score:** 32

**Matched Keywords:** quantum circuit synthesis

**Abstract:** Abstract
Quantum noise in real-world devices poses a significant challenge in achieving practical quantum advantage, since accurately compiled and executed circuits are typically deep and highly susceptible to decoherence. To facilitate the implementation of complex quantum algorithms on noisy hardware, we propose an approximate method for compiling target quantum circuits into brick-wall layouts. This new circuit design consists of two-qubit CNOT gates that can be directly implemented on real quantum computers, in conjunction with optimized one-qubit gates, to approximate the essential dynamics of the original circuit while significantly reducing its depth. Our approach is evaluated through numerical simulations of time-evolution circuits for the critical Ising model, quantum Fourier transformation, and Haar-random quantum circuits, as well as experiments on IBM quantum platforms. By accounting for compilation error and circuit noise, we demonstrate that time evolution and quantum Fourier transformation circuits achieve high compression rates, while random quantum circuits are less compressible. The degree of compression is related to the rate of entanglement accumulation in the target circuit. In particular, experiments on IBM platforms achieve a compression rate of $12.5$ for $N=12$, significantly extending the application of current quantum devices. Furthermore, large-scale numerical simulations for system sizes up to $N=30$ reveal that the optimal depth $d_{\rm max}$ to achieve maximal overall fidelity is independent of system size $N$, suggesting the scalability of our method for large quantum devices in terms of quantum resources.

**Link:** [https://arxiv.org/abs/2407.00736](https://arxiv.org/abs/2407.00736)

---

### 7. Unitary synthesis of clifford+ t circuits with reinforcement learning

**Reference:** S Rietsch, C Ufrecht (2024). Unitary synthesis of clifford+ t circuits with reinforcement learning. S Rietsch. Retrieved from https://ieeexplore.ieee.org/abstract/document/10821409/

**Relevance Score:** 30

**Matched Keywords:** reinforcement learning

**Abstract:** We study temporal entanglement in dual-unitary Clifford circuits with probabilistic measurements preserving spatial unitarity. We exactly characterize the temporal entanglement barrier in the measurement-free regime, exhibiting ballistic growth and decay and a volume-law peak. In the presence of measurements, we relate the temporal entanglement to the scrambling properties of the circuit. For “good scramblers” measurements do not qualitatively change the temporal entanglement profile but only result in a reduced entanglement velocity, whereas for “poor scramblers” the initial ballistic growth of temporal entanglement with bath size is modified to diffusive. This difference is understood through a mapping of the underlying operator dynamics to a biased and an unbiased persistent random walk, respectively. In the latter case measurements additionally modify the ballistic decay to the perfect dephaser limit, with vanishing temporal entanglement, to an exponential decay, which we describe through a spatial transfer matrix method. This spatial dynamics is shown to be described by a non-Hermitian hopping model, exhibiting a PT-breaking transition at a critical measurement rate p=1/2. In all cases the peak value of the temporal entanglement barrier exhibits volume-law scaling for all measurement rates.




Published by the American Physical Society
2024




**Link:** [https://ieeexplore.ieee.org/abstract/document/10821409/](https://ieeexplore.ieee.org/abstract/document/10821409/)

---

### 8. Fault-tolerant resource estimation of quantum random-access memories

**Reference:** O Di Matteo, V Gheorghiu (2020). Fault-tolerant resource estimation of quantum random-access memories. O Di Matteo. Retrieved from https://ieeexplore.ieee.org/abstract/document/8962352/

**Relevance Score:** 18

**Matched Keywords:** quantum fault-tolerant

**Abstract:** … is known, further optimization can be done to reduce parameters such as the T-count and T-… state of quantum hardware and quantum fault-tolerant error correction. Under our (currently …

**Link:** [https://ieeexplore.ieee.org/abstract/document/8962352/](https://ieeexplore.ieee.org/abstract/document/8962352/)

---

