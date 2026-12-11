# Brain-inspired machine learning models

Trainable models that borrow a mechanism from neuroscience. Listed by the biological mechanism.

| Mechanism | ML model | Key reference |
|---|---|---|
| spiking neurons | surrogate-gradient SNNs; neuromorphic chips (Loihi, SpiNNaker, TrueNorth) | Neftci, Mostafa & Zenke 2019; Davies et al. 2018 |
| convolution / receptive fields | Neocognitron, CNNs | Fukushima 1980; LeCun et al. 1989 |
| divisive normalization | local response normalization, GDN | Ballé, Laparra & Simoncelli 2016 |
| gating (basal ganglia, thalamus) | LSTM, GRU gates; mixture of experts | Hochreiter & Schmidhuber 1997; Shazeer et al. 2017 |
| attention | transformer attention; also = modern Hopfield retrieval | Vaswani et al. 2017; Ramsauer et al. 2021 |
| short-term synaptic plasticity | fast weights, linear transformers as fast-weight programmers, STPN | Ba et al. 2016; Schlag et al. 2021; Rodriguez et al. 2022 |
| Hebbian plasticity in the loop | differentiable plasticity | Miconi et al. 2018 |
| neuromodulated plasticity | Backpropamine | Miconi et al. 2019 |
| neuromodulation of gain / dynamics | NM-RNN (a small modulatory RNN scales low-rank weights of a larger RNN); NMN for meta-RL; hypernetworks | Costacurta et al. 2024 [V]; Vecoven et al. 2020 [V]; Ha, Dai & Le 2016 |
| three-factor learning / eligibility | e-prop | Bellec et al. 2020 |
| local Hebbian + homeostatic self-organization | SORN | Lazar, Pipa & Triesch 2009 [V] |
| dendrites | active dendrites for continual learning; dendritic neuron models | Iyer et al. 2022 |
| Dale's law / E-I | Dale's ANNs (DANNs) | Cornford et al. 2021 |
| oscillators and phase | coRNN, LinOSS, AKOrN, complex-valued nets | Rusch & Mishra 2021; Rusch & Rus 2025; Miyato et al. 2025 |
| unitary / near-neutral memory | uRNN, LRU, state-space models (S4, Mamba) | Arjovsky et al. 2016; Orvieto et al. 2023; Gu et al. 2022 |
| attractors | Hopfield networks, energy-based models | Hopfield 1982; Krotov & Hopfield 2016 |
| vector-symbolic binding | holographic reduced representations, FHRR, VSA | Plate 1995; Kanerva 2009 |
| hippocampal cognitive maps | Tolman–Eichenbaum Machine; successor features | Whittington et al. 2020; Barreto et al. 2017 |
| replay and consolidation | experience replay, generative replay, EWC, synaptic intelligence | Mnih et al. 2015; van de Ven et al. 2020; Kirkpatrick et al. 2017; Zenke et al. 2017 |
| sparse expansion (cerebellum, mushroom body) | random features, FlyHash, sparse coding layers | Dasgupta, Stevens & Navlakha 2017 |
| predictive coding | PredNet; predictive coding networks | Lotter, Kreiman & Cox 2017; Millidge et al. 2022 |
| structural plasticity | DEEP R, SET, RigL | Bellec et al. 2018; Mocanu et al. 2018; Evci et al. 2020 |
| adaptive computation (energy) | ACT, PonderNet, early exit | Graves 2016; Banino et al. 2021 |
| development / morphogenesis | neural cellular automata (growing, self-repairing) | Mordvintsev et al. 2020 |
| dopamine RL | TD learning, actor–critic, distributional RL | Sutton & Barto 2018; Dabney et al. 2020 |
| meta-learning in PFC | meta-RL in recurrent networks | Wang et al. 2018 |

## Neural cellular automata (NCA)

Each cell holds a state vector updated by the same learned local rule from its neighbors: $s_i^{t+1}=s_i^t+f_\theta\big(s_i^t,\{s_j^t\}_{j\in\mathcal N(i)}\big)\cdot m_i^t$ with stochastic update mask $m$. Trained to grow a target pattern from a seed and to regenerate after damage (Mordvintsev et al. 2020, *Distill*). A model of morphogenesis and of global organization from local rules.

## What the brain does that current ML mostly does not

- continual learning without catastrophic forgetting;
- learning from few examples with fast hippocampal-like memory;
- local learning rules with broadcast modulation instead of global backprop;
- self-regulation (homeostasis, sleep);
- energy efficiency (~20 W);
- active sensing and closed-loop interaction with a body and environment;
- development: growing its own architecture.

These are the open directions in NeuroAI (Zador et al. 2023, "Catalyzing next-generation AI through NeuroAI").
