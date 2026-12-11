# Basal ganglia

## What it is

A group of deep forebrain and midbrain nuclei that form loops with cortex and thalamus:

| Nucleus | Role in the circuit |
|---|---|
| **striatum** (caudate, putamen, nucleus accumbens) | input stage; ~95% GABAergic medium spiny neurons (MSNs) |
| **globus pallidus externus (GPe)** | indirect pathway relay |
| **subthalamic nucleus (STN)** | the only glutamatergic nucleus; "hyperdirect" pathway from cortex |
| **globus pallidus internus (GPi) / substantia nigra pars reticulata (SNr)** | output; tonically active inhibition of thalamus and brainstem |
| **substantia nigra pars compacta (SNc), VTA** | dopamine source |

## How it works

The output nuclei inhibit the thalamus by default. Behavior is released by **disinhibition**.

- **Direct pathway ("Go"):** cortex → striatal D1 MSNs → inhibit GPi/SNr → thalamus released → action facilitated.
- **Indirect pathway ("NoGo"):** cortex → striatal D2 MSNs → inhibit GPe → disinhibit STN → excite GPi/SNr → thalamus suppressed.
- **Hyperdirect pathway ("Stop"):** cortex → STN → GPi/SNr; a fast global brake, e.g. when stopping an action or resolving conflict.
- **Dopamine** excites D1 (boosts Go) and inhibits D2 (weakens NoGo), shifting the balance toward action. Phasic dopamine also drives plasticity at cortico-striatal synapses: D1 synapses strengthen after positive prediction errors, D2 synapses after negative ones (Frank 2005) [LIT].

The circuit is organized into parallel loops (motor, oculomotor, dorsolateral prefrontal, orbitofrontal, limbic) that pass through the same nuclei (Alexander, DeLong & Strick 1986).

## What it computes

1. **Action selection:** pick one of several competing cortical proposals and suppress the rest (Redgrave, Prescott & Gurney 1999).
2. **Reinforcement learning:** dopamine neurons fire like a **temporal-difference reward prediction error** (Schultz, Dayan & Montague 1997):
   $$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t).$$
   Unexpected reward → burst; expected reward → no change; omitted reward → dip. The striatum is the classic actor–critic substrate (ventral striatum ≈ critic, dorsal ≈ actor) [LIT].
3. **Habits vs goals:** dorsomedial striatum supports goal-directed (model-based) behavior; dorsolateral striatum supports habits (model-free); training shifts control from one to the other (Daw, Niv & Dayan 2005).
4. **Gating working memory:** in the PBWM model, basal ganglia decide when prefrontal working memory updates and when it holds against distractors (O'Reilly & Frank 2006) [LIT].
5. **Vigor and timing:** tonic dopamine sets movement speed and willingness to spend effort (Niv et al. 2007).

Disorders: Parkinson's (dopamine loss → too much NoGo → slowness), Huntington's (indirect-pathway loss → involuntary movements), Tourette's, OCD and addiction involve these loops.

Dopamine nuance: besides RPE, dopamine neurons respond to novelty, salience and movement, and some argue release encodes causal associations rather than pure RPE (Jeong et al. 2022) [DEBATED]. Distributional RL: different dopamine neurons appear to encode different quantiles of the reward distribution (Dabney et al. 2020) [LIT].

## Modeling notes

- TD learning, actor–critic and Q-learning (`03-math-models/11-reinforcement-learning.md`).
- Gurney–Prescott–Redgrave selection model; Frank's Go/NoGo network; PBWM for gating memory.
- Gating in ML (LSTM input/forget gates) solves the same problem PBWM addresses: when to write and when to protect a memory.
