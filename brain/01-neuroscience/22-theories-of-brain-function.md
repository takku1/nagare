# Theories of brain function

Overarching frameworks that try to say what the brain is *for* computationally. Most are compatible with each other in part; none is settled.

## Information processing and levels

**Marr's three levels** (1982): computational (what problem and why), algorithmic (what representation and procedure), implementational (what physical substrate). A theory should say which level it addresses.

## Bayesian brain [LIT as a description of behavior; DEBATED as a mechanism]

Perception and action approximate Bayesian inference: combine prior beliefs $p(s)$ with likelihoods $p(x\mid s)$ into posteriors $p(s\mid x)\propto p(x\mid s)p(s)$. Evidence: near-optimal cue combination, sensory illusions as sensible priors (e.g. the slow-motion prior), motor learning with priors (Knill & Pouget 2004). Open question: how neurons represent uncertainty (probabilistic population codes, sampling-based codes).

## Predictive processing / predictive coding

The brain is a hierarchical generative model. Higher levels predict lower-level activity; lower levels send up only **prediction errors**; perception is the best explanation of the input (Rao & Ballard 1999; Friston 2005; Clark 2013). Mapping to cortex: deep layers send predictions down, superficial layers send errors up. Supported by repetition suppression, mismatch negativity and expectation effects; the specific error-unit circuit is [DEBATED] (Walsh et al. 2020).

## Free-energy principle and active inference

Friston's generalization: self-organizing systems minimize variational free energy, an upper bound on surprise. Perception updates beliefs to reduce prediction error; **action** changes the input to match predictions; planning picks policies that minimize expected free energy (balancing reward-seeking and information-seeking) (Friston 2010; Parr, Pezzulo & Friston 2022). Very general; critics argue it is closer to a modeling framework than a falsifiable theory [DEBATED].

## Reinforcement learning

The brain learns to maximize long-term reward; dopamine carries TD errors; basal ganglia implement actor–critic; model-based and model-free controllers compete (Sutton & Barto; Daw et al. 2005). Among the best-supported computational theories in neuroscience (`03-math-models/11-reinforcement-learning.md`).

## Efficient coding

Sensory systems remove redundancy and maximize information under metabolic and noise constraints (Barlow 1961; Simoncelli & Olshausen 2001). Explains retinal center-surround, V1 receptive fields (sparse coding), and adaptation.

## Dynamical systems / computation through dynamics

Computation is the evolution of population activity on low-dimensional manifolds shaped by connectivity: attractors store memories, line attractors integrate, rotations generate movements, and inputs set initial conditions or push between states (Vyas et al. 2020). Driven by large-scale recordings and RNN models.

## Critical brain hypothesis

The brain operates near a phase transition between order and disorder, maximizing dynamic range, information transmission and memory; neuronal avalanches have power-law size distributions (Beggs & Plenz 2003). Evidence and interpretation [DEBATED] (`03-math-models/14-criticality-and-regimes.md`).

## Complementary learning systems

Fast hippocampal and slow neocortical learning together avoid catastrophic forgetting (`09-hippocampus-and-memory.md`).

## Thousand brains / cortical columns as models

Each cortical column learns complete object models using reference frames, and columns vote (Hawkins et al. 2019) [DEBATED; limited direct evidence].

## Theories of consciousness [all DEBATED]

| Theory | Core claim | Key prediction |
|---|---|---|
| **Global neuronal workspace** (Baars; Dehaene) | contents become conscious when broadcast across a fronto-parietal workspace; "ignition" | late, sudden, widespread activation for seen vs unseen stimuli |
| **Integrated information theory** (Tononi) | consciousness = integrated information Φ of a system's causal structure | posterior "hot zone"; feedforward systems have zero Φ |
| **Higher-order theories** (Rosenthal; Lau) | a state is conscious when represented by a higher-order (prefrontal) state | prefrontal role in awareness |
| **Recurrent processing** (Lamme) | local recurrent processing in sensory cortex suffices | recurrence, not prefrontal broadcast |
| **Predictive / beast-machine** (Seth) | conscious experience is controlled hallucination grounded in interoceptive prediction | |
| **Attention schema** (Graziano) | awareness is the brain's simplified model of its own attention | |

An adversarial collaboration tested GNWT against IIT; results challenged key predictions of both (Cogitate Consortium 2025, *Nature*) [LIT].

## Modeling notes

Each theory has a matching formal apparatus in `03-math-models/`: Bayesian and predictive models (12), RL (11), coding theory (13), dynamical systems and attractors (07–09), criticality (14).
