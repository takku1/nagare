# **Multiscale Recurrent Neural Dynamics**

### **A mathematical framework for representation, memory, imagination and thought**

I would move away from *harmonics* as the primary term and toward **collective spatiotemporal neural dynamics**.

Harmonics are a particular mathematical description of collective activity. We don't yet know whether they are the essential mechanism of thought, a mechanism of coordination, or simply a useful way of analyzing neural activity.

The consolidated hypothesis from our discussions is:

> Cognition arises through the continuous evolution of distributed neural population states, constrained by learned connectivity, coordinated through recurrent interactions, and regulated by activity-dependent changes in effective connectivity.

This framework should account for perception, memory reconstruction, imagination, dreaming, deliberate reasoning and metacognition without requiring each to have a fundamentally different computational substrate.

The following is a synthesis of established neuroscience and a proposed mathematical abstraction, not a claim that neuroscience has already established a unified theory of thought.

## **1. Scientific foundations**

The closest established research areas are not exclusively about oscillations. They investigate how computation arises from the collective organization of neural activity.

| Research field                  | Relevant mathematical concept                         |
| ------------------------------- | ----------------------------------------------------- |
| Neural population dynamics      | Nonlinear dynamical systems                           |
| Neural population coding        | Distributed representations                           |
| Neural manifolds                | Low-dimensional latent geometry                       |
| Connectome harmonics            | Graph spectral decomposition                          |
| Neural field theory             | Spatially distributed differential equations          |
| Communication through coherence | Phase-dependent effective connectivity                |
| Corticothalamic dynamics        | Recurrent regulation of connectivity                  |
| Activity-silent working memory  | Transient synaptic state                              |
| Mental imagery                  | Endogenous reconstruction of sensory representations  |
| Metacognition                   | Internal representation and regulation of computation |

Several research findings directly support investigating this combined framework:

- **Vyas et al. (2020):** neural population dynamics provide a mathematical framework for understanding computation, including working memory, timing and decision-making.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://www.annualreviews.org\&sz=32)

  Annual Reviews

- **Atasoy et al. (2016):** characteristic spatial patterns of brain activity can be described using harmonic modes derived from structural connectivity.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

  Nature

- **Glomb et al. (2021):** functional harmonics describe cortical organization across multiple spatial scales and can reconstruct task-related activity patterns.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

  PubMed

- **Schmitt et al. (2017):** in mice, the mediodorsal thalamus can maintain cortical rule representations by amplifying cortical connectivity without itself transmitting the categorical information.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

  Nature

- **Stokes (2015):** working memory need not depend exclusively on continuously sustained neural activity.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

  PubMed

- **Dijkstra et al. (2019):** perception and mental imagery share substantial representational machinery despite differences in their sources of activation.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

  PubMed



The interesting research opportunity is to integrate these findings into one computational formulation.

## **2. Multiscale neural organization**

Define the brain as a heterogeneous, directed, adaptive graph:

\\[ \mathcal G(t)=(V,E,W(t)) \\]

where \\(V\\) contains neural units, \\(E\\) describes their anatomical connectivity, and \\(W(t)\\) describes their effective interaction strengths.

The graph contains populations:

\\[ V=\bigcup\_{r=1}^{R}V_r \\]

Each population contains potentially millions of neurons and may contain additional subdivisions.

Abstract population-level organization. Connections represent interacting neural populations, not individual anatomical pathways.

The important distinction is that these populations are not indivisible computational functions.

Each population has:

- Internal recurrent connectivity.
- External population-to-population connectivity.
- Excitatory and inhibitory interactions.
- Intrinsic dynamics and timescales.
- Plasticity and regulatory mechanisms.

Specialization can therefore arise from differences in dynamics and connectivity, rather than requiring entirely different computational primitives.

## **3. Fundamental dynamical state**

Define the complete system state as:

\\[ \boxed{ X(t)=(z(t),S(t),W(t),m(t)) } \\]

| Variable | Definition                       |
| -------- | -------------------------------- |
| \\(z\\)  | Fast neural activity             |
| \\(S\\)  | Transient synaptic configuration |
| \\(W\\)  | Slowly learned connectivity      |
| \\(m\\)  | Modulatory and regulatory state  |
| \\(u\\)  | External input                   |

A minimal stochastic rate-based formulation is:

\\[ T_z\\,dz= \left[ -z+\phi(C(X)z+Bu+b) \right]dt+\Sigma\\,dB_t \\]

where \\(B_t\\) is Brownian motion representing stochastic fluctuations, and \\(B\\) is the input projection.

Effective connectivity is defined as:

\\[ C(X)=A\odot(W+S)\odot G(m,z) \\]

Here:

- \\(A\\) is the anatomical connectivity mask.
- \\(W+S\\) combines persistent and transient connectivity.
- \\(G\\) regulates effective interaction strengths.
- \\(\phi\\) introduces nonlinear neural responses.
- \\(T_z\\) specifies neuronal timescales.

The other states evolve according to:

\\[ T_S\dot S=-S+F_S(z,S,W,m) \\]

\\[ T_W\dot W=F_W(z,S,W,m) \\]

\\[ T_m\dot m=F_m(z,S,W,m,u) \\]

Typically, persistent learning occurs more slowly than neural activity, although biological timescales overlap considerably.

The entire system can therefore be expressed as:

\\[ \boxed{ dX=F\_\theta(X,u)\\,dt+ Q\_\theta(X)\\,dB_t } \\]

This is the fundamental mathematical object: a coupled, adaptive, stochastic dynamical system.

## **4. Population-level computation**

Partition neural activity into population states:

\\[ z=(z_1,z_2,\ldots,z_R) \\]

The dynamics of population \\(r\\) become:

\\[ T_r\dot z_r= -z_r+ \phi_r\left( C\_{rr}z_r+ \sum\_{s\ne r}C\_{rs}z_s+ B_ru \right) \\]

This separates two important types of computation:

\\[ \underbrace{C\_{rr}z_r}\_{\text{within-population dynamics}} \\]

\\[ \underbrace{\sum\_{s\ne r}C\_{rs}z_s}\_{\text{between-population dynamics}} \\]

A prefrontal population may regulate another population without explicitly representing the same information.

For example:

\\[ C\_{rs}(t)= g\_{rs}(m_t)\\,\overline C\_{rs} \\]

The regulatory state changes how strongly population \\(s\\) influences population \\(r\\).

This is particularly relevant to the experimental evidence concerning thalamic regulation of cortical connectivity.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature+1



**Information processing and regulation of information processing are distinct operations, but both can arise from neural population activity.**

## **5. Collective representations**

A representation need not correspond to a particular neuron, anatomical region or instantaneous firing pattern.

Define a population representation through a mapping:

\\[ q(t)=\Psi(X\_{t-\Delta:t}) \\]

The mapping can depend on the recent trajectory of the complete state, rather than only the current neural activity.

For example:

\\[ q(t)= \Psi(z_t,S_t,m_t,z\_{t-1},\ldots) \\]

Two different physical states can represent the same functional information:

\\[ \Psi(X_a)=\Psi(X_b) \\]

even when:

\\[ X_a\ne X_b \\]

This permits representations to remain functionally stable while their underlying neural activity changes.

Different population configurations may encode the same functional content.

This is consistent with research on dynamic working-memory representations, where the underlying neural activity can change without necessarily losing the represented information.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)+1



However, successful decoding alone is insufficient to establish that the system actually uses a representation. That requires causal intervention.

## **6. Harmonics, modes and neural manifolds**

Your harmonic intuition has a legitimate mathematical foundation. I would separate it into three distinct mechanisms.

### **6.1 Spatial harmonic organization**

For a symmetric structural adjacency matrix \\(A_s\\), define the graph Laplacian:

\\[ L=D-A_s \\]

Its eigenvectors satisfy:

\\[ L\psi_k=\lambda_k\psi_k \\]

These eigenvectors form spatial basis functions.

Neural activity can be decomposed into them:

\\[ z(t)=\sum\_{k=1}^{N}a_k(t)\psi_k \\]

with:

\\[ a_k(t)=\psi_k^\top z(t) \\]

This is a graph Fourier representation.

### **Spatial mode composition**

ψ1

ψ2

ψ3

Mode 1

1.00

Mode 2

0.60

Mode 3

0.40

\\[ z=1.00\psi_1+0.60\psi_2+0.40\psi_3 \\]

Illustrative spatial basis functions. Adjusting their coefficients changes the collective representation.

Connectome harmonic research provides evidence that such decompositions can capture meaningful aspects of cortical organization. It does not establish that individual semantic thoughts are encoded by specific harmonics.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature+1



### **6.2 Dynamical modes**

Spatial harmonics describe configurations. Dynamical modes describe how configurations evolve.

Linearize the fast dynamics around a state \\(z\_\*\\), with the slower states temporarily fixed:

\\[ \delta\dot z=J\_\*\delta z \\]

where:

\\[ J\_\*= \left.\frac{\partial F_z}{\partial z}\right|\_{z\_\*} \\]

If the Jacobian is diagonalizable:

\\[ J\_\*v_k=\mu_kv_k \\]

then:

\\[ \delta z(t)= \sum_k c_ke^{\mu_kt}v_k \\]

For a complex eigenvalue:

\\[ \mu_k=\alpha_k+i\omega_k \\]

- \\(\alpha_k\\) determines local growth or decay.
- \\(\omega_k\\) determines angular frequency.
- \\(v_k\\) determines the collective activity pattern.

These modes can emerge from interacting neurons without requiring each individual neuron to be an explicit oscillator.

For nonlinear, time-varying or nonnormal systems, eigenvalues alone are insufficient. Finite-time propagation, singular vectors and trajectory-dependent dynamics also matter.

### **6.3 Temporal phase coordination**

Where oscillatory population activity exists, it can be described by:

\\[ h_r(t)=A_r(t)e^{i\theta_r(t)} \\]

A candidate phase-coupling model is:

\\[ \dot\theta_r= \omega_r+ \sum_s K\_{rs} \sin(\theta_s-\theta_r-\delta\_{rs}) \\]

Phase relationships could regulate effective communication:

\\[ C\_{rs}^{\mathrm{eff}}(t) = C\_{rs}(t) g(\theta_s-\theta_r) \\]

This is a possible mathematical implementation of phase-dependent communication, not a universal law of neural signaling.

### **The distinction**

| Mechanism             | Describes                                    |
| --------------------- | -------------------------------------------- |
| Spatial harmonics     | Organization across neural populations       |
| Dynamical modes       | Evolution of collective activity             |
| Temporal oscillations | Rhythmic changes over time                   |
| Phase coupling        | Coordination between oscillatory populations |
| Neural manifolds      | Geometry of accessible population states     |

I would retain all five as analytical possibilities rather than assume harmonics alone explain cognition.

## **7. Memory as a constraint on future dynamics**

Instead of defining memory solely as stored content, define it operationally through its effect on future computation.

Let an experience \\(e\\) modify the system:

\\[ X^+=\mathcal L_e(X^-) \\]

The resulting system responds differently to a subsequent input:

\\[ \Phi\_\tau(X^+,u) \ne \Phi\_\tau(X^-,u) \\]

where \\(\Phi\_\tau\\) is the evolution operator over duration \\(\tau\\).

For that difference to constitute functional memory, it must preserve information about the experience and influence an appropriate subsequent computation.

This permits multiple physical memory mechanisms.

| Mechanism                       | Primary carrier                     |
| ------------------------------- | ----------------------------------- |
| Persistent activity             | \\(z\\)                             |
| Transient synaptic memory       | \\(S\\)                             |
| Long-term learned structure     | \\(W\\)                             |
| Context-dependent accessibility | \\(m,S,z\\)                         |
| Distributed memory              | Relationships across the full state |

A representation can disappear from current activity while remaining recoverable through the configuration of the system.

\\[ \Psi_z(z_t)\not\approx q \\]

but:

\\[ \Psi_z\bigl(\Phi\_\tau(X_t,u\_\*)\_z\bigr) \approx q \\]

Here \\(u\_\*\\) is a content-neutral stimulus, and \\(\Phi\_\tau(\cdot)\_z\\) denotes the resulting fast activity.

This is a mathematical distinction between active expression and latent accessibility.

## **8. Perception, imagination and dreaming**

These processes can be modeled using the same underlying dynamics, with different sources and regulation of activity.

Shared representational mechanisms operating under different dynamical conditions.

### **Perception**

External sensory input substantially constrains the resulting state:

\\[ \dot X=F(X,u\_{\mathrm{sensory}}) \\]

### **Imagination**

Internally generated activity recruits representational populations, with little or no corresponding external sensory input:

\\[ \dot X=F(X,0) \\]

The initial state and ongoing regulatory dynamics influence which representations are constructed.

### **Dreaming**

The system continues generating activity under altered physiological conditions:

\\[ dX= F(X,u\_{\mathrm{sleep}};m\_{\mathrm{sleep}})\\,dt+ Q\_{\mathrm{sleep}}(X)\\,dB_t \\]

Sleep involves changes in neuromodulation, sensory coupling, network dynamics and cognitive regulation.

Dreaming is not necessarily the replay of previously stored representations. It can involve novel combinations of learned information.

Research supports substantial overlap between visual imagery and perception, while dream research identifies cortical activity associated with reported dream experience.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed+1



The proposed equations unify their computational description, not their entire biological physiology.

## **9. Attention as effective causal influence**

Rather than defining attention as an explicit stack of representations, define it through the selective influence of information on ongoing computation.

For a representation \\(q_i\\), consider a controlled intervention that changes its content while preserving unrelated information.

Define its causal influence on future output \\(Y\\):

\\[ \mathcal I_i(\tau)= \mathbb E\left[ d\left( Y\_{t+\tau}^{do(q_i=a)}, Y\_{t+\tau}^{do(q_i=b)} \right) \right] \\]

where \\(d\\) measures the difference between the resulting outputs.

An attentional mechanism may increase the influence of selected information relative to competing information.

\\[ \mathcal I_i(\tau)> \mathcal I_j(\tau) \\]

Possible physical implementations include changes in:

- Neural gain.
- Inhibition.
- Effective connectivity.
- Synaptic accessibility.
- Phase coordination.
- Population recruitment.

This formulation does not require attention to be a separate memory carrier.

It also distinguishes high neural activation from high computational relevance. A weakly expressed representation could have considerable causal influence.

## **10. Thinking as endogenous representational transformation**

This is the central concept.

Define thought at the population level as a sequence of causally connected representational transformations:

\\[ q_0\rightarrow q_1\rightarrow q_2 \rightarrow\cdots \\]

Each representation arises through the evolution of the underlying physical state:

\\[ X\_{t+\Delta}=\Phi\_\Delta(X_t,u) \\]

\\[ q\_{t+\Delta}=\Psi(X\_{t+\Delta}) \\]

For internally generated thought, no new content-bearing external input is required:

\\[ u=0 \\]

Consequently:

\\[ \boxed{ q\_{t+\Delta}= \Psi\left(\Phi\_\Delta(X_t,0)\right) } \\]

However, spontaneous activity alone does not constitute meaningful reasoning.

For structured cognition, the transformations must preserve and manipulate relevant relationships.

Conceptual trajectory of endogenous computation. Alternative trajectories may correspond to competing associations or interpretations.

For a meaningful macro-level computational description, we would like:

\\[ \Psi(\Phi\_\Delta(X,u)) \approx f(\Psi(X),u) \\]

This is an approximate closure condition.

If it holds across different microscopic configurations representing the same information, then the population-level representation supports a reusable computational operation.

If it does not hold, additional state variables or contextual information may be necessary.

**Thinking, in this formulation, is not the representation itself. It is the structured evolution and transformation of representations.**

## **11. Stability without stagnation**

A cognitive system must satisfy two apparently competing requirements:

1. Preserve relevant information despite perturbations.
2. Transform that information when computation requires it.

For an irrelevant perturbation \\(\delta X\\), we want:

\\[ d\left( \Psi(\Phi\_\tau(X+\delta X)), \Psi(\Phi\_\tau(X)) \right) \leq\epsilon \\]

For a relevant computational intervention \\(v\\), we want:

\\[ \Psi(\Phi\_\tau(X,v)) \approx f_v(\Psi(X)) \\]

This suggests that stability should be defined relative to represented content and computational objectives, rather than simply minimizing changes in neural activity.

Possible mechanisms include attractors, transient trajectories, metastable states, synaptic reactivation and dynamically regulated subspaces.

None is assumed to be universally necessary.

## **12. Metacognition and recursive thought**

To address the original *I think, therefore I am* question, the system must potentially represent aspects of its own computational state.

Define:

\\[ q\_{\mathrm{meta}}(t)= \Psi\_{\mathrm{meta}}(X\_{t-\Delta:t}) \\]

This representation might encode:

- Uncertainty about a conclusion.
- Whether a memory is accessible.
- Whether an ongoing computation is succeeding.
- Whether an alternative computation should be initiated.

The representation must then influence subsequent dynamics:

\\[ X\_{t+\Delta} = \Phi\_\Delta(X_t,u) \\]

where intervening on the physical realization of \\(q\_{\mathrm{meta}}\\) changes the future computation.

The meta-representation is not an external observer. It is part of the system being observed and regulated.

This provides a possible functional account of self-monitoring and recursive cognition. It does not explain why those processes produce subjective experience or establish a complete theory of consciousness.

## **13. Consolidated mathematical framework**

The complete conceptual formulation can be reduced to five mathematical objects.

**Physical state**

\\[ X=(z,S,W,m) \\]

**Effective connectivity**

\\[ C=A\odot(W+S)\odot G(X) \\]

**Adaptive dynamics**

\\[ dX=F\_\theta(X,u)\\,dt+ Q\_\theta(X)\\,dB_t \\]

**Collective representation**

\\[ q_t=\Psi(X\_{t-\Delta:t}) \\]

**Endogenous computation**

\\[ q\_{t+\tau}= \Psi(\Phi\_\tau(X_t,0)) \\]

In the final expression, Ψ is evaluated on the trajectory generated by the evolution operator when temporal history is required.

Everything else is a candidate functional property of this system.

| Cognitive property | Mathematical interpretation                               |
| ------------------ | --------------------------------------------------------- |
| Representation     | Functionally meaningful collective state                  |
| Memory             | Experience-dependent modification of future dynamics      |
| Context            | State-dependent transformation of computation             |
| Attention          | Selective causal influence                                |
| Working memory     | Temporarily maintained computational accessibility        |
| Imagination        | Endogenous construction of representations                |
| Dreaming           | Endogenous dynamics under sleep physiology                |
| Reasoning          | Structured composition of transformations                 |
| Decision           | Selection among competing outcomes                        |
| Metacognition      | Causally effective representation of internal computation |
| Learning           | Persistent modification of the dynamical system           |

## **14. What would actually validate this concept?**

The framework is broad enough that it needs falsifiable hypotheses to become a scientific theory.

| Hypothesis                | Required evidence                                                                    |
| ------------------------- | ------------------------------------------------------------------------------------ |
| Collective representation | Distributed activity encodes information beyond individual units                     |
| Functional modes          | Intervening on identified modes changes specific computations                        |
| Dynamic accessibility     | Latent information can be reactivated without supplying its identity                 |
| Population specialization | Distinct populations develop measurable computational roles                          |
| Regulatory coordination   | One population changes another's computation without carrying its content            |
| Endogenous construction   | New representations arise without new content-bearing input                          |
| Compositional thought     | Internally constructed results causally participate in later operations              |
| Metacognition             | Internal-state representations regulate subsequent computation                       |
| Harmonic contribution     | Spectral or phase structure provides benefits beyond matched nonoscillatory controls |

For the harmonic hypothesis specifically, I would compare:

- Spatial harmonic decomposition.
- Jacobian-derived dynamical modes.
- PCA and learned nonlinear manifolds.
- Random orthogonal bases.
- Phase-scrambled activity.
- Matched nonoscillatory dynamics.

A harmonic description is valuable only if it explains, predicts or causally contributes to computation beyond these alternatives.

Simply being able to decompose neural activity into harmonics is not enough. Almost any finite-dimensional signal can be decomposed into an appropriate basis.

## **15. Core research literature**

| Publication                                                                              | Relevance                                        |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Vyas et al., 2020: Computation Through Neural Population Dynamics                        | General mathematical foundation                  |
| Atasoy et al., 2016: Human brain networks function in connectome-specific harmonic waves | Structural harmonic modes                        |
| Glomb et al., 2021: Functional harmonics                                                 | Multiscale functional organization               |
| Schmitt et al., 2017: Thalamic amplification of cortical connectivity                    | Regulation without content transmission          |
| Halassa and Kastner, 2017: Thalamic functions in distributed cognitive control           | Population-level coordination                    |
| Stokes, 2015: Activity-silent working memory                                             | Dynamic and latent representations               |
| Dijkstra et al., 2019: Shared Neural Mechanisms of Visual Perception and Imagery         | Internally generated representations             |
| Siclari et al., 2017: The neural correlates of dreaming                                  | Neural activity associated with dream experience |

## **16. Implications for Nagare**

I think this provides a potentially important extension to our existing research direction.

Previously, we were primarily investigating:

\\[ \text{Adaptive local interactions} \rightarrow \text{Emergent computation} \\]

The expanded research hypothesis is:

\\[ \begin{aligned} &\text{Adaptive local interactions}\\\ &\quad\downarrow\\\ &\text{Collective population dynamics}\\\ &\quad\downarrow\\\ &\text{Functional representations}\\\ &\quad\downarrow\\\ &\text{Interpopulation coordination}\\\ &\quad\downarrow\\\ &\text{Endogenous representational transformations} \end{aligned} \\]

These are research targets, not necessarily sequential architectural layers.

I would not introduce explicit prefrontal, thalamic or hippocampal modules. Nor would I immediately reintroduce complex-valued oscillatory neurons.

Instead, I would investigate whether multiple interacting populations, potentially with heterogeneous dynamics and timescales, develop useful collective computational organization.

Our earlier phase-based experiments investigated how phase could encode information. This framework investigates whether **collective dynamical organization itself constitutes a computational representation**.

Those are substantially different hypotheses.

## **Final consolidated definition**

> Cognition is the adaptive, context-dependent transformation of distributed representations through recurrent, multiscale neural population dynamics. Learned connectivity constrains possible representations; transient activity and synaptic configurations determine their current accessibility; regulatory interactions determine their causal influence; and endogenous evolution enables the construction, maintenance and transformation of information without requiring continuous external input.

I would call this research direction **Multiscale Adaptive Population Dynamics (MAPD)**, although the name is provisional.

The neuroscience foundations are established to varying degrees. The unified equations, causal definitions and proposed connection to Nagare are our synthesis, not a validated biological theory. This was a targeted literature review rather than an exhaustive systematic review.

The central unresolved question is whether such a system can develop representations that are not merely decodable, but **causally reusable in subsequent internally generated computation**.

That is the mathematical property I would pursue above everything else.