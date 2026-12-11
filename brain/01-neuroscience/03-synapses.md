# Synapses

## What it is

The junction where one neuron influences another. Two kinds:

| | Chemical synapse | Electrical synapse (gap junction) |
|---|---|---|
| mechanism | transmitter released into a ~20 nm cleft, binds receptors | direct ion flow through connexin channels |
| delay | ~0.5–1 ms | ~0.1 ms |
| direction | one-way | usually two-way |
| sign | excitatory or inhibitory, set by transmitter and receptor | follows the voltage difference |
| plastic | strongly | modestly |
| where | most of the brain | inhibitory interneuron networks, inferior olive, retina; promotes synchrony |

## How chemical transmission works

1. A spike reaches the terminal; voltage-gated Ca²⁺ channels open.
2. Ca²⁺ triggers vesicle fusion (SNARE proteins, synaptotagmin). Release is **probabilistic**: a cortical synapse releases on perhaps 10–50% of spikes.
3. Transmitter binds postsynaptic receptors:
   - **ionotropic** (ligand-gated channels): fast, ms (AMPA, NMDA, GABA-A, nicotinic);
   - **metabotropic** (G-protein coupled): slow, 100 ms to minutes; change excitability, release and plasticity rather than carrying the signal (mGluR, GABA-B, all dopamine, most serotonin, adrenergic and muscarinic receptors).
4. Transmitter is cleared by reuptake, enzymes or diffusion.

**NMDA receptor: a molecular AND gate.** It passes current only when glutamate is bound *and* the membrane is already depolarized (which removes a Mg²⁺ block). That makes it a coincidence detector for pre- and postsynaptic activity, and its Ca²⁺ influx is the trigger for most Hebbian plasticity [LIT].

## Short-term plasticity (ms to s)

Synaptic strength changes with recent use:

- **Depression:** vesicles run out, so repeated spikes produce smaller responses (high-release-probability synapses).
- **Facilitation:** residual Ca²⁺ raises release probability, so responses grow (low-release-probability synapses).

The Tsodyks–Markram model (1997) captures both with a resource $x$ and a utilization $u$:

$$\dot x=\frac{1-x}{\tau_D}-u\,x\,\delta(t-t_{\text{sp}}),\qquad \dot u=\frac{U-u}{\tau_F}+U(1-u)\,\delta(t-t_{\text{sp}}),\qquad \text{efficacy}\propto u\,x.$$

**Computational roles** [LIT] (Abbott & Regehr 2004): gain control, temporal filtering (depressing synapses respond to changes, facilitating ones to sustained bursts), adaptation, and **activity-silent working memory**: an item can be held for ~1 s in elevated $u$ with no persistent firing (Mongillo, Barak & Tsodyks 2008) [LIT].

## Long-term plasticity (minutes to lifetime)

- **LTP / LTD:** lasting increases or decreases in strength, triggered by Ca²⁺ level (high → LTP, moderate → LTD).
- **STDP:** pre-before-post within ~20 ms strengthens; post-before-pre weakens (Bi & Poo 1998; Markram et al. 1997).
- **Early vs late phase:** early LTP (≈1 h) uses existing proteins; late LTP needs protein synthesis and gene expression. **Synaptic tagging and capture**: a weakly stimulated synapse sets a tag that captures proteins made in response to strong stimulation elsewhere on the cell (Frey & Morris 1997), linking events minutes apart.

Details in `17-learning-and-plasticity.md`.

## Other synaptic features

- **Retrograde signals:** endocannabinoids and nitric oxide travel post → pre and suppress or enhance release.
- **Presynaptic modulation:** receptors on terminals let neuromodulators change release probability without changing the postsynaptic cell.
- **Silent synapses** with only NMDA receptors can be "unsilenced" by inserting AMPA receptors: a structural route to new connections.
- **Synapse count and turnover:** in adult cortex a fraction of dendritic spines appear and disappear daily; learning stabilizes some (Holtmaat & Svoboda 2009) [LIT].

## Modeling notes

A biological synapse is a small dynamical system with state, not a single weight. A compact model synapse carries:

| Variable | Meaning | Model |
|---|---|---|
| $w_{ij}$ | long-term strength | plasticity rules (`03-math-models/04-plasticity-rules.md`) |
| $d_{ij}$ | conduction + synaptic delay | delay term $s_j(t-d_{ij})$ |
| $u_{ij},x_{ij}$ | short-term facilitation and depression | Tsodyks–Markram |
| $e_{ij}$ | eligibility / tag | three-factor rules, synaptic tagging and capture |
| receptor mix | which modulators affect it and how | gain and plasticity factors per receptor |

Transmission then reads $I_{ij}(t)=w_{ij}\,u_{ij}x_{ij}\,s_j(t-d_{ij})$. Equations for conductances, NMDA voltage dependence, stochastic release and short-term plasticity are in `03-math-models/03-synapse-models.md`.
