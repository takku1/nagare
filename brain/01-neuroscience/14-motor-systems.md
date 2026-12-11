# Motor systems

## Hierarchy

| Level | Structures | Role |
|---|---|---|
| goals and plans | prefrontal cortex, premotor cortex, supplementary motor area (SMA), posterior parietal cortex | what to do, sequences, sensorimotor transformations |
| commands | primary motor cortex (M1) | descending commands to spinal circuits |
| selection and vigor | basal ganglia | which action, how vigorously (`08-basal-ganglia.md`) |
| calibration and timing | cerebellum | prediction, error correction, timing (`10-cerebellum.md`) |
| execution | brainstem, spinal cord | reflexes, rhythms, motor neurons |
| effectors | motor units: one motor neuron + the muscle fibres it innervates | force via recruitment (size principle) and rate |

## Spinal circuits

- **Reflexes:** stretch reflex (monosynaptic: spindle → motor neuron), withdrawal reflex, reciprocal inhibition of antagonists.
- **Central pattern generators (CPGs):** spinal networks generate rhythmic locomotion without brain input or sensory feedback (cats on a treadmill after spinal transection; Brown 1911; Grillner). Half-centre oscillators: two mutually inhibiting populations alternate. Also breathing (pre-Bötzinger), chewing, swimming in lamprey and tadpole.
- **Corticospinal tract:** ~1 million axons per side; in primates some connect directly to motor neurons for fine finger control.

## Motor cortex

- **Somatotopy:** the motor homunculus (Penfield), coarse and overlapping.
- **Population coding of direction:** single M1 neurons are broadly tuned to movement direction; the population vector predicts it (Georgopoulos et al. 1986).
- **Dynamical systems view:** M1 population activity during reaching follows low-dimensional rotational dynamics, with preparation setting an initial condition that the dynamics then unfold (Churchland et al. 2012; Shenoy, Sahani & Churchland 2013) [LIT]. Preparatory activity lives in an output-null subspace that does not move the muscles.
- **Brain–computer interfaces** decode M1 activity to drive cursors, robotic arms and speech synthesizers.

## Theories of motor control

| Idea | Content |
|---|---|
| **internal models** | forward models predict sensory consequences of commands; inverse models compute commands for a desired outcome (Wolpert, Ghahramani & Jordan 1995) |
| **efference copy / corollary discharge** | a copy of the command cancels predicted self-generated input (why the world does not jump during saccades) |
| **optimal feedback control** | the brain minimizes a cost (effort plus error), correcting only task-relevant deviations: the "minimum intervention principle" (Todorov & Jordan 2002) |
| **Bayesian integration** | priors and noisy feedback combine optimally (Körding & Wolpert 2004) |
| **motor synergies** | the nervous system controls a few coordinated muscle patterns rather than each muscle (Bernstein's degrees-of-freedom problem) |
| **speed–accuracy trade-off** | Fitts' law: movement time grows with log(distance / target width) |

## Motor learning

Fast error-based adaptation (cerebellum), slower use-dependent and reinforcement learning (basal ganglia, M1), and explicit strategy (prefrontal). Adaptation shows multiple timescales: a fast process that learns and forgets quickly plus a slow one that retains (Smith, Ghazizadeh & Shadmehr 2006):
$$x_f(n+1)=A_fx_f(n)+B_fe(n),\quad x_s(n+1)=A_sx_s(n)+B_se(n),\quad x=x_f+x_s,$$
with $A_f<A_s$ and $B_f>B_s$. This explains savings and spontaneous recovery [LIT].

## Modeling notes

Half-centre and coupled-oscillator CPG models; linear dynamical systems fitted to M1 (jPCA); optimal control (LQG); RNNs trained on reaching reproduce M1-like rotational dynamics (Sussillo et al. 2015).
