# Attention: selection, interference, control

Attention is the set of processes that give some information priority over other information in processing, memory and action. It is not one mechanism; the effects below dissociate.

## 1. Where selection happens

| Theory | Claim | Key evidence |
|---|---|---|
| Early selection (Broadbent 1958) | a filter on physical features before meaning | dichotic listening: little is reported from the unattended ear (Cherry 1953) |
| Attenuation (Treisman 1964) | the unattended channel is weakened, not blocked | your own name breaks through (Moray 1959); meaning follows across ears |
| Late selection (Deutsch & Deutsch 1963) | everything reaches meaning; selection happens at response | semantic priming from unattended words [DEBATED] |
| Load theory (Lavie 1995) | selection is early under high perceptual load, late under low load | flanker interference disappears under high load |

Load theory resolves much of the debate: the locus of selection depends on spare capacity. [K]

## 2. Interference paradigms

**Stroop** (Stroop 1935). Naming the ink colour of an incongruent colour word is much slower than naming colour patches; Experiment 2 is reported as roughly 63 s vs 110 s per 100 items [K]. Reading the word is barely affected by the ink. The effect is asymmetric: the more practised pathway (reading) interferes with the less practised one (colour naming). Cattell (1886) had already found that words are read faster than colours are named. [V: `raw/cattell-...`] Review: MacLeod (1991).

**Model** (Cohen, Dunbar & McClelland 1990). A parallel distributed processing (PDP) network with a word pathway and a colour pathway; the word pathway has stronger weights from more practice. *Task-demand units* add top-down bias to the task-relevant pathway. Its output:
- interference and facilitation asymmetries;
- speed-of-processing effects without a serial order.

Control is the biasing of competition. [K]

**Flanker** (Eriksen & Eriksen 1974). Incompatible flanking letters slow the response to a central target; spatial attention has a minimum width (the "zoom lens"). **Simon effect:** the irrelevant location of the stimulus primes the spatially matching response. [K]

**Conflict adaptation** (Gratton et al. 1992). Interference is smaller after an incongruent trial. The **conflict-monitoring model** (Botvinick et al. 2001) measures conflict as the Hopfield energy between competing response units, $E = -\sum_{i\ne j} w_{ij} a_i a_j$, and raises control in proportion to it. [K; the interpretation is DEBATED: feature-repetition confounds]

## 3. Limits in time

**Attentional blink** (Raymond, Shapiro & Arnell 1992). Rapid serial visual presentation (RSVP) runs at about 10 items/s. Report of a second target (T2) is impaired 200–500 ms after the first (T1), with **lag-1 sparing**: T2 immediately after T1 is often spared. Accounts:
- **two-stage bottleneck** (Chun & Potter 1995): consolidating T1 into working memory is capacity-limited;
- **boost-and-bounce** (Olivers & Meeter 2008): a distractor after T1 triggers inhibition;
- **episodic simultaneous type, serial token** (Wyble, Bowman & Nieuwenstein 2009): T1's encoding into a working-memory token is protected by suppressing new input.

The blink shrinks when no distractor follows T1 [K]. So the blink is about *protecting an encoding in progress* from new input.

**Psychological refractory period (PRP)** (Telford 1931; Pashler 1994). Two tasks with stimulus onset asynchrony (SOA). The central-bottleneck model says response selection is serial:

$$RT_2 = \max(A_1 + B_1,\; \mathrm{SOA} + A_2) + B_2 + C_2 - \mathrm{SOA}$$

$A$ is the perceptual stage, $B$ central and $C$ motor. Prediction: at short SOA, $RT_2$ falls with slope −1 as SOA grows, and $RT_2$ is flat at long SOA. Lengthening $A_2$ is absorbed at short SOA ("slack"); lengthening $B_2$ adds at every SOA. These locus-of-slack predictions are confirmed. [K]

## 4. Control of task set

**Task switching** (Jersild 1927; Rogers & Monsell 1995; Monsell 2003):
- **Switch cost:** a switch trial is slower than a repeat trial.
- It shrinks with preparation time but leaves a **residual cost** even after long preparation.
- **Mixing cost:** repeat trials in mixed blocks are slower than pure blocks.
- **Task-set inertia** (Allport et al. 1994): the previous set persists and interferes.
- **Backward inhibition** (Mayr & Keele 2000): returning to a task left recently (ABA) costs more than to one left longer ago (CBA).

**Inhibition and stopping.** The stop-signal task (Logan & Cowan 1984) is modelled as a race between independent go and stop processes:

$$P(\text{respond} \mid \text{stop signal at SSD}) = P(T_{go} < \mathrm{SSD} + \mathrm{SSRT})$$

The stop-signal reaction time (SSRT, about 200 ms) is estimated by the integration method. Inhibition here is *withholding*, which is distinct from the *suppression of representations* in retrieval-induced forgetting (Anderson et al. 1994), where the inhibitory account is [DEBATED]. [K]

## 5. Search and binding

**Visual search** (Treisman & Gelade 1980):
- Feature targets pop out (flat RT vs set size).
- Conjunction targets give slopes of about 20–30 ms/item when present and about twice that when absent.
- **Feature integration theory:** binding features into objects needs focused attention. Without it, **illusory conjunctions** appear (Treisman & Schmidt 1982).

**Guided search** (Wolfe 1994; 2021) replaces the serial/parallel split with a priority map: bottom-up salience plus top-down feature weights. Slopes form a continuum. [K]

**Theory of visual attention (TVA)** (Bundesen 1990). The processing rate at which object $x$ is categorized as $i$:

$$v(x,i) = \eta(x,i)\,\beta_i\,\frac{w_x}{\sum_{z\in S} w_z}, \qquad w_x = \sum_{j\in R} \eta(x,j)\,\pi_j$$

- $\eta$ = sensory evidence, $\beta_i$ = category bias, $\pi_j$ = pertinence;
- items race into a visual short-term memory of about $K \approx 4$ slots;
- *filtering* = the weights $w$; *pigeonholing* = the biases $\beta$.

TVA fits whole report and partial report quantitatively and is the standard formal model of selection. Its neural version is NTVA (Bundesen et al. 2005). [K]

**Biased competition** (Desimone & Duncan 1995). Objects compete for representation, and a top-down template biases the competition. This is the neural counterpart of TVA's weights. [K]

## 6. Failures of awareness without attention

- **Inattentional blindness** (Mack & Rock 1998; Simons & Chabris 1999): an unexpected salient object goes unreported in about 50% of observers.
- **Change blindness** (Rensink et al. 1997): large changes across a brief interruption go unnoticed without focused attention.

Both show that what is *available* in the input is not what is *held*. [K]

## 7. Arousal and performance

**Yerkes–Dodson** (1908). Mice learning a brightness discrimination with shock learned fastest at an *intermediate* shock strength. The optimum shifted lower as the discrimination got harder:

> *"an intermediate range of intensity of stimulation proved to be most favorable to the acquisition of a habit"* (`raw/yerkes-dodson-1908-strength-of-stimulus.txt`:74)

and the difficulty manipulation is at :86. The later "inverted-U of arousal and performance" generalization goes beyond the original data (Teigen 1994). [V for the original; the generalization is DEBATED]

## Summary of principles

1. Selection is competition biased by goals (TVA, biased competition, the Stroop PDP model).
2. Capacity limits are central and serial for response selection (PRP) and for consolidation into working memory (attentional blink).
3. Interference grows with the strength of the irrelevant pathway (practice asymmetry).
4. Control has costs and inertia: task sets persist, switching takes time, and stopping is a race.
5. Binding needs attention (feature integration theory, illusory conjunctions).
