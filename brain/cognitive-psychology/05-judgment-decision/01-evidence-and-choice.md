# Judgment and decision-making: evidence, commitment, bias

## 1. Sequential sampling

**Sequential probability ratio test (SPRT)** (Wald 1947). Accumulate the log-likelihood ratio $\Lambda_n = \sum_k \ln \frac{p(x_k\mid H_1)}{p(x_k\mid H_0)}$ and stop when it crosses $\pm a$. For given error rates, this minimizes the expected number of samples. [K]

**Drift-diffusion model (DDM)** (Ratcliff 1978; Ratcliff & McKoon 2008). Evidence follows $dx = v\,dt + s\,dW$, starting at $z$, with absorbing bounds at $0$ and $a$. With $s$ fixed:

$$P(\text{upper}) = \frac{1 - e^{-2vz/s^2}}{1 - e^{-2va/s^2}}, \qquad \mathbb E[T_d]\big|_{z=a/2} = \frac{a}{2v}\tanh\!\Big(\frac{va}{2s^2}\Big)$$

$$RT = T_d + T_{er}$$

The parameters map onto separate factors:
- drift $v$ ↔ stimulus quality;
- boundary $a$ ↔ speed–accuracy instructions;
- start point $z$ ↔ prior or payoff bias;
- $T_{er}$ ↔ encoding and motor time.

The full model adds trial-to-trial variability in $v$, $z$ and $T_{er}$, which explains fast errors (variable $z$) and slow errors (variable $v$). [K]

**Other accumulators:**
- **Race / LBA** (Brown & Heathcote 2008): independent linear ballistic accumulators.
- **Leaky competing accumulator** (Usher & McClelland 2001): $dx_i = [I_i - kx_i - \beta\sum_{j\ne i} x_j]\,dt + \sigma\,dW_i$.
- **Urgency signals** (Cisek et al. 2009): collapsing bounds.

The neural counterpart is ramping activity in LIP and FEF that rises to a threshold (Shadlen & Newsome 2001; Gold & Shadlen 2007). [K]

**Hick–Hyman law** (Hick 1952; Hyman 1953). Choice RT rises with the information in the stimulus: $RT = a + b\,H$, with $H = \log_2 n$ for $n$ equiprobable alternatives (Hick used $\log_2(n+1)$). [K]

**Confidence:**
- **Balance of evidence** (Vickers 1979).
- **Two-stage dynamic signal detection** (Pleskac & Busemeyer 2010): accumulation continues after the choice, so confidence can disagree with the choice and change-of-mind can happen (Resulaj et al. 2009).
- Metacognitive sensitivity is measured by meta-d′ (Maniscalco & Lau 2012); see `../consciousness/02-measures`. [K]

## 2. Choice under risk

**Expected utility** (von Neumann & Morgenstern 1944) is violated systematically:
- the Allais paradox;
- framing effects (Tversky & Kahneman 1981, the "Asian disease" problem).

**Prospect theory** (Kahneman & Tversky 1979; Tversky & Kahneman 1992):

$$v(x) = \begin{cases} x^\alpha & x \ge 0 \\ -\lambda(-x)^\beta & x < 0 \end{cases}, \qquad w(p) = \frac{p^\gamma}{(p^\gamma + (1-p)^\gamma)^{1/\gamma}}$$

1992 estimates: $\alpha = \beta = 0.88$, $\lambda = 2.25$, $\gamma = 0.61$ (gains) and $0.69$ (losses). This captures reference dependence, loss aversion, and the overweighting of small probabilities. [K]

**Description–experience gap** (Hertwig et al. 2004). When probabilities are learned from sampling, rare events are *under*weighted, the reverse of choices from description. [K]

## 3. Heuristics and biases

**Tversky & Kahneman (1974):**
- representativeness (base-rate neglect, the conjunction fallacy: "Linda");
- availability;
- anchoring and adjustment.

**Ecological rationality** (Gigerenzer et al. 1999). Simple heuristics (take-the-best, recognition) can match complex models in uncertain environments. Natural-frequency formats reduce base-rate neglect (Gigerenzer & Hoffrage 1995). [K]

**Bounded rationality** (Simon 1955): satisficing with limited search. **Resource-rational analysis** (Lieder & Griffiths 2020): biases as optimal use of limited computation. [K]

## 4. Bayesian models of cognition

- **Cue combination.** Estimates are combined by inverse-variance weighting, $\hat s = \sum_i w_i \hat s_i$ with $w_i = \sigma_i^{-2} / \sum_j \sigma_j^{-2}$. This holds for vision and touch (Ernst & Banks 2002). [K]
- **Predicting everyday quantities** (Griffiths & Tenenbaum 2006). People's predictions match Bayes with realistic priors. [K]
- **Critique** (Bowers & Davis 2012; Jones & Love 2011): flexible priors make Bayesian fits unfalsifiable unless the priors are measured independently. [DEBATED]

## 5. Commitment and its costs

- **Choice-induced preference change** (Brehm 1956). Choosing raises the value of the chosen option; the effect is partly an artifact (Chen & Risen 2010). [DEBATED]
- **Sunk cost** and **escalation of commitment** (Arkes & Blumer 1985).
- **Confirmation bias** (Wason 1960 2-4-6 task; Nickerson 1998): after committing, people seek evidence that agrees.
- **Speed–accuracy tradeoff**: committing early raises error; urgency lowers the bound over time.

All [K].

## Summary of principles

1. Decisions accumulate noisy evidence to a bound, and the bound sets the speed–accuracy tradeoff (SPRT is optimal; DDM fits behaviour and neurons).
2. Choice RT rises with the stimulus information in bits.
3. Valuation is reference-dependent, loss-averse, and distorts probabilities.
4. Many biases are efficient heuristics, or optimal under limited computation.
5. Multisensory estimates weight sources by their reliability.
6. Commitment changes later processing (confirmation, escalation, preference change).
