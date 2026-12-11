# Decision dynamics: accumulation, speed–accuracy, choice number

All [K].

## 1. Sequential sampling

**SPRT** (Wald 1947): accumulate the log-likelihood ratio until it crosses ±A. This minimizes the expected number of samples for a given error rate, and it is optimal for two hypotheses with stationary evidence.

**Drift-diffusion model (DDM;** Ratcliff 1978):

$$dx = v\,dt + s\,dW$$

with absorbing bounds at 0 and a, starting point z, and non-decision time T_er.

**Closed forms** for an unbiased start (z = a/2) and s = 1:

- P(correct) = 1 / (1 + e^{−va})
- E[decision time] = (a / 2v)·tanh(va / 2)
- The RT distribution is right-skewed; its first-passage density is a series (Feller 1968; Navarro & Fuss 2009 give fast evaluation).

**The full DDM** adds across-trial variability in drift (η), start point (s_z) and T_er (s_t). These explain slow errors (η) and fast errors (s_z).

**Signatures:**
- RT distributions are right-skewed;
- the mean and SD of RT rise together;
- harder stimuli shift the distribution and stretch its tail;
- under speed instructions the boundary a falls and errors increase.

**Neural evidence:** LIP neurons in monkeys ramp to a fixed level before the saccade (Roitman & Shadlen 2002); in humans the CPP EEG signal does the same (O'Connell et al. 2012).

## 2. Variants

| Model | Change | Explains |
|---|---|---|
| Race / LBA (Brown & Heathcote 2008) | independent accumulators for each option; ballistic | multi-alternative choice, analytic likelihood |
| Leaky competing accumulator (Usher & McClelland 2001) | leak λ + lateral inhibition β | primacy and recency of evidence; the leak–inhibition balance gives the DDM as a limit |
| Collapsing bounds / urgency (Cisek et al. 2009; Drugowitsch et al. 2012) | the boundary falls with time | optimal when the reward rate matters and difficulty is mixed |
| Attentional DDM (Krajbich et al. 2010) | drift weighted by fixation | value-based choice |
| 2DSD (Pleskac & Busemeyer 2010) | accumulation continues after the choice | confidence and changes of mind (Resulaj et al. 2009) |

## 3. Speed–accuracy tradeoff

- Raising the boundary gives slower and more accurate responses.
- **Optimal boundary for reward rate** (Bogacz et al. 2006): maximize RR = P(correct) / (DT + T_er + D_ITI). People are near-optimal but err toward caution.
- **Wickelgren (1977):** speed–accuracy curves are an exponential approach to an asymptote.

## 4. Hick–Hyman law

$$RT = a + b \log_2(n + 1)$$

for n equiprobable alternatives (Hick 1952; Hyman 1953 generalized it to the entropy H of the stimulus set). The rate is about 5–7 bits/s. The law follows from accumulator races (an SPRT with n hypotheses scales with log n; McMillen & Holmes 2006). Highly practised or compatible mappings flatten the slope.

## 5. Time perception and scalar timing

**Scalar property:** σ_t / t is constant (Gibbon 1977, scalar expectancy theory). This is Weber's law for time. Drift-diffusion timing models reproduce it (Simen et al. 2011).

## Summary of principles

1. Decisions integrate noisy evidence to a bound, so accuracy, speed and their tradeoff are set by the drift and the boundary.
2. Boundary height is a control parameter, set by urgency and reward rate.
3. Choice time grows with log(number of alternatives), that is, with information.
4. Integration with leak and inhibition gives order effects. A perfect integrator (λ = 0) is a special case.
5. Accumulation can continue after the choice, which grounds confidence and changes of mind.
6. The scalar property (Weber for magnitude, number and time) is general.
