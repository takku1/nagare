# Formal models of perceptual organization

Six families, from quantitative laws to dynamics. All [K].

## 1. Quantitative grouping laws

**Pure distance law** (Kubovy & Wagemans 1995; Kubovy, Holcombe & Wagemans 1998). Dot lattices are perceived as rows along one of several vectors $\mathbf a, \mathbf b, \dots$ The odds of seeing organization $\mathbf b$ rather than the shortest, $\mathbf a$:

$$\ln\frac{p(\mathbf b)}{p(\mathbf a)} = -\alpha\left(\frac{\lVert\mathbf b\rVert}{\lVert\mathbf a\rVert} - 1\right)$$

The attraction depends only on *relative* distance (a Weber-like form), not on lattice angle or absolute scale. $\alpha$ varies across observers.

**Additivity** (Kubovy & van den Berg 2008). Proximity and similarity add in log-odds:

$$\ln\frac{p(\mathbf b)}{p(\mathbf a)} = -\alpha(v_b - 1) + \beta\,\Delta s$$

Here $v_b = \lVert\mathbf b\rVert/\lVert\mathbf a\rVert$ and $\Delta s$ is the feature-similarity difference. This answers the classical complaint that the laws had no rule of combination.

## 2. Contour integration and association fields

**Association field** (Field, Hayes & Hess 1993). Gabor elements aligned along a smooth path are found among random elements. Detection falls as the path angle between neighbours rises above about 30°, and falls sharply after 60°.

Linking strength between two edge elements at relative position $(d, \theta)$ with orientations $\phi_1, \phi_2$ is high when they are **co-circular** (tangent to a common circle) and close:

$$w_{12} \propto \exp\!\Big(-\frac{d^2}{2\sigma_d^2}\Big)\exp\!\Big(-\frac{(\phi_1 + \phi_2 - 2\theta)^2}{2\sigma_c^2}\Big)$$

The co-circularity term is one standard form (Parent & Zucker 1989; Geisler et al. 2001). It matches long-range horizontal connections in V1 that link cells with similar orientation preferences (Bosking et al. 1997).

**Ecological statistics** (Geisler, Perry, Super & Gallogly 2001; Elder & Goldberg 2002). Measured edge co-occurrence in natural images predicts human contour grouping. The Gestalt laws are approximately the statistics of the world: good continuation is a likelihood.

## 3. Simplicity vs likelihood (Prägnanz formalized)

| Principle | Statement | Formal form |
|---|---|---|
| **Simplicity** (Hochberg & McAlister 1953; Leeuwenberg 1969, structural information theory) | perceive the interpretation with the shortest description | $\arg\min_h L(h) + L(D \mid h)$ |
| **Likelihood** (Helmholtz; Pomerantz & Kubovy 1986) | perceive the most probable world state | $\arg\max_h p(h)\,p(D \mid h)$ |

**Equivalence** (Chater 1996). With code lengths set to $L = -\log_2 p$ (Shannon; Kolmogorov / minimum description length), the two principles pick the same interpretation, so Prägnanz *is* Bayesian inference with a simplicity prior. Van der Helm (2000) argues they differ when descriptions are restricted to structural regularities. [DEBATED]

**Bayesian contour grouping** (Feldman 2001; Feldman & Singh 2005). Successive turning angles follow a von Mises distribution centred at 0, and a contour is accepted when its likelihood beats a random-placement model. This gives "good continuation" a quantitative threshold.

## 4. Grouping as partition

**Normalized cut** (Shi & Malik 2000). Elements are nodes with affinities $w_{ij}$, and the graph is split into $A, B$ by minimizing

$$\mathrm{Ncut}(A,B) = \frac{\mathrm{cut}(A,B)}{\mathrm{assoc}(A,V)} + \frac{\mathrm{cut}(A,B)}{\mathrm{assoc}(B,V)}$$

The relaxed solution is the second eigenvector of $D^{-1/2}(D - W)D^{-1/2}$ (spectral clustering). Grouping by several cues means building $W$ from them, e.g. $w_{ij} = \exp(-\lVert x_i - x_j\rVert^2/\sigma_x^2 - \lVert f_i - f_j\rVert^2/\sigma_f^2)$.

**Markov random fields / Ising.** Each element has a label $s_i$ (figure or ground, group identity). The energy is

$$E(s) = -\sum_{i<j} J_{ij}\,s_i s_j - \sum_i h_i s_i$$

Figural cues enter as the local fields $h$ and grouping cues as the couplings $J$. Organization is the energy minimum: Köhler's minimum principle, made precise (`raw/koehler-1920-...`:524–529).

## 5. Dynamics: organization as attractor

- **Hopfield networks** (Hopfield 1982). A symmetric $W$ gives a Lyapunov energy. Completion from partial input (amodal completion, closure) is relaxation into a stored attractor.
- **Multistability models.** Two populations $r_1, r_2$ with mutual inhibition $\beta$, adaptation $a_i$ and noise $n_i$:

$$\tau \dot r_i = -r_i + f(I_i - \beta r_j - g a_i + n_i), \qquad \tau_a \dot a_i = -a_i + r_i$$

The dynamics give oscillation when adaptation is strong and noise-driven switching between attractors when it is weak. Fitting the gamma-shaped dominance durations and Levelt's propositions puts the visual system near the boundary between the two (Moreno-Bote, Rinzel & Rubin 2007; Shpiro et al. 2009).
- **Binding by synchrony** (von der Malsburg 1981; Gray & Singer 1989). Grouped elements fire in synchrony, and segregated groups desynchronize. The temporal-correlation hypothesis is [DEBATED]; Shadlen & Movshon (1999) found it unnecessary and unsupported. An oscillator model is LEGION (Wang & Terman 1995).
- **Border-ownership circuits** (Craft et al. 2007; Zhaoping 2005). Grouping cells pool edge signals on a convex arc and feed back, assigning ownership through recurrent loops within one feedforward-plus-feedback cycle.

## 6. Isomorphism, re-read

Literal spatial isomorphism (Köhler) is false: cortical fields are not shaped like the percept. The surviving form is **second-order isomorphism** (Shepard & Chipman 1970): similarity *relations* among representations mirror similarity relations among the things represented. It is measured by **representational similarity analysis** (RSA; Kriegeskorte, Mur & Bandettini 2008): correlate the representational dissimilarity matrix (RDM) of brain or model states with that of the stimuli or task.

$$\text{isomorphism score} = \rho_{\text{Spearman}}\big(\mathrm{RDM}_{\text{model}},\; \mathrm{RDM}_{\text{task}}\big)$$

## Summary

| Gestalt idea | Formalization |
|---|---|
| proximity, similarity | log-odds additive attraction functions |
| good continuation | co-circularity association field; von Mises turning-angle likelihood |
| Prägnanz | minimum description length, equivalent to Bayes with a simplicity prior |
| grouping | graph partition (normalized cut, spectral) |
| figure–ground, closure | MRF/Ising energy minimum; Hopfield relaxation |
| multistability | mutual inhibition + adaptation + noise near a bifurcation |
| binding | synchrony [DEBATED], or grouping-cell feedback |
| isomorphism | second-order isomorphism, measured by RSA |
