# Long-term memory: forgetting, order, organization, reconstruction

## 1. Forgetting curves

**Ebbinghaus (1885).** Ebbinghaus learned lists of nonsense syllables to one perfect recitation and relearned them after a delay. Savings $Q$ (see `00-foundations`):

| Delay | Savings % | Source line in `raw/ebbinghaus-1913-memory.txt` |
|---|---|---|
| 19 min | 58.2 | series I header 4421, value 4534 |
| 63 min | 44.2 | 4538 / 4728 |
| 525 min (8.75 h) | 35.8 | 4732 / 4879 |
| 1 day | 33.7 | 4883 / 5106 |
| 2 days | 27.8 | 5108 / 5329 |
| 6 days | 25.4 | 5331 / 5554 |
| 31 days | 21.1 | 5557 / 5984 |

The loss is steep at first and then very slow. Ebbinghaus fitted $b = 100k / ((\log t)^c + k)$. [V]

**Functional form.** Across datasets a **power function** $R(t) = a\,(1 + b t)^{-c}$ fits better than a single exponential (Wixted & Ebbesen 1991; Rubin & Wenzel 1996). A power law is what you get by averaging exponentials with different rates, so a group-level power law does not imply one at the individual level (Anderson & Tweney 1997). [K]

**Jost's law** (1897). Of two traces of equal strength, the older one decays more slowly and benefits more from repetition. This is the hallmark of consolidation, where a trace's state changes with age. [K]

**Ribot's law** (1881). Retrograde amnesia is temporally graded: recent memories are lost first. [K]

## 2. Interference

- **Retroactive inhibition** (Müller & Pilzecker 1900, *"rückwirkende Hemmung"*, section at `raw/mueller-pilzecker-1900-gedaechtniss-de.txt`:12351). Learning new material after the target impairs the target, most strongly soon after the original learning. The same work introduced **perseveration** of traces (*Perseverationstendenzen*, :12255) and the idea of **consolidation**. [V]
- **Proactive interference** (Underwood 1957). Prior lists drive most forgetting of a new list over 24 h; the more prior lists, the more forgetting. [K]
- **Similarity.** Interference rises with similarity between the cue–target associations: the A–B, A–C paradigm (McGeoch 1942; Osgood 1949 transfer surface). [K]
- **Fan effect** (Anderson 1974). The more facts are linked to a concept, the slower each one is retrieved. In ACT-R, activation is spread by $S_{ji} = S - \ln(\mathrm{fan}_j)$. [K]

**Principle:** forgetting is mainly cue overload and competition at retrieval. Raw decay plays a small role.

## 3. Serial position and order

**Serial position curve** (Murdock 1962): free recall shows primacy and recency.
- A 30-s filled delay removes recency and leaves primacy.
- Slower presentation improves primacy and leaves recency unchanged (Glanzer & Cunitz 1966).

That dissociation was the evidence for two stores. But **long-term recency** under continual distraction (Bjork & Whitten 1974) follows the ratio rule, recency ∝ log(IPI/RI), so recency is also a temporal-distinctiveness effect. [K]

**Lag-CRP** (Kahana 1996). After recalling item $i$, the next recall is most likely $i+1$, then $i-1$. There is a forward asymmetry, and the contiguity effect holds at every time scale. [K]

**Models of order:**

| Model | Mechanism | Core equation |
|---|---|---|
| **TCM** (Howard & Kahana 2002) | a drifting context vector; items bind to the context at study; a recalled item retrieves its context | $t_i = \rho_i t_{i-1} + \beta\, t^{IN}_i$, with $\rho_i = \sqrt{1 + \beta^2[(t_{i-1}\!\cdot t^{IN}_i)^2 - 1]} - \beta(t_{i-1}\!\cdot t^{IN}_i)$ keeping $\lVert t\rVert = 1$ |
| **SIMPLE** (Brown, Neath & Chater 2007) | items as points on a log-time axis; retrieval depends on discriminability | $\eta_{ij} = e^{-c\,\lvert\ln T_i - \ln T_j\rvert}$, $\;P(i) \propto 1/\sum_j \eta_{ij}$ |
| **Primacy model** (Page & Norris 1998) | activation gradient falling over positions; competitive queuing picks the strongest, then suppresses it | output = argmax, then inhibit |
| **Competitive queuing** (Houghton 1990; Grossberg 1978) | parallel planning layer + choice layer + self-inhibition after output | — |
| **SAM** (Raaijmakers & Shiffrin 1981) | search of associative memory: cue-dependent sampling, then recovery | $P_S(i\mid Q) = \frac{\prod_j S(Q_j,i)^{w_j}}{\sum_k \prod_j S(Q_j,k)^{w_j}}$ |

Errors in serial recall are mostly **transpositions to nearby positions** and **protrusions** (an item recalled in its position from the previous list). That points to position–item binding with a graded position code (Henson 1998). [K]

## 4. Chunking and organization

- **Chunk:** a unit formed from items already bound in LTM. Chess masters recall real positions far better than novices but random positions about equally (Chase & Simon 1973; Gobet & Simon 1996). [K]
- **Template theory** (Gobet & Simon 1996): chunks grow into templates with slots.
- **Compression** (Mathy & Feldman 2012): span measured in compressed units is about 3–4 chunks. Capacity is a limit on description length, not on raw item count. [K]
- **Subjective organization** (Tulving 1962) and **category clustering** (Bousfield 1953): recall imposes structure even on lists given in random order. [K]

## 5. Encoding, retrieval and the testing and spacing laws

- **Levels of processing** (Craik & Lockhart 1972). Semantic encoding beats shallow encoding. The concept is [DEBATED] because "depth" is hard to define independently.
- **Transfer-appropriate processing** (Morris, Bransford & Franks 1977). Memory depends on the match between processing at study and at test.
- **Encoding specificity** (Tulving & Thomson 1973). A cue works only if it was encoded with the target. **Context-dependent memory:** divers recalled better in the environment where they learned, land or underwater (Godden & Baddeley 1975).
- **Testing effect** (Roediger & Karpicke 2006). Retrieval practice beats restudy at long delays, even though restudy wins at short ones.
- **Spacing effect** (Ebbinghaus 1885; Cepeda et al. 2006 meta-analysis). Spaced practice beats massed. The optimal gap grows with the retention interval, at roughly 10–20% of it (Cepeda et al. 2008).

All [K].

## 6. Reconstruction

- **Bartlett (1932), *Remembering*.** Retelling "The War of the Ghosts" made the story shorter and more conventional and fitted it to the reteller's culture. Remembering is reconstruction by schema. [K, cited]
- **Misinformation** (Loftus & Palmer 1974). Post-event wording ("smashed" vs "hit") changes speed estimates and false reports of broken glass. [K]
- **DRM false memory** (Roediger & McDermott 1995). Studying associates of an absent lure gives recall and confident recognition of the lure at rates close to studied items. [K]
- **Recognition: dual process** (Yonelinas 2002). Recollection is a threshold process; familiarity is signal detection. Together they explain asymmetric ROCs. [DEBATED vs unequal-variance SDT]

## 7. Consolidation

- **Synaptic consolidation** (hours) vs **systems consolidation** (weeks to years; hippocampus → neocortex).
- **Complementary learning systems** (McClelland, McNaughton & O'Reilly 1995): fast hippocampal learning plus slow interleaved cortical learning, which avoids catastrophic interference (McCloskey & Cohen 1989).
- **Reconsolidation** (Nader, Schafe & LeDoux 2000): a retrieved memory becomes labile again and must be restabilized.
- **Multiple trace / trace transformation** theory (Nadel & Moscovitch 1997): episodic detail stays hippocampus-dependent.

All [K]. Neural details are in `../01-neuroscience/09`.

## Summary of principles

1. Forgetting is fast then slow; group curves are power-like, and averaging different rates can produce that shape.
2. Most forgetting is interference and cue competition, not decay.
3. Order is held by binding items to a slowly drifting context, or to a graded positional code.
4. Capacity counts chunks, which are compressed units from LTM.
5. Retrieval is cue-dependent and itself changes memory (testing effect, reconsolidation).
6. Memories are reconstructed from schemas, so they are fallible in systematic ways.
7. Fast and slow learning systems are complementary; interleaving prevents catastrophic interference.
