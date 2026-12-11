# Sentence processing: garden paths, surprisal, locality

All [K].

## 1. Garden paths and parsing strategies

**Garden paths.** "The horse raced past the barn fell" (Bever 1970). Readers commit to the main-verb reading, then must reanalyse.

**Garden-path model** (Frazier & Fodor 1978; Frazier 1987):
- **minimal attachment** and **late closure** heuristics;
- serial commitment, then reanalysis;
- eye-tracking regressions at the disambiguating word.

**Constraint-based models** (MacDonald, Pearlmutter & Seidenberg 1994; Trueswell et al. 1994): parallel, graded competition among analyses using lexical frequency, plausibility and context. Garden paths happen when the wrong analysis is strongly favoured.

## 2. Surprisal theory

**Hale (2001); Levy (2008):** processing difficulty at a word is proportional to its surprisal,

$$\text{difficulty}(w_t) \propto -\log P(w_t \mid w_{1..t-1})$$

**Levy's derivation:** surprisal equals the KL divergence between the parser's beliefs over structures before and after the word. Difficulty = the amount of belief update.

**Evidence:**
- reading times are linear in surprisal over a wide range (Smith & Levy 2013: n-gram surprisal, logarithmic);
- surprisal from GPT-2 models predicts reading times (Wilcox et al. 2020; Shain et al. 2024).
- But surprisal **under-predicts garden-path difficulty** (van Schijndel & Linzen 2021): reanalysis costs exceed surprisal.

## 3. Memory-based costs: dependency locality

**Dependency Locality Theory** (Gibson 1998; 2000):
- **storage cost:** the number of incomplete predicted dependencies held;
- **integration cost:** grows with the distance (intervening new discourse referents) between head and dependent.

**Object relatives are harder than subject relatives:**
- "The reporter who the senator attacked admitted the error" (object relative) is harder than
- "The reporter who attacked the senator admitted the error" (subject relative).

There is a locality cost at the embedded verb (Grodner & Gibson 2005).

**Cue-based retrieval** (Lewis & Vasishth 2005, an ACT-R model; Lewis, Vasishth & Van Dyke 2006): dependents are retrieved by content-addressable cues from memory, not from a stack. This predicts:
- **similarity-based interference:** similar intervening nouns slow retrieval (Van Dyke & McElree 2006);
- **agreement attraction:** "The key to the cabinets *are*" (Wagers, Lau & Phillips 2009).

Only about 1–2 items are held in focal attention (McElree 2006: speed–accuracy tradeoff shows retrieval for all but the most recent item).

**Center embedding:** comprehension collapses beyond 2 levels ("The rat the cat the dog chased killed ate the malt"). Miller & Chomsky (1963) attributed this to memory, not grammar. Karlsson (2007) found a corpus maximum of 3 in written text and 2 in speech.

**Dependency length minimization:** across 37 languages, real dependency lengths are shorter than random baselines (Futrell, Mahowald & Gibson 2015). Languages are shaped by the memory limit.

## 4. Lossy-context surprisal

**Futrell, Gibson & Levy (2020):** surprisal is computed from a *lossy memory* representation of the context. Distant context is noisily retained. This unifies surprisal (expectation) and locality (memory) in one framework, and explains structural forgetting ("grammaticality illusion" for doubly embedded sentences missing a verb; Gibson & Thomas 1999).

## 5. Lexical access

- **Cohort model** (Marslen-Wilson 1987): incremental activation of word candidates, with a uniqueness point.
- **TRACE** (McClelland & Elman 1986): interactive activation.
- Frequency, neighbourhood density and semantic priming effects.

## Summary of principles

1. Language arrives serially (Saussure's linearity), so structure needs held, incomplete dependencies.
2. Difficulty has two sources: expectation (surprisal = belief update) and memory (storage and integration over distance).
3. Retrieval of earlier material is content-addressed and subject to similarity interference. Only about 1–2 items are in the focus.
4. Commitment (garden-path) and reanalysis costs exceed what surprisal predicts.
5. Memory limits shape grammar itself (dependency length minimization, the center-embedding limit).
6. Lossy memory of context unifies expectation and locality.
