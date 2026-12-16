# Interpreting the baseline results

These notes cover the [v1.0.0 paper](manuscript/main.pdf). For commands and software requirements, see the [baseline README](README.md). The [data inventory](data/manifest.json) identifies the inputs for each calculation.

## Finite calculations

The two-qubit calculation checks 1,296 deterministic encoder and receiver pairs. On the 3 × 3 Bell patch, the program enumerates 32,768 binary encoders up to relabelling, updates integer likelihood masses and uses a rational supporting line to allow mixtures and selective acceptance. The independent strip calculation varies exterior errors and Bell masks. It gives an upper bound of 2,041/4,800 at p = 1/300.

[Comb calculations](src/stage3_comb_exact/peine_dp_exacto.py) use integer multiplicities and exact fractions to split ties at the acceptance boundary. The best encoder on a finite grid gives an achievable risk. Logarithms, plotted rates and Monte Carlo intervals are numerical estimates.

## Simulations and intervals

Decoders at the same physical setting see the same shots. NumPy streams depend on the setting and simulation shard. Each Stim circuit uses its assigned seed. Independent public randomness supplies Bell masks and breaks ties at the retention quota. Timings depend on the host computer.

At full coverage, Wilson intervals approximate the binomial uncertainty in the failure rate at each setting. At 90% coverage, ranking the batch couples the acceptance decisions. Wilson bars on retained errors describe that batch. The nominal 95% level need not hold for selective risk in the population or for a new batch. The unflagged planar sweep uses the points on either side of a crossing to screen interpolated estimates.

For flagged erasures, estimate the probability of ambiguity from **all shots**. Apply the following transformation to both endpoints `q` of its Wilson interval, with coverage `α` and residual risk `u` on locally resolved records.

| Decoder | Transformed endpoint |
| --- | --- |
| Exact strip or global | `max(0, q + α − 1) / (2α)` |
| Zero bits | `u + (1/2 − u) max(0, q + α − 1) / α` |

For the exact strip and global decoder, both endpoints can map to zero. These intervals use the erasure model in Theorem 5. Direct Wilson bars on the retained errors answer a different question.

## Hardware comparisons

The experiments partition records from a single device in software. Willow and Kunlun use synthetic classical Bell shares. The acquisition contains no physical link between modules. Willow uses the published prior. Kunlun uses the published parity matrices and the original BP+OSD implementation.

Each of the 2,000 paired bootstrap replicates applies the same resampling weights to all methods, reranks the scores and enforces each quota. The resulting percentiles describe variation within the recorded campaigns.

**Willow.** [Resampling](src/stage5_hardware/g3_20a_willow.py) groups adjacent rows in file order. Shot timestamps are unavailable, so the intervals cannot capture longer-term drift. At distance 7 in the one-round X memory, Frontier had zero failures in 45,000 retained shots. Both empirical percentiles are zero, which leaves future risk uncertain.

**IBM.** [Resampling](src/core/statistics.py) keeps all chains from a shot together and draws circular blocks within each preparation. In `ibm_fez/d3_r3/job_2` each preparation fills a single 512-shot block. Every resample therefore gives the same counts. The vote had 322 errors in 10,240 outcomes at full coverage and 179 in 9,216 at 90%.

For the other 40 acquisitions, blocks of 1,000, 1,000 and 48 shots cover each preparation. Under independence, the expected bootstrap variance of the full-coverage mean is a fraction `1 − Σ(ℓ/N)²` of its sampling variance, where `ℓ` denotes each block length and `N` the preparation size. Here that fraction is 52.26%. Correlations in the data preclude using this calculation as a correction. [Omitting the short acquisition](src/stage5_hardware/cadena_ibm_g3_20b.py) changes the pooled flag-minus-vote difference from 1.203 to 1.198 percentage points at full coverage and from 0.839 to 0.842 points at 90%.

## Comparing figures

Stage 6 compares the pages and regenerated plots with the reference PDFs at 72 dpi. Font, TeX and Poppler versions can change pixel comparisons. To check numerical values independently of rendering, use the short run in the baseline README.
