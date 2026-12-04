# Classical Communication Area Laws and Rate–Exponent Trade-offs in Modular Quantum Error Correction

Vicenzo Scavino Alfaro

How many classical bits must two modules exchange to recover a logical observable? The paper studies this question on surface codes and repetition codes, and compares decoding messages on published Willow, Kunlun and IBM measurements.

[Read the paper (PDF)](reproduction/manuscript/main.pdf) · [Download the archived release on Zenodo](https://doi.org/10.5281/zenodo.24815192)

## Reproduce the results

The [reproduction guide](reproduction/README.md) lists the dependencies, maps the paper's results to the code and explains how to rerun the experiments. With the dependencies installed, run the seven verification stages from the package directory.

```sh
cd reproduction
python -B verify_all.py
```

The release includes the manuscript source, derived datasets and verification code. The [license](LICENSE) covers the original software under MIT and the manuscript, original figures and derived data under CC BY 4.0. The guide links the third-party hardware data to their original providers.
