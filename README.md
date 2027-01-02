# Local decoding changes how communication scales in a modular quantum memory

Vicenzo Scavino Alfaro · Software and derived data · v1.5.0

How much of a quantum memory's measurement record needs to cross a module boundary? This package compares raw measurement parities with local decoding. It includes the fixed 193-bit protocol, the bounds for preserving a qubit with ideal recovery, and comparisons on software partitions of device records.

## Reproduce the article

Download [Supplementary Software 1](https://github.com/vicenzoscavino1999/modular-qec-communication/releases/download/v1.5.0/Supplementary_Software_1.zip) and extract it into a writable folder, or open `software/` in this repository. From the folder containing `verify.py`, use a clean CPython 3.12.10 environment and run

```sh
python -m pip install -r requirements.txt
python -B verify.py --figures
```

After installation, the calculation runs offline on a CPU. Look for `PASS QUICK` and eight PDFs in `figures/`. For the path counts and 500,000 additional simulated blocks, run `python -B verify.py --full`.

- The [article guide](software/README.txt) maps figures and tables to the underlying records and gives the optional command for the four pages of diagrams.
- The [replay guide](software/REPLAYS.txt) explains how to repeat simulations from seeds, process original measurements and measure timing on a new host.
- The [fixed matrix](software/interface/fixed/matrix_192x448.txt) specifies the 192 pair parities. Run `python -B verify.py --finite` for its bounds and paired decisions.

## Extended preprint

The [extended preprint](https://arxiv.org/abs/2612.08578) also studies other interface geometries. Use the following commands for the geometry calculations and the 15 numerical plots. Section 6 of the replay guide identifies the output for each figure.

```sh
python -B verify.py --geometry
python -B make_figures.py --archive --output preprint_figures
```

## Cite and reuse

The [release](https://github.com/vicenzoscavino1999/modular-qec-communication/releases/tag/v1.5.0) and its [manifest](software/SHA256SUMS) identify the exact files. Zenodo archives the [software series](https://doi.org/10.5281/zenodo.24815191). To reproduce arXiv v4 as released, use [software v1.4.0](https://doi.org/10.5281/zenodo.25823252).

The original code uses the MIT licence. The author's derived data and original figures use CC BY 4.0. See [terms of reuse](software/LICENSE.txt) and the source records in Section 7 of the replay guide.
