# Baseline experiments and manuscript (v1.0.0)

This directory reproduces the [original paper](manuscript/main.pdf), *Classical Communication Area Laws and Rate–Exponent Trade-offs in Modular Quantum Error Correction*. Figure numbers here refer to that paper. For the current figures and the studies of duration and local access, start with the README at the top of the v1.2.0 package.

## Check the saved results

Run these commands from `reproduction/`, the folder containing `verify_all.py`. Use CPython 3.12.10. Keep the virtual environment and all output folders outside this directory. If you installed the dependencies at the top level, skip the first command.

```sh
python -m pip install -r requirements.txt
python -B verify_all.py --stage 0 --stage 1 --stage 6 --no-latex
```

The last line starts with `EXIT 0` on success. This short run tests the files, finite calculations and numerical tables without a compiler, TeX or hardware downloads.

For all seven stages, install a C++17 compiler, pdfLaTeX with REVTeX 4.2, BibTeX and Poppler (`pdftoppm` and `pdftotext`). On Windows the erasure decoder uses Visual Studio x64 Build Tools with the C++ desktop workload and Windows SDK. Then run

```sh
python -B verify_all.py
```

The default run works offline and writes `dist/arxiv_v1_source.tar.gz`. Add `--no-latex` to omit typesetting. Use `--stage` to select one or more rows below.

| Stage | Calculation | Where to look |
| --- | --- | --- |
| 0 | Input files and unit tests | [Input sources](data/manifest.json) and [tests](tests) |
| 1 | Exact finite examples, Bell interfaces and strip votes | [Theory](src/stage1_exact_theory) |
| 2 | Planar codes and flagged erasures, Figs. 3 and 5 | [Planar experiments](src/stage2_planar_erasures) and [message encoding](src/core/erasures_3L2.py) |
| 3 | Repetition comb through width 200, Fig. 6 | [Integer calculation](src/stage3_comb_exact/peine_dp_exacto.py) |
| 4 | Repeated measurements and circuit decoding, Fig. 8 | [Circuits](src/stage4_circuit_2p1d) |
| 5 | Willow, Kunlun and IBM, Figs. 9 and 10 | [Hardware analysis](src/stage5_hardware) |
| 6 | Tables, figures and typesetting | [Table calculations](src/stage6_manuscript/evidence.py) and [TeX source](manuscript/main.tex) |

To save the six numerical plots from the supplied data, use a fresh output folder. The other four figures are drawn in the TeX source.

```sh
python -B verify_all.py --stage 6 --regen-figures --work-dir ../baseline-figures
```

## Repeat the simulations

The following run generates new outputs under `../baseline-run`. Stages 2 and 4 simulate millions of shots. Select stages individually to reduce runtime.

```sh
python -B verify_all.py --full --stage 2 --stage 3 --stage 4 --work-dir ../baseline-run --workers 4
```

## Decode the original hardware records

Only this route requires the raw records. Choose a cache outside `reproduction/`. Kunlun uses a separate copy of `ldpc==0.1.53`. Install it into the cache with `--target` so it stays separate from the version used for the other devices. A source build may require C/C++ tools and Python development headers.

**Linux**

```sh
export PAPER3_CACHE="$(pwd)/../paper3-raw"
python -m pip install --no-deps --target "$PAPER3_CACHE/ldpc_autores" ldpc==0.1.53
```

**Windows PowerShell**

```powershell
$env:PAPER3_CACHE = Join-Path (Get-Location) '..\paper3-raw'
python -m pip install --no-deps --target "$env:PAPER3_CACHE/ldpc_autores" ldpc==0.1.53
```

Download the files and decode a short sample. The last command repeats the complete hardware analysis and can be run separately using the same cache.

```sh
python -B verify_all.py --fetch-hardware
python -B verify_all.py --stage 5 --from-cache
python -B verify_all.py --full --stage 5 --from-cache --work-dir ../baseline-hardware --workers 4
```

See the [technical notes](TECHNICAL_NOTES.md) for the interpretation of the intervals and the limits of resampling.

## Sources and reuse

<!-- ids -->Archive DOI [10.5281/zenodo.24815192](https://doi.org/10.5281/zenodo.24815192). Source repository [GitHub](https://github.com/vicenzoscavino1999/modular-qec-communication).<!-- /ids -->

Credit Vicenzo Scavino Alfaro and the providers of the [Willow](https://zenodo.org/records/13273331), [Kunlun](https://github.com/ZhideLu/Exp_BivariateBicycleCode/tree/09cc674091116ee898f8c8bbb2c9c57817e36f1c) and [IBM](https://zenodo.org/records/20768087) records. [MIT covers the original software and CC BY 4.0 covers the manuscript, original figures and derived data](LICENSE). Third-party materials retain their original terms.
