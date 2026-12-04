# Classical Communication Area Laws and Rate--Exponent Trade-offs in Modular Quantum Error Correction

This package accompanies the manuscript by Vicenzo Scavino Alfaro.  
It reproduces bounds on the classical information exchanged between two parts of a quantum code.  
Exact certificates, paired simulations and virtual partitions of public hardware records test different observation models.  
Six measurement extracts regenerate the numerical fields, tables and six measurement figures in the paper.

[Manuscript PDF](manuscript/main.pdf) · [Technical notes](TECHNICAL_NOTES.md) · [Input provenance](data/manifest.json)

<!-- ids -->Archive DOI [10.5281/zenodo.24815192](https://doi.org/10.5281/zenodo.24815192). Source repository [GitHub](https://github.com/vicenzoscavino1999/modular-qec-communication).<!-- /ids -->

## Quick verification

Use CPython 3.12.10, a C++17 compiler, pdfLaTeX with REVTeX 4.2, BibTeX, and Poppler (`pdftoppm` and `pdftotext`) on PATH. On Windows, install Visual Studio x64 Build Tools with the C++ desktop workload and Windows SDK. The offline verification takes under four minutes on the reference workstation after dependency installation. Run from the extracted root with an external virtual environment.

```sh
# Linux
python3.12 -m venv ../paper3-venv
. ../paper3-venv/bin/activate
python -m pip install -r requirements.txt
python -B verify_all.py
```

```powershell
# Windows
py -3.12 -m venv ../paper3-venv
& ../paper3-venv/Scripts/python.exe -m pip install -r requirements.txt
& ../paper3-venv/Scripts/python.exe -B verify_all.py
```

Below, `python` denotes the environment interpreter. The default check restores `dist/arxiv_v1_source.tar.gz` and discards its temporary builds. Repeat `--stage` to select several stages. Use `--no-latex` to check the numerical evidence and bibliography with typesetting omitted.

| Stage | Default check | Extended run |
|---|---|---|
| 0 | Inventory, hygiene, decoder lock, bibliography, pytest | Same checks |
| 1 | Two-qubit vertices, Bell patch, strips, percolation, Walsh/Pfaffian identities and space-time bridge | Exact finite replay |
| 2 | Paired planar decoding, serialized erasure messages and mask changes | Full code-capacity and erasure grids, timing and figures |
| 3 | Exhaustive small combs, integer DP at width 200 and seeded Monte Carlo | Dense rate scans and heterogeneous backgrounds |
| 4 | Stim fault catalogues for both bases, collision and receiver-only tests | Full rotated-memory grid and timing |
| 5 | Hardware counts, retained risks and paired resampling | Raw prefix replay or full campaigns |
| 6 | 93 fields; bibliography and clean builds; pixel comparison | Regenerate all six measurement figures |

## Paper-to-code map

Analytical proofs are in [main.tex](manuscript/main.tex). The programs below reproduce finite certificates and empirical results. Figure numbers refer to the printed PDF. Figures 1, 2, 4 and 7 are inline TikZ schematics. The other six are vector plots.

| Manuscript | Exact source |
|---|---|
| I, introduction; Fig. 1, seam schematic; Table I, communication contracts | [Inline TikZ schematic and contract table](manuscript/main.tex) |
| II, finite nonlinear separation | [Two-qubit replay](src/stage1_exact_theory/minimal.py), [Bell rational dual](src/stage1_exact_theory/frontera_finita.py) |
| III, Theorem 1, Bell area law | [Proof and constants in Appendix A](manuscript/main.tex), [planar sender and receiver](src/core/planar_2d.py) |
| III, Theorem 2, alternating check owners | [Block coupling and proof in Appendix A.4](manuscript/main.tex) |
| III, Theorem 3, diverging strip-vote budget | [Disjoint-strip test](src/stage1_exact_theory/strips.py), [proof in Appendix A.3](manuscript/main.tex) |
| III, Theorem 4, odd boundary modes | [Walsh spectrum](src/stage1_exact_theory/espectro.py), [Pfaffian transfer and packets](src/stage2_planar_erasures/pfaffian_altura.py) |
| IV, Theorem 5, exact erasure strips | [Wire codec](src/core/erasures_3L2.py), [component kernel](src/core/erasures_3L2_kernel.cpp) |
| IV, Theorem 6, selective comb exponent | [Integer masses and selective ties](src/stage3_comb_exact/peine_dp_exacto.py), [exhaustive controls](src/stage3_comb_exact/verificar_g3_19c.py) |
| V, Theorem 7, phenomenological space-time protocol and network extensions | [Proof](manuscript/main.tex), [finite bridge](src/stage4_circuit_2p1d/puente_2p1d_exacto.py), [frozen receiver](src/core/frontier_2p1d.py) |
| VI, Willow, Kunlun, IBM; Table II, hardware census | [Willow](src/stage5_hardware/g3_20a_willow.py), [Kunlun](src/stage5_hardware/g3_20b_kunlun_ibm.py), [IBM](src/stage5_hardware/cadena_ibm_g3_20b.py), [census](src/stage5_hardware/runner.py) |
| VII, limitations and open problems; availability statement | [Discussion and declarations](manuscript/main.tex) |
| Fig. 2, seam contacts and disjoint strip votes | [Inline TikZ schematic](manuscript/main.tex) |
| Fig. 3, planar code capacity | [Plot and estimators](src/stage2_planar_erasures/analisis_g3_19a.py) |
| Fig. 4, flagged boundary contacts and the repetition comb | [Inline TikZ schematic](manuscript/main.tex) |
| Fig. 5, flagged 2D erasures | [Plot and crossings](src/stage2_planar_erasures/analisis_g3_19b.py) |
| Fig. 6, comb rate curves | [Plot](src/stage3_comb_exact/figura_g3_19c.py) |
| Fig. 7, space-time seam and path projection | [Inline TikZ schematic](manuscript/main.tex) |
| Fig. 8, rotated circuits | [Plot](src/stage4_circuit_2p1d/analisis_g3_19d.py), [isolated faults](src/stage4_circuit_2p1d/controles_g3_19d.py) |
| Fig. 9, Willow | [Plot](src/stage5_hardware/g3_20a_willow.py) |
| Fig. 10, Kunlun and IBM | [Plot](src/stage5_hardware/informe_g3_20b.py) |
| Appendix A, sewing, rectangles, voting, ownership and abstention | [Proofs](manuscript/main.tex), [independent planar reference](src/stage1_exact_theory/protocolo.py) |
| Appendix B, finite separation, relative precision, spectrum and percolation | [Finite replay](src/stage1_exact_theory/runner.py), [marked exteriors](src/stage1_exact_theory/caras.py) |
| Appendix C, erasure and comb proofs, timing/orientation/basis contracts | [Proofs and benchmark definitions](manuscript/main.tex), [certificates](data/finite_theory.json.gz), [comb DP](src/stage3_comb_exact/peine_dp_exacto.py) |
| Appendix D, space-time contacts and collection | [Proofs](manuscript/main.tex), [Stim generator](src/stage4_circuit_2p1d/verificar_g3_19d.py) |
| Appendix E, Tables III–V | [Generator for the numerical tables](src/stage6_manuscript/evidence.py), [derived LaTeX](manuscript/evidence.tex), [original input digests](data/manifest.json) |

## Full reproduction from scratch

Use a persistent external working directory. Stages 2 and 4 run the original multi-million-shot schedules. Stage 3 scans rates through width 200. Allow for substantial runtime and storage. Shot counts are replayable; serial timing depends on the machine.

```sh
python -B verify_all.py --stage 1
python -B verify_all.py --full --stage 2 --work-dir ../paper3-run --workers 4
python -B verify_all.py --full --stage 3 --work-dir ../paper3-run
python -B verify_all.py --full --stage 4 --work-dir ../paper3-run --workers 4
```

For hardware, choose the cache before downloading. The downloader verifies 42 Willow ZIP members, 12 Kunlun files at the pinned commit, and three IBM files. The original data remain under their providers’ terms. [Willow, Zenodo 13273331](https://zenodo.org/records/13273331) · [Kunlun, exact Git commit](https://github.com/ZhideLu/Exp_BivariateBicycleCode/tree/09cc674091116ee898f8c8bbb2c9c57817e36f1c) · [IBM, Zenodo 20768087](https://zenodo.org/records/20768087)

Kunlun additionally uses the authors’ BP+OSD backend in an isolated directory. A source build may require a C/C++ compiler and Python development headers.

```sh
# Linux
export PAPER3_CACHE="$(pwd)/../paper3-raw"
python -m pip install --no-deps --target "$PAPER3_CACHE/ldpc_autores" ldpc==0.1.53
```

```powershell
# Windows
$env:PAPER3_CACHE = [IO.Path]::GetFullPath('../paper3-raw')
python -m pip install --no-deps --target "$env:PAPER3_CACHE/ldpc_autores" ldpc==0.1.53
```

```sh
python -B verify_all.py --fetch-hardware
python -B verify_all.py --stage 5 --from-cache
python -B verify_all.py --full --stage 5 --from-cache --work-dir ../paper3-run --workers 4
python -B verify_all.py --stage 6 --regen-figures
```

The cache replay verifies decoding signatures on raw prefixes. The full hardware command recomputes the campaigns. Figure regeneration uses the published extracts, including the recorded timings. Use a fresh external `--work-dir ../paper3-figures` to retain regenerated PDF/SVG figures.

After assigning public identifiers, run `python -B verify_all.py --set-ids DOI GITHUB_URL` with their actual values. The command verifies the staged release, updates citation metadata and the manuscript, and rebuilds both distribution archives locally.

## Licensing

Original software uses MIT. The manuscript, original figures, derived tables and measurement extracts use CC BY 4.0. Credit Vicenzo Scavino Alfaro and cite the hardware data providers. Third-party materials retain their applicable terms. [License](LICENSE).
