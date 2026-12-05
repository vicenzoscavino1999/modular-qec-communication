# Classical communication in modular quantum error correction

Vicenzo Scavino Alfaro · Code and derived data · v1.1.0

[Archived release on Zenodo](https://doi.org/10.5281/zenodo.24852187) · [Versioned source on GitHub](https://github.com/vicenzoscavino1999/modular-qec-communication/tree/v1.1.0)

The package compares classical messages across a virtual cut on experimental records from three superconducting processors and one neutral-atom processor. It also includes simulations of planar and circuit memories, integer calculations on a repetition comb and finite checks for the communication bounds.

## Reproduce the figures

From the repository root, use Python 3.12 and install the dependencies. Regenerating the nine numerical figures uses the archived results and works offline.

~~~sh
python -m pip install -r reproduction/requirements.txt
python -B analysis/generar_figuras_np.py --output figures
~~~

## Find the data and calculations

| Result | Derived data | Calculation |
| --- | --- | --- |
| Planar codes, erasures, forward comb, repeated measurements, Willow, Kunlun and IBM | [Compressed numerical extracts](reproduction/data) | [Baseline analysis guide](reproduction/README.md) |
| Neutral-atom loss flags | [Counts, paired intervals and per-round error ratios](hardware/results_bluvstein.json) and [per-shot predictions and scores](hardware/working) | [Neutral-atom analysis](hardware/exp1_bluvstein_neutral_atoms.py) |
| Willow and simulated alternative boundary messages | [Packet lengths, errors and paired intervals](hardware/results_soft_boundary.json) | [Paired hardware and Stim analysis](hardware/exp2_soft_boundary_willow_stim.py) |
| Destructive readout on the unrotated circuit | [Counts by size and link channel](circuit/results_certified_point.json) | [Simulation](circuit/sim_certified_point.py) and [finite proof checks](circuit/verify_circuit_area.py) |
| Two-way communication on the comb | [Exact risks and exponents](feedback/results_comb_reverse_w200.json) | [Reverse protocol](feedback/comb_reverse_w200.py) and [interactive bounds](feedback/verify_interactive.py) |
| Planar lower bounds and critical rate | [Bell-row, alternating-ownership and critical-rate checks](planar) | Run the three scripts in this directory |

The baseline extracts and their source inventory remain under [reproduction](reproduction). Its manuscript and citation file document the original [v1.0.0 release](https://doi.org/10.5281/zenodo.24815192). Cite the v1.1.0 DOI above for the expanded data and code. [Table calculations](analysis/submission_evidence.py) use the same derived records as the figures. Circuit and hardware reruns record elapsed times that depend on the computer.

For the additional hardware analyses install ldpc 2.4.1. Run the commands below from the root of a working copy. The replay downloads the original Willow and neutral-atom inputs, checks the member hashes and compares the decoded shots with the archived results. To regenerate the numerical summaries, run the two hardware analysis scripts linked above in a separate working copy. The baseline Kunlun reconstruction uses its own dependency environment as described in its guide.

~~~sh
python -m pip install ldpc==2.4.1
python -B hardware/sources.py willow
python -B hardware/sources.py bluvstein
python -B hardware/verify_hw_v11.py
~~~

## Data sources and reuse

Original software is licensed under MIT. Original figures and derived data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party inputs retain their original licences. The neutral-atom predictions and statistics are derived from Dolev Bluvstein, Alexandra A. Geim and colleagues' public measurements (CC BY 4.0) by imposing a virtual boundary and decoding the records. The original acquisitions are available from [Harvard/QuEra](https://doi.org/10.5281/zenodo.15685795), [Google Quantum AI's Willow archive](https://zenodo.org/records/13273331), [Ke Wang and colleagues' Kunlun repository](https://github.com/ZhideLu/Exp_BivariateBicycleCode/tree/09cc674091116ee898f8c8bbb2c9c57817e36f1c) and [Samuel Stein's IBM archive](https://zenodo.org/records/20768087).
