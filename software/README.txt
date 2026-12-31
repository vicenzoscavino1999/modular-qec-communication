Supplementary Software 1
Local decoding changes how communication scales in a modular quantum memory

1. Run the article checks
-------------------------

Extract the ZIP to a writable directory. Open a terminal beside verify.py.
Use CPython 3.12.10 with assertions enabled. To create an isolated environment,
run python -m venv .venv. Activate it with .\.venv\Scripts\Activate.ps1
in PowerShell or source .venv/bin/activate in Bash. Then run

    python -m pip install -r requirements.txt
    python -B verify.py
    python -B make_figures.py --output figures

The first command installs the packages. The next two work offline on a
CPU. Allow several minutes. Look for PASS QUICK and PASS 8 numerical plots.
No other software release, quantum device or compiler is needed for them.

The default check recomputes bounds, errors, intervals and comparisons
from circuit definitions, saved counts, decisions and timing traces.
To regenerate the path counts and repeat 500,000 additional simulated
blocks, use python -B verify.py --full in place of the default check.
This takes longer and ends with PASS FULL.

To rerun an experiment from its seeds or original device records, use
REPLAYS.txt. It lists each simulation, download and timing procedure.
Some programs write new results. Run them in a separate extraction so
that verify.py can still compare the original files with SHA256SUMS.

If a dependency check fails, compare python --version and python -m pip
list with the versions above and in requirements.txt. For a checksum
mismatch, extract the archive again.

2. Locate a result
------------------

The numbers refer to the article, Extended Data (ED) and Supplementary
Information (SI). The last column points to a section of REPLAYS.txt.

    Figure      File in figures/                       Replay
    1c          constant_message.pdf                   2
    2a,b        extended_certified_circuit.pdf         2
    2c          same file                              3
    2d-h        same file                              2
    3           interface_193.pdf                      3, 4
    ED 1        fig4_2p1d_stim_modular.pdf             5
    ED 2        fig5a_willow_virtual_bipartition.pdf   5
    SI 1        supp_duration.pdf                      2
    SI 2        supp_readout.pdf                       4, 5
    SI 3        timing_windows.pdf                     4, 5

To draw the complete Fig. 1 and the diagram in Fig. 4, generate figures/
as above, then run the command below with pdfLaTeX, TikZ, Latin Modern,
AMS, geometry and microtype installed. The two pages of article_diagrams.pdf
contain Figs. 1 and 4 in that order.

    pdflatex -no-shell-escape -halt-on-error article_diagrams.tex

ED Table 1 links each scaling law to its proof. ED Table 2 compares
reports at the same budget or deadline. Use the width, fixed-matrix and
window comparisons below. The preprint index is in REPLAYS.txt, Section 6.

    SI table    Source in this directory                         Replay
    1           data/results_certified_point.json                2
    2           memory/paired_results.csv, memory/width_results.csv  2
    3           memory/width_results.csv, long_duration/risks.csv    2
    4           data/circuit_2p1d.json.gz                        5
    5, 6        data/results_soft_boundary.json                  5
    7           interface/window/results/summary.csv             4
    8           interface/link/trace.csv, trace_paired.csv       4

3. Check just one part
----------------------

Each of these options runs a subset of the default checks.

    python -B verify.py --finite
        Figs. 2c and 3. Lossless coding, the fixed matrix, frame and
        qubit bounds, saved decisions, timings and the rotated circuit
        (SI 2.5, 4.3-4.4 and 7.1.1-7.1.2).

    python -B verify.py --extensions
        Raw parities, final readout, two messages and paired comparisons
        (SI Notes 4-5 and Sections 7.2-7.3).

    python -B verify.py --resources
        Fig. 4. Gate elimination, accepted blocks requiring local work,
        routing and decision time (SI 4.2, 5.2 and Note 6).

    python -B verify.py --interface
        Window decoding, transport, calibration and Willow contact
        selection (SI 7.3 and Tables 7-8).

For the separate analysis of disagreement versus storage time, run

    python -B willow_trends.py

It compares 78 series and six fitted slopes with willow_series.csv and
willow_trends.csv. Slopes are in percentage points per 100 rounds.

4. Read the comparisons
-----------------------

Width and duration. The code distance is n and T counts rounds. W is the
width examined locally and L is the width reported. Q_per_side counts
values inspected per module. Risks in the width tables are fractions.
CPU times are in microseconds per block. Fig. 1c fixes T=L=3 and compares
W=L with W=n at nine bits. Fig. 2d uses an independent sample.

Two uses of 193 bits. Fig. 2c preserves a seven-column decision from
3,072 inputs. Reconstructing every input required an average of 485.75
bits with the best lossless code tested on 375,424 blocks.

Fig. 3 uses all 31 columns. The fixed matrix in
interface/fixed/matrix_192x448.txt specifies 192 pair parities. The last
bit depends on the output. The bounds are 0.725% for frame error and
0.833% for entanglement infidelity with ideal recovery in B. Timing covers
the classical decision. The measurements with an emulated link depend on
the host. Fig. 4 gives asymptotic costs under the clock model of SI Note 6.

Willow. A software partition of one device uses synthetic Bell masks.
At distance seven, 13 durations per basis and 50,000 shots per duration
give 1,300,000 decisions at full coverage.

    Contact selection (readout/contacts/results.csv) preserved every
    decision of the full strip. At 250 rounds the payload fell from
    2,500 bits to 754 in Z or 755 in X.

    Earlier commitment (readout/tables/willow.csv) kept the original
    payload. The four-plane window changed 647 decisions and deferred
    34 bits in Z or 37 in X. Disagreement compares two decoders. Logical
    error compares each decision with the stored bit.

Data sources and reuse terms are in Section 7 of REPLAYS.txt.
