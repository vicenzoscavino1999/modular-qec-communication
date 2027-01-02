Supplementary Software 1, version 1.5.0
Local decoding changes how communication scales in a modular quantum memory

Start here
----------

Extract the ZIP to a writable folder. Open a terminal in the folder that
contains verify.py. Use CPython 3.12.10 with assertions enabled.

    python --version
    python -m venv .venv

Activate the environment using the command for your shell.

    PowerShell    .\.venv\Scripts\Activate.ps1
    Bash          source .venv/bin/activate

Install the dependencies once, then reproduce the numerical results and
plots from the supplied records.

    python -m pip install -r requirements.txt
    python -B verify.py --figures

Allow several minutes on a CPU. The run ends with PASS 8 numerical plots
and PASS QUICK. Open figures/ for the eight PDFs. After installation this
works offline, using only this ZIP. It needs neither a compiler nor access
to a quantum device.

The program recalculates bounds, reconstructs tables from batches and
compares paired decisions and timing traces. It uses stored path counts
and shot records. For fresh simulations, original device records or new
timing measurements, choose the corresponding section of REPLAYS.txt.
Use a separate extraction for those runs because some replace input files.

Find a figure or table
----------------------

ED denotes Extended Data and SI denotes Supplementary Information.
The last column gives the section of REPLAYS.txt for each result.

    Figure         PDF in figures/                         Replay
    1c             constant_message.pdf                    2
    2              extended_certified_circuit.pdf          2, 3
    3              interface_193.pdf                       3, 4
    ED 1           fig4_2p1d_stim_modular.pdf              5
    ED 2           fig5a_willow_virtual_bipartition.pdf    5
    SI 1           supp_duration.pdf                       2
    SI 2           supp_readout.pdf                        4
    SI 3           timing_windows.pdf                      5

To draw the plots alone, run python -B make_figures.py --output figures.
For the diagrams, generate the plots first, then run

    pdflatex -no-shell-escape -halt-on-error article_diagrams.tex

This optional step needs TikZ, Latin Modern, AMS, geometry and microtype.
Pages 1-3 of article_diagrams.pdf give Fig. 1, Fig. 4 and the two cut
orientations in SI 7.2. Page 4 shows the staircase in Section F.21 of
the extended preprint.

    SI table       Input files                             Replay
    1              data/results_certified_point.json       2
    2              memory/paired_results.csv               2
                   memory/width_results.csv
    3              memory/width_results.csv                2
                   long_duration/risks.csv
    4              data/circuit_2p1d.json.gz               5
    5              interface/window/results/summary.csv    4
    6              interface/link/trace.csv                4
                   interface/link/trace_paired.csv

ED Table 1 connects the scaling laws to their proofs. REPLAYS.txt,
Section 1, gives commands for the corresponding numerical examples.

Read the comparisons
--------------------

ED Table 2 compares three uses of 193 bits at distance 31 over 31 rounds.

    Fig. 2c    Seven columns. Sending 192 contacts and a frame bit lets
               the receiver reproduce a decision based on 3,072 input
               values. The best lossless code tested used 485.75 bits
               on average to reconstruct all the inputs.

    Fig. 3     Full width. Each module inspects 15,072 values. A fixed
               matrix specifies 192 pairs of contacts and the last bit
               depends on the task. The bounds are below 0.725% for frame
               error and below 0.833% for entanglement infidelity with
               ideal recovery in B. Timings cover the classical decision.

    SI Table 5 One open plane. The sender commits to 186 contacts early
               and sends seven bits at readout. SI Table 6 also counts
               transport overhead on the emulated link.

The Willow comparisons split records from one device in software. Both
use the same 1,300,000 decisions at full coverage. Selecting contacts
preserved every full-strip decision. At 250 rounds the payload fell from
2,500 bits to 754 in Z or 755 in X. Keeping the last four planes open
instead preserved the original payload and changed 647 decisions across
all 13 durations in both bases. Disagreement measures a change relative
to the full strip. Logical error compares a decision with the stored bit.

For the extended preprint and data sources, see REPLAYS.txt, Sections 6-7.
