# Local decoding changes how communication scales in a modular quantum memory

Vicenzo Scavino Alfaro · Software and derived data · v1.4.0

These programs compare sending raw measurement parities with decoding locally in a surface-code memory. They include a fixed 193-bit message at distance 31, separate certificates for a logical frame and a recovered qubit, and tests on software partitions of recorded device data.

## Reproduce the results

Download [Supplementary_Software_1.zip](https://github.com/vicenzoscavino1999/modular-qec-communication/releases/download/v1.4.0/Supplementary_Software_1.zip) and extract it into a writable directory. If you cloned this repository, open `software/` instead. In either case, run these commands beside `verify.py` in a clean CPython 3.12.10 environment.

```sh
python -m pip install -r requirements.txt
python -B verify.py
python -B make_figures.py --output figures
```

After installation the checks run offline on a CPU. Expect `PASS QUICK` and eight numerical plots. Use `python -B verify.py --full` to regenerate the path counts and repeat 500,000 simulated blocks.

- [Article guide](software/README.txt) links figures, tables and individual checks to the files they use.
- [Replay instructions](software/REPLAYS.txt) cover seeds, original device records, timing and the integral preprint. Section 6 maps the preprint plots. To draw all 15, run `python -B make_figures.py --archive --output preprint_figures`.
- [Fixed matrix](software/interface/fixed/matrix_192x448.txt) specifies the 192 pair parities. The last bit depends on the output. Use `python -B verify.py --finite` for these bounds and the rotated circuit.

## Cite and reuse

The [integral preprint](https://arxiv.org/abs/2612.08578) is titled *Local processing separates communication from data access in modular surface codes* in the updated source. For the earlier preprint (v3), use [software v1.3.1](https://github.com/vicenzoscavino1999/modular-qec-communication/releases/tag/v1.3.1).

The [release](https://github.com/vicenzoscavino1999/modular-qec-communication/releases/tag/v1.4.0) contains the exact ZIP for this edition. Its [manifest](software/SHA256SUMS) identifies the files in the package. Zenodo archives the [software series](https://doi.org/10.5281/zenodo.24815191).

The original code uses the MIT licence. The author's derived data and original figures use CC BY 4.0. See the [licence and attribution](software/LICENSE.txt) and the source records in section 7 of the replay instructions.
