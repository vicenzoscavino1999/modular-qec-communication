"""Compare local loss processing and explicit flag transmission for Extended Data Table 3."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def compare_basis(hw, reader, summarize, basis):
    name = f"d5_{basis}_memory.npz"
    with np.load(hw / "sources" / "bluvstein" / name) as data:
        measurements = data["measurement_events"]
        truth = data["observable_flips"]
    _, converter, H, Y, dem, _, coords, sites = reader.circuit_data(5, basis, None)
    syn, observable = converter.convert(measurements=measurements == 1, separate_observables=True)
    np.testing.assert_array_equal(observable[:, 0], truth)
    syn = syn.astype(np.uint8)
    loss = measurements == 2
    axis = "XZ".index(basis)
    cut = 1.5
    decoder = reader.F.Frontier(dem, coordinates=coords, cut_axis="xy"[axis],
                                cut_coord=cut, band_side="low")
    a, b = syn[:, decoder.alice_ids], syn[:, decoder.bob_ids]
    mask = np.random.default_rng(sum(name.encode())).integers(
        2, size=(len(syn), len(decoder.seam_ids)), dtype=np.uint8)
    half_b = mask ^ syn[:, decoder.seam_ids]
    owned = sites[:, axis] <= cut
    touches_b = H[:, np.r_[decoder.seam_ids, decoder.bob_ids]].any(axis=1)
    shared = owned & ((sites[:, axis] == cut) | touches_b)

    bare = decoder.send(a, mask)
    pred, gap, _ = decoder.receive(bare, b, half_b)
    results = {"bare": (pred, gap)}
    contacts = reader.sender(decoder, a, mask, loss & owned, H, Y)
    size = decoder.nbits
    local = reader.pack(contacts, size)
    extended = reader.pack(np.column_stack((contacts, loss[:, shared])), size + int(shared.sum()))
    assert (bare.nbits, local.nbits, extended.nbits) == (24, 24, 48)
    local_word = reader.unpack(local)
    extended_word = reader.unpack(extended)
    np.testing.assert_array_equal(local_word, extended_word[:, :size])

    receiver_y = Y.copy()
    receiver_y[owned & H[:, decoder.alice_ids].any(axis=1)] = 0
    known = loss & ~owned
    results["local"] = reader.receiver(decoder, local_word, b, half_b, known, H, receiver_y)
    known[:, shared] = extended_word[:, size:]
    results["flags"] = reader.receiver(decoder, extended_word[:, :size], b, half_b, known, H, receiver_y)

    seed = 50 + ord(basis)
    tie = np.random.default_rng(seed).permutation(len(truth))
    block_ids = np.arange(len(truth)) // 1000
    report = summarize({k: v[0] for k, v in results.items()}, {k: v[1] for k, v in results.items()},
                       truth, tie, block_ids, seed, [("bare", "local"), ("flags", "local")])
    archive = json.loads((Path(__file__).resolve().parent / "data/results_bluvstein.json").read_text(encoding="utf8"))["cells"]["d5" + basis]
    print(basis, "basis, 90% coverage")
    for key, row in report["methods"].items():
        r = row["90"]
        if key in ("bare", "flags"):
            original = archive["methods"]["Frontier bare" if key == "bare" else "Frontier flagged"]["90"]
            assert (r["errors"], r["accepted"]) == (original["errors"], original["accepted"])
            np.testing.assert_allclose(r["ci95"], original["ci95"], rtol=0, atol=1e-14)
        print(f"  {key}: {r['errors']}/{r['accepted']} ({100*r['risk']:.4f}%)")
    for label, contrast in report["paired"].items():
        r = contrast["90"]
        lo, hi = 100 * np.array(r["ci95"])
        print(f"  {label}: {100*r['difference']:+.4f} pp, 95% paired interval [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hardware", nargs="?", type=Path, default=Path(__file__).resolve().parent/"hardware", help="Directory with the atom-loss model and source records")
    hw = parser.parse_args().hardware.resolve()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(hw))
    import atom_loss as reader
    from stats_hw import summarize

    for basis in "XZ":
        compare_basis(hw, reader, summarize, basis)
