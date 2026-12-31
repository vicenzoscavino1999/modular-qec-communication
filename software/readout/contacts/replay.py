"""Replay the contact selection from the original Google Willow files.

Run from the software root after fetching the Willow inputs. The default
compares with the distributed decisions in selected.npz. Use --save
with a new .npz path to export an independent copy of the decisions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "willow"))
import willow as w
import measure
from willow import np, fr
import rule

FROZEN = HERE / "layouts.json.gz"
assert w.sha(FROZEN) == "a408e5dd50565eb7ea2f0ba7db11a55a99fe1f0ab2a9c71b6fcbe0e7fb19ccde"
LAYOUTS = json.loads(gzip.decompress(FROZEN.read_bytes()))


def check_positions(b, t, f, layout):
    """Confirm the ten-round stencil in transformed detector coordinates."""
    xy = [(10, -2), (14, -2), (18, -2)] if b == "Z" else [(12, -6), (12, -2), (12, 2)]
    extra = [] if b == "Z" else [(14, 0, 1)]
    masks = layout["mask_indices"]
    kept = layout["kept_including_frame"]
    assert kept[:len(masks)] == masks and kept[-1] == f.nbits - 1
    coords = f.xyz[f.port_ids[kept[:-1]]]
    assert sorted(map(tuple, coords[:len(masks)])) == [(x, y, r) for x, y in xy for r in range(t + 1)]
    assert list(map(tuple, coords[len(masks):])) == extra


def replay(task):
    b, t, root = task
    w.INPUT = measure.INPUT = root / "d7_at_q6_7"
    key = b + str(t)
    layout = LAYOUTS[key]
    # Reconstruct the entire public selection before using any shot.
    dem, f = w.model(b, t)
    half = fr.Frontier(dem, coordinates=f.xyz, rho=.5, mode="bell")
    assert (half.axis, half.cut, half.band_side, 2*half.L) == (f.axis, f.cut, f.band_side, f.L)
    assert rule.select(f, b, t, half.nbits) == layout
    check_positions(b, t, f, layout)
    im = layout["mask_indices"]
    ia = layout["active_bob"]
    kept = layout["kept_including_frame"]
    active = np.r_[im, len(f.seam_ids) + np.asarray(ia)]
    assert set(active) == rule.receiver_support(f)[0]
    hashes = measure.checks(b, t)
    det, truth = w.read(b, t, f)
    with np.load(measure.data_path(b, t), allow_pickle=False) as saved:
        old = saved["reference"]
        meta = json.loads(str(saved["meta"]))
        assert meta["files"] == hashes and np.array_equal(truth, saved["truth"])
        assert (meta["basis"], meta["T"], meta["shots"], meta["repair"]) == (b, t, 50000, 0)
    seed = 616402000 + 2*t + int(b == "Z")
    assert seed == meta["mask_seed"]
    original = np.random.default_rng(seed)
    reduced = np.random.default_rng(seed + 1000)
    out = np.empty_like(truth)
    full_views, short_views = [], []
    for start in range(0, len(det), 500):
        sl = slice(start, start + 500)
        data = np.unpackbits(det[sl], axis=1, count=f.N, bitorder="little")
        a, mask, bob, half_b = w.view(f, data, original)
        # Fresh shares. Neither the original packet nor the discarded
        # detector values enter B's reduced calculation.
        r = reduced.integers(0, 2, (len(data), len(im)), dtype=np.uint8)
        msg = rule.send(f, layout, a, r)
        out[sl], vs = rule.receive(f, layout, msg, bob[:, ia], data[:, f.seam_ids[im]] ^ r)
        if msg.nbits % 8:
            assert not (msg.data[:, -1] >> (msg.nbits % 8)).any()
        wire = f.send(a, mask)
        ref, _, bad = f.receive(wire, bob, half_b, gap=False)
        assert not bad.any() and np.array_equal(ref, old[sl])
        word, u = rule.unpack(msg), rule.unpack(wire)
        assert not u[:, layout["strictly_dominated"]].any()
        assert np.array_equal(word[:, len(im):], u[:, kept[len(im):]])
        assert np.array_equal(word[:, :len(im)] ^ r, u[:, im] ^ mask[:, im])
        vf = np.column_stack((half_b, bob))
        vf[:, f._local_ports] ^= u[:, :-1]
        assert np.array_equal(vs[:, active], vf[:, active])
        assert np.array_equal(word[:, -1], u[:, -1])
        # Both sector minima on all ten-round rows. On the longer series
        # use the midpoint of each batch and every changed decision.
        ids = np.arange(len(data)) if t == 10 else np.unique(np.r_[250, np.flatnonzero(ref != out[sl])])
        full_views.append(vf[ids].copy())
        short_views.append(vs[ids].copy())
        matched = rule.send(f, layout, a[ids], mask[ids][:, im])
        repeat, view = rule.receive(f, layout, matched, bob[ids][:, ia], half_b[ids][:, im])
        assert np.array_equal(repeat, out[sl][ids]) and np.array_equal(view, vs[ids])
    d1 = rule.signed_cost(f.receiver, np.vstack(full_views))
    d2 = rule.signed_cost(f.receiver, np.vstack(short_views))
    assert np.array_equal(d1, d2) and len(d1) == (50000 if t == 10 else 100)
    assert np.array_equal(out, old), key
    print(f"{key}   {f.nbits} -> {layout['bits']} bits   {len(out):,} matches   "
          f"{len(d1):,} sector checks   {(d1 == 0).sum()} ties", flush=True)
    return key, np.packbits(out, bitorder="little")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=w.INPUT.parent,
                        help="Local input directory containing d7_at_q6_7")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save", type=Path, help="New .npz file for regenerated decisions")
    args = parser.parse_args()
    if not (args.inputs / "d7_at_q6_7").is_dir():
        parser.error("Fetch reference, anchor and reserved inputs first. See README.txt.")
    measure.selection()
    pairs = [(b, t, args.inputs.resolve()) for t in (*reversed(measure.TEST), 10) for b in "ZX"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        decoded = dict(pool.map(replay, pairs))
    assert len(decoded) == 28 and set(decoded) == set(LAYOUTS)
    if args.save is not None:
        with args.save.open("xb") as target:
            np.savez_compressed(target, **decoded)
    else:
        with np.load(HERE / "selected.npz", allow_pickle=False) as saved:
            assert set(saved.files) == set(decoded)
            for k, row in decoded.items():
                assert np.array_equal(row, saved[k]), k
    print("PASS Willow replay, 100,000 development and 1,300,000 longer records", flush=True)


if __name__ == "__main__":
    main()
