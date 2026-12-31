"""Offline paired comparison for Section 7.3.4. Run replay.py for raw detector files."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O.")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
WINDOW = HERE.parent / "willow"


def main():
    maps = json.loads(gzip.decompress((HERE / "layouts.json.gz").read_bytes()))
    with (BASE / "willow_series.csv").open(encoding="utf8") as stream:
        windows = {(r["basis"], int(r["T"])): r for r in csv.DictReader(stream) if r["h"] == "4"}
    with (HERE / "results.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    durations = json.loads((WINDOW / "selection.json").read_text())["test_rounds"]
    assert len(durations) == 13 and min(durations) == 13 and max(durations) == 250
    assert set(windows) == {(b, t) for b in "ZX" for t in durations}
    assert len(rows) == 28 and {(r["basis"], int(r["T"])) for r in rows} == set(windows) | {("Z", 10), ("X", 10)}
    totals = {t: np.zeros(5, dtype=np.int64) for t in durations}
    supported = {"X": 0, "Z": 0}
    with np.load(HERE / "selected.npz", allow_pickle=False) as packed:
        assert set(maps) == set(packed.files) == {r["basis"] + r["T"] for r in rows}
        for row in rows:
            b, t = row["basis"], int(row["T"])
            key = b + str(t)
            plan = maps[key]
            with np.load(WINDOW / "data" / f"{b}_{t:03d}.npz", allow_pickle=False) as z:
                truth, ref = z["truth"], z["reference"]
                meta = json.loads(str(z["meta"]))
                h = next(i for i, p in enumerate(meta["bits"]) if p["h"] == 4)
                win = z["decision"][h]
            assert (meta["basis"], meta["T"], meta["repair"]) == (b, t, 0)
            assert (plan["basis"], plan["rounds"], plan["distance"]) == (b, t, 7)
            assert plan["prior_sha256"] in meta["files"].values()
            kept = plan["kept_including_frame"]
            masks = plan["mask_indices"]
            assert len(masks) == 3 * (t + 1) and kept[:len(masks)] == masks
            assert kept[-1] == 10 * t - 1 and len(kept) == 3*t + 4 + (b == "X")
            assert sorted(kept + plan["irrelevant"] + plan["strictly_dominated"]) == list(range(10*t))
            assert len(kept) == plan["bits"] == int(row["selected_bits"])
            assert meta["bits"][h]["total"] == plan["original_bits"] == int(row["original_bits"]) == 10*t
            selected = np.unpackbits(packed[key], bitorder="little")
            assert ref.shape == selected.shape == win.shape == truth.shape == (50000,)
            assert len(selected) == int(row["shots"])
            assert hashlib.sha256(selected.tobytes()).hexdigest() == row["selected_sha256"]
            changes = np.count_nonzero(selected != ref)
            errors = np.count_nonzero(ref != truth)
            assert changes == int(row["changed"]) == 0
            assert errors == int(row["original_errors"])
            assert np.count_nonzero(selected != truth) == int(row["selected_errors"])
            if t == 10:  # Development data are not part of the duration comparison.
                assert errors == {"Z": 3882, "X": 4068}[b]
                continue
            v = windows[b, t]
            late = meta["bits"][h]["late"]
            assert late == int(v["late_bits"]) == {"Z": 34, "X": 37}[b]
            assert int(v["total_bits"]) == 10*t and int(v["shots"]) == len(win)
            d, e = np.count_nonzero(win != ref), np.count_nonzero(win != truth)
            assert (d, e, errors) == (int(v["changed"]), int(v["window_errors"]), int(v["ref_errors"]))
            meets = float(v["hi99_pct"]) <= 0.10
            assert v["status"] == ("supported" if meets else "undetermined")
            supported[b] += int(meets)
            totals[t] += (len(ref), changes, d, errors, e)
    assert tuple(totals[13]) == (100000, 0, 33, 10411, 10416)
    assert tuple(totals[250]) == (100000, 0, 47, 49612, 49617)
    assert supported == {"X": 13, "Z": 5}
    shots, reduced, early, _, _ = sum(totals.values())
    assert (shots, reduced, early) == (1300000, 0, 647)
    print(f"PASS Willow contacts | {reduced:,} changes in {shots:,} decisions | 250 rounds: 2,500 -> 754 Z / 755 X bits")
    print(f"Separate four-plane window | {early:,} changes ({100*early/shots:.3f}%) | 13/13 X and 5/13 Z met the criterion")
    print("Pooled full-strip errors at 13 and 250 rounds: 10.41% and 49.61%. Development rows excluded.")


if __name__ == "__main__":
    main()
