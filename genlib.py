"""genlib.py - loads the MAD76 track and every data/mapN_params.mat as Track objects."""
import glob, json, os
import track as tk0
from track_multi import Track


def load_tracks():
    T = {"mad76": Track("data/t71_mad76_params.mat", tk0.FINISH, "mad76", start=(0.460, 0.350, 0.0))}
    for mat in sorted(glob.glob("data/map*_params.mat")):
        info = mat.replace("_params.mat", "_info.json")
        if os.path.exists(info):
            name = os.path.basename(mat).split("_")[0]
            T[name] = Track(mat, json.load(open(info))["FINISH"], name)
    if os.environ.get("EXTRA_MAPS"):
        info = json.load(open("data/newmap_info.json"))
        T["newmap"] = Track("data/newmap_params.mat", info["FINISH"], "newmap")
    if os.environ.get("EXTRA_X"):
        for mat in sorted(glob.glob("data/extra/[xyz]*_params.mat")):
            nm = os.path.basename(mat).split("_")[0]
            T[nm] = Track(mat, json.load(open(mat.replace("_params.mat", "_info.json")))["FINISH"], nm)
    if os.environ.get("FRESH"):          # fresh tracks of the final test (tools/make_fresh_tracks.py)
        for mat in sorted(glob.glob("data/fresh/f*_params.mat")):
            nm = os.path.basename(mat).split("_")[0]
            T[nm] = Track(mat, json.load(open(mat.replace("_params.mat", "_info.json")))["FINISH"], nm)
    return T


def pick(T, names):
    bad = [n for n in names if n not in T]
    if bad:
        raise SystemExit(f"unknown map(s) {bad}; available: {list(T)}")
    return [T[n] for n in names]
