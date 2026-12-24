import re, json, glob, os
def parse(p):
    out = {}; cur = None
    for l in open(p):
        if l.startswith("-----"): cur = l[5:].strip(); out[cur] = {}; continue
        m = re.match(r"^(\S+)\s+([\d.]+)\s+(\d+)/8\s+(\d+)/8\s+(\d+)/8\s+(\d+)/8\s+(\d+) %\s+([\d.]+|nan|-+)", l)
        if cur and m:
            out[cur][m.group(1)] = dict(laps=int(m.group(3)), coll=int(m.group(4)), left=int(m.group(5)), rear=int(m.group(6)), frac=int(m.group(7)),
                                        t=float(m.group(8)) if re.match(r"[\d.]+$", m.group(8)) else None)
    return out
R = {}
for d, pat in (("f6", "figdata/f6/test_*.txt"), ("f5", "figdata/f5/test_*.txt")):
    for p in sorted(glob.glob(pat)):
        R.setdefault(d, {})[os.path.basename(p)[5:-4]] = parse(p)
json.dump(R, open("figdata/f6/parsed.json", "w"), indent=1)
M = ["map3", "map5", "map7", "x6", "z1", "z8"]
for tag, blocks in R["f6"].items():
    for b, mp in blocks.items():
        if not mp: continue
        L = sum(mp[m]["laps"] for m in M); C = sum(mp[m]["coll"] for m in M); D = sum(mp[m]["left"] for m in M)
        print(f"{tag:12s} {b:38s} laps {L:2d} coll {C:2d} left {D} out {48-L-C-D}  per map {[mp[m]['laps'] for m in M]}  t {[mp[m]['t'] for m in M]}")
for tag, blocks in R["f5"].items():
    for b, mp in blocks.items():
        if not mp or "filter 5" not in b or "opponent" in b: continue
        L = sum(mp[m]["laps"] for m in M); C = sum(mp[m]["coll"] for m in M); D = sum(mp[m]["left"] for m in M)
        print(f"F5 {tag:12s} {b:30s} laps {L} coll {C} left {D} out {48-L-C-D} t {[mp[m]['t'] for m in M]}")
