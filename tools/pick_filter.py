"""Choose the horizon of the track-boundary filter from validation runs (rule fixed before testing).

Input: lines "<horizon> === ... laps X/N ... | collisions C | left road D | ..." as written by tools/run_s3.sh.
Rule: most completed laps; on a tie fewer drives off the road, then fewer collisions, then the shorter horizon."""
import re, sys
best = None
for line in open(sys.argv[1]):
    m = re.match(r"(\d+)\s+=== .*laps (\d+)/(\d+).*collisions (\d+) \| left road (\d+)", line)
    if not m: continue
    h, laps, n, col, left = map(int, m.groups())
    key = (-laps, left, col, h)
    if best is None or key < best[0]: best = (key, h)
print(best[1] if best else 12)
