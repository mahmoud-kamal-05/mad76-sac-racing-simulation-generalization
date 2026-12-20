"""prints the total completed laps of one test block of an eval_gen2.py output file.
usage: python tools/laps_total.py results/recipe/s3GA_s0.txt "TEST validation-selected, no filter" """
import re, sys
f, head = sys.argv[1], sys.argv[2]; on = False; tot = 0
for line in open(f):
    if line.startswith("-----"):
        on = line[5:].strip() == head; continue
    m = re.match(r"^(\S+)\s+[\d.]+\s+(\d+)/8\s", line)
    if on and m: tot += int(m.group(2))
print(tot)
