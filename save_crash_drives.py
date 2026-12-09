"""save_crash_drives.py - save every collision of a diag_g2.py run as a video, without and with the filter."""
import argparse, csv, subprocess, sys
ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="results/shield/v4_val_lat035.csv")
ap.add_argument("--actor", default="runs/gen2_v4/actor_bestval.pt")
ap.add_argument("--headway", type=float, required=True, help="filter setting to compare with")
ap.add_argument("--lat", type=float, required=True)
a = ap.parse_args()
rows = [r for r in csv.DictReader(open(a.csv)) if float(r["headway"]) == 0.0]
print(f"{len(rows)} collisions without the filter in {a.csv}")
for r in rows:
    for hw in (0.0, a.headway):
        subprocess.run([sys.executable, "view_drive.py", "--actor", a.actor, "--map", r["map"], "--start", r["start"],
                        "--headway", str(hw), "--lat", str(a.lat), "--save", "--no-show"], check=False)
