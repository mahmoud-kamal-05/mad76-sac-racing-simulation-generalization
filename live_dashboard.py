#!/usr/bin/env python3
"""Live dashboard for stage-2 SAC training.

Reads train2.log (while it is being written), redraws live/dashboard.png every
few seconds and serves a small web page with the plots plus the newest
videos / images found in your run folders.

    python live_dashboard.py                      # then open http://localhost:8000/live/index.html
    python live_dashboard.py --log train2.log --every 5 --port 8000
    python live_dashboard.py --media "runs/**/*.mp4" --media "runs/**/*.png"
"""
import argparse, functools, glob, html, http.server, json, os, re, socketserver, threading, time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EP = re.compile(r"ep\s+(\d+) \| return\s+(-?[\d.]+) \| avg50\s+(-?[\d.]+) \| coll50\s+(\d+)% "
                r"\| viol50\s+(\d+)% \| alpha\s+([\d.]+) \| steps (\d+) \| (\d+)s")
EV = re.compile(r">>> EVALUATION after (\d+) episodes: return\s+(-?[\d.]+)\s+\(target\s+([\d.]+)\)")
EVD = re.compile(r"collisions in (\d+)/(\d+) episodes, rear-axle violations in (\d+)/(\d+)")

LIVE_DIR = "live"


def parse(path):
    eps, evals = [], []
    if not os.path.exists(path):
        return eps, evals
    with open(path, errors="replace") as f:
        for line in f:
            m = EP.search(line)
            if m:
                eps.append(dict(ep=int(m[1]), ret=float(m[2]), avg=float(m[3]), coll=int(m[4]),
                                viol=int(m[5]), alpha=float(m[6]), steps=int(m[7]), t=int(m[8])))
                continue
            m = EV.search(line)
            if m:
                evals.append(dict(ep=int(m[1]), ret=float(m[2]), target=float(m[3]), coll=None, viol=None))
                continue
            m = EVD.search(line)
            if m and evals:
                evals[-1]["coll"] = 100 * int(m[1]) / int(m[2])
                evals[-1]["viol"] = 100 * int(m[3]) / int(m[4])
    return eps, evals


def draw(eps, evals, out_png):
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
    fig.suptitle("Stage 2 training" + (f"  -  episode {eps[-1]['ep']}, {eps[-1]['steps']} steps, "
                 f"{eps[-1]['t'] / 60:.1f} min" if eps else "  -  waiting for data"), fontsize=14)
    x = [e["ep"] for e in eps]

    a = ax[0, 0]
    a.set_title("Return")
    if eps:
        a.plot(x, [e["ret"] for e in eps], color="tab:blue", alpha=0.35, label="episode (logged)")
        a.plot(x, [e["avg"] for e in eps], color="tab:blue", lw=2.2, label="avg50")
    if evals:
        a.plot([v["ep"] for v in evals], [v["ret"] for v in evals], "*", color="gold",
               mec="k", ms=14, label="evaluation")
        a.axhline(evals[-1]["target"], color="green", ls="--", label=f"target {evals[-1]['target']:g}")
    a.set_xlabel("episode"); a.grid(alpha=.3); a.legend(loc="upper left", fontsize=8)

    a = ax[0, 1]
    a.set_title("Collisions and rear-axle violations (last 50 eps)")
    if eps:
        a.plot(x, [e["coll"] for e in eps], color="tab:red", lw=2, label="collisions %")
        a.plot(x, [e["viol"] for e in eps], color="tab:orange", lw=2, label="violations %")
    a.set_ylim(-2, 102); a.set_xlabel("episode"); a.grid(alpha=.3); a.legend(fontsize=8)

    a = ax[0, 2]
    a.set_title("Entropy weight alpha")
    if eps:
        a.plot(x, [e["alpha"] for e in eps], color="tab:purple", lw=2)
    a.set_xlabel("episode"); a.grid(alpha=.3)

    a = ax[1, 0]
    a.set_title("Environment steps vs wall time")
    if eps:
        a.plot([e["t"] / 60 for e in eps], [e["steps"] for e in eps], color="tab:green", lw=2)
    a.set_xlabel("minutes"); a.set_ylabel("env steps"); a.grid(alpha=.3)

    a = ax[1, 1]
    a.set_title("Evaluation return")
    if evals:
        a.plot([v["ep"] for v in evals], [v["ret"] for v in evals], "o-", color="goldenrod", lw=2)
        a.axhline(evals[-1]["target"], color="green", ls="--")
    else:
        a.text(.5, .5, "no evaluation yet", ha="center", va="center", transform=a.transAxes, color="gray")
    a.set_xlabel("episode"); a.grid(alpha=.3)

    a = ax[1, 2]
    a.set_title("Evaluation failures (% of eval episodes)")
    ev = [v for v in evals if v["coll"] is not None]
    if ev:
        a.plot([v["ep"] for v in ev], [v["coll"] for v in ev], "o-", color="tab:red", label="collisions")
        a.plot([v["ep"] for v in ev], [v["viol"] for v in ev], "s-", color="tab:orange", label="rear-axle viol.")
        a.legend(fontsize=8)
    else:
        a.text(.5, .5, "no evaluation yet", ha="center", va="center", transform=a.transAxes, color="gray")
    a.set_ylim(-2, 102); a.set_xlabel("episode"); a.grid(alpha=.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    tmp = out_png + ".tmp.png"
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    os.replace(tmp, out_png)


def find_media(patterns, n_vid=1, n_img=4):
    files = []
    for p in patterns:
        files += glob.glob(p, recursive=True)
    files = [f for f in set(files) if os.path.isfile(f) and not f.startswith(LIVE_DIR + os.sep)]
    files.sort(key=os.path.getmtime, reverse=True)
    vids = [f for f in files if f.lower().endswith((".mp4", ".webm"))][:n_vid]
    imgs = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg", ".gif"))][:n_img]
    return vids, imgs


def media_fragment(vids, imgs):
    parts = []
    for v in vids:
        parts.append(f'<div class="card"><div>{html.escape(v)}</div>'
                     f'<video src="../{html.escape(v)}?m={int(os.path.getmtime(v))}" controls loop muted '
                     f'height="320"></video></div>')
    for i in imgs:
        parts.append(f'<div class="card"><div>{html.escape(i)}</div>'
                     f'<img src="../{html.escape(i)}?m={int(os.path.getmtime(i))}" height="320"></div>')
    return "\n".join(parts) or "<i>No videos/images found yet (pass --media patterns).</i>"


PAGE = """<!doctype html><meta charset="utf-8"><title>Stage 2 live</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}
.card{display:inline-block;margin:6px;vertical-align:top;font-size:12px}
#dash{max-width:100%}</style>
<h2>Stage 2 training - live</h2>
<img id="dash" src="dashboard.png">
<h3>Latest videos / images</h3><div id="media">__MEDIA__</div>
<script>
setInterval(()=>{document.getElementById('dash').src='dashboard.png?t='+Date.now()},4000);
setInterval(async()=>{try{const t=await (await fetch('media.html?t='+Date.now())).text();
 const m=document.getElementById('media'); if(m.dataset.h!==t){m.innerHTML=t;m.dataset.h=t;}}catch(e){}},15000);
</script>"""


def write_text(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def serve(port):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.getcwd())
    handler.log_message = lambda *a, **k: None
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="train2.log")
    ap.add_argument("--every", type=float, default=5.0, help="seconds between redraws")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--media", action="append",
                    help="glob for videos/images, repeatable (default: runs/**/*.mp4, runs/**/*.png, *.mp4, *.png)")
    a = ap.parse_args()
    patterns = a.media or ["runs/**/*.mp4", "runs/**/*.png", "*.mp4", "*.png"]

    os.makedirs(LIVE_DIR, exist_ok=True)
    serve(a.port)
    print(f"Open http://localhost:{a.port}/live/index.html   (Ctrl+C to stop)")

    n = 0
    while True:
        eps, evals = parse(a.log)
        draw(eps, evals, os.path.join(LIVE_DIR, "dashboard.png"))
        if n % 3 == 0:
            frag = media_fragment(*find_media(patterns))
            write_text(os.path.join(LIVE_DIR, "media.html"), frag)
            write_text(os.path.join(LIVE_DIR, "index.html"), PAGE.replace("__MEDIA__", frag))
        n += 1
        time.sleep(a.every)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
