#!/usr/bin/env python3
"""Professional live dashboard for stage-2 SAC training.

    python live_dashboard.py
    open http://localhost:8000/live_g2v6/index.html
Optional: --total-episodes N / --total-steps N enable "training progress" bars.
"""
import argparse, functools, http.server, json, os, re, shutil, socketserver, subprocess, threading, time

EP = re.compile(r"ep\s+(\d+) \| return\s+(-?[\d.]+) \| avg50\s+(-?[\d.]+) \| coll50\s+(\d+)% "
                r"\| viol50\s+(\d+)% \| alpha\s+([\d.]+) \| steps (\d+) \| (\d+)s")
EV = re.compile(r">>> EVALUATION after (\d+) episodes: return\s+(-?[\d.]+)\s+\(target\s+([\d.]+)\)")
EVD = re.compile(r"collisions in (\d+)/(\d+) episodes, rear-axle violations in (\d+)/(\d+)")

LIVE_DIR = "live_g2v6"


def parse(path):
    eps, evals = [], []
    with open(path, errors="replace") as f:
        for line in f:
            m = EP.search(line)
            if m:
                eps.append([int(m[1]), float(m[2]), float(m[3]), int(m[4]), int(m[5]),
                            float(m[6]), int(m[7]), int(m[8])])
                continue
            m = EV.search(line)
            if m:
                evals.append(dict(ep=int(m[1]), ret=float(m[2]), target=float(m[3]), coll=None, viol=None))
                continue
            m = EVD.search(line)
            if m and evals:
                evals[-1]["coll"] = round(100 * int(m[1]) / int(m[2]), 1)
                evals[-1]["viol"] = round(100 * int(m[3]) / int(m[4]), 1)
    return eps, evals


class LogCache:
    def __init__(self, path):
        self.path, self.key, self.eps, self.evals = path, None, [], []

    def get(self):
        try:
            st = os.stat(self.path)
        except OSError:
            return [], [], None
        key = (st.st_mtime, st.st_size)
        if key != self.key:
            self.eps, self.evals = parse(self.path)
            self.key = key
        return self.eps, self.evals, st.st_mtime


class ProcWatch:
    """Only checks whether the training script is running (no CPU/RAM metrics)."""

    def __init__(self, proc_name):
        self.proc_name = proc_name.encode()
        self.pid, self.pid_scan = None, 0.0
        self.proc = dict(pid=None)

    def _find_pid(self):
        me = os.getpid()
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) == me:
                continue
            try:
                with open(f"/proc/{d}/cmdline", "rb") as f:
                    args = f.read().split(b"\0")
            except Exception:
                continue
            if any(a.endswith(self.proc_name) for a in args):
                return int(d)
        return None

    def sample(self):
        now = time.time()
        if (self.pid is None and now - self.pid_scan > 10) or (self.pid and not os.path.exists(f"/proc/{self.pid}")):
            self.pid = self._find_pid()
            self.pid_scan = now
        self.proc = dict(pid=self.pid)


def update_poster(vpath, state):
    """Still frame of the video (used in screenshots, because headless Chromium cannot play H.264)."""
    if not vpath.endswith(".mp4") or not shutil.which("ffmpeg"):
        return
    m = os.path.getmtime(vpath)
    if state.get("m") == m:
        return
    out = os.path.join(LIVE_DIR, "video_frame.png")
    tmp = os.path.join(LIVE_DIR, "video_frame.tmp.png")
    for ss in ("4", "1", "0"):
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", ss, "-i", vpath, "-frames:v", "1", tmp],
                           timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
                os.replace(tmp, out)
                state["m"] = m
                return
        except Exception:
            pass


def media_list(media_dir, pstate):
    slots = {"video": ["latest.mp4", "latest.webm", "latest.gif"], "stats": ["stats.png"], "traj": ["trajectories.png"]}
    out = []
    for slot, names in slots.items():
        cands = [os.path.join(media_dir, n) for n in names if os.path.isfile(os.path.join(media_dir, n))]
        if not cands:
            continue
        f = max(cands, key=os.path.getmtime)
        m = os.path.getmtime(f)
        item = dict(slot=slot, url=f"../{os.path.relpath(f)}?m={int(m)}", mtime=m,
                    kind="video" if f.endswith((".mp4", ".webm")) else "img")
        if item["kind"] == "video":
            update_poster(f, pstate)
            if os.path.exists(os.path.join(LIVE_DIR, "video_frame.png")):
                item["poster"] = f"video_frame.png?m={int(pstate.get('m', 0))}"
        out.append(item)
    return out


def write_text(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MAD76 - Stage 2 multi-map attempt 6 (wider sensing: 0.15 m behind to 0.50 m ahead, lateral speed)</title>
<style>
:root{--bg:#0b0c0e;--panel:#141619;--line:#2a2e33;--fg:#d8d9da;--muted:#8e9399;
--blue:#5794f2;--green:#73bf69;--yellow:#f2cc0c;--orange:#ff9830;--red:#f2495c;--purple:#b877d9;--cyan:#4fd1c5;--gold:#fade2a}
*{box-sizing:border-box}
html{background:var(--bg)}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.top{position:sticky;top:0;z-index:20;display:flex;justify-content:space-between;align-items:center;gap:16px;
padding:10px 20px;background:#111317;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:12px}
.bt{font-size:15px;font-weight:600;color:#fff}.bs{font-size:11.5px;color:var(--muted)}
.chips{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end}
.chip{display:inline-flex;align-items:center;gap:7px;padding:4px 10px;border:1px solid var(--line);border-radius:999px;
background:var(--panel);font-size:12px;color:var(--muted)}
.chip b{color:var(--fg);font-weight:600}
.dot{width:8px;height:8px;border-radius:50%;background:var(--muted)}
.dot.on{background:var(--green);animation:pulse 1.8s infinite}
.dot.off{background:var(--red)}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(115,191,105,.6)}100%{box-shadow:0 0 0 8px rgba(115,191,105,0)}}
.wrap{max-width:1680px;margin:0 auto;padding:0 20px 28px}
section{padding-top:14px}
.sh{display:flex;justify-content:space-between;align-items:center;margin:0 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sh h2{margin:0;font-size:11.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:600}
.snapinfo{display:none;color:var(--muted);font-size:11.5px}
.g{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:12px}
.g+.g{margin-top:12px}
.s2{grid-column:span 2}.s4{grid-column:span 4}.s6{grid-column:span 6}.s8{grid-column:span 8}.s12{grid-column:span 12}
.card{background:var(--panel);border:1px solid var(--line);border-radius:6px;display:flex;flex-direction:column;min-width:0}
.ch{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:9px 12px;border-bottom:1px solid var(--line)}
.ct{font-weight:600;color:#e6e8ea;font-size:13px}.cs{color:var(--muted);font-size:11.5px}
.cb{padding:8px 12px 10px;flex:1;min-height:0}
.cb.flush{padding:0}
.tile{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--ac);border-radius:6px;
padding:10px 12px;display:flex;flex-direction:column;gap:2px;min-width:0}
.tl{color:var(--muted);font-size:11.5px}
.tv{font-size:28px;font-weight:600;color:#fff;font-variant-numeric:tabular-nums;line-height:1.15}
.td{font-size:11.5px;min-height:16px}
.spark{height:28px;margin-top:4px}
.good{color:var(--green)}.bad{color:var(--red)}.warn{color:var(--orange)}.muted{color:var(--muted)}
.bars{display:grid;grid-template-columns:1fr 1fr;gap:14px 28px;padding:14px 14px 12px}
.bars .pb:last-child:nth-child(odd){grid-column:1/-1}
.pbh{display:flex;justify-content:space-between;margin-bottom:5px;gap:8px}
.pbh b{color:#fff;font-variant-numeric:tabular-nums}
.track{height:10px;background:#23272c;border-radius:5px;overflow:hidden}
.track i{display:block;height:100%;border-radius:5px;transition:width .6s}
.pbn{font-size:11px;color:var(--muted);margin-top:3px;min-height:14px}
.info{display:grid;grid-template-columns:auto 1fr;gap:8px 14px;padding:14px;margin:0;font-size:12.5px}
.info dt{color:var(--muted)}.info dd{margin:0;text-align:right;color:#e6e8ea;font-variant-numeric:tabular-nums}
.chart{position:relative;height:262px}
.legend{display:flex;gap:14px;height:24px;align-items:center;font-size:11.5px;color:var(--muted);flex-wrap:wrap}
.legend i{display:inline-block;width:10px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.tk{fill:#8e9399;font-size:10.5px}.gl{stroke:#23272c}.gv{stroke:#1b1e22}.cross{stroke:#6e7681;stroke-dasharray:3 3}.rl{font-size:10px}
.tip{display:none;position:absolute;pointer-events:none;background:#0b0c0e;border:1px solid #3a3f45;border-radius:4px;
padding:6px 8px;font-size:11.5px;z-index:5;white-space:nowrap}
.tip div{display:flex;gap:8px;align-items:center}.tip i{width:8px;height:8px;border-radius:2px}
.tip b{margin-left:auto;padding-left:12px;color:#fff}.tip .th{color:var(--muted);margin-bottom:3px}
.nodata{display:flex;align-items:center;justify-content:center;color:var(--muted)}
.mbox{aspect-ratio:2/1;display:flex;align-items:center;justify-content:center;background:#0e1013;overflow:hidden}
.mbox video,.mbox img{width:100%;height:100%;object-fit:contain;display:block}
.mbox .shotimg{display:none}
.ph{text-align:center;color:var(--muted);line-height:1.7;padding:12px}
.tbl{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:12.5px}
.tbl th{color:var(--muted);font-weight:500;text-align:right;padding:7px 12px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--panel)}
.tbl td{padding:5px 12px;text-align:right;border-bottom:1px solid #1d2024}
.tbl th:first-child,.tbl td:first-child{text-align:left}
.tbl tr.ok td{color:var(--green)}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:11.5px;border:1px solid}
.p-col{color:var(--red);border-color:#6a2230}.p-crash{color:var(--orange);border-color:#6a4220}.p-time{color:var(--green);border-color:#2f5d2b}
.new{background:var(--green);color:#0b0c0e;border-radius:4px;padding:0 6px;font-size:10.5px;margin-left:8px;font-weight:700}
.scroll{max-height:340px;overflow:auto}
body.shot .scroll{max-height:none}
footer{color:var(--muted);font-size:11.5px;text-align:center;padding:18px 0 0}
body.shot .top{position:static}
body.shot .snapinfo{display:block}
body.shot .dot.on{animation:none}
body.shot .tip{display:none!important}
body.shot .mbox .shotimg{display:block}
body.shot .mbox video{display:none}
body.shot section{padding:14px 16px 16px;background:var(--bg)}
@media(max-width:1300px){.s2{grid-column:span 4}.s4{grid-column:span 6}.s8,.wide-md{grid-column:span 12}
.g>.s4:last-child:nth-child(odd){grid-column:span 12}}
@media(max-width:800px){.s2{grid-column:span 6}.s4,.s6{grid-column:span 12}.bars{grid-template-columns:1fr}
.top{flex-direction:column;align-items:flex-start}.chips{justify-content:flex-start}}
</style></head><body>
<header class="top">
 <div class="brand">
  <svg width="30" height="30" viewBox="0 0 32 32"><rect width="32" height="32" rx="7" fill="#1f6feb"/>
  <path d="M7 21a9 9 0 1 1 18 0" fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/>
  <path d="M16 21l5-7" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/></svg>
  <div><div class="bt">MAD76 &middot; Stage 2 attempt 6 on 5 maps (1 opponent, wider sensing)</div>
  <div class="bs">Soft Actor-Critic with opponent cars &middot; source: <span id="logname">train2.log</span></div></div>
 </div>
 <div class="chips">
  <span class="chip"><i class="dot" id="dot"></i><b id="live_txt">Connecting</b></span>
  <span class="chip" id="chip_goal">Target <b id="goal_txt">-</b></span>
  <span class="chip">Refresh <b>2 s</b></span>
  <span class="chip">Updated <b id="upd">-</b></span>
 </div>
</header>
<div class="wrap">

<section id="sec-overview">
 <div class="sh"><h2>Overview</h2><span class="snapinfo"></span></div>
 <div class="g" id="tiles"></div>
 <div class="g">
  <div class="card s8"><div class="ch"><span class="ct">Progress to goal</span><span class="cs">bar = how close to the required result</span></div>
   <div class="bars" id="bars"></div></div>
  <div class="card s4 wide-md"><div class="ch"><span class="ct">Run information</span><span class="cs" id="info_sub"></span></div>
   <dl class="info" id="info"></dl></div>
 </div>
</section>

<section id="sec-live">
 <div class="sh"><h2>Live episode monitor and records</h2><span class="snapinfo"></span></div>
 <div class="g" id="live_tiles"></div>
 <div class="g">
  <div class="card s6"><div class="ch"><span class="ct">Records</span><span class="cs">replaced only when beaten</span></div><dl class="info" id="rec"></dl></div>
  <div class="card s6"><div class="ch"><span class="ct">Evaluations ranked by failures</span><span class="cs">fewest failures first</span></div><div class="cb flush scroll" id="evtab"></div></div>
 </div>
 <div class="g">
  <div class="card s6"><div class="ch"><span class="ct">Return per episode</span><span class="cs">last 400 episodes</span></div><div class="cb"><div class="chart" id="c_lret"></div></div></div>
  <div class="card s6"><div class="ch"><span class="ct">Outcomes, rolling 50 episodes</span><span class="cs">% of episodes</span></div><div class="cb"><div class="chart" id="c_lout"></div></div></div>
 </div>
 <div class="g"><div class="card s12"><div class="ch"><span class="ct">Latest episodes</span><span class="cs" id="live_note"></span></div><div class="cb flush scroll" id="eptab"></div></div></div>
</section>

<section id="sec-curves">
 <div class="sh"><h2>Training curves</h2><span class="snapinfo"></span></div>
 <div class="g">
  <div class="card s4"><div class="ch"><span class="ct">Return</span><span class="cs">per logged episode, avg of 50, evaluation</span></div><div class="cb"><div class="chart" id="c_ret"></div></div></div>
  <div class="card s4"><div class="ch"><span class="ct">Collisions and violations</span><span class="cs">% of last 50 training episodes</span></div><div class="cb"><div class="chart" id="c_fail"></div></div></div>
  <div class="card s4"><div class="ch"><span class="ct">Evaluation return</span><span class="cs">fixed test, deterministic actor</span></div><div class="cb"><div class="chart" id="c_evret"></div></div></div>
  <div class="card s4"><div class="ch"><span class="ct">Evaluation failures</span><span class="cs">% of evaluation episodes</span></div><div class="cb"><div class="chart" id="c_evfail"></div></div></div>
  <div class="card s4"><div class="ch"><span class="ct">Entropy weight &alpha;</span><span class="cs">exploration strength</span></div><div class="cb"><div class="chart" id="c_alpha"></div></div></div>
  <div class="card s4"><div class="ch"><span class="ct">Environment steps</span><span class="cs">cumulative, vs wall time</span></div><div class="cb"><div class="chart" id="c_steps"></div></div></div>
 </div>
</section>

<section id="sec-throughput">
 <div class="sh"><h2>Training throughput</h2><span class="snapinfo"></span></div>
 <div class="g">
  <div class="card s12"><div class="ch"><span class="ct">Training throughput</span><span class="cs">environment steps per second</span></div><div class="cb"><div class="chart" id="c_thr"></div></div></div>
 </div>
</section>

<section id="sec-visuals">
 <div class="sh"><h2>Live visuals</h2><span class="snapinfo"></span></div>
 <div class="g">
  <div class="card s6"><div class="ch"><span class="ct">Latest drive</span><span class="cs" id="mt_video">white = ego car, red = opponents</span></div><div class="cb flush"><div class="mbox" id="m_video"></div></div></div>
  <div class="card s6"><div class="ch"><span class="ct">Return and speed statistics</span><span class="cs" id="mt_stats"></span></div><div class="cb flush"><div class="mbox" id="m_stats"></div></div></div>
  <div class="card s12"><div class="ch"><span class="ct">Trajectories coloured by speed</span><span class="cs" id="mt_traj">dashed red = opponents</span></div><div class="cb flush"><div class="mbox" id="m_traj"></div></div></div>
 </div>
</section>
<script>
(async()=>{try{
 const p=await (await fetch('paper_eval.json?t='+Date.now(),{cache:'no-store'})).json();
 const f=(x,k)=>x==null?'-':Number(x).toFixed(k);
 let rows='';
 Object.entries(p.seeds).forEach(([s,r])=>{rows+='<tr><td>seed '+s+'</td><td>'+r.viol+'</td><td>'+r.coll+'</td><td>'+r.crash+'</td><td>'+f(r.mn,3)+' / '+f(r.mx,3)+' / '+f(r.mean,3)+'</td></tr>';});
 const m=p.mean,q=p.paper;
 rows+='<tr style="font-weight:600"><td>mean</td><td>'+f(m.viol,1)+'</td><td>'+f(m.coll,2)+'</td><td>'+f(m.crash,1)+'</td><td>'+f(m.mn,3)+' / '+f(m.mx,3)+' / '+f(m.mean,3)+'</td></tr>';
 rows+='<tr style="opacity:.8"><td>paper, Table VI</td><td>'+q.viol+'</td><td>'+q.coll+'</td><td>-</td><td>'+f(q.mn,3)+' / '+f(q.mx,3)+' / -</td></tr>';
 const c=document.createElement('div');c.className='card';c.style.margin='14px';
 c.innerHTML='<div class="ch"><span class="ct">Paper test (Table VI, 3 opponents)</span><span class="cs">'+p.actor+' &middot; '+p.laps+' laps per seed</span></div><div class="cb"><table style="width:100%;border-collapse:collapse;font-size:13px"><tr style="text-align:left"><th>run</th><th>violations</th><th>collisions</th><th>crashes</th><th>lap min / max / mean (s)</th></tr>'+rows+'</table></div>';
 document.querySelector('footer').before(c);
}catch(e){}})();
</script>
<footer>Live episode panel and records update after every episode &middot; training curves when train2.log gets a new line (every 25 episodes) &middot; visuals when a new best actor is saved</footer>
</div>

<script>
if(location.search.includes('shot=1'))document.body.classList.add('shot');
const $=id=>document.getElementById(id);
const C={blue:'#5794f2',green:'#73bf69',yellow:'#f2cc0c',orange:'#ff9830',red:'#f2495c',purple:'#b877d9',cyan:'#4fd1c5',gold:'#fade2a'};
const nf=(v,d=1)=>(v===null||v===undefined||isNaN(v))?'-':(+v).toFixed(d);
const fmtK=v=>{const a=Math.abs(v);return a>=1e6?(+(v/1e6).toFixed(2))+'M':a>=1e4?(+(v/1e3).toFixed(1))+'k':String(+(+v).toFixed(3))};
const dur=s=>{s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=s%60;return h?`${h}h ${m}m`:m?`${m}m ${x}s`:`${x}s`};

function niceTicks(a,b,n){const span=b-a;if(!(span>0))return[a];const raw=span/n,p=Math.pow(10,Math.floor(Math.log10(raw))),f=raw/p;
 const s=(f<1.5?1:f<3?2:f<7?5:10)*p,out=[];for(let v=Math.ceil(a/s)*s;v<=b+1e-9;v+=s)out.push(+v.toFixed(10));return out;}

function chart(el,cfg){try{return chart_(el,cfg);}catch(e){console.error('chart',el.id,e);}}
function chart_(el,cfg){
 const W=Math.max(240,el.clientWidth),H=el.clientHeight||262,LEG=24,SH=H-LEG;
 const sig=W+'|'+cfg.series.map(s=>s.data.length+':'+(s.data.length?s.data[s.data.length-1].join(','):'')).join('|')+'|'+(cfg.refs||[]).map(r=>r.y).join(',');
 if(el._sig===sig)return;
 if(el._sig&&el.matches(':hover'))return;
 el._sig=sig;
 const all=[];cfg.series.forEach(s=>s.data.forEach(p=>all.push(p)));
 if(!all.length){el.innerHTML=`<div class="nodata" style="height:${H}px">${cfg.empty||'Waiting for data...'}</div>`;return;}
 const m={l:48,r:14,t:8,b:36},iw=W-m.l-m.r,ih=SH-m.t-m.b;
 let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
 all.forEach(p=>{if(p[0]<x0)x0=p[0];if(p[0]>x1)x1=p[0];if(p[1]<y0)y0=p[1];if(p[1]>y1)y1=p[1];});
 (cfg.refs||[]).forEach(r=>{y0=Math.min(y0,r.y);y1=Math.max(y1,r.y);});
 if(cfg.xmin!==undefined)x0=cfg.xmin;if(cfg.xmax!==undefined)x1=cfg.xmax;if(x1===x0)x1=x0+1;
 if(cfg.ymin!==undefined)y0=cfg.ymin;else{y0-=((y1-y0)||1)*.1;}
 if(cfg.ymax!==undefined)y1=cfg.ymax;else{y1+=((y1-y0)||1)*.1;}
 const sx=v=>m.l+(v-x0)/(x1-x0)*iw,sy=v=>m.t+ih-(v-y0)/(y1-y0)*ih,yf=cfg.yf||fmtK,xf=cfg.xf||fmtK;
 let g='';
 niceTicks(y0,y1,5).forEach(v=>{g+=`<line class="gl" x1="${m.l}" x2="${W-m.r}" y1="${sy(v)}" y2="${sy(v)}"/><text class="tk" x="${m.l-6}" y="${sy(v)+3}" text-anchor="end">${yf(v)}</text>`;});
 niceTicks(x0,x1,Math.max(3,Math.floor(iw/90))).forEach(v=>{g+=`<line class="gv" x1="${sx(v)}" x2="${sx(v)}" y1="${m.t}" y2="${m.t+ih}"/><text class="tk" x="${sx(v)}" y="${m.t+ih+14}" text-anchor="middle">${xf(v)}</text>`;});
 if(cfg.xl)g+=`<text class="tk" x="${m.l+iw/2}" y="${SH-3}" text-anchor="middle">${cfg.xl}</text>`;
 cfg.series.forEach(s=>{if(!s.data.length)return;
  const pts=s.data.map(p=>`${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`),base=m.t+ih;
  if(s.area)g+=`<polygon points="${sx(s.data[0][0]).toFixed(1)},${base} ${pts.join(' ')} ${sx(s.data[s.data.length-1][0]).toFixed(1)},${base}" fill="${s.color}" fill-opacity=".14"/>`;
  if(s.line!==false)g+=`<polyline fill="none" stroke="${s.color}" stroke-width="${s.w||2}" stroke-opacity="${s.op||1}" stroke-linejoin="round" points="${pts.join(' ')}"/>`;
  if(s.markers)s.data.forEach(p=>{g+=`<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="${s.r||3.5}" fill="${s.color}" stroke="#0b0c0e" stroke-width="1"/>`;});
 });
 (cfg.refs||[]).forEach(r=>{g+=`<line x1="${m.l}" x2="${W-m.r}" y1="${sy(r.y)}" y2="${sy(r.y)}" stroke="${r.color}" stroke-dasharray="5 4"/><text class="rl" x="${W-m.r-4}" y="${sy(r.y)-4}" text-anchor="end" fill="${r.color}">${r.label}</text>`;});
 g+=`<line class="cross" y1="${m.t}" y2="${m.t+ih}" style="display:none"/>`;
 const leg=cfg.series.filter(s=>s.name).map(s=>`<span><i style="background:${s.color}"></i>${s.name}</span>`).join('');
 el.innerHTML=`<div class="legend">${leg}</div><svg width="${W}" height="${SH}">${g}</svg><div class="tip"></div>`;
 const svg=el.querySelector('svg'),tip=el.querySelector('.tip'),cross=svg.querySelector('.cross');
 svg.addEventListener('mouseleave',()=>{tip.style.display='none';cross.style.display='none';});
 svg.addEventListener('mousemove',ev=>{
  const r=svg.getBoundingClientRect(),px=(ev.clientX-r.left)*(W/r.width);
  if(px<m.l||px>W-m.r){tip.style.display='none';cross.style.display='none';return;}
  const mx=x0+(px-m.l)/iw*(x1-x0);let rows='',best=null;
  cfg.series.forEach(s=>{if(!s.data.length)return;let b=s.data[0],bd=Infinity;
   for(const p of s.data){const d=Math.abs(p[0]-mx);if(d<bd){bd=d;b=p;}}
   if(s.name)rows+=`<div><i style="background:${s.color}"></i>${s.name}<b>${yf(b[1])}</b></div>`;
   if(best===null||bd<best[1])best=[b[0],bd];});
  if(best===null)return;
  const cx=sx(best[0]);cross.setAttribute('x1',cx);cross.setAttribute('x2',cx);cross.style.display='block';
  tip.innerHTML=`<div class="th">${cfg.xl?cfg.xl+' ':''}${xf(best[0])}</div>`+rows;tip.style.display='block';
  const tw=tip.offsetWidth;tip.style.left=(cx+14+tw>W?cx-14-tw:cx+14)+'px';tip.style.top=(LEG+6)+'px';
 });
}

function spark(el,vals,color){vals=vals.filter(v=>v!==null&&v!==undefined).slice(-60);
 if(vals.length<2){el.innerHTML='';return;}
 const lo=Math.min(...vals),hi=Math.max(...vals),r=(hi-lo)||1;
 const pts=vals.map((v,i)=>`${(i/(vals.length-1)*100).toFixed(1)},${(26-(v-lo)/r*22).toFixed(1)}`);
 el.innerHTML=`<svg viewBox="0 0 100 28" preserveAspectRatio="none" width="100%" height="28"><polygon points="0,28 ${pts.join(' ')} 100,28" fill="${color}" fill-opacity=".13"/><polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke"/></svg>`;}

function delta(cur,prev,goodUp,d,suf){
 if(prev===undefined)return '<span class="muted">first sample</span>';
 const x=cur-prev;if(Math.abs(x)<1e-9)return '<span class="muted">no change</span>';
 const up=x>0,cls=goodUp===null?'muted':(up===goodUp?'good':'bad');
 return `<span class="${cls}">${up?'&#9650;':'&#9660;'} ${nf(Math.abs(x),d)}${suf||''}</span> <span class="muted">vs previous log</span>`;}

function bar(label,txt,pct,note){pct=Math.max(0,Math.min(100,pct||0));
 const c=pct>=100?'var(--green)':pct>=70?'var(--yellow)':pct>=40?'var(--orange)':'var(--red)';
 return `<div class="pb"><div class="pbh"><span>${label}</span><b>${txt} &middot; ${nf(pct,0)}%</b></div><div class="track"><i style="width:${pct}%;background:${c}"></i></div><div class="pbn">${note||''}</div></div>`;}

const TILES=[['ep','Episode','--blue'],['steps','Environment steps','--cyan'],['avg','Average return (50)','--blue'],
 ['coll','Collisions (last 50)','--red'],['viol','Rear-axle violations (50)','--orange'],['alpha','Entropy weight &alpha;','--purple']];
$('tiles').innerHTML=TILES.map(t=>`<div class="tile s2" style="--ac:var(${t[2]})"><div class="tl">${t[1]}</div><div class="tv" id="tv_${t[0]}">-</div><div class="td" id="td_${t[0]}"></div><div class="spark" id="sp_${t[0]}"></div></div>`).join('');

function setTile(id,val,sub,vals,color,cls){const v=$('tv_'+id);v.innerHTML=val;v.className='tv '+(cls||'');$('td_'+id).innerHTML=sub||'';spark($('sp_'+id),vals||[],color);}
const pcls=v=>v===0?'good':v<30?'warn':'bad';

function renderMedia(list){
 const sig=JSON.stringify(list.map(m=>[m.slot,m.url,m.poster]));if(window._msig===sig)return;window._msig=sig;
 ['video','stats','traj'].forEach(slot=>{const m=list.find(x=>x.slot===slot),box=$('m_'+slot),st=$('mt_'+slot);
  if(!m){box.innerHTML='<div class="ph">Waiting for the first render<br><span style="font-size:11.5px">live_visuals.py writes this after a best actor is saved</span></div>';return;}
  st.textContent='rendered '+new Date(m.mtime*1000).toLocaleTimeString();
  box.innerHTML=m.kind==='video'?`<video src="${m.url}" ${m.poster?`poster="${m.poster}"`:''} controls loop muted autoplay playsinline></video>${m.poster?`<img class="shotimg" src="${m.poster}">`:''}`:`<img src="${m.url}" alt="${slot}">`;});}

function renderLive(d){
 const R=d.live_eps||[],T=d.live_total||{},rec=d.records||{},ET=d.eval_table||[];
 const last=R[R.length-1],w=R.slice(-50);
 const P=f=>w.length?Math.round(100*w.filter(f).length/w.length)+'%':'-';
 const lbl=e=>e==='collision'?'Collision':e==='crash'?'Left track':'Time limit';
 const cls=e=>e==='collision'?'p-col':e==='crash'?'p-crash':'p-time';
 const isNew=r=>r&&d.now-r.t<90;
 const tl=[
  ['Last episode',last?last[0]:'-',last?`return <b>${nf(last[1])}</b> <span class="pill ${cls(last[3])}">${lbl(last[3])}</span>`:'waiting for data','--blue'],
  ['Collisions',T.n?T.collision:'-',P(e=>e[3]==='collision')+' of last 50','--red'],
  ['Left the track (crash)',T.n?T.crash:'-',P(e=>e[3]==='crash')+' of last 50','--orange'],
  ['Rear-axle violations',T.n?T.rear:'-',P(e=>e[4]===1)+' of last 50','--yellow'],
  ['Clean episodes',T.n?T.clean:'-',P(e=>e[3]==='timeout'&&e[4]===0)+' of last 50','--green'],
  ['Average speed (50)',w.length?nf(w.reduce((a,e)=>a+e[5],0)/w.length,2):'-','m/s','--cyan']];
 $('live_tiles').innerHTML=tl.map(t=>`<div class="tile s2" style="--ac:var(${t[3]})"><div class="tl">${t[0]}</div><div class="tv">${t[1]}</div><div class="td">${t[2]}</div></div>`).join('');
 const rr=(l,r,x)=>r?`<dt>${l}${isNew(r)?'<span class="new">NEW</span>':''}</dt><dd>episode <b>${r.ep}</b> &middot; return ${nf(r.ret)}${x(r)}</dd>`:`<dt>${l}</dt><dd class="muted">none yet</dd>`;
 $('rec').innerHTML=rr('Best evaluation return',rec.best_return,r=>` &middot; ${r.coll} coll, ${r.viol} viol`)
  +rr('Fewest evaluation failures',rec.best_clean,r=>` &middot; ${r.coll} coll, ${r.viol} viol<br><span class="muted">saved as ${r.file}</span>`)
  +rr('Best training episode',rec.best_episode,r=>'');
 const ev=ET.slice().sort((a,b)=>(a[2]+a[3])-(b[2]+b[3])||b[1]-a[1]).slice(0,10);
 $('evtab').innerHTML=ev.length?'<table class="tbl"><tr><th>Episode</th><th>Return</th><th>Collisions</th><th>Violations</th><th>Failures</th></tr>'
  +ev.map(r=>`<tr class="${r[2]+r[3]===0?'ok':''}"><td>${r[0]}</td><td>${nf(r[1])}</td><td>${r[2]}</td><td>${r[3]}</td><td>${r[2]+r[3]}</td></tr>`).join('')+'</table>'
  :'<div class="ph">No evaluations recorded yet</div>';
 const lt=R.slice(-14).reverse();
 $('eptab').innerHTML=lt.length?'<table class="tbl"><tr><th>Episode</th><th>Return</th><th>Ended by</th><th>Rear axle</th><th>Steps</th><th>Avg speed</th><th>Ended at s5</th><th>Opponent</th><th>Map</th></tr>'
  +lt.map(r=>{const ov=parseFloat(r[8]);return `<tr><td>${r[0]}</td><td>${nf(r[1])}</td><td><span class="pill ${cls(r[3])}">${lbl(r[3])}</span></td><td>${r[4]?'<span class="warn">outside</span>':'<span class="muted">ok</span>'}</td><td>${r[2]}</td><td>${nf(r[5],2)} m/s</td><td>${nf(r[6],2)} m</td><td>${r[7]==='stand'?'standing':isNaN(ov)?'-':nf(ov,2)+' m/s'}</td><td>${r[9]||'-'}</td></tr>`;}).join('')+'</table>'
  :'<div class="ph">No per-episode data yet. Start training with the patched train2.py.</div>';
 $('live_note').textContent=T.n?('since episode '+T.first+': '+T.n+' episodes recorded'):'no per-episode data yet';
 const roll=f=>R.map((r,i)=>{const s=R.slice(Math.max(0,i-49),i+1);return [r[0],100*s.filter(f).length/s.length];});
 const avg=R.map((r,i)=>{const s=R.slice(Math.max(0,i-49),i+1);return [r[0],s.reduce((a,x)=>a+x[1],0)/s.length];});
 chart($('c_lret'),{xl:'episode',series:[{name:'Episode return',color:C.blue,data:R.map(r=>[r[0],r[1]]),w:1.2,op:.45},{name:'Average (50)',color:C.blue,data:avg,w:2.4}],refs:[{y:d.target||95,color:C.green,label:'target '+(d.target||95)}],empty:'No per-episode data yet'});
 chart($('c_lout'),{xl:'episode',ymin:0,ymax:100,yf:v=>v+'%',series:[{name:'Collisions',color:C.red,data:roll(e=>e[3]==='collision'),w:2.2},{name:'Left track',color:C.orange,data:roll(e=>e[3]==='crash'),w:2.2},{name:'Rear-axle violations',color:C.yellow,data:roll(e=>e[4]===1),w:2.2}],empty:'No per-episode data yet'});
}

function render(d){
 const E=d.eps,V=d.evals,last=E[E.length-1],prev=E[E.length-2],ev=V[V.length-1],tgt=ev?ev.target:(d.target||95);
 try{renderMedia(d.media||[]);renderLive(d);}catch(e){console.error('media',e);}
 $('logname').textContent=d.log;$('upd').textContent=new Date().toLocaleTimeString();
 const running=!!(d.proc&&d.proc.pid),alive=running||(d.log_age!==null&&d.log_age<120);
 $('dot').className='dot '+(alive?'on':'off');
 $('live_txt').textContent=running?'LIVE - training running':alive?'LIVE':'NOT RUNNING';
 $('goal_txt').textContent=ev?`eval ${nf(ev.ret)} / ${tgt}`+(ev.ret>=tgt?' - reached':''):String(tgt);
 const thr=[];for(let i=1;i<E.length;i++){const dt=E[i][7]-E[i-1][7];if(dt>0)thr.push([E[i][0],(E[i][6]-E[i-1][6])/dt]);}
 const thrNow=thr.length?thr[thr.length-1][1]:null;
 if(last){
  setTile('ep',last[0],`last logged return <b>${nf(last[1])}</b>`,E.map(e=>e[1]),C.blue);
  setTile('steps',last[6].toLocaleString(),`${nf(thrNow,0)} steps/s &middot; ${dur(last[7])}`,thr.map(t=>t[1]),C.cyan);
  setTile('avg',nf(last[2]),delta(last[2],prev&&prev[2],true,1),E.map(e=>e[2]),C.blue);
  setTile('coll',last[3]+'%',delta(last[3],prev&&prev[3],false,0,'%'),E.map(e=>e[3]),C.red,pcls(last[3]));
  setTile('viol',last[4]+'%',delta(last[4],prev&&prev[4],false,0,'%'),E.map(e=>e[4]),C.orange,pcls(last[4]));
  setTile('alpha',nf(last[5],3),delta(last[5],prev&&prev[5],null,3),E.map(e=>e[5]),C.purple);
 }
 let b='';
 b+=bar('Evaluation return &rarr; target',ev?`${nf(ev.ret)} / ${tgt}`:'- / '+tgt,ev?ev.ret/tgt*100:0,ev?`best so far ${nf(Math.max(...V.map(v=>v.ret)))} &middot; after episode ${ev.ep}`:'no evaluation yet');
 b+=bar('Average return (train) &rarr; target',last?`${nf(last[2])} / ${tgt}`:'-',last?last[2]/tgt*100:0,'last 50 training episodes');
 const evf=[...V].reverse().find(v=>v.coll!==null);
 b+=bar('Collision-free evaluation episodes',evf?nf(100-evf.coll,0)+'%':'-',evf?100-evf.coll:0,'goal: 100%');
 b+=bar('Rear-axle-compliant evaluation episodes',evf?nf(100-evf.viol,0)+'%':'-',evf?100-evf.viol:0,'goal: 100%');
 b+=bar('Collision-free training episodes',last?(100-last[3])+'%':'-',last?100-last[3]:0,'last 50 episodes');
 b+=bar('Rear-axle-compliant training episodes',last?(100-last[4])+'%':'-',last?100-last[4]:0,'last 50 episodes');
 if(d.total_episodes&&last)b+=bar('Episode budget',`${last[0]} / ${d.total_episodes}`,last[0]/d.total_episodes*100,'');
 if(d.total_steps&&last)b+=bar('Step budget',`${last[6].toLocaleString()} / ${d.total_steps.toLocaleString()}`,last[6]/d.total_steps*100,'');
 $('bars').innerHTML=b;
 const p=d.proc||{};
 $('info_sub').textContent=running?'PID '+p.pid:'process not found';
 const rows=[['Status',running?'<span class="good">running</span>':alive?'<span class="good">log active</span>':'<span class="bad">not running</span>'],
  ['Runtime',last?dur(last[7]):'-'],['Last log line',d.log_age===null?'no log file':dur(d.log_age)+' ago'],
  ['Throughput',thrNow===null?'-':nf(thrNow,0)+' steps/s'],['Evaluations done',String(V.length)],
  ['Best evaluation',V.length?nf(Math.max(...V.map(v=>v.ret))):'-']];
 $('info').innerHTML=rows.map(r=>`<dt>${r[0]}</dt><dd>${r[1]}</dd>`).join('');

 const pe=(i)=>E.map(e=>[e[0],e[i]]);
 chart($('c_ret'),{xl:'episode',series:[{name:'Episode return',color:C.blue,data:pe(1),w:1.2,op:.4},{name:'Average (50)',color:C.blue,data:pe(2),w:2.4},
  {name:'Evaluation',color:C.gold,data:V.map(v=>[v.ep,v.ret]),line:false,markers:true,r:5}],refs:[{y:tgt,color:C.green,label:'target '+tgt}]});
 chart($('c_fail'),{xl:'episode',ymin:0,ymax:100,yf:v=>v+'%',series:[{name:'Collisions',color:C.red,data:pe(3),w:2.2},{name:'Rear-axle violations',color:C.orange,data:pe(4),w:2.2}]});
 chart($('c_evret'),{xl:'episode',series:[{name:'Evaluation return',color:C.gold,data:V.map(v=>[v.ep,v.ret]),markers:true,r:4,w:2.2}],refs:[{y:tgt,color:C.green,label:'target '+tgt}],empty:'No evaluation yet'});
 const vf=V.filter(v=>v.coll!==null);
 chart($('c_evfail'),{xl:'episode',ymin:0,ymax:100,yf:v=>v+'%',series:[{name:'Collisions',color:C.red,data:vf.map(v=>[v.ep,v.coll]),markers:true,w:2},{name:'Rear-axle violations',color:C.orange,data:vf.map(v=>[v.ep,v.viol]),markers:true,w:2}],empty:'No evaluation yet'});
 chart($('c_alpha'),{xl:'episode',series:[{name:'alpha',color:C.purple,data:pe(5),area:true,w:2.2}]});
 chart($('c_steps'),{xl:'minutes since start',series:[{name:'Environment steps',color:C.green,data:E.map(e=>[e[7]/60,e[6]]),area:true,w:2.2}]});
  chart($('c_thr'),{xl:'episode',ymin:0,series:[{name:'Steps per second',color:C.cyan,area:true,data:thr,w:2.2}]});
 document.querySelectorAll('.snapinfo').forEach(e=>{e.textContent='Snapshot '+new Date().toLocaleString()+(last?` - episode ${last[0]}, ${last[6].toLocaleString()} steps`:'');});
}

async function pull(){
 try{const d=await (await fetch('data.json?t='+Date.now(),{cache:'no-store'})).json();window._d=d;render(d);}
 catch(e){$('dot').className='dot off';$('live_txt').textContent='Dashboard script not reachable';}
 if(!window.__ready){await Promise.all([...document.images].map(i=>i.complete?0:new Promise(r=>{i.onload=i.onerror=r;})));window.__ready=true;}
}
window.addEventListener('resize',()=>{document.querySelectorAll('.chart').forEach(e=>{e._sig=null;});if(window._d)render(window._d);});
pull();setInterval(pull,2000);
</script></body></html>'''


_EX = {"key": None, "val": ([], {})}


def extra_data(run_dir):
    import csv
    out = dict(live_eps=[], live_total={}, records={}, eval_table=[])
    try:
        p = os.path.join(run_dir, "episodes.csv"); st = os.stat(p); key = (st.st_mtime, st.st_size)
        if _EX["key"] != key:
            rows = {}
            with open(p, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        ov = float(r["opp_v"]) if r["opp_v"] != "" else None
                        rows[int(r["episode"])] = [int(r["episode"]), round(float(r["return"]), 1), int(r["steps"]), r["ended"],
                                                   int(r["rear_outside"]), float(r["avg_speed"]), float(r["end_s5"]), r["opp_mode"], ov, r.get("map", "")]
                    except Exception:
                        pass
            eps = [rows[k] for k in sorted(rows)]
            tot = dict(n=len(eps), first=eps[0][0] if eps else None,
                       collision=sum(e[3] == "collision" for e in eps), crash=sum(e[3] == "crash" for e in eps),
                       rear=sum(e[4] for e in eps), clean=sum(e[3] == "timeout" and e[4] == 0 for e in eps))
            _EX["key"], _EX["val"] = key, (eps[-400:], tot)
        out["live_eps"], out["live_total"] = _EX["val"]
    except OSError:
        pass
    try:
        with open(os.path.join(run_dir, "records.json")) as f:
            out["records"] = json.load(f)
    except Exception:
        pass
    try:
        ev = {}
        with open(os.path.join(run_dir, "evals.csv"), newline="") as f:
            for r in csv.DictReader(f):
                ev[int(r["episode"])] = [int(r["episode"]), float(r["return"]), int(r["collisions"]), int(r["violations"]), int(r["n_eval"])]
        out["eval_table"] = [ev[k] for k in sorted(ev)]
    except Exception:
        pass
    return out


def serve(port):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.getcwd())
    handler.log_message = lambda *a, **k: None
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer.daemon_threads = True
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="train2.log")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between updates")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--media-dir", default="runs/stage2/live_media")
    ap.add_argument("--proc", default="train2.py", help="name of the training script to monitor")
    ap.add_argument("--target", type=float, default=95.0)
    ap.add_argument("--total-episodes", type=int, default=0)
    ap.add_argument("--total-steps", type=int, default=0)
    ap.add_argument("--run-dir", default="runs/stage2", help="folder with episodes.csv, evals.csv, records.json")
    ap.add_argument("--title", default=None, help="page title, e.g. 'Stage 3 run A on 5 maps (3 opponents)'")
    ap.add_argument("--n-opp", type=int, default=1, help="number of opponents (the episode table then shows the first one)")
    a = ap.parse_args()

    os.makedirs(LIVE_DIR, exist_ok=True)
    page = PAGE
    if a.title:
        page = page.replace("MAD76 &middot; Stage 2 attempt 6 on 5 maps (1 opponent, wider sensing)", "MAD76 &middot; " + a.title)
        page = page.replace("MAD76 - Stage 2 multi-map attempt 6 (wider sensing: 0.15 m behind to 0.50 m ahead, lateral speed)", "MAD76 - " + a.title)
    if a.n_opp > 1:
        page = page.replace("<th>Opponent</th>", "<th>First opponent</th>")
    write_text(os.path.join(LIVE_DIR, "index.html"), page)
    serve(a.port)
    print(f"Open http://localhost:{a.port}/live_g2v6/index.html   (Ctrl+C to stop)")

    logc, sysm, pstate, media, n = LogCache(a.log), ProcWatch(a.proc), {}, [], 0
    while True:
        t0 = time.time()
        try:
            sysm.sample()
            if n % 3 == 0:
                media = media_list(a.media_dir, pstate)
            eps, evals, mt = logc.get()
            d = dict(now=round(time.time(), 1), log=a.log, log_age=None if mt is None else round(time.time() - mt, 1),
                     eps=eps, evals=evals, proc=sysm.proc, target=a.target,
                     total_episodes=a.total_episodes, total_steps=a.total_steps, media=media,
                     **extra_data(a.run_dir))
            write_text(os.path.join(LIVE_DIR, "data.json"), json.dumps(d, separators=(",", ":")))
        except Exception as e:
            print("warning:", repr(e))
        n += 1
        time.sleep(max(0.2, a.every - (time.time() - t0)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
