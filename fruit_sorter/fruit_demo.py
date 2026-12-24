#!/usr/bin/env python3
"""Fruit classification demo dashboard (sample images, no webcam).

Runs the FQCAD MobileNetV3 ONNX models on the Pi 5 and serves a dashboard:

    http://<pi-address>:8000

* Gallery of held-out test images (never seen in training): click to classify.
* "Auto demo" cycles through them; "Run full test" scores every sample.
* Upload / drag-and-drop any photo to classify it.

Start on the Pi:  ~/fruit_sorter/start_demo.sh
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from fruit_live import COLORS, Models, verdict

HERE = Path(__file__).resolve().parent


def classify(models, bgr, conf):
    t0 = time.perf_counter()
    tensor = models.tensor(bgr)
    res = {}

    def head(task):
        p = models.probs(task, tensor)
        labels = models.classes[task]
        i = int(np.argmax(p))
        res[task] = {"label": labels[i], "score": float(p[i]),
                     "probs": {labels[j]: round(float(p[j]), 4) for j in range(len(labels))}}

    head("identity")
    item = res["identity"]["label"]
    for task in (f"{item}_condition", "apple_maturity" if item == "apple" else None):
        if task and task in models.sessions:
            head(task)
    ms = (time.perf_counter() - t0) * 1000
    return {"result": res, "verdict": verdict(res, conf), "ms": round(ms, 2)}


def correct(sample, out):
    r = out["result"]
    if r["identity"]["label"] != sample["item"]:
        return False
    if sample["task"] == "identity":
        return True
    return sample["task"] in r and r[sample["task"]]["label"] == sample["truth"]


PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fruit Sorter · AI Quality Classification</title>
<style>
:root{--bg:#0b1220;--panel:#111a2e;--line:#1e2a44;--text:#e2e8f0;--mute:#94a3b8;--acc:#38bdf8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;align-items:center;gap:14px;padding:14px 24px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:20px;margin:0;font-weight:700}header .sub{color:var(--mute);font-size:13px}.grow{flex:1}
.pill{padding:4px 11px;border-radius:99px;background:var(--panel);border:1px solid var(--line);font-size:12px;color:var(--mute)}.pill b{color:var(--text)}
main{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(360px,1fr);gap:20px;padding:20px 24px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px}
h3{margin:0 0 10px;font-size:12px;color:var(--mute);text-transform:uppercase;letter-spacing:1.2px;font-weight:650}
.bar-top{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
.chip{background:#0b1220;border:1px solid #334155;color:var(--text);border-radius:99px;padding:6px 12px;font-size:13px;cursor:pointer}
.chip.on{background:#1d4ed8;border-color:#1d4ed8}
button{background:#1e293b;color:var(--text);border:1px solid #334155;border-radius:9px;padding:8px 14px;font:inherit;font-size:13px;cursor:pointer}
button:hover{background:#273449}button.primary{background:#2563eb;border-color:#2563eb}button.on{background:#16a34a;border-color:#16a34a}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(92px,1fr));gap:9px;max-height:56vh;overflow:auto;padding:2px}
.tile{position:relative;border-radius:10px;overflow:hidden;border:2px solid transparent;cursor:pointer;background:#000;aspect-ratio:1}
.tile img{width:100%;height:100%;object-fit:cover;display:block}.tile:hover{border-color:#475569}.tile.sel{border-color:var(--acc)}
.tile .cap{position:absolute;left:0;right:0;bottom:0;font-size:10.5px;padding:2px 5px;background:#000a;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tile .mk{position:absolute;top:4px;right:4px;width:20px;height:20px;border-radius:50%;font-size:12px;display:none;align-items:center;justify-content:center;font-weight:800}
.tile.ok .mk{display:flex;background:#16a34a}.tile.bad .mk{display:flex;background:#dc2626}
.drop{margin-top:12px;border:2px dashed #334155;border-radius:12px;padding:14px;text-align:center;color:var(--mute);font-size:13px;cursor:pointer}
.drop.over{border-color:var(--acc);color:var(--text)}
.side{display:flex;flex-direction:column;gap:18px}
.viewer{display:grid;grid-template-columns:190px 1fr;gap:16px;align-items:center}
.viewer img{width:190px;height:190px;border-radius:12px;object-fit:cover;background:#000;border:1px solid var(--line);image-rendering:auto}
#verdict{border-radius:14px;padding:18px;text-align:center;transition:background .3s}
#headline{font-size:34px;font-weight:850;letter-spacing:.5px;color:#0b1220;line-height:1.1}
#detail{font-size:14px;color:#0b1220cc;margin-top:4px}
#decision{display:inline-block;margin-top:10px;padding:4px 14px;border-radius:99px;background:#0b122033;color:#0b1220;font-weight:800;font-size:12px;letter-spacing:1.5px}
.truth{margin-top:12px;font-size:13px;color:var(--mute)}.truth b{color:var(--text)}
.okb{color:#22c55e;font-weight:700}.badb{color:#ef4444;font-weight:700}
.head{margin-bottom:12px}.head .name{font-size:12.5px;margin-bottom:4px;color:var(--mute)}
.bar{display:grid;grid-template-columns:96px 1fr 44px;gap:8px;align-items:center;font-size:13px;margin:3px 0}
.track{height:10px;background:#1e293b;border-radius:9px;overflow:hidden}.fill{height:100%;border-radius:9px;background:#64748b;transition:width .35s}
.fill.top{background:var(--acc)}.num{text-align:right;color:var(--mute);font-variant-numeric:tabular-nums}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.stat{background:#0b1220;border:1px solid var(--line);border-radius:10px;padding:10px;text-align:center}
.stat .v{font-size:23px;font-weight:800}.stat .k{font-size:10.5px;color:var(--mute);letter-spacing:1px}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}td,th{padding:5px 6px;border-bottom:1px solid var(--line);text-align:left}th{color:var(--mute);font-weight:600}
.muted{color:var(--mute);font-size:13px}
.tiles{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}.vt{flex:1;min-width:90px;background:#0b1220;border:1px solid var(--line);border-left:4px solid;border-radius:9px;padding:6px 9px}.vt .n{font-size:11px;color:var(--mute);letter-spacing:.8px;text-transform:uppercase}.vt .x{font-weight:700}
@media(max-width:950px){main{grid-template-columns:1fr}}
</style></head><body>
<header><div><h1>Fruit Sorter · AI Quality Classification</h1>
<div class="sub">MobileNetV3 models running on Raspberry Pi 5 · apple ripeness & defects · potato defects · foreign objects</div></div>
<div class="grow"></div><span class="pill">device <b>Raspberry Pi 5 CPU</b></span><span class="pill">last inference <b id="ms">-</b> ms</span></header>
<main>
<section class="card">
 <div class="bar-top" id="chips"></div>
 <div class="bar-top"><button class="primary" id="autoBtn" onclick="toggleAuto()">▶ Auto demo</button>
  <button onclick="runAll()">Run full test</button><span class="muted" id="runmsg"></span></div>
 <div class="grid" id="grid"></div>
 <label class="drop" id="drop">Drop a photo here or click to upload your own image
  <input type="file" id="file" accept="image/*" hidden></label>
</section>
<section class="side">
 <div class="card"><div class="viewer"><img id="view" alt="">
  <div><div id="verdict"><div id="headline">Pick an image</div><div id="detail">click any sample on the left</div><div id="decision">-</div></div>
  <div class="tiles" id="tiles"></div><div class="truth" id="truth"></div></div></div></div>
 <div class="card"><h3>Model outputs</h3><div id="heads" class="muted">-</div></div>
 <div class="card"><h3>Test-set score (held-out images)</h3>
  <div class="stats"><div class="stat"><div class="v" id="s_n">-</div><div class="k">IMAGES</div></div>
  <div class="stat"><div class="v" id="s_acc" style="color:#22c55e">-</div><div class="k">ACCURACY</div></div>
  <div class="stat"><div class="v" id="s_ms">-</div><div class="k">MS / IMAGE</div></div>
  <div class="stat"><div class="v" id="s_fps">-</div><div class="k">IMAGES / S</div></div></div>
  <div id="pertask" class="muted" style="margin-top:8px">press “Run full test”</div></div>
</section></main>
<script>
const TONES=%TONES%;
const NAMES={identity:"Item type",apple_maturity:"Apple ripeness",apple_condition:"Apple condition",potato_condition:"Potato condition"};
const GROUPS=[["All",s=>true],["Ripe apples",s=>s.task=="apple_maturity"&&s.truth=="mature"],["Ripening",s=>s.task=="apple_maturity"&&s.truth=="transitional"],
 ["Unripe",s=>s.task=="apple_maturity"&&s.truth=="immature"],["Apple defects",s=>s.task=="apple_condition"],["Potatoes",s=>s.item=="potato"],["Foreign objects",s=>s.task=="identity"]];
let samples=[],group=0,cur=null,auto=null,autoIdx=0;
const pretty=s=>({identity:s.truth,apple_maturity:"apple · "+s.truth,apple_condition:"apple · "+s.truth,potato_condition:"potato · "+s.truth})[s.task];
function chips(){document.getElementById('chips').innerHTML=GROUPS.map((g,i)=>`<span class="chip ${i==group?'on':''}" onclick="group=${i};chips();grid()">${g[0]}</span>`).join('')}
function grid(){const f=GROUPS[group][1];document.getElementById('grid').innerHTML=samples.filter(f).map(s=>
 `<div class="tile ${cur==s.file?'sel':''} ${s.ok===true?'ok':s.ok===false?'bad':''}" id="t_${s.file}" onclick="pick('${s.file}')"><img src="/img/${s.file}" loading="lazy"><span class="mk">${s.ok?'✓':'✗'}</span><span class="cap">${pretty(s)}</span></div>`).join('')}
function bars(task,o){let h=`<div class="head"><div class="name">${NAMES[task]}</div>`;
 for(const [k,v] of Object.entries(o.probs).sort((a,b)=>b[1]-a[1]))h+=`<div class="bar"><span>${k}</span><div class="track"><div class="fill ${k==o.label?'top':''}" style="width:${(v*100).toFixed(1)}%"></div></div><span class="num">${(v*100).toFixed(1)}%</span></div>`;
 return h+'</div>'}
function show(out,src,sample){document.getElementById('view').src=src;const v=out.verdict;
 document.getElementById('verdict').style.background=TONES[v.tone];document.getElementById('headline').textContent=v.headline;
 document.getElementById('detail').textContent=v.detail;document.getElementById('decision').textContent=v.decision;
 document.getElementById('ms').textContent=out.ms;
 document.getElementById('tiles').innerHTML=(v.tiles||[]).map(t=>`<div class="vt" style="border-left-color:${TONES[t.tone]}"><div class="n">${t.name}</div><div class="x">${t.value} <span class="muted">${Math.round(t.score*100)}%</span></div></div>`).join('');
 let h='';for(const t of ['identity','apple_maturity','apple_condition','potato_condition'])if(out.result[t])h+=bars(t,out.result[t]);
 document.getElementById('heads').innerHTML=h;
 document.getElementById('truth').innerHTML=sample?`Ground truth: <b>${pretty(sample)}</b> &nbsp; ${out.correct?'<span class="okb">✓ correct</span>':'<span class="badb">✗ wrong</span>'}`:'Your uploaded image (no ground truth)'}
async function pick(f){cur=f;document.querySelectorAll('.tile.sel').forEach(e=>e.classList.remove('sel'));const t=document.getElementById('t_'+f);if(t){t.classList.add('sel');t.scrollIntoView({block:'nearest'})}
 const out=await (await fetch('/classify?file='+encodeURIComponent(f),{method:'POST'})).json();show(out,'/img/'+f,samples.find(s=>s.file==f))}
function toggleAuto(){const b=document.getElementById('autoBtn');if(auto){clearInterval(auto);auto=null;b.textContent='▶ Auto demo';b.classList.remove('on');return}
 b.textContent='■ Stop demo';b.classList.add('on');const step=()=>{const list=samples.filter(GROUPS[group][1]);if(!list.length)return;pick(list[autoIdx++%list.length].file)};step();auto=setInterval(step,2600)}
async function runAll(){document.getElementById('runmsg').textContent='running…';const r=await (await fetch('/evaluate',{method:'POST'})).json();
 for(const s of samples)s.ok=r.per_file[s.file];grid();
 document.getElementById('s_n').textContent=r.n;document.getElementById('s_acc').textContent=(r.accuracy*100).toFixed(1)+'%';
 document.getElementById('s_ms').textContent=r.ms_per_image;document.getElementById('s_fps').textContent=Math.round(1000/r.ms_per_image);
 document.getElementById('pertask').innerHTML='<table><tr><th>Group</th><th>Correct</th><th>Accuracy</th></tr>'+Object.entries(r.groups).map(([k,g])=>`<tr><td>${k}</td><td>${g.ok} / ${g.n}</td><td>${(g.ok/g.n*100).toFixed(0)}%</td></tr>`).join('')+'</table>';
 document.getElementById('runmsg').textContent=`done · ${r.n} images`}
async function upload(file){const out=await (await fetch('/upload',{method:'POST',body:file})).json();
 if(out.error){alert(out.error);return}cur=null;grid();show(out,URL.createObjectURL(file),null)}
const drop=document.getElementById('drop');document.getElementById('file').onchange=e=>e.target.files[0]&&upload(e.target.files[0]);
drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};drop.ondragleave=()=>drop.classList.remove('over');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');e.dataTransfer.files[0]&&upload(e.dataTransfer.files[0])};
(async()=>{samples=await (await fetch('/samples')).json();chips();grid();if(samples.length)pick(samples.find(s=>s.task=='apple_maturity'&&s.truth=='mature')?.file||samples[0].file)})();
</script></body></html>"""


GROUP_NAMES = {("apple_maturity", "mature"): "Ripe apple", ("apple_maturity", "transitional"): "Ripening apple",
               ("apple_maturity", "immature"): "Unripe apple", ("potato_condition", "healthy"): "Healthy potato"}


def group_of(s):
    if s["task"] == "identity":
        return "Foreign object (" + s["truth"] + ")"
    if (s["task"], s["truth"]) in GROUP_NAMES:
        return GROUP_NAMES[(s["task"], s["truth"])]
    return f"{s['item'].title()} {s['truth']}"


def make_handler(models, samples_dir, samples, conf):
    page = PAGE.replace("%TONES%", json.dumps(COLORS)).encode()
    by_file = {s["file"]: s for s in samples}

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _run(self, name):
            s = by_file[name]
            out = classify(models, cv2.imread(str(samples_dir / name)), conf)
            out["correct"] = correct(s, out)
            return out

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if path == "/samples":
                return self._send(200, samples)
            if path.startswith("/img/") and path[5:] in by_file:
                return self._send(200, (samples_dir / path[5:]).read_bytes(), "image/jpeg")
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/classify":
                name = parse_qs(u.query).get("file", [""])[0]
                if name not in by_file:
                    return self._send(404, {"error": "unknown sample"})
                out = self._run(name)
                print(time.strftime("%H:%M:%S"), name, "->", out["verdict"]["headline"],
                      "ok" if out["correct"] else "WRONG", f"{out['ms']} ms", flush=True)
                return self._send(200, out)
            if u.path == "/upload":
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n < 25_000_000:
                    return self._send(400, {"error": "image missing or too large"})
                img = cv2.imdecode(np.frombuffer(self.rfile.read(n), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    return self._send(400, {"error": "could not read that image (use JPG or PNG)"})
                out = classify(models, img, conf)
                print(time.strftime("%H:%M:%S"), "upload ->", out["verdict"]["headline"], flush=True)
                return self._send(200, out)
            if u.path == "/evaluate":
                per, groups, total_ms = {}, {}, 0.0
                for s in samples:
                    out = self._run(s["file"])
                    per[s["file"]] = out["correct"]
                    total_ms += out["ms"]
                    g = groups.setdefault(group_of(s), {"ok": 0, "n": 0})
                    g["n"] += 1
                    g["ok"] += int(out["correct"])
                n = len(samples)
                acc = sum(per.values()) / max(n, 1)
                print(time.strftime("%H:%M:%S"), f"full test: {acc:.1%} of {n}", flush=True)
                return self._send(200, {"n": n, "accuracy": acc, "per_file": per, "groups": groups,
                                        "ms_per_image": round(total_ms / max(n, 1), 1)})
            return self._send(404, {"error": "not found"})

        def log_message(self, *a):
            pass

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--models", type=Path, default=HERE / "models")
    ap.add_argument("--samples", type=Path, default=HERE / "samples")
    ap.add_argument("--conf", type=float, default=0.65)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    cv2.setNumThreads(2)
    models = Models(a.models, a.threads)
    samples = json.loads((a.samples / "samples.json").read_text())
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(models, a.samples, samples, a.conf))
    srv.daemon_threads = True
    print(f"fruit demo on port {a.port}: {len(samples)} samples, models {list(models.sessions)}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
