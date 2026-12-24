"""Fine-tune YOLO26n for apple / potato / stone plus the things most easily mistaken for them."""
import collections, glob, json, os, random, re, shutil, subprocess, sys, zipfile
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics", "onnx", "onnxslim", "rembg", "onnxruntime-gpu"], check=True)
import time
T0 = time.time()
import yaml, cv2, numpy as np
random.seed(0)
NAMES = ["apple", "potato", "stone", "orange", "tomato", "onion", "lemon", "pear", "carrot", "banana", "bottle", "can", "cup", "brick"]
SAME = {"rock": "stone", "papercup": "cup", "orange/orange fruit": "orange", "orange_(fruit)": "orange", "mandarin orange": "orange", "mandarin_orange": "orange"}
IN, D = Path("/kaggle/input"), Path("/kaggle/tmp/d")
for s in ("train", "val"):
    (D / "images" / s).mkdir(parents=True, exist_ok=True); (D / "labels" / s).mkdir(parents=True, exist_ok=True)
def names_of(root):
    for y in root.rglob("*.y*ml"):
        n = yaml.safe_load(open(y)).get("names")
        if n: return {int(k): v for k, v in (n.items() if isinstance(n, dict) else enumerate(n))}
TRASH = dict(enumerate("bottle brick battery can carrot china paperCup pill potato radish stone potato_chip".split()))
roots = {}
for img in IN.rglob("*.jpg"):
    s = str(img)
    if "trash-sort" not in s and "lvis" not in s.lower(): continue
    roots.setdefault("trash" if "trash" in s.lower() else "lvis", []).append(img)
print({k: len(v) for k, v in roots.items()})
stat = collections.Counter()
for key, imgs in roots.items():
    base = next(p for p in imgs[0].parents if ("trash" in p.name.lower() if key == "trash" else "lvis" in p.name.lower()))
    names = names_of(base) or TRASH; print(key, names)
    m = {}
    for i, n in names.items():
        n = str(n).lower().strip(); n = SAME.get(n, n)
        if n in NAMES: m[i] = NAMES.index(n)
    print(key, {names[i]: NAMES[c] for i, c in m.items()})
    for img in imgs:
        lab = Path(re.sub(r"/images/(?!.*/images/)", "/labels/", str(img))).with_suffix(".txt")
        if not lab.is_file(): continue
        rows = []
        for l in lab.read_text().splitlines():
            v = l.split()
            if len(v) < 5 or int(float(v[0])) not in m: continue
            f = [float(x) for x in v[1:]]
            if len(f) > 4: xs, ys = f[0::2], f[1::2]; f = [(min(xs)+max(xs))/2, (min(ys)+max(ys))/2, max(xs)-min(xs), max(ys)-min(ys)]
            if f[2] * f[3] > 2e-4: rows.append((m[int(float(v[0]))], *f[:4]))
        cl = {r[0] for r in rows}
        split = "val" if ("/val" in str(img) or "/test" in str(img)) else "train"
        if split == "train" and key == "trash" and "/val" not in " ".join(map(str, imgs[:0])) and hash(img.stem) % 1 == 1: split = "val"
        big = any(r[0] in (0, 1, 2) and r[3] * r[4] > .01 for r in rows)
        rep = 2 if split == "train" and key == "lvis" and 1 in cl and big else 1
        if not rows and random.random() > .3: continue
        for k in range(rep):
            n = f"{key}_{img.stem}_{k}"
            os.symlink(img, D / "images" / split / f"{n}.jpg")
            (D / "labels" / split / f"{n}.txt").write_text("\n".join(" ".join(f"{x:.6g}" for x in r) for r in rows))
        for r in rows: stat[(key, split, NAMES[r[0]])] += 1
for k, v in sorted(stat.items()): print(k, v)

# ---- everyday scenes to paste onto
os.makedirs("/kaggle/tmp", exist_ok=True); os.chdir("/kaggle/tmp")
subprocess.run("curl -sLO http://images.cocodataset.org/zips/val2017.zip && curl -sLO http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q val2017.zip && unzip -q annotations_trainval2017.zip", shell=True, check=True)
a = json.load(open("annotations/instances_val2017.json")); cid = {c["id"]: c["name"] for c in a["categories"]}
bad = {x["image_id"] for x in a["annotations"] if cid[x["category_id"]] in NAMES + ["bowl", "wine glass", "sandwich", "pizza", "cake", "broccoli", "donut"]}
bgs = [f"/kaggle/tmp/val2017/{i['file_name']}" for i in a["images"] if i["id"] not in bad]; random.shuffle(bgs)
print("scenes", len(bgs), f"{time.time()-T0:.0f}s", flush=True)
# ---- cut single objects out of ordinary photos
src = collections.defaultdict(list); EXT = {".jpg", ".jpeg", ".png"}
for p in IN.rglob("*"):
    if p.suffix.lower() not in EXT: continue
    q = str(p).lower()
    if "trash-sort" in q or "lvis" in q or "yolo26n" in q: continue
    d = p.parent.name.lower()
    if "rock" in q and "classification" in q: src["stone"].append(p)
    elif "pebble" in d and "shell" not in d: src["stone"].append(p)
    elif "pebble" in p.name.lower(): src["stone"].append(p)
    elif d in ("apple", "potato", "orange", "tomato", "onion", "lemon", "pear", "carrot", "banana"): src[d].append(p)
    elif d == "sweetpotato": src["potato"].append(p)
print({k: len(v) for k, v in src.items()}, flush=True)
import onnxruntime as ort
try: import torch; ort.preload_dlls()
except Exception as e: print("preload", e)
from rembg import new_session, remove
ses = new_session("u2net", providers=["CUDAExecutionProvider", "CPUExecutionProvider"]); print(ses.inner_session.get_providers(), flush=True)
CAP = dict(stone=1500, potato=900, apple=250); cut = collections.defaultdict(list); T1 = time.time(); why = collections.Counter()
order = [(k, p) for k, v in src.items() for p in random.sample(v, min(len(v), CAP.get(k, 110)))]; random.shuffle(order)
for k, p in order:
    if time.time() - T1 > 600: print("cut-out time limit"); break
    im = cv2.imread(str(p))
    if im is None: continue
    r = 480 / max(im.shape[:2]); im = cv2.resize(im, None, fx=r, fy=r, interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR) if r < 1 else im
    m = remove(im, session=ses, only_mask=True); m = m if m.ndim == 2 else m[..., 0]
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > 127).astype(np.uint8))
    if n < 2: why["empty"] += 1; continue
    b = 1 + st[1:, 4].argmax(); x, y, w, h, area = st[b]; one = (lab == b).astype(np.uint8)
    if area < .8 * st[1:, 4].sum(): why["many"] += 1; continue
    if min(w, h) < 60 or not .05 < area / m.size < .93: why["size"] += 1; continue
    c = max(cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    sol = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)
    if sol < (.75 if k in ("banana", "carrot", "pear") else .92): why["shape"] += 1; continue
    if k in ("stone", "potato", "apple") and max(w, h) / min(w, h) > 2.6: why["long"] += 1; continue
    edge = (x <= 1) + (y <= 1) + (x + w >= m.shape[1] - 1) + (y + h >= m.shape[0] - 1)
    if edge > 1: why["edge"] += 1; continue
    al = cv2.GaussianBlur(cv2.erode(one * 255, np.ones((3, 3), np.uint8)), (3, 3), 0)
    cut[k].append(np.dstack([im, al])[y:y + h, x:x + w])
print("cut out", {k: len(v) for k, v in cut.items()}, dict(why), f"{time.time()-T0:.0f}s", flush=True)
W = Path("/kaggle/working")
for k in ("stone", "potato", "apple"):
    t = []
    for c in cut[k][:80]:
        f = 96 / max(c.shape[:2]); c = cv2.resize(c, None, fx=f, fy=f); z = np.full((96, 96, 3), 200, np.uint8); A = c[..., 3:] / 255.; z[:c.shape[0], :c.shape[1]] = c[..., :3] * A + 200 * (1 - A); t.append(z)
    t += [np.zeros((96, 96, 3), np.uint8)] * (-len(t) % 16)
    if t: cv2.imwrite(str(W / f"cut_{k}.jpg"), np.vstack([np.hstack(t[i:i + 16]) for i in range(0, len(t), 16)]))
hold = {k: v[:max(1, len(v) // 10)] for k, v in cut.items()}; tr = {k: v[len(v) // 10:] or v for k, v in cut.items()}
P = dict(stone=.36, potato=.32, apple=.14); rest = [k for k in tr if k not in P]
U = random.uniform
def paste(bg, pool, n):
    H, WW = bg.shape[:2]; rows = []; boxes = []
    for _ in range(n):
        k = random.choices(list(P) + ["*"], list(P.values()) + [.18])[0]; k = random.choice(rest) if k == "*" else k
        if not pool.get(k): continue
        c = random.choice(pool[k]).copy()
        if random.random() < .5: c = c[:, ::-1].copy()
        s = min(H, WW) * (U(.1, .3) if random.random() < .45 else U(.3, .75)) / max(c.shape[:2]); c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        h, w = c.shape[:2]; ang = U(-180, 180) if k in ("stone", "potato") else U(-40, 40); M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1); co, si = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(h * si + w * co) + 2, int(h * co + w * si) + 2
        M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2; c = cv2.warpAffine(c, M, (nw, nh)); ys, xs = np.where(c[..., 3] > 100)
        if len(xs) < 50: continue
        c = c[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; h, w = c.shape[:2]
        x, y = int(U(-.15 * w, max(WW - .85 * w, 1))), int(U(-.15 * h, max(H - .85 * h, 1)))
        X1, Y1, X2, Y2 = max(x, 0), max(y, 0), min(x + w, WW), min(y + h, H)
        if X2 - X1 < 12 or Y2 - Y1 < 12: continue
        if any(max(0, min(X2, q[2]) - max(X1, q[0])) * max(0, min(Y2, q[3]) - max(Y1, q[1])) > .25 * min((X2 - X1) * (Y2 - Y1), (q[2] - q[0]) * (q[3] - q[1])) for q in boxes): continue
        rgb = c[..., :3].astype(np.float32); reg = bg[Y1:Y2, X1:X2].astype(np.float32)
        t = U(0, .35); mean = reg.mean((0, 1)); rgb *= (1 - t) + t * np.clip(mean / 128, .45, 1.5)         # partly take on the scene's light
        gx = np.linspace(U(.6, 1), U(.6, 1.15), w)[None, :, None]; gy = np.linspace(U(.8, 1.15), U(.55, 1), h)[:, None, None]; rgb = np.clip(rgb * gx * gy * U(.75, 1.15), 0, 255)
        A = c[..., 3].astype(np.float32) / 255
        if random.random() < .35:                                                        # partly covered, as when held in a hand
            f = bg if random.random() < .5 else cv2.imread(random.choice(bgs)); o = np.zeros((h, w), np.uint8); side = random.choice("lrtb"); d = U(.1, .35)
            cx, cy = {"l": (0, U(.2, .8) * h), "r": (w, U(.2, .8) * h), "t": (U(.2, .8) * w, 0), "b": (U(.2, .8) * w, h)}[side]
            cv2.ellipse(o, (int(cx), int(cy)), (max(int(w * d), 2), max(int(h * d), 2)), U(0, 180), 0, 360, 1, -1); skin = np.array([U(60, 170), U(90, 190), U(130, 230)], np.float32) * U(.6, 1)
            rgb[o > 0] = skin * np.random.normal(1, .04, (int((o > 0).sum()), 1)); 
        sh = cv2.GaussianBlur(A, (0, 0), max(w, h) * .06); q = slice(Y1 - y, Y2 - y), slice(X1 - x, X2 - x)
        reg = reg * (1 - U(0, .45) * sh[q][..., None]); Q = A[q][..., None]; bg[Y1:Y2, X1:X2] = reg * (1 - Q) + rgb[q] * Q
        boxes.append((X1, Y1, X2, Y2)); rows.append((NAMES.index(k), (X1 + X2) / 2 / WW, (Y1 + Y2) / 2 / H, (X2 - X1) / WW, (Y2 - Y1) / H))
    return bg, rows
def camera(im):                                                                          # cheap-webcam look
    im = im.astype(np.float32)
    if random.random() < .5: im *= np.array([U(.8, 1.15), U(.88, 1.1), U(.8, 1.15)])
    if random.random() < .5: im = 255 * (np.clip(im, 0, 255) / 255) ** U(.6, 1.7)
    if random.random() < .5: im = cv2.GaussianBlur(im, (0, 0), U(.4, 1.6))
    if random.random() < .5: im += np.random.normal(0, U(2, 12), im.shape)
    return np.clip(im, 0, 255).astype(np.uint8)
def make(a):
    i, split, pool = a; random.seed(i * 7 + (split == "val")); np.random.seed(i)
    bg = cv2.imread(bgs[i % len(bgs)])
    im, rows = paste(bg, pool, random.choice([1, 1, 1, 2, 2, 3, 4])); im = camera(im)
    cv2.imwrite(str(D / "images" / split / f"syn_{i}.jpg"), im, [1, random.randint(45, 92)]); (D / "labels" / split / f"syn_{i}.txt").write_text("\n".join(" ".join(f"{x:.6g}" for x in r) for r in rows))
from multiprocessing import get_context
cv2.setNumThreads(1)
_T, _V = tr, hold
def mk(i): make((i, "train", _T))
def mv(i): make((i, "val", _V))
with get_context("fork").Pool(4) as pool: pool.map(mk, range(8000), 50); pool.map(mv, range(8000, 8500), 50)
print("composites done", f"{time.time()-T0:.0f}s", flush=True)
g = [cv2.resize(cv2.imread(str(D / "images/train" / f"syn_{i}.jpg")), (240, 180)) for i in range(30)]; cv2.imwrite(str(W / "syn.jpg"), np.vstack([np.hstack(g[i:i + 6]) for i in range(0, 30, 6)]))
for i, f in enumerate(random.sample(bgs, 1300)):
    s = "val" if i < 200 else "train"; n = Path(f).name; os.symlink(f, D / "images" / s / f"bg_{n}"); (D / "labels" / s / f"bg_{n[:-4]}.txt").write_text("")
print({s: len(os.listdir(D / "images" / s)) for s in ("train", "val")})
yaml.safe_dump({"path": str(D), "train": "images/train", "val": "images/val", "names": dict(enumerate(NAMES))}, open(D / "d.yaml", "w"))
from ultralytics import YOLO
start = next(iter(IN.rglob("fruit26n.pt")), "yolo26n.pt"); print("start from", start)
YOLO(str(start)).train(data=str(D / "d.yaml"), imgsz=512, epochs=40, time=0.42, batch=64, device=0, workers=4, cache=False, project="/kaggle/tmp/run", name="r", degrees=10, flipud=.1, hsv_h=.01, hsv_s=.5, hsv_v=.5, scale=.6, close_mosaic=6, plots=False)
best = "/kaggle/tmp/run/r/weights/best.pt"; shutil.copy(best, W / "fruit26n.pt")
r = YOLO(best).val(data=str(D / "d.yaml"), imgsz=512, plots=False)
print("RESULT", {r.names[c]: [round(float(x), 3) for x in r.class_result(i)] for i, c in enumerate(r.box.ap_class_index)})
for s in ((384, 512), (480, 640)):
    f = YOLO(best).export(format="onnx", imgsz=s, simplify=True, opset=17); shutil.move(f, W / f"fruit26n_{s[0]}.onnx")

# backup: open-vocabulary nano with richer descriptions
try:
    from ultralytics import YOLOE
    g = dict(apple=["apple"], potato=["potato", "raw potato", "brown potato", "potato tuber", "root vegetable", "sweet potato"], stone=["stone", "rock", "pebble", "grey stone", "round stone", "cobblestone"])
    n = [(a, p) for a, v in g.items() for p in v] + [(p, p) for p in ("person", "hand", "bottle", "cup", "laptop", "chair", "bag", "box", "book")]
    m = YOLOE("yoloe-26n-seg.pt"); m.set_classes([p for _, p in n]); m.model.model[-1].fuse(m.model.pe)
    f = m.export(format="onnx", imgsz=(384, 512), simplify=True, opset=17); shutil.move(f, W / "open26n_384.onnx"); json.dump([a for a, _ in n], open(W / "open26n_384.json", "w"))
except Exception as e: print("backup failed:", e)
print("DONE")
