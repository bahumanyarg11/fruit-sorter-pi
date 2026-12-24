"""Fine-tune YOLO26n for apple / potato / stone plus the things most easily mistaken for them."""
import collections, glob, json, os, random, re, shutil, subprocess, sys, zipfile
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics", "onnx", "onnxslim", "onnxruntime"], check=True)
import yaml
random.seed(0)
NAMES = ["apple", "potato", "stone", "orange", "tomato", "onion", "lemon", "pear", "carrot", "banana", "bottle", "can", "cup", "brick"]
SAME = {"rock": "stone", "papercup": "cup", "orange/orange fruit": "orange", "orange_(fruit)": "orange", "mandarin orange": "orange", "mandarin_orange": "orange"}
IN, D = Path("/kaggle/input"), Path("/kaggle/tmp/d")
for s in ("train", "val"):
    (D / "images" / s).mkdir(parents=True, exist_ok=True); (D / "labels" / s).mkdir(parents=True, exist_ok=True)
for p in list(IN.rglob("*"))[:40]: print(p)
def names_of(root):
    for y in root.rglob("*.y*ml"):
        n = yaml.safe_load(open(y)).get("names")
        if n: return {int(k): v for k, v in (n.items() if isinstance(n, dict) else enumerate(n))}
TRASH = dict(enumerate("bottle brick battery can carrot china paperCup pill potato radish stone potato_chip".split()))
roots = {}
for img in IN.rglob("*.jpg"):
    s = str(img); roots.setdefault("trash" if "trash" in s.lower() else "lvis", []).append(img)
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
        rep = 1 if split == "val" else (5 if key == "trash" and cl & {1, 2} else 4 if 1 in cl else 2 if 0 in cl and big else 1)
        if not rows and random.random() > .3: continue
        for k in range(rep):
            n = f"{key}_{img.stem}_{k}"
            os.symlink(img, D / "images" / split / f"{n}.jpg")
            (D / "labels" / split / f"{n}.txt").write_text("\n".join(" ".join(f"{x:.6g}" for x in r) for r in rows))
        for r in rows: stat[(key, split, NAMES[r[0]])] += 1
for k, v in sorted(stat.items()): print(k, v)
# ordinary scenes without any of these objects: teaches the model to stay quiet
try:
    os.chdir("/kaggle/tmp")
    subprocess.run("curl -sLO http://images.cocodataset.org/zips/val2017.zip && curl -sLO http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q val2017.zip && unzip -q annotations_trainval2017.zip", shell=True, check=True)
    a = json.load(open("annotations/instances_val2017.json")); cid = {c["id"]: c["name"] for c in a["categories"]}
    bad = {x["image_id"] for x in a["annotations"] if cid[x["category_id"]] in NAMES + ["bowl", "dining table", "wine glass", "sandwich", "pizza", "cake"]}
    good = [i["file_name"] for i in a["images"] if i["id"] not in bad]; random.shuffle(good)
    for i, f in enumerate(good[:1500]):
        s = "val" if i < 200 else "train"; os.symlink(f"/kaggle/tmp/val2017/{f}", D / "images" / s / f"bg_{f}"); (D / "labels" / s / f"bg_{f[:-4]}.txt").write_text("")
    print("background scenes", min(1500, len(good)))
except Exception as e: print("no background scenes:", e)
print({s: len(os.listdir(D / "images" / s)) for s in ("train", "val")})
yaml.safe_dump({"path": str(D), "train": "images/train", "val": "images/val", "names": dict(enumerate(NAMES))}, open(D / "d.yaml", "w"))
from ultralytics import YOLO
W = Path("/kaggle/working")
YOLO("yolo26n.pt").train(data=str(D / "d.yaml"), imgsz=512, epochs=45, time=0.38, batch=64, device=0, workers=4, cache=False, project="/kaggle/tmp/run", name="r", degrees=15, flipud=.2, hsv_h=.01, hsv_s=.5, hsv_v=.5, scale=.6, close_mosaic=6, plots=False)
best = "/kaggle/tmp/run/r/weights/best.pt"; shutil.copy(best, W / "fruit26n.pt")
r = YOLO(best).val(data=str(D / "d.yaml"), imgsz=512, plots=False)
print("RESULT", {r.names[c]: [round(float(x), 3) for x in r.class_result(i)] for i, c in enumerate(r.box.ap_class_index)})
for s in ((384, 512), (320, 416), (480, 640)):
    f = YOLO(best).export(format="onnx", imgsz=s, simplify=True, opset=17); shutil.move(f, W / f"fruit26n_{s[0]}.onnx")
print("DONE")
