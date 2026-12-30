"""Loads the scene of the public SONIC release (52 files) and the 40 LAFAN1 motions into data/, and checks every file (files.json: sha256). python scripts/get_data.py
Nothing of this belongs to this package; the licences are in THIRD_PARTY.md. LAFAN1: not for commercial use, no changed copies."""
import hashlib, json, os, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(os.path.dirname(HERE), "data"); WANT = json.load(open(os.path.join(HERE, "files.json")))
REPO = "NVlabs/GR00T-WholeBodyControl/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/data/robot_model/model_data/g1/"


def url(f):
    kind, name = f.split("/", 1)
    if kind == "g1": return "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/" + name
    return ("https://media.githubusercontent.com/media/" if name.endswith(".STL") else "https://raw.githubusercontent.com/") + REPO + name


def get(f):
    p = os.path.join(DATA, f); ok = lambda b: hashlib.sha256(b).hexdigest() == WANT[f]
    if os.path.exists(p) and ok(open(p, "rb").read()): return None
    for _ in range(3):
        try:
            b = urllib.request.urlopen(url(f), timeout=60).read()
            if ok(b): break
            why = "is not the file that was tested"
        except OSError as e: why = str(e)
    else: return f"{f}: {why}"
    os.makedirs(os.path.dirname(p), exist_ok=True); open(p + ".part", "wb").write(b); os.replace(p + ".part", p)


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as e: bad = [x for x in e.map(get, WANT) if x]
    print(f"{len(WANT) - len(bad)} of {len(WANT)} files are in data/"); print("\n".join(bad)); raise SystemExit(bool(bad))
