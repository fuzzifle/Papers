import csv, random
import numpy as np
import matplotlib.pyplot as plt

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "Subclasses"))

from store import Store
from language import Language

BLOCK = 2000
SEEDS = [0, 1, 2, 3, 4]

def load_text(path):
    with open(path, encoding="utf-8") as f:
        return " ".join(f.read().lower().split())

def shuffled(text, seed):
    chars = list(text)
    random.Random(seed).shuffle(chars)    # its own generator, so the seed can't be ignored
    return "".join(chars)

def run(text):
    """One run with fresh memory. Returns letters/stops for each full block."""
    sto = Store(np.random.default_rng(0), 2048)   # fresh store: never load or save mars.json
    lang = Language(sto)
    pos1, pos2 = lang.position(1), lang.position(2)
    chunks, current = {}, None                    # local, so nothing leaks between runs
    letters = stops = 0
    results = []
    for p in lang.transduce(text):
        letters += 1
        if current is None:                    # first packet: it just becomes current
            current = p
        else:
            key = (current, p)
            vid = chunks.get(key)
            if vid is not None:                # known pair: count it, current grows
                sto.counts[vid] = sto.counts.get(vid, 0) + 1
                current = vid
            else:                              # new pair: store it, restart from p
                name = sto.get_name(current) + sto.get_name(p)
                vid = sto.new_structure([[pos1, current], [pos2, p]], "PAIR", name)[0]
                chunks[key] = vid
                sto.counts[vid] = 1
                current = p
                stops += 1
        if letters == BLOCK:
            results.append(letters / stops)
            letters = stops = 0
    return results

text = load_text(HERE / "text_files" / "alice.txt")


# sanity checks: these would have caught the seed bug
assert sorted(shuffled(text, 0)) == sorted(text)    # same letters, different order
assert shuffled(text, 0) != shuffled(text, 1)        # different seeds really differ

real = run(text)
shuf = {s: run(shuffled(text, s)) for s in SEEDS}

out_dir = HERE / "results"
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "exp_a.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["chars_read", "real"] + [f"shuffle_{s}" for s in SEEDS])
    for i in range(len(real)):
        w.writerow([(i + 1) * BLOCK, real[i]] + [shuf[s][i] for s in SEEDS])

# ---------- Figure ----------
x = [(i + 1) * BLOCK for i in range(len(real))]
rows = list(zip(*[shuf[s] for s in SEEDS]))         # the shuffle values for each block
shuf_mean = [sum(r) / len(r) for r in rows]
shuf_lo = [min(r) for r in rows]
shuf_hi = [max(r) for r in rows]

fig, ax = plt.subplots(figsize=(6, 3.5))           # inches = its size on the page
ax.plot(x, real, color="black", lw=1.5, marker="o", ms=4, label="Real text")
ax.plot(x, shuf_mean, color="0.45", lw=1.5, ls="--", marker="o", ms=4,
        label=f"Shuffled (mean of {len(SEEDS)} seeds)")
ax.fill_between(x, shuf_lo, shuf_hi, color="0.45", alpha=0.2, lw=0,
                label="Shuffled (range across seeds)")
ax.set_xlabel("Characters read")
ax.set_ylabel("Characters per new chunk\n(per 2,000-character block)")
ax.grid(alpha=0.3)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(out_dir / "exp_a.pdf")                 # vector, for the paper


