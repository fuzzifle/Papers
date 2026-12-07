import csv, random
import numpy as np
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
        # --- your step() logic here, using chunks/current; stops += 1 on a new chunk ---
        if letters == BLOCK:
            results.append(letters / stops)
            letters = stops = 0
    return results

text = load_text("text_files/alice.txt")

# sanity checks: these would have caught the seed bug
assert sorted(shuffled(text, 0)) == sorted(text)    # same letters, different order
assert shuffled(text, 0) != shuffled(text, 1)        # different seeds really differ

real = run(text)
shuf = {s: run(shuffled(text, s)) for s in SEEDS}

with open("reports/language/exp_a.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["chars_read", "real"] + [f"shuffle_{s}" for s in SEEDS])
    for i in range(len(real)):
        w.writerow([(i + 1) * BLOCK, real[i]] + [shuf[s][i] for s in SEEDS])