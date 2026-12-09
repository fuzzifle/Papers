### Test for how weighted each letter is

def load_text(path):
    with open(path, encoding="utf-8") as f:
        return " ".join(f.read().lower().split())

text = load_text("language/text_files/alice.txt")
counts = {}
for ch in text:
    counts[ch] = counts.get(ch, 0) + 1     # add 1 to this character's count

total = len(text)
for ch, n in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
    print(repr(ch), f"{100 * n / total:.2f}%")