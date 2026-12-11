import re, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPOCH = re.compile(r"-\s*loss:\s*([\d.eE+-]+)\s*-\s*accuracy:\s*([\d.]+)\s*-\s*val_loss:\s*([\d.eE+-]+)\s*-\s*val_accuracy:\s*([\d.]+)")

def parse(path, fold=None):
    cur_fold, phase = None, None
    p1, p2 = [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"Fold\s+(\d+)\s*/\s*\d+", line)
        if m: cur_fold = int(m.group(1)); continue
        if "Phase 1" in line: phase = 1; continue
        if "Phase 2" in line: phase = 2; continue
        if fold is not None and cur_fold != fold: continue
        if phase is None: continue
        m = EPOCH.search(line)
        if m and "ETA" not in line:
            row = tuple(float(g) for g in m.groups())   # loss, acc, val_loss, val_acc
            (p1 if phase == 1 else p2).append(row)
    return p1, p2

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--fold", type=int)
ap.add_argument("--title", default=""); ap.add_argument("--out", required=True)
a = ap.parse_args()
p1, p2 = parse(a.log, a.fold)
rows = p1 + p2
assert rows, "no epoch lines found - check the log file / --fold"
loss, acc, vloss, vacc = zip(*rows)
cut = len(p1) - 0.5

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for a_, tr, va, yl in [(ax[0], acc, vacc, "Accuracy"), (ax[1], loss, vloss, "Loss")]:
    a_.plot(tr, label="Train"); a_.plot(va, label="Validation")
    a_.axvline(cut, color="red", ls="--", lw=1, label="Phase 2 transition")
    a_.set_xlabel("Epoch"); a_.set_ylabel(yl); a_.grid(alpha=.3)
ax[0].legend(fontsize=7)
fig.suptitle(a.title, fontsize=9); fig.tight_layout(); fig.savefig(a.out, dpi=300)
print(f"{len(p1)} phase-1 epochs, {len(p2)} phase-2 epochs -> {a.out}")