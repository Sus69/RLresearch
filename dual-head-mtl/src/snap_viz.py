"""Headless graph snapshotter: renders the training-monitor charts to PNG
checkpoints without a browser.

Behavior:
  * every CHECKPOINT_INTERVAL seconds -> results/snapshots/latest.png
  * every timestamped copy  -> results/snapshots/train_YYYYmmdd_HHMMSS.png
  * when runner.log reports a run finished -> results/snapshots/<run>_done.png
    (a true checkpoint image: the state of every graph at the moment a run ends)

Run detached:  python src/snap_viz.py   (started automatically by start_monitor.bat)
"""

import io
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SNAP = os.path.join(RES, "snapshots")
CHECKPOINT_INTERVAL = 300  # seconds between timestamped snapshots

RUNS = ["e0", "e0_3shot", "e1", "e1b", "e2_lambda01", "e2_lambda03",
        "e2_lambda1", "e2_lambda3", "e2_lambda10"]
E2 = ["e2_lambda01", "e2_lambda03", "e2_lambda1", "e2_lambda3", "e2_lambda10"]
COLORS = {"e1": "#4f8ef7", "e1b": "#f76e8e", "e2_lambda01": "#59c98d",
          "e2_lambda03": "#e3b34f", "e2_lambda1": "#b07ef7",
          "e2_lambda3": "#4fd0e2", "e2_lambda10": "#f78e4f",
          "e0": "#8ba3c9", "e0_3shot": "#d05567"}


def load_runs():
    data = {}
    for run in RUNS:
        path = os.path.join(RES, f"{run}.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            data[run] = [json.loads(l) for l in f if l.strip()]
    return data


def series(recs, mode, yk, xk="step"):
    return [(r.get(xk), r[yk]) for r in recs
            if r.get("mode") == mode and r.get(yk) is not None]


def render(data, out_path, title_suffix=""):
    panelsets = [
        ("Decision loss (E1 + E2 sweep)", lambda r: series(r, "train", "dec_loss"),
         ["e1"] + E2, "loss"),
        ("Explanation loss (E1b + E2 sweep)", lambda r: series(r, "train", "exp_loss"),
         ["e1b"] + E2, "loss"),
        ("Dev accuracy at eval steps", lambda r: series(r, "eval", "accuracy"),
         RUNS, "dev accuracy"),
        ("Grad cosine (E2 sweep, per step)", lambda r: series(r, "train_step", "grad_cosine"),
         E2, "cos(g_dec, g_exp)"),
        ("Grad norm ratio (per step)", lambda r: series(r, "train_step", "grad_norm_ratio"),
         E2, "||g_dec|| / ||g_exp||"),
        ("Conflict rate: % negative-cosine steps", lambda r: series(r, "train_step", "pct_neg_100"),
         E2, "fraction"),
        ("Pre-clip grad norm", lambda r: series(r, "train", "preclip_norm"),
         ["e1b"] + E2, "||g|| pre-clip"),
        ("Peak VRAM (ceiling 3200 MiB)", lambda r: series(r, "train", "peak_mib"),
         RUNS, "MiB"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(15, 18))
    fig.suptitle(f"Hybrid Transformer training monitor{title_suffix} · SmolLM2-360M · 25k e-SNLI",
                 fontsize=13, y=0.995)
    for ax, (title, get, runs, ylab) in zip(axes.flat, panelsets):
        drawn = False
        for run in runs:
            pts = get(data.get(run, []))
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, label=run, color=COLORS.get(run), lw=1.2)
            drawn = True
        if title.startswith("Peak VRAM"):
            ax.axhline(3200, color="#d05567", ls="--", lw=1, label="ceiling")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_xlabel("optimizer step", fontsize=9)
        ax.grid(alpha=0.25)
        if drawn:
            ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def finished_runs():
    done = set()
    path = os.path.join(RES, "runner.log")
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            if " finished " in line and " (exit 0) " in line:
                done.add(line.split(" finished ")[1].split(" (")[0])
    return done


def main():
    os.makedirs(SNAP, exist_ok=True)
    seen_done = set()
    while True:
        try:
            data = load_runs()
            latest = os.path.join(SNAP, "latest.png")
            render(data, latest)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            render(data, os.path.join(SNAP, f"train_{stamp}.png"),
                   title_suffix=f" · {stamp}")

            for run in finished_runs() - seen_done:
                render(data, os.path.join(SNAP, f"CHECKPOINT_{run}.png"),
                       title_suffix=f" · checkpoint: {run} complete")
                seen_done.add(run)
        except Exception as exc:  # keep the loop alive no matter what
            with open(os.path.join(RES, "snap_viz.err"), "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%F %T')} {exc!r}\n")
        time.sleep(CHECKPOINT_INTERVAL)


if __name__ == "__main__":
    main()
