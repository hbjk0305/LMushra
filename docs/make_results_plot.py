"""Results slides: three variants of the metric panels for the ODAQ results slide.

Writes docs/results_plot_v2.png (four panels, no slide frame) and
docs/results_slide_{a,b,c}.png (16:9 slides with one-sentence metric notes).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

models = ["Baseline", "DAC LoRA", "EnCodec LoRA", "DAC two-stage", "Projector-only DAC",
          "Projector-only DAC + heads", "ABX pilot (caption-only)", "ABX pilot (caption + ABX)"]
mae = pd.read_csv("eval/odaq/objective/severity_mae_direct.csv").set_index("run")
listener_mae, constant_mae = mae.loc["one listener vs other 25", "mae"], mae.loc["constant (mean rating)", "mae"]
CHANCE, LISTENER = (0.5, "chance\n0.5"), (0.933, "one listener\n0.93")

M = {
    # objective/describe_compare.csv correct_named (140 non-identical pairs)
    "type": dict(title="Artifact-type accuracy (%)", sub="% of descriptions naming\nthe correct processing type",
                 vals=[9, 45, 39, 32, 39, 25, 34, 36], c="#e0ac88", hi="#a64b1f", best=max, fmt="{:.0f}", lim=(0, 50),
                 note="Artifact-type accuracy: the share of descriptions that name the processing actually applied "
                      "(TM and UN never appear in training)."),
    # objective/severity_mae_direct.csv
    "mae": dict(title="Severity rating MAE ↓", sub="|model rating − listeners' mean|\nin MUSHRA points (0–100)",
                vals=[mae.loc[m, "mae"] for m in models], c="#8898b5", hi=None, best=min, fmt="{:.1f}", lim=(0, 30),
                refs=[(listener_mae, f"one listener\n{listener_mae:.1f}"), (constant_mae, f"always guess\nthe mean {constant_mae:.1f}")],
                note="Severity rating MAE: how many MUSHRA points (0–100) the model's 1–5 severity rating, "
                     "mapped onto that scale, is off from the listeners' average (lower is better)."),
    # ranking_accuracy_*.csv expected_severity, direct prompt, acc_sig
    "sevrank": dict(title="Severity ranking accuracy", sub="model's 1–5 rating\norders clips as listeners do",
                    vals=[.397, .636, .619, .736, .547, .535, .721, .705], c="#8898b5", hi="#1b2a52", best=max, fmt="{:.3f}", lim=(0, 1),
                    refs=[CHANCE, LISTENER],
                    note="Severity ranking accuracy: how often the model's 1–5 severity rating puts two degraded versions "
                         "of the same clip in the same order as the listeners (chance 0.5)."),
    # text_metrics/summary.csv bertscore
    "bert": dict(title="BERTScore F1", sub="description vs. a reference\ncaption built from metadata",
                 vals=[.358, .403, .391, .372, .378, .169, .374, .371], c="#90bab2", hi="#2a6356", best=max, fmt="{:.3f}", lim=(0, 0.5),
                 note="BERTScore F1: how close in meaning the description is to a reference sentence built from the pair's "
                      "processing type and listener-rated severity."),
    # ranking_accuracy_*.csv clap_delta acc_sig
    "clap": dict(title="CLAP Δ ranking accuracy", sub="CLAP(text, degraded) − CLAP(text, ref)\norders clips as listeners do",
                 vals=[.678, .683, .713, .706, .671, .631, .744, .723], c="#b3a3cc", hi="#4e3a7a", best=max, fmt="{:.3f}", lim=(0, 1),
                 refs=[CHANCE, LISTENER],
                 note="CLAP Δ ranking accuracy: CLAP Δ is how much better the description fits the degraded audio than the clean "
                      "reference, and we report how often it orders two versions of a clip as listeners do (chance 0.5)."),
}


def draw(axes, keys):
    y = list(range(len(models)))[::-1]
    for ax, k in zip(axes, keys):
        m = M[k]
        vals, lim, b = m["vals"], m["lim"], m["best"](m["vals"])
        ax.barh(y, vals, height=0.56, color=[m["hi"] if m["hi"] and v == b else m["c"] for v in vals])
        for yy, v in zip(y, vals):
            if m["hi"] is None:  # label inside the bar end, clear of the reference lines
                ax.text(v - lim[1] * 0.015, yy, m["fmt"].format(v), va="center", ha="right", fontsize=13, color="white")
            else:
                ax.text(v + lim[1] * 0.015, yy, m["fmt"].format(v), va="center", fontsize=13, color="#222")
        for x, lab in m.get("refs", []):
            ax.axvline(x, color="#666", ls="--", lw=1.2)
            ax.annotate(lab, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -26), textcoords="offset points",
                        ha="center", va="top", fontsize=10.5, color="#444")
        ax.set_xlim(*lim)
        ax.set_title(m["title"], fontsize=18, fontweight="bold", color="#1b2433", pad=44)
        ax.text(0.5, 1.015, m["sub"], transform=ax.transAxes, ha="center", va="bottom", fontsize=11.5, color="#555")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=12, length=0)
    axes[0].set_yticks(y, [m + (" *" if m.endswith("heads") else "") for m in models], fontsize=13)


FOOT = "* Projector-only DAC + heads gives no usable 1–5 rating on about half the pairs, so its severity score covers only those it rated."

# plain four-panel plot
fig, axes = plt.subplots(1, 4, figsize=(27, 9), sharey=True)
draw(axes, ["type", "mae", "bert", "clap"])
fig.text(0.01, 0.02, FOOT, fontsize=11, color="#555")
fig.subplots_adjust(left=0.125, right=0.985, top=0.83, bottom=0.14, wspace=0.2)
fig.savefig("docs/results_plot_v2.png", dpi=110)
plt.close(fig)

# 16:9 slides
for tag, keys in (("a", ["type", "mae", "clap"]), ("b", ["type", "sevrank", "bert", "clap"]),
                  ("c", ["type", "mae", "bert", "clap"])):
    fig = plt.figure(figsize=(19.2, 10.8))
    fig.text(0.035, 0.94, "Results", fontsize=44, fontweight="bold", color="#e8692c", va="center")
    n = len(keys)
    axes = fig.subplots(1, n, sharey=True,
                        gridspec_kw=dict(left=0.155, right=0.985, top=0.79, bottom=0.33, wspace=0.22 if n == 4 else 0.25))
    draw(axes, keys)
    notes = [M[k]["note"] for k in keys]
    if "mae" in keys or "sevrank" in keys:
        notes.append(FOOT)
    fig.text(0.035, 0.175, "\n".join("•  " + t if not t.startswith("*") else t for t in notes),
             fontsize=13 if n == 3 else 12.5, color="#222", va="top", linespacing=1.7, wrap=True)
    fig.savefig(f"docs/results_slide_{tag}.png", dpi=100)
    plt.close(fig)
