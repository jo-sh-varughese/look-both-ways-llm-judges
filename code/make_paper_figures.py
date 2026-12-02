"""Result figures for the SwapBench + Look Both Ways (LBW) manuscripts.
Output: papers/shared/figures/*.pdf (vector, created on first run).  Validated categorical
slots 1-2 (blue, orange); identity also carried by marker shape and labels."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "papers", "shared", "figures")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42})


def short(j):
    j = j.replace("unsloth/", "").replace("Qwen/", "").replace("microsoft/", "").replace("mistralai/", "")
    for a, b in (("-Instruct", ""), ("Meta-Llama", "Llama"), ("-it", ""), ("-instruct", ""), ("-v0.3", "")):
        j = j.replace(a, b)
    return j


def fig_swapbench():
    c = json.load(open(os.path.join(RES, "composition.json")))
    r = json.load(open(os.path.join(RES, "restate.json")))
    base = [j for j in c if not j.startswith("LBW-")]
    order = sorted(base, key=lambda j: c[j]["kappa_TOT"][0])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(order))
    for key, col, mk, lab, off in (("filler", BLUE, "o", "content-free filler", 0.14),
                                   ("restate", ORANGE, "s", "restatement", -0.14)):
        for i, j in enumerate(order):
            v = c[j]["kappa_TOT"] if key == "filler" else (r[j]["restate"]["kappa_TOT"] if j in r else None)
            if v is None:
                continue
            a1.errorbar(v[0], i + off, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=mk, color=col, ms=3.6,
                        lw=1.1, capsize=0, label=lab if i == 0 or (key == "restate" and j == next(x for x in order if x in r)) else None)
    a1.axvline(0, color=MUTED, lw=0.6); a1.grid(axis="x", color=GRID, lw=0.5); a1.set_axisbelow(True)
    a1.set_yticks(y); a1.set_yticklabels([short(j) for j in order])
    a1.set_xlabel(r"total-length effect on position bias ($\mathrm{TOT}$ of $\kappa$)")
    h, l = a1.get_legend_handles_labels(); keep = dict(zip(l, h))
    a1.legend(keep.values(), keep.keys(), loc="lower right", fontsize=6.8)
    # panel b: mean |kappa| base vs LBW
    pairs = [("unsloth/Meta-Llama-3.1-8B-Instruct", "LBW-unsloth/Meta-Llama-3.1-8B-Instruct"),
             ("Qwen/Qwen2.5-7B-Instruct", "LBW-Qwen/Qwen2.5-7B-Instruct"),
             ("mistralai/Mistral-7B-Instruct-v0.3", "LBW-mistralai/Mistral-7B-Instruct-v0.3")]
    import glob, pandas as pd
    from composition_analysis import per_stimulus
    absk = {}
    for f in glob.glob(os.path.join(HERE, "..", "data", "composition", "*.jsonl")):
        df = pd.read_json(f, lines=True)
        ps = per_stimulus(df)
        absk[df.judge.iloc[0].replace("S3D-", "LBW-")] = float(np.abs(ps[["kappa00", "kappa01", "kappa10", "kappa11"]]).mean().mean())
    mk = lambda j: absk[j]
    allj = sorted(base, key=mk)
    yb = np.arange(len(allj))
    a2.barh(yb, [mk(j) for j in allj], color=GRID, height=0.62, edgecolor="none")
    for i, j in enumerate(allj):
        a2.text(mk(j) + 0.01, i, f"{mk(j):.2f}", va="center", fontsize=6.5, color=MUTED)
    for bj, lj in pairs:
        if lj in c:
            i = allj.index(bj)
            a2.plot([mk(bj), mk(lj)], [i, i], color=BLUE, lw=1.4)
            a2.plot(mk(lj), i, "o", color=BLUE, ms=4.5)
            a2.text(mk(lj), i - 0.42, "LBW", fontsize=6.3, color=BLUE, ha="center", va="top")
    a2.set_yticks(yb); a2.set_yticklabels([short(j) for j in allj])
    a2.set_xlabel(r"mean per-pair $|\kappa|$ on SwapBench"); a2.set_xlim(0, 1.0)
    a2.grid(axis="x", color=GRID, lw=0.5); a2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_swapbench.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_lbw():
    runs = [("s3d_compare_s3d_llama.json", "Llama-3.1-8B"), ("s3d_compare_s3d_qwen7b.json", "Qwen2.5-7B")]
    extra = {"s3d_compare_s3d_llama_steer.json": "LBW target, steering vector",
             "s3d_compare_s3d_llama_label.json": "supervised swap augmentation"}
    methods = [("base_single", "one order", MUTED, "o"), ("base_offset", "+ constant offset", MUTED, "v"),
               ("base_isotonic", "+ isotonic calibration", ORANGE, "s"), ("s3d_single", "LBW (LoRA), one order", BLUE, "D")]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True)
    ylab = []
    yy = 0
    rows = []
    for fn, lab in runs:
        p = os.path.join(RES, fn)
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        for m, ml, col, mk in methods:
            rows.append((f"{lab}: {ml}", d["methods"][m], col, mk))
        if lab.startswith("Llama"):
            for f2, ml in extra.items():
                p2 = os.path.join(RES, f2)
                if os.path.exists(p2):
                    rows.append((f"{lab}: {ml}", json.load(open(p2))["methods"]["s3d_single"], BLUE, "^"))
        rows.append(None)
    rows = rows[:-1]
    y = 0
    for row in rows[::-1]:
        if row is None:
            y += 0.6; continue
        name, v, col, mk = row
        for ax, key, sc in ((axes[0], "acc", 100), (axes[1], "agree_two_order", 100), (axes[2], "rmse_two_order", 1)):
            ax.plot(v[key] * sc, y, mk, color=col, ms=4.2, mfc=col if mk in "D^s" else "white")
            if key == "acc":
                ax.plot([v["acc_ci"][0] * 100, v["acc_ci"][1] * 100], [y, y], color=col, lw=0.8, alpha=0.6)
        ylab.append((y, name)); y += 1
    for ax, t in zip(axes, ("accuracy vs held-out\nlabels (%)", "agreement with\ntwo-order verdict (%)",
                            "RMSE to\ntwo-order score")):
        ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_xlabel(t)
    axes[0].set_yticks([p for p, _ in ylab]); axes[0].set_yticklabels([n for _, n in ylab], fontsize=6.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lbw.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_attention():
    p = os.path.join(RES, "mechanism.json")
    if not os.path.exists(p):
        return
    v = next(iter(json.load(open(p)).values()))["upper"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.2, 1.9), gridspec_kw={"width_ratios": [1, 1]})
    names = ["slot A padded", "slot B padded"]
    m = [-100 * v["rdilA"][0], -100 * v["rdilB"][0]]
    lo = [-100 * v["rdilA"][2], -100 * v["rdilB"][2]]; hi = [-100 * v["rdilA"][1], -100 * v["rdilB"][1]]
    a1.barh([1, 0], m, color=[BLUE, ORANGE], height=0.55)
    a1.errorbar(m, [1, 0], xerr=[np.array(m) - np.array(lo), np.array(hi) - np.array(m)], fmt="none", ecolor=INK, lw=0.8)
    for yv, val in zip([1, 0], m):
        a1.text(val + 3.2, yv, f"{val:.1f}%", va="center", fontsize=7, color=INK)
    a1.set_yticks([1, 0]); a1.set_yticklabels(names)
    a1.set_xlabel("attention lost by the padded\nresponse's own content (%)"); a1.set_xlim(0, 34)
    a1.grid(axis="x", color=GRID, lw=0.5); a1.set_axisbelow(True)
    s = [100 * v["shareA_none"][0], 100 * v["shareA_both"][0]]
    a2.plot([0, 1], s, "-o", color=BLUE, ms=4.5, lw=1.6)
    for xv, val in zip([0, 1], s):
        a2.text(xv, val + 0.6, f"{val:.1f}%", ha="center", fontsize=7, color=INK)
    a2.axhline(50, color=MUTED, lw=0.6, ls="--")
    a2.set_xticks([0, 1]); a2.set_xticklabels(["neither padded", "both padded"]); a2.set_xlim(-0.4, 1.4)
    a2.set_ylabel("verdict attention\non slot A (%)"); a2.set_ylim(40, 56)
    a2.grid(axis="y", color=GRID, lw=0.5); a2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_attention.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_teaser():
    """Summary figure: base vs LBW per judge on (a) per-pair |kappa| (1000 held-out
    pairs), (b) agreement with MT-Bench expert majorities, (c) length-dependent
    position bias under restatement padding."""
    p = os.path.join(RES, "v3.json")
    if not os.path.exists(p):
        return
    r = json.load(open(p))
    rs = json.load(open(os.path.join(RES, "restate.json"))) if os.path.exists(os.path.join(RES, "restate.json")) else {}
    names = [("llama", "Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B-Instruct"), ("qwen", "Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"),
             ("mistral", "Mistral-7B", "mistralai/Mistral-7B-Instruct-v0.3")]
    names = [n for n in names if n[0] in r["heldout"]]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 1.9), sharey=True)
    y = np.arange(len(names))[::-1]
    for i, (m, lab, full) in enumerate(names):
        h = r["heldout"][m]
        axes[0].plot([h["kappa_abs_base"], h["kappa_abs_lbw"]], [y[i], y[i]], color=GRID, lw=2.2, zorder=1)
        axes[0].scatter(h["kappa_abs_base"], y[i], color=ORANGE, marker="s", s=18, zorder=2, label="base judge" if i == 0 else None)
        axes[0].scatter(h["kappa_abs_lbw"], y[i], color=BLUE, marker="o", s=20, zorder=3, label="LBW" if i == 0 else None)
        if m in r["human"]:
            u = r["human"][m]
            axes[1].plot([100 * u["base_single"]["acc"], 100 * u["lbw_single"]["acc"]], [y[i], y[i]], color=GRID, lw=2.2, zorder=1)
            axes[1].scatter(100 * u["base_single"]["acc"], y[i], color=ORANGE, marker="s", s=18, zorder=2)
            axes[1].scatter(100 * u["base_two_order"]["acc"], y[i], facecolors="none", edgecolors=MUTED, marker="D", s=18, lw=0.9, zorder=2,
                            label="base, two orders (2$\\times$)" if i == 0 else None)
            axes[1].scatter(100 * u["lbw_single"]["acc"], y[i], color=BLUE, marker="o", s=20, zorder=3)
        bkey, lkey = full, "LBW-" + full
        if bkey in rs and lkey in rs:
            b, l = rs[bkey]["restate"]["kappa_TOT"][0], rs[lkey]["restate"]["kappa_TOT"][0]
            axes[2].plot([b, l], [y[i], y[i]], color=GRID, lw=2.2, zorder=1)
            axes[2].scatter(b, y[i], color=ORANGE, marker="s", s=18, zorder=2)
            axes[2].scatter(l, y[i], color=BLUE, marker="o", s=20, zorder=3)
    axes[0].set_yticks(y); axes[0].set_yticklabels([n[1] for n in names])
    for ax, t in zip(axes, ("per-pair position effect $|\\kappa|$", "agreement with experts (%)",
                            "length-dependent bias ($\\mathrm{TOT}$)")):
        ax.set_xlabel(t); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[2].axvline(0, color=MUTED, lw=0.6)
    axes[0].set_ylim(y.min() - 0.6, y.max() + 0.6)
    h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.1), fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "fig_teaser.pdf"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig_swapbench(); fig_lbw(); fig_attention(); fig_teaser()
    import shutil
    for f in ("fig_composition.pdf", "fig_dpl.pdf", "fig_rejudge.pdf"):
        src = os.path.join(HERE, "..", "paper", "figures", f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, f))
    print("ok")
