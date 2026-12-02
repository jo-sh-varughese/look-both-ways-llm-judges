"""Figures for the paper (vector PDF).  Palette: validated categorical slots
1-2 (blue, orange); identity is also carried by marker shape and labels."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "paper", "figures")
os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ORDER = ["GPT-4-Turbo", "Llama-3-70B", "Claude-3-Opus", "Claude-3.5-Sonnet",
         "Gemini-1.5-Pro", "GPT-4.1", "Gemini-2.5"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42,
})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.axhline(0, color=MUTED, lw=0.6)


def fig_composition():
    r = json.load(open(os.path.join(RES, "ah_analysis.json")))["judges"]
    fig, axes = plt.subplots(1, 7, figsize=(7.0, 1.9), sharey=True)
    x = np.arange(1, 6)
    for ax, j in zip(axes, ORDER):
        v = r[j]
        for key, col, mk, lab in (("kappa5_by_tot_q", BLUE, "o", "total length"),
                                  ("kappa5_by_agap_q", ORANGE, "s", "|length gap|")):
            m = np.array([t[0] for t in v[key]]); lo = np.array([t[1] for t in v[key]]); hi = np.array([t[2] for t in v[key]])
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, m, color=col, lw=1.6, marker=mk, ms=3.2, label=lab)
        style(ax)
        ax.set_title(j, fontsize=6.6, color=INK)
        ax.set_xticks(x); ax.set_xticklabels(["1", "", "3", "", "5"])
    axes[0].set_ylabel(r"position effect $\hat\kappa$")
    fig.supxlabel("quintile of the pair's composition variable", fontsize=8, y=0.02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07), fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(FIG, "fig_composition.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_dpl():
    r = json.load(open(os.path.join(RES, "ah_analysis.json")))["judges"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, (key, title) in zip(axes, (("dpl", "Latent scale (DPL), within prompt"),
                                       ("fe_kappa5", r"Probability scale ($\kappa$), within prompt"))):
        for k, (var, col, mk, lab, off) in enumerate((("tot", BLUE, "o", "total length", 0.13),
                                                      ("agap", ORANGE, "s", "|length gap|", -0.13))):
            est = [r[j][key][var] for j in ORDER]
            m = np.array([e[0] for e in est]); lo = np.array([e[1] for e in est]); hi = np.array([e[2] for e in est])
            ax.errorbar(m, y + off, xerr=[m - lo, hi - m], fmt=mk, color=col, ms=3.5, lw=1.2, capsize=0, label=lab)
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("slope per unit log length" if key == "dpl" else r"slope of $\kappa$ per unit log length")
    axes[0].set_yticks(y); axes[0].set_yticklabels(ORDER)
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dpl.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_correction():
    r = json.load(open(os.path.join(RES, "ah_cpc.json")))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, (met, title) in zip(axes, (("err_vs_verbosity_r", "corr(model error, verbosity)"),
                                       ("mae", "leaderboard MAE (win-rate points)"))):
        a = np.array([r[j]["obs2"]["const"][met] for j in ORDER])
        b = np.array([r[j]["obs2"]["cpc"][met] for j in ORDER])
        c = np.array([r[j]["obs2"]["random_cpc"][met] for j in ORDER])
        for yi, ai, bi in zip(y, a, b):
            ax.plot([ai, bi], [yi, yi], color=GRID, lw=2.2, zorder=1)
        ax.scatter(a, y, color=ORANGE, marker="s", s=16, zorder=2, label="fixed order, constant correction")
        ax.scatter(b, y, color=BLUE, marker="o", s=16, zorder=3, label="fixed order, CPC")
        ax.scatter(c, y, facecolors="none", edgecolors=MUTED, marker="D", s=14, lw=0.8, zorder=3, label="random order, R-CPC")
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8, color=INK)
    axes[0].set_yticks(y); axes[0].set_yticklabels(ORDER)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.08), fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(FIG, "fig_correction.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_controlled():
    p = os.path.join(RES, "composition.json")
    if not os.path.exists(p):
        return
    r = json.load(open(p))
    judges = list(r)
    if len(judges) == 1:
        return fig_controlled_single(judges[0], r[judges[0]])
    return fig_controlled_multi(r)
    fig, axes = plt.subplots(1, len(judges), figsize=(min(7.0, 1.75 * len(judges) + 0.4), 2.0), sharey=False)
    axes = np.atleast_1d(axes)
    labels = ["neither", "one", "both"]
    for ax, j in zip(axes, judges):
        v = r[j]
        for key, col, mk, lab in (("kappa_cells", BLUE, "o", r"$\kappa$ (probability)"),
                                  ("alpha_cells", ORANGE, "s", r"$\alpha$ (log-odds)")):
            c = v[key]
            vals = [c["00"], (c["10"] + c["01"]) / 2, c["11"]]
            ax.plot(range(3), vals, color=col, marker=mk, ms=3.5, lw=1.6, label=lab)
        style(ax)
        ax.set_xticks(range(3)); ax.set_xticklabels(labels)
        ax.set_title(j.split("/")[-1].replace("-Instruct", ""), fontsize=7.5, color=INK)
    axes[0].set_ylabel("position effect")
    fig.supxlabel("responses padded", fontsize=8, y=0.02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08), fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(os.path.join(FIG, "fig_controlled.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_rejudge():
    """Budgeted re-judging: label agreement (left) and leaderboard MAE (right)
    vs extra-judgment budget, mean over the seven Arena-Hard judges with the
    across-judge range shaded."""
    p1, p2 = os.path.join(RES, "ah_targeted.json"), os.path.join(RES, "ah_sod.json")
    if not (os.path.exists(p1) and os.path.exists(p2)):
        return
    t, s = json.load(open(p1)), json.load(open(p2))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    bt = sorted(float(b) for b in t[ORDER[0]])
    for key, col, mk, lab in (("uniform", ORANGE, "s", "uniform re-judging"),
                              ("weakest", BLUE, "o", "weakest verdicts first")):
        M = np.array([[t[j][str(b)][key]["agree"] for b in bt] for j in ORDER]) * 100
        a1.fill_between(np.array(bt) * 100, M.min(0), M.max(0), color=col, alpha=0.15, lw=0)
        a1.plot(np.array(bt) * 100, M.mean(0), color=col, marker=mk, ms=3.5, lw=1.8, label=lab)
    a1.set_xlabel("extra judgments (% of items)"); a1.set_ylabel("labels = two-order winner (%)")
    a1.grid(color=GRID, lw=0.5); a1.set_axisbelow(True); a1.legend(loc="lower right", fontsize=7)
    bs = [b for b in sorted(float(b) for b in s[ORDER[0]]) if 0 < b < 1]
    for key, col, mk, lab in (("subsample", ORANGE, "s", "uniform (no weights)"),
                              ("sod", BLUE, "o", "adaptive + IPW (Swap-on-Demand)")):
        M = np.array([[s[j][str(b)][key]["mae"] for b in bs] for j in ORDER])
        a2.fill_between(np.array(bs) * 100, M.min(0), M.max(0), color=col, alpha=0.15, lw=0)
        a2.plot(np.array(bs) * 100, M.mean(0), color=col, marker=mk, ms=3.5, lw=1.8, label=lab)
    a2.set_xlabel("extra judgments (% of items)"); a2.set_ylabel("leaderboard MAE (points)")
    a2.grid(color=GRID, lw=0.5); a2.set_axisbelow(True); a2.legend(loc="upper right", fontsize=7)
    a2.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_rejudge.pdf"), bbox_inches="tight")
    plt.close(fig)


def short_name(j):
    n = j.split("/")[-1]
    for a, b in (("-Instruct", ""), ("-instruct", ""), ("Meta-Llama", "Llama"), ("-AWQ", " (4-bit)"),
                 ("-INT4", ""), ("-it", ""), ("prometheus-7b-v2.0", "Prometheus-2-7B"),
                 ("Skywork-Critic-Llama-3.1-8B", "Skywork-Critic-8B")):
        n = n.replace(a, b)
    return n


def fig_controlled_multi(r):
    """Forest plots across exact-probability judges: probability-scale TOT vs GAP,
    and latent slot-specific padding effects pad_A vs pad_B."""
    order = sorted(r, key=lambda j: r[j]["kappa_TOT"][0])
    y = np.arange(len(order))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 0.32 * len(order) + 1.1), sharey=True)
    for ax, pairs, xl in ((a1, (("kappa_TOT", BLUE, "o", "total length (TOT)", 0.15),
                                ("kappa_GAP", ORANGE, "s", "length gap (GAP)", -0.15)),
                           r"composition contrast of $\kappa$"),
                          (a2, (("padA", BLUE, "o", "pad slot A", 0.15),
                                ("padB", ORANGE, "s", "pad slot B", -0.15)),
                           "log-odds effect on padded response")):
        for key, col, mk, lab, off in pairs:
            m = np.array([r[j][key][0] for j in order]); lo = np.array([r[j][key][1] for j in order])
            hi = np.array([r[j][key][2] for j in order])
            ax.errorbar(m, y + off, xerr=[m - lo, hi - m], fmt=mk, color=col, ms=3.5, lw=1.1, capsize=0, label=lab)
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_xlabel(xl); ax.legend(loc="lower right", fontsize=6.5)
    a1.set_yticks(y); a1.set_yticklabels([short_name(j) for j in order], fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_controlled.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_controlled_single(name, v):
    """Two panels for one exact-probability judge: position effect by padding
    state on both scales, and the slot-specific padding effects."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.2), gridspec_kw={"width_ratios": [1.15, 1]})
    labels = ["neither", "one", "both"]
    for key, col, mk, lab in (("kappa_cells", BLUE, "o", r"$\kappa$ (probability scale)"),
                              ("alpha_cells", ORANGE, "s", r"$\alpha$ (log-odds scale)")):
        c = v[key]
        vals = [c["00"], (c["10"] + c["01"]) / 2, c["11"]]
        a1.plot(range(3), vals, color=col, marker=mk, ms=4, lw=1.8, label=lab)
        a1.annotate(f"{vals[-1]:.2f}", (2, vals[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    style(a1)
    a1.set_xticks(range(3)); a1.set_xticklabels(labels); a1.set_xlim(-0.2, 2.45)
    a1.set_xlabel("responses padded"); a1.set_ylabel("position effect")
    a1.legend(loc="upper left", fontsize=7)
    names = [r"pad slot A", r"pad slot B", "swap-averaged"]
    keys = ["padA", "padB", "latent_verbosity"]
    m = np.array([v[k][0] for k in keys]); lo = np.array([v[k][1] for k in keys]); hi = np.array([v[k][2] for k in keys])
    y = np.arange(3)[::-1]
    a2.errorbar(m, y, xerr=[m - lo, hi - m], fmt="o", color=BLUE, ms=4, lw=1.4, capsize=0)
    a2.axvline(0, color=MUTED, lw=0.6)
    a2.grid(axis="x", color=GRID, lw=0.5); a2.set_axisbelow(True)
    a2.set_yticks(y); a2.set_yticklabels(names)
    a2.set_ylim(-0.6, 2.6)
    a2.set_xlabel("log-odds effect on padded response")
    fig.suptitle(name.split("/")[-1], fontsize=8, color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_controlled.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_composition(); fig_dpl(); fig_correction(); fig_controlled(); fig_rejudge()
    print("ok")
