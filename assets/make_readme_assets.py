"""
make_readme_assets.py -- the README's manuscript-style SVG panels.

Typeset in STIX Two Text (SIL OFL), subset per panel and embedded as woff2,
so the panels render identically on GitHub in either theme.  Every number is
read from the paper's generated macros (papers/shared/tables/lbwnum.tex) and
results files, so the README cannot drift from the manuscripts.

    pip install fonttools brotli matplotlib   # fonts are fetched on first run
    python code/make_paper_tables.py          # refresh the macros first
    python assets/make_readme_assets.py       # writes one self-contained SVG per panel
"""
from __future__ import annotations
import base64, io, json, re, urllib.request
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools import subset
from fontTools.varLib import instancer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
FONTS = OUT / "fonts"
GF = "https://github.com/google/fonts/raw/main/ofl/stixtwotext/"
W = 1000

THEME = dict(ink="#23224A", acc="#7A3D12", mut="#66648C", rule="#CBC9DD",
             blue="#2F5D9E", fill="#F3F2F8", paper="#FBFAF6", warm="#C8692A")


# ------------------------------------------------------------------ fonts
def fonts():
    FONTS.mkdir(parents=True, exist_ok=True)
    spec = {"r": ("STIXTwoText%5Bwght%5D.ttf", 400),
            "i": ("STIXTwoText-Italic%5Bwght%5D.ttf", 400),
            "b": ("STIXTwoText%5Bwght%5D.ttf", 600),
            "bi": ("STIXTwoText-Italic%5Bwght%5D.ttf", 700)}
    out = {}
    for k, (src, w) in spec.items():
        p = FONTS / f"stix-{k}.ttf"
        if not p.exists():
            var = FONTS / src.replace("%5B", "[").replace("%5D", "]")
            if not var.exists():
                urllib.request.urlretrieve(GF + src, var)
            instancer.instantiateVariableFont(TTFont(var), {"wght": w}).save(p)
        out[k] = p
    return out


FONT_PATHS = fonts()
_TT = {k: TTFont(p) for k, p in FONT_PATHS.items()}
_MK = re.compile(r"([_^])\{([^}]*)\}")


def plain(s):
    return _MK.sub(lambda m: m.group(2), s)


def width(text, cls, size):
    f = _TT[cls]
    cmap, hmtx, upm = f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm
    return sum(hmtx[cmap.get(ord(ch), cmap[ord("?")])][0] for ch in plain(text)) * size / upm


def wrap(text, cls, size, maxw):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if width(t, cls, size) <= maxw:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def spans(s, size):
    out, pos, small = [], 0, round(size * 0.68, 1)
    for m in _MK.finditer(s):
        if m.start() > pos:
            out.append(f"<tspan>{esc(s[pos:m.start()])}</tspan>")
        dy = size * (0.28 if m.group(1) == "_" else -0.38)
        out.append(f'<tspan dy="{dy:.1f}" font-size="{small}">{esc(m.group(2))}</tspan>'
                   f'<tspan dy="{-dy:.1f}"> </tspan>')
        pos = m.end()
    out.append(f"<tspan>{esc(s[pos:])}</tspan>")
    return "".join(out)


class Panel:
    def __init__(self, h, title):
        self.h, self.title, self.items, self.used = h, title, [], {k: set() for k in _TT}

    def text(self, x, y, s, cls="r", size=16, col="ink", anchor="start", extra=""):
        self.used[cls].update(plain(s) + " ")
        self.items.append(("t", x, y, s, cls, size, col, anchor, extra))

    def raw(self, svg):
        self.items.append(("raw", svg))

    def line(self, x1, y1, x2, y2, col="rule", w=1):
        self.items.append(("l", x1, y1, x2, y2, col, w))

    def rect(self, x, y, w, h, col="fill", stroke=None, rx=0):
        self.items.append(("rect", x, y, w, h, col, stroke, rx))

    def arrow(self, x1, y1, x2, y2, col="mut", w=1.6):
        self.line(x1, y1, x2, y2, col, w)
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        p1 = (x2 - 9 * math.cos(a - 0.45), y2 - 9 * math.sin(a - 0.45))
        p2 = (x2 - 9 * math.cos(a + 0.45), y2 - 9 * math.sin(a + 0.45))
        self.raw(f'<polygon points="{x2:.1f},{y2:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" '
                 f'fill="{{{col}}}"/>')

    def para(self, x, y, s, maxw, cls="r", size=17, lh=27, col="ink"):
        lines = wrap(s, cls, size, maxw)
        for i, ln in enumerate(lines):
            self.text(x, y + i * lh, ln, cls, size, col)
        return y + len(lines) * lh

    def render(self):
        c = THEME
        css = []
        for k, chars in self.used.items():
            if not chars:
                continue
            opts = subset.Options()
            opts.flavor = "woff2"
            opts.layout_features = ["kern", "liga", "lnum", "pnum"]
            f = TTFont(FONT_PATHS[k])
            sub = subset.Subsetter(opts)
            sub.populate(text="".join(sorted(chars)) + "?")
            sub.subset(f)
            buf = io.BytesIO()
            f.flavor = "woff2"
            f.save(buf)
            b64 = base64.b64encode(buf.getvalue()).decode()
            css.append(f"@font-face{{font-family:'X{k}';src:url(data:font/woff2;base64,{b64}) "
                       f"format('woff2');}}\n.{k}{{font-family:'X{k}','STIX Two Text',Georgia,serif;"
                       f"font-feature-settings:'kern','liga','lnum','pnum';}}")
        PADX, PADY = 16, 12
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
               f'viewBox="0 0 {W + 2 * PADX} {self.h + 2 * PADY}" '
               f'width="{W + 2 * PADX}" height="{self.h + 2 * PADY}" role="img"><title>{esc(self.title)}</title>'
               f'<defs><style>{chr(10).join(css)}</style></defs>'
               f'<rect x="0.5" y="0.5" width="{W + 2 * PADX - 1}" height="{self.h + 2 * PADY - 1}" rx="6" '
               f'fill="{c["paper"]}" stroke="{c["rule"]}" stroke-width="1"/>'
               f'<g transform="translate({PADX},{PADY})">']
        for it in self.items:
            if it[0] == "t":
                _, x, y, s, cls, size, col, anchor, extra = it
                out.append(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" '
                           f'fill="{c[col]}" text-anchor="{anchor}" {extra} xml:space="preserve">{spans(s, size)}</text>')
            elif it[0] == "l":
                _, x1, y1, x2, y2, col, w = it
                out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c[col]}" stroke-width="{w}"/>')
            elif it[0] == "rect":
                _, x, y, w, h, col, stroke, rx = it
                st = f' stroke="{c[stroke]}" stroke-width="1"' if stroke else ""
                out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{c[col]}"{st}/>')
            else:
                s = it[1]
                for k, v in c.items():
                    s = s.replace("{" + k + "}", v)
                out.append(s)
        out.append("</g></svg>")
        return "\n".join(out)

    def save(self, name):
        (OUT / f"{name}.svg").write_text(self.render(), encoding="utf-8")


def head(p, label, right, y=34):
    p.line(6, 8, 994, 8, "ink", 1.6)
    p.text(6, y, label, "r", 13, "acc", extra='letter-spacing="1.1"')
    p.text(994, y, right, "i", 14.5, "mut", "end")


# ------------------------------------------------------------ numbers
def macros():
    tex = (ROOT / "papers/shared/tables/lbwnum.tex").read_text(encoding="utf-8")
    out = {}
    for name, val in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", tex, flags=re.M):
        v = re.sub(r"^\\ensuremath\{(.*)\}$", r"\1", val)
        v = v.replace("\\times10^{", "×10^{").replace("p<", "p < ").replace("p=", "p = ")
        out[name] = v.replace("-", "−")
    return out


M = macros()
V3 = json.loads((ROOT / "results/v3.json").read_text())
RS = json.loads((ROOT / "results/restate.json").read_text())
JUDGES = [("llama", "Llama-3.1-8B", "Ll", "unsloth/Meta-Llama-3.1-8B-Instruct"),
          ("qwen", "Qwen2.5-7B", "Qw", "Qwen/Qwen2.5-7B-Instruct"),
          ("mistral", "Mistral-7B", "Mi", "mistralai/Mistral-7B-Instruct-v0.3")]


def m(k):
    return M[k]


# ----------------------------------------------------------------- panels
def plate():
    p = Panel(560, "Look Both Ways: Measuring and Removing Pair-Specific Position Bias in "
                   "LLM Judges. Johan S. Varughese.")
    head(p, "PLATE  ·  LLM-AS-A-JUDGE EVALUATION", "Code and data release, 2026")
    p.text(6, 102, "Look Both Ways", "r", 56, "ink")
    p.text(6, 144, "Measuring and Removing Pair-Specific Position Bias in LLM Judges", "i", 25, "mut")
    p.text(6, 184, "Johan S. Varughese", "b", 17, "ink")
    p.text(6 + width("Johan S. Varughese", "b", 17) + 14, 184,
           "Mar Baselios College of Engineering and Technology, Thiruvananthapuram", "i", 16, "mut")
    p.line(6, 210, 994, 210)
    # --- the projection diagram
    p.text(6, 246, "The method in one picture", "bi", 16, "acc")
    bx, bw, bh = 6, 200, 46
    p.rect(bx, 266, bw, bh, "fill", "rule", 4)
    p.text(bx + bw / 2, 288, "judge reads (x, y)", "i", 15, "mut", "middle")
    p.text(bx + bw / 2, 306, "p_{xy}", "r", 17, "ink", "middle")
    p.rect(bx, 330, bw, bh, "fill", "rule", 4)
    p.text(bx + bw / 2, 352, "judge reads (y, x), mirrored", "i", 15, "mut", "middle")
    p.text(bx + bw / 2, 370, "p̄_{yx}", "r", 17, "ink", "middle")
    p.arrow(bx + bw + 4, 289, 262, 316)
    p.arrow(bx + bw + 4, 353, 262, 330)
    p.rect(266, 298, 220, 52, "paper", "acc", 4)
    p.text(376, 322, "q = ½ (p_{xy} + p̄_{yx})", "r", 19, "acc", "middle")
    p.text(376, 342, "nearest position-free judge", "i", 13.5, "mut", "middle")
    p.arrow(376, 352, 376, 398)
    p.rect(266, 402, 220, 52, "fill", "rule", 4)
    p.text(376, 425, "student: same judge + LoRA", "i", 15, "mut", "middle")
    p.text(376, 444, "one call, position-free", "r", 16, "ink", "middle")
    p.para(6, 412, "No labels. The target is a theorem, not a heuristic (Prop. 4).", 236, "i", 14.5, 20, "mut")
    # --- headline numbers
    x = 540
    p.line(x - 22, 232, x - 22, 540)
    rows = [(f"−{m('hdKredMi')}%", "per-pair position effect of Mistral-7B on 1,000 held-out pairs; "
             f"−{m('hdKredLl')}% Llama-3.1-8B, −{m('hdKredQw')}% Qwen2.5-7B."),
            (f"{m('huDaccOneMi')} pts", "agreement with expert human votes from one call "
             f"({m('huDaccPOneMi')}), statistically indistinguishable from judging both orders."),
            ("½ cost", "of two-order judging, the standard remedy, at matched agreement with "
             "human experts for all three judges.")]
    y = 262
    for big, txt in rows:
        p.text(x, y, big, "r", 38, "acc", extra='letter-spacing="-0.5"')
        p.para(x + 172, y - 20, txt, 994 - x - 172, "r", 15.5, 21)
        y += 96
    p.text(x, 540, "Every number above is generated from the released results.", "i", 14, "mut")
    p.save("plate")


def highlights():
    p = Panel(436, "Highlights of the paper.")
    head(p, "HIGHLIGHTS", "What the evidence in the paper shows")
    cells = [
        (f"{m('sbNtotPos')} of {m('sbNjudges')}",
         "open judges whose position bias grows with the total length of the pair, "
         "measured with exact verdict probabilities in SwapBench.", "code/composition_analysis.py"),
        ("¼ E Var(κ | W)", "lower bound on the error of any correction applied to a fixed "
         "judge's single-order output. Calibration cannot reach the pair-specific effect.",
         "Proposition 2 below"),
        ("2 · JS", "distance from a judge to its nearest position-free version. The "
         "order average is that unique projection, and LBW learns it.", "Proposition 4 below"),
        (f"+{m('hdDaccOneMi').lstrip('+')} pts",
         f"accuracy of Mistral-7B from one LBW call ({m('hdDaccPOneMi')}); "
         f"{m('hdGapMi')}% of the gain that a second, swapped call would bring.", "Tables 2–3 below"),
        (f"{m('sbKabsMi')} → {m('lbKabsMi')}",
         "mean per-pair position effect of Mistral-7B on SwapBench, whose responses "
         "and filler never appear in training.", "Figure 4 below"),
        (f"{m('ahN')}", "two-order verdicts of seven frontier judges on Arena-Hard, "
         "analysed with a discordant-pair conditional logit.", "code/ah_analysis.py"),
    ]
    colw = (988 - 2 * 36) / 3
    for n, (big, txt, ref) in enumerate(cells):
        r, cidx = divmod(n, 3)
        x = 6 + cidx * (colw + 36)
        y = 92 + r * 206
        p.text(x, y, big, "r", 40, "acc", extra='letter-spacing="-0.5"')
        yy = p.para(x, y + 32, txt, colw - 8, "r", 16, 22)
        p.text(x, yy + 4, ref, "i", 13.5, "mut")
        if cidx:
            p.line(x - 18, y - 40, x - 18, y + 118)
    p.save("highlights")


def abstract():
    txt = ("Pairwise LLM judges rank models on leaderboards and label preference data for "
           "alignment, yet their verdicts depend on which response is shown first. Position bias "
           "is commonly treated as a constant of the judge. This paper shows that it is a property "
           "of the judged pair, and that the distinction decides which remedies can work. A swap "
           "decomposition splits any judge's expected verdict uniquely into an antisymmetric "
           "content preference and a symmetric position effect whose pair-specific component no "
           "correction of a fixed judge's single-order output can remove. SwapBench measures it: "
           f"across {m('sbNjudges')} open judges, position bias grows with the total length of the "
           f"pair in {m('sbNtotPos')}. Look Both Ways removes it without labels: the order-averaged "
           "verdict is the unique nearest position-free judge, and LBW trains the judge to compute "
           "it from one presentation. On 1,000 held-out pairs LBW cuts the per-pair position effect "
           f"of Llama-3.1-8B, Qwen2.5-7B and Mistral-7B by {m('hdKredLl')}%, {m('hdKredQw')}% and "
           f"{m('hdKredMi')}%, beats output calibration, and agrees with expert human votes as "
           "often as judging both orders, at half the cost.")
    p = Panel(470, "Abstract.")
    lines = wrap("Abstract. " + txt, "r", 19, 680)
    y = 26
    for i, ln in enumerate(lines):
        if i == 0:
            p.text(6, y, "Abstract.", "bi", 19, "ink")
            p.text(6 + width("Abstract. ", "bi", 19), y, ln[len("Abstract. "):], "r", 19, "ink")
        else:
            p.text(6, y, ln, "r", 19, "ink")
        y += 30
    notes = [(116, f"Theorem 1 and Prop. 2. The identities are checked on every judge to "
                   f"{m('sbIdErr')}."),
             (266, f"Restatement padding, which preserves content, confirms a genuine length "
                   f"effect in {m('sbNrestatePos')} of {m('sbNrestate')} judges."),
             (416, f"{m('huN')} MT-Bench pairs with expert votes; three training seeds; "
                   "an unseen judging prompt.")]
    for (yy, s), k in zip(notes, "123"):
        p.text(712, yy - 5, k, "r", 9.3, "acc")
        p.para(722, yy, s, 270, "i", 15, 21, "mut")
    p.h = max(y, 450) + 10
    p.save("abstract")


def theory():
    p = Panel(620, "Five results.")
    head(p, "§3 AND §5  ·  FIVE RESULTS", "Stated for any judge, any verdict scale")
    rows = [
        ("Theorem 1", "Swap decomposition", "ρ(x,y) = θ(x,y) + ½ κ(x,y)",
         "Any judge's expected slot-A score splits uniquely into an antisymmetric content "
         "preference θ and a symmetric position effect κ; on the log-odds scale, into Δ and a "
         "latent primacy α."),
        ("Proposition 1", "Tie coding", "c(tie) = ½",
         "The only coding that measures position bias without error for every judge. Counting "
         "a tie for slot B shifts κ by the tie rate and can reverse the sign of the measured bias."),
        ("Proposition 2", "Limit of post-hoc correction", "E(f(W) − θ)^{2} ≥ ¼ E Var(κ | W)",
         "Any function f of a fixed judge's single-order output W misses the pair-specific "
         "part of the position effect. Removing it requires changing the judge."),
        ("Proposition 3", "Padding identity", "α_{11} − α_{00} = pad_{A} − pad_{B}",
         "Length-dependent position bias equals the gap between the judge's responses to "
         f"added length in the two slots; exact to {m('sbIdErr')} on every judge."),
        ("Proposition 4", "Nearest position-free judge", "q = ½(p_{xy} + p̄_{yx}),  min D = 2 JS",
         "Among judges that commute with the swap, the order average is the unique KL "
         "projection of the judge. Look Both Ways learns it, so it changes only what order affects."),
    ]
    y = 78
    for lab, name, eq, txt in rows:
        p.text(6, y, lab, "bi", 16, "acc")
        p.text(6, y + 22, name, "i", 15, "mut")
        p.text(200, y, eq, "r", 19, "ink")
        yy = p.para(500, y, txt, 494, "r", 15.5, 21)
        y = max(yy, y + 50) + 22
        p.line(6, y - 26, 994, y - 26)
    p.h = y - 10
    p.save("theory")


def table():
    p = Panel(600, "Table: held-out accuracy, agreement, position effect and expert agreement.")
    head(p, "TABLES 2–3  ·  THREE JUDGES, THREE FAMILIES",
         "1,000 held-out pairs; 899 MT-Bench pairs with expert votes")
    cols = [(6, "Judge", "start"), (150, "Method", "start"), (390, "Cost", "end"),
            (570, "Accuracy  [95% CI]", "end"), (690, "Agreement", "end"),
            (800, "|κ|", "end"), (994, "Experts", "end")]
    for x, h, a in cols:
        p.text(x, 72, h, "i", 14.5, "mut", a)
    p.line(6, 84, 994, 84)
    y = 110
    meth = [("base_single", "Single order", "1×"), ("base_isotonic", "+ isotonic calibration", "1×"),
            ("lbw_single", "Look Both Ways", "1×"), ("base_two_order", "Two orders (reference)", "2×")]
    for key, lab, k, _ in JUDGES:
        h, u = V3["heldout"][key], V3["human"][key]
        for j, (mk, ml, cost) in enumerate(meth):
            v = h[mk]
            lbw = mk == "lbw_single"
            col = "acc" if lbw else "ink"
            kab = h["kappa_abs_base"] if mk == "base_single" else (h["kappa_abs_lbw"] if lbw else None)
            hum = u.get(mk, {}).get("acc")
            vals = [lab if j == 0 else "", ml, cost,
                    f"{100 * v['acc']:.1f}  [{100 * v['acc_ci'][0]:.1f}, {100 * v['acc_ci'][1]:.1f}]",
                    "—" if mk == "base_two_order" else f"{100 * v['agree']:.1f}",
                    f"{kab:.3f}" if kab is not None else "—",
                    f"{100 * hum:.1f}" if hum is not None else "—"]
            for (x, _, a), s in zip(cols, vals):
                p.text(x, y, s, "b" if (lbw and x == 150) else "r", 16,
                       "ink" if x == 6 else col, a)
            y += 27
        y += 8
        p.line(6, y - 22, 994, y - 22)
    p.line(6, y - 22, 994, y - 22, "ink", 1.2)
    y = p.para(6, y + 4, "Agreement is with the base judge's own two-order verdict; Experts is "
               "agreement with the strict majority of MT-Bench expert votes. One LBW call matches "
               "the expert agreement of two-order judging for every judge; on Mistral-7B, whose "
               "verdict reverses with order on most pairs, it adds "
               f"{m('hdDaccOneMi').lstrip('+')} accuracy points and {m('huDaccOneMi').lstrip('+')} "
               "expert-agreement points over a single call.", 988, "i", 15, 21, "mut")
    p.h = y + 6
    p.save("table")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for k in ("r", "i"):
        font_manager.fontManager.addfont(str(FONT_PATHS[k]))
    fam = TTFont(FONT_PATHS["r"])["name"].getDebugName(1)
    plt.rcParams.update({"font.family": fam, "font.size": 13, "svg.fonttype": "path"})
    return plt


def _embed(fig, plt, name, title, label, right, caption):
    buf = io.StringIO()
    fig.savefig(buf, format="svg", transparent=True)
    plt.close(fig)
    body = buf.getvalue()
    body = body[body.index("<svg"):]
    inner = re.sub(r"^<svg[^>]*>", "", body).rsplit("</svg>", 1)[0]
    inner = re.sub(r"<metadata>.*?</metadata>", "", inner, flags=re.S)
    vb = re.search(r'viewBox="([^"]+)"', body).group(1).split()
    sc = 988 / float(vb[2])
    fh = float(vb[3]) * sc
    p = Panel(int(fh + 120), title)
    head(p, label, right)
    p.raw(f'<g transform="translate(6,46) scale({sc:.4f})">{inner}</g>')
    y = p.para(6, fh + 70, caption, 988, "i", 15, 21, "mut")
    p.h = int(y + 4)
    p.save(name)


def _style(ax, c):
    ax.tick_params(colors=c["mut"], length=0)
    ax.xaxis.grid(True, color=c["rule"], lw=0.7)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def figure():
    plt = _mpl()
    c = THEME
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    fig.patch.set_alpha(0)
    ys = list(range(len(JUDGES)))[::-1]
    for (key, lab, k, full), y in zip(JUDGES, ys):
        h, u = V3["heldout"][key], V3["human"][key]
        pairs = [(axes[0], h["kappa_abs_base"], h["kappa_abs_lbw"], None),
                 (axes[1], 100 * u["base_single"]["acc"], 100 * u["lbw_single"]["acc"],
                  100 * u["base_two_order"]["acc"]),
                 (axes[2], RS[full]["restate"]["kappa_TOT"][0], RS["LBW-" + full]["restate"]["kappa_TOT"][0], None)]
        for ax, b, l, ref in pairs:
            ax.plot([b, l], [y, y], color=c["rule"], lw=3, solid_capstyle="round", zorder=1)
            ax.plot(b, y, "s", ms=8, color=c["warm"], zorder=3)
            ax.plot(l, y, "o", ms=8.5, color=c["blue"], zorder=4)
            if ref is not None:
                ax.plot(ref, y, "D", ms=7.5, mfc="none", mec=c["ink"], mew=1.4, zorder=2)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([j[1] for j in JUDGES], color=c["ink"])
    titles = ["per-pair position effect |κ|", "agreement with experts (%)",
              "length-dependent position bias (TOT)"]
    for ax, t in zip(axes, titles):
        _style(ax, c)
        ax.patch.set_alpha(0)
        ax.set_xlabel(t, color=c["mut"])
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_ylim(-0.6, len(JUDGES) - 0.4)
    axes[2].axvline(0, color=c["mut"], lw=0.9)
    hdl = [plt.Line2D([], [], color=c["warm"], marker="s", lw=0, ms=8, label="base judge, one call"),
           plt.Line2D([], [], color=c["blue"], marker="o", lw=0, ms=8.5, label="Look Both Ways, one call"),
           plt.Line2D([], [], color=c["ink"], marker="D", mfc="none", lw=0, ms=7.5,
                      label="base judge, both orders (2×)")]
    lg = fig.legend(handles=hdl, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.04))
    for t in lg.get_texts():
        t.set_color(c["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _embed(fig, plt, "figure", "Figure 1. Look Both Ways at a glance.", "FIGURE 1",
           "Look Both Ways at a glance",
           "Figure 1. For each judge, the base judge's single call (squares) against the LBW student "
           "(circles). Left: mean per-pair position effect on 1,000 held-out pairs. Centre: agreement "
           "with MT-Bench expert majorities; diamonds mark two-order judging at twice the cost. Right: "
           "the total-length component of position bias under restatement padding, never seen in "
           "training.")


def swapbench():
    plt = _mpl()
    c = THEME
    rows = [("Mistral-7B", "Mi"), ("Phi-3.5-mini", "Ph"), ("Qwen2.5-0.5B", "Qh"), ("Qwen2.5-7B", "Qw"),
            ("Qwen2.5-1.5B", "Qo"), ("Gemma-2-9B", "Gm"), ("Llama-3.1-8B", "Ll")]
    fig, ax = plt.subplots(figsize=(11, 3.9))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ys = list(range(len(rows)))[::-1]
    for (lab, k), y in zip(rows, ys):
        b = float(m(f"sbKabs{k}").replace("−", "-"))
        ax.barh(y, b, height=0.56, color=c["fill"], edgecolor=c["rule"])
        ax.text(b + 0.012, y, f"{b:.2f}", va="center", color=c["mut"], fontsize=12)
        if f"lbKabs{k}" in M:
            l = float(m(f"lbKabs{k}").replace("−", "-"))
            ax.annotate("", xy=(l, y), xytext=(b - 0.01, y),
                        arrowprops=dict(arrowstyle="-|>", color=c["blue"], lw=1.8))
            ax.plot(l, y, "o", ms=9, color=c["blue"], zorder=4)
            ax.text(l, y - 0.42, f"LBW −{m(f'lbKabsRed{k}')}%", ha="left", va="center",
                    color=c["blue"], fontsize=11.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], color=c["ink"])
    ax.set_xlim(0, 1.0)
    _style(ax, c)
    ax.set_xlabel("mean per-pair position effect |κ| on SwapBench (filler padding)", color=c["mut"])
    fig.tight_layout()
    _embed(fig, plt, "swapbench", "Figure 4. SwapBench position profiles of seven open judges.",
           "FIGURE 4", "SwapBench: seven open judges, five families",
           "Figure 4. Mean per-pair position effect of seven open judges on SwapBench, whose 143 "
           "stimuli are judged in a 2×2 length composition and both orders with exact verdict "
           "probabilities. Arrows mark the LBW students, evaluated on responses and filler never seen "
           "in training.")


def links():
    rows = [("code", "Code", "code/  ·  runpod/", "reproduces every number and figure"),
            ("web", "Website", "johansv.netlify.app", ""),
            ("mail", "Email", "johan.varughesee@gmail.com", "")]
    for key, lab, val, note in rows:
        p = Panel(38, f"{lab}: {val}")
        p.text(6, 26, lab, "i", 18.5, "acc")
        p.text(170, 26, val, "r", 19, "ink", extra='text-decoration="underline"')
        if note:
            p.text(994, 26, note, "i", 15, "mut", "end")
        p.save(f"link-{key}")


if __name__ == "__main__":
    plate(); highlights(); abstract(); theory(); table(); figure(); swapbench(); links()
    print(sorted(x.name for x in OUT.glob("*.svg")))
