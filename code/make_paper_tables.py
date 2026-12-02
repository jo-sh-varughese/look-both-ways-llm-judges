"""Tables and in-text macros for the SwapBench + Look Both Ways manuscripts.
Output: papers/shared/tables/{lbwnum.tex, tab_*.tex}, created on first run."""
import glob, json, os
import numpy as np
import pandas as pd
from composition_analysis import per_stimulus

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "papers", "shared", "tables")
os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(os.path.join(RES, f)))
M = []
AH = ["GPT-4-Turbo", "Llama-3-70B", "Claude-3-Opus", "Claude-3.5-Sonnet", "Gemini-1.5-Pro", "GPT-4.1", "Gemini-2.5"]


def mac(name, val):
    val = str(val)
    if "$" not in val and any(ch.isdigit() for ch in val) and "," not in val.replace(", ", ";"):
        val = f"\\ensuremath{{{val}}}"
    M.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def short(j):
    j = j.replace("unsloth/", "").replace("Qwen/", "").replace("microsoft/", "").replace("mistralai/", "")
    for a, b in (("-Instruct", ""), ("Meta-Llama", "Llama"), ("-it", ""), ("-instruct", ""), ("-v0.3", "")):
        j = j.replace(a, b)
    return j.replace("LBW-", "LBW: ")


def ci(t, d=3):
    return f"${t[0]:+.{d}f}$\\,{{\\scriptsize$[{t[1]:+.{d}f},{t[2]:+.{d}f}]$}}"


def star(t):
    return "$^{*}$" if (t[1] > 0 or t[2] < 0) else ""


def swapbench():
    c, r = J("composition.json"), J("restate.json")
    absk = {}
    for f in glob.glob(os.path.join(HERE, "..", "data", "composition", "*.jsonl")):
        df = pd.read_json(f, lines=True)
        ps = per_stimulus(df)
        absk[df.judge.iloc[0].replace("S3D-", "LBW-")] = float(np.abs(ps[["kappa00", "kappa01", "kappa10", "kappa11"]]).mean().mean())
    base = sorted([j for j in c if not j.startswith("LBW-")], key=lambda j: -c[j]["kappa_TOT"][0])
    rows = []
    for j in base + [j for j in c if j.startswith("LBW-")]:
        v = c[j]
        rt = r.get(j, {}).get("restate", {}).get("kappa_TOT")
        rows.append(" & ".join([short(j), f"${v['kappa_cells']['00']:+.2f}$", f"{absk[j]:.2f}",
                                f"${v['kappa_TOT'][0]:+.3f}${star(v['kappa_TOT'])}",
                                (f"${rt[0]:+.3f}${star(rt)}" if rt else "--"),
                                f"${v['kappa_GAP'][0]:+.3f}${star(v['kappa_GAP'])}",
                                f"${v['padA'][0]:+.2f}$", f"${v['padB'][0]:+.2f}$",
                                f"${v['verbosity_theta'][0]:+.3f}${star(v['verbosity_theta'])}"]) + r" \\")
        if j == base[-1]:
            rows.append("\\midrule")
    open(os.path.join(OUT, "tab_swapbench.tex"), "w").write("\n".join(rows))
    nb = len(base)
    sig_pos = [j for j in base if c[j]["kappa_TOT"][1] > 0]
    mac("sbNjudges", str(nb)); mac("sbNtotPos", str(len(sig_pos)))
    asym_ok = sum(1 for j in sig_pos if c[j]["padA"][0] > c[j]["padB"][0])
    mac("sbNasym", str(asym_ok))
    rb = [j for j in r if not j.startswith("LBW-")]
    mac("sbNrestate", str(len(rb)))
    mac("sbNrestatePos", str(sum(1 for j in rb if r[j]["restate"]["kappa_TOT"][1] > 0)))
    kz = [abs(c[j]["kappa_cells"]["00"]) for j in base]
    mac("sbKmin", f"{min(absk[j] for j in base):.2f}"); mac("sbKmax", f"{max(absk[j] for j in base):.2f}")
    mx = max(v["padid_maxerr"] for v in c.values())
    e = int(np.floor(np.log10(mx)))
    mac("sbIdErr", f"{mx / 10 ** e:.1f}\\times10^{{{e}}}")
    for j, k in (("unsloth/Meta-Llama-3.1-8B-Instruct", "Ll"), ("Qwen/Qwen2.5-7B-Instruct", "Qw"),
                 ("unsloth/gemma-2-9b-it", "Gm"), ("Qwen/Qwen2.5-0.5B-Instruct", "Qh"),
                 ("Qwen/Qwen2.5-1.5B-Instruct", "Qo"), ("mistralai/Mistral-7B-Instruct-v0.3", "Mi"),
                 ("microsoft/Phi-3.5-mini-instruct", "Ph")):
        if j not in c:
            continue
        v = c[j]
        mac(f"sbTot{k}", f"{v['kappa_TOT'][0]:+.3f}"); mac(f"sbTotCI{k}", f"[{v['kappa_TOT'][1]:+.3f}, {v['kappa_TOT'][2]:+.3f}]")
        mac(f"sbPadA{k}", f"{v['padA'][0]:+.2f}"); mac(f"sbPadB{k}", f"{v['padB'][0]:+.2f}")
        mac(f"sbKzero{k}", f"{v['kappa_cells']['00']:+.2f}"); mac(f"sbKabs{k}", f"{absk[j]:.2f}")
        mac(f"sbVerb{k}", f"{v['verbosity_theta'][0]:+.3f}")
        if j in r:
            t = r[j]["restate"]["kappa_TOT"]; tf = r[j]["restate_faithful"]["kappa_TOT"]
            mac(f"sbRtot{k}", f"{t[0]:+.3f}"); mac(f"sbRtotCI{k}", f"[{t[1]:+.3f}, {t[2]:+.3f}]")
            mac(f"sbRtotF{k}", f"{tf[0]:+.3f}"); mac(f"sbRtotFCI{k}", f"[{tf[1]:+.3f}, {tf[2]:+.3f}]")
            mac(f"sbRpadA{k}", f"{r[j]['restate']['padA'][0]:+.2f}"); mac(f"sbRpadB{k}", f"{r[j]['restate']['padB'][0]:+.2f}")
            mac(f"sbRverb{k}", f"{r[j]['restate']['verbosity_theta'][0]:+.3f}")
    for j, k in (("LBW-unsloth/Meta-Llama-3.1-8B-Instruct", "Ll"), ("LBW-Qwen/Qwen2.5-7B-Instruct", "Qw"),
                 ("LBW-mistralai/Mistral-7B-Instruct-v0.3", "Mi")):
        if j not in c:
            continue
        v = c[j]
        mac(f"lbTot{k}", f"{v['kappa_TOT'][0]:+.3f}"); mac(f"lbKabs{k}", f"{absk[j]:.2f}")
        mac(f"lbVerb{k}", f"{v['verbosity_theta'][0]:+.3f}")
        b = j.replace("LBW-", "")
        mac(f"lbKabsRed{k}", f"{100 * (1 - absk[j] / absk[b]):.0f}")
        if j in r:
            t = r[j]["restate"]["kappa_TOT"]
            mac(f"lbRtot{k}", f"{t[0]:+.3f}"); mac(f"lbRtotCI{k}", f"[{t[1]:+.3f}, {t[2]:+.3f}]")
            mac(f"lbRpadA{k}", f"{r[j]['restate']['padA'][0]:+.2f}"); mac(f"lbRpadB{k}", f"{r[j]['restate']['padB'][0]:+.2f}")
            mac(f"lbRverb{k}", f"{r[j]['restate']['verbosity_theta'][0]:+.3f}")
    rs = [json.loads(l) for l in open(os.path.join(HERE, "..", "data", "composition_stimuli_restate.jsonl"), encoding="utf8")]
    w = [len(x["pad_x"].split()) for x in rs] + [len(x["pad_y"].split()) for x in rs]
    mac("rsWords", f"{np.mean(w):.0f}")
    f = json.load(open(os.path.join(HERE, "..", "data", "restate_faithfulness.json")))
    mac("rsFaithN", str(sum(v >= 0.5 for v in f.values())))


def lbw():
    runs = [("s3d_llama", "Llama-3.1-8B", "Ll"), ("s3d_qwen7b", "Qwen2.5-7B", "Qw")]
    rows = []
    for tag, lab, k in runs:
        p = os.path.join(RES, f"s3d_compare_{tag}.json")
        if not os.path.exists(p):
            continue
        d = J(f"s3d_compare_{tag}.json"); m = d["methods"]
        ent = [("base_single", "Single order", "1$\\times$", d["kappa_abs_base"]),
               ("base_offset", "+ constant offset", "1$\\times$", None),
               ("base_isotonic", "+ isotonic calibration", "1$\\times$", None)]
        for m_, name, cost, kab in ent:
            v = m[m_]
            rows.append(f"{lab if m_ == 'base_single' else ''} & {name} & {cost} & {100 * v['acc']:.1f}\\,{{\\scriptsize[{100 * v['acc_ci'][0]:.1f}, {100 * v['acc_ci'][1]:.1f}]}} & {100 * v['agree_two_order']:.1f} & {v['rmse_two_order']:.3f} & {('%.3f' % kab) if kab is not None else '--'} \\\\")
        extra = []
        if tag == "s3d_llama":
            for t2, name in (("s3d_llama_label", "Supervised swap augmentation$^{\\dagger}$"),
                             ("s3d_llama_steer", "LBW target, steering vector")):
                p2 = os.path.join(RES, f"s3d_compare_{t2}.json")
                if os.path.exists(p2):
                    extra.append((J(f"s3d_compare_{t2}.json"), name))
        # bold the best single-order value per column (two-order reference excluded)
        cands = [m["base_single"]["acc"], m["base_offset"]["acc"], m["base_isotonic"]["acc"], m["s3d_single"]["acc"]] + \
                [d2["methods"]["s3d_single"]["acc"] for d2, _ in extra]
        best_acc = max(cands)
        B = lambda x, cond: f"\\textbf{{{x}}}" if cond else x
        for d2, name in extra:
            v = d2["methods"]["s3d_single"]
            rows.append(f" & {name} & 1$\\times$ & {B(f'{100 * v[chr(97)+chr(99)+chr(99)]:.1f}', v['acc'] == best_acc)}\\,{{\\scriptsize[{100 * v['acc_ci'][0]:.1f}, {100 * v['acc_ci'][1]:.1f}]}} & {100 * v['agree_two_order']:.1f} & {v['rmse_two_order']:.3f} & {d2['kappa_abs_s3d']:.3f} \\\\")
        v = m["s3d_single"]
        rows.append(f" & \\textbf{{LBW (LoRA)}} & 1$\\times$ & {B(f'{100 * v[chr(97)+chr(99)+chr(99)]:.1f}', v['acc'] == best_acc)}\\,{{\\scriptsize[{100 * v['acc_ci'][0]:.1f}, {100 * v['acc_ci'][1]:.1f}]}} & \\textbf{{{100 * v['agree_two_order']:.1f}}} & \\textbf{{{v['rmse_two_order']:.3f}}} & \\textbf{{{d['kappa_abs_s3d']:.3f}}} \\\\")
        v = m["base_two_order"]
        rows.append(f" & Two orders (reference) & 2$\\times$ & {100 * v['acc']:.1f}\\,{{\\scriptsize[{100 * v['acc_ci'][0]:.1f}, {100 * v['acc_ci'][1]:.1f}]}} & 100.0 & 0 & -- \\\\")
        rows.append("\\midrule")
        # macros
        mac(f"lwKb{k}", f"{d['kappa_abs_base']:.3f}"); mac(f"lwKs{k}", f"{d['kappa_abs_s3d']:.3f}")
        mac(f"lwKred{k}", f"{100 * (1 - d['kappa_abs_s3d'] / d['kappa_abs_base']):.0f}")
        mac(f"lwMb{k}", f"{d['kappa_mean_base']:+.3f}"); mac(f"lwMs{k}", f"{d['kappa_mean_s3d']:+.3f}")
        for m_, n in (("base_single", "One"), ("base_isotonic", "Iso"), ("s3d_single", "Lbw"), ("base_two_order", "Two")):
            mac(f"lwAcc{n}{k}", f"{100 * m[m_]['acc']:.1f}"); mac(f"lwAgr{n}{k}", f"{100 * m[m_]['agree_two_order']:.1f}")
            mac(f"lwRm{n}{k}", f"{m[m_]['rmse_two_order']:.3f}")
        for ref, n in (("base_single", "One"), ("base_isotonic", "Iso"), ("base_two_order", "Two")):
            dd = d[f"diff_s3d_vs_{ref}"]
            mac(f"lwDacc{n}{k}", f"{100 * dd['acc'][0]:+.1f}"); mac(f"lwDaccCI{n}{k}", f"[{100 * dd['acc'][1]:+.1f}, {100 * dd['acc'][2]:+.1f}]")
            mac(f"lwDagr{n}{k}", f"{100 * dd['agree'][0]:+.1f}"); mac(f"lwDagrCI{n}{k}", f"[{100 * dd['agree'][1]:+.1f}, {100 * dd['agree'][2]:+.1f}]")
        mac(f"lwRmRed{k}", f"{100 * (1 - m['s3d_single']['rmse_two_order'] / m['base_isotonic']['rmse_two_order']):.0f}")
        for d2, name in extra:
            kk = "St" if "steering" in name else "Su"
            v = d2["methods"]["s3d_single"]
            mac(f"lw{kk}Acc", f"{100 * v['acc']:.1f}"); mac(f"lw{kk}Agr", f"{100 * v['agree_two_order']:.1f}")
            mac(f"lw{kk}Rm", f"{v['rmse_two_order']:.3f}"); mac(f"lw{kk}K", f"{d2['kappa_abs_s3d']:.3f}")
            mac(f"lw{kk}Kred", f"{100 * (1 - d2['kappa_abs_s3d'] / d2['kappa_abs_base']):.0f}")
            mac(f"lw{kk}M", f"{d2['kappa_mean_s3d']:+.3f}")
            dd = d2["diff_s3d_vs_base_single"]
            mac(f"lw{kk}Dagr", f"{100 * dd['agree'][0]:+.1f}"); mac(f"lw{kk}DagrCI", f"[{100 * dd['agree'][1]:+.1f}, {100 * dd['agree'][2]:+.1f}]")
    open(os.path.join(OUT, "tab_lbw.tex"), "w").write("\n".join(rows[:-1]))


def frontier():
    a = J("ah_analysis.json")["judges"]
    rows = []
    for j in AH:
        v = a[j]
        rows.append(f"{j} & {v['n_pairs']:,} & {v['tie_rate']:.3f} & ${v['kappa_5'][0]:+.3f}$ & ${v['kappa_slot'][0]:+.3f}$ & "
                    f"${v['kappa5_by_tot_q'][0][0]:+.3f}$ & ${v['kappa5_by_tot_q'][4][0]:+.3f}$ & {ci(v['dpl']['tot'], 2)} \\\\")
    open(os.path.join(OUT, "tab_frontier.tex"), "w").write("\n".join(rows))
    small = [f"{j} & {a[j]['n_pairs']:,} & ${a[j]['kappa_5'][0]:+.3f}$ & ${a[j]['kappa_slot'][0]:+.3f}$ & {ci(a[j]['dpl']['tot'], 2)} \\\\"
             for j in AH]
    open(os.path.join(OUT, "tab_frontier_small.tex"), "w").write("\n".join(small))
    mac("ahN", f"{sum(a[j]['n_pairs'] for j in AH):,}")
    flips = sum(1 for j in AH if a[j]["kappa_5"][0] > 0 and a[j]["kappa_slot"][0] < 0)
    mac("ahFlips", str(flips))
    sig = [j for j in AH if a[j]["dpl"]["tot"][1] > 0]
    mac("ahDplSig", str(len(sig)))
    for j, k in (("GPT-4-Turbo", "Gt"), ("Llama-3-70B", "Ll"), ("GPT-4.1", "Gf"), ("Gemini-2.5", "Gm")):
        v = a[j]
        mac(f"ahDpl{k}", f"{v['dpl']['tot'][0]:+.2f}"); mac(f"ahDplCI{k}", f"[{v['dpl']['tot'][1]:+.2f}, {v['dpl']['tot'][2]:+.2f}]")
        mac(f"ahQone{k}", f"{v['kappa5_by_tot_q'][0][0]:+.3f}"); mac(f"ahQfive{k}", f"{v['kappa5_by_tot_q'][4][0]:+.3f}")
    s = J("ah_cpc.json")
    mac("ahRvConst", f"{np.mean([s[j]['obs2']['const']['err_vs_verbosity_r'] for j in AH]):+.2f}")
    mt = J("mtbench.json"); h = mt["human"]
    mac("mtGain", f"{h['mae_gain_two_vs_single'][0]:.3f}")
    mac("mtGainCI", f"[{h['mae_gain_two_vs_single'][1]:.3f}, {h['mae_gain_two_vs_single'][2]:.3f}]")
    mac("mtVotes", str(h["n_votes"])); mac("mtPairs", str(h["n_pairs"]))


def mechanism_and_limits():
    m = next(iter(J("mechanism.json").values()))["upper"]
    mac("atDilA", f"{-100 * m['rdilA'][0]:.1f}"); mac("atDilB", f"{-100 * m['rdilB'][0]:.1f}")
    mac("atDiff", f"{100 * m['rdilA_minus_rdilB'][0]:.1f}")
    mac("atDiffCI", f"[{100 * m['rdilA_minus_rdilB'][1]:.1f}, {100 * m['rdilA_minus_rdilB'][2]:.1f}]")
    mac("atShareNone", f"{100 * m['shareA_none'][0]:.1f}"); mac("atShareBoth", f"{100 * m['shareA_both'][0]:.1f}")
    mac("atCorr", f"{m['corr_attn_asym_vs_verdict_asym']:.2f}"); mac("atCorrCI", f"[{m['corr_ci'][0]:.2f}, {m['corr_ci'][1]:.2f}]")
    s = J("spsr.json")
    sd = [v["alpha_sd"] for v in s.values()]
    mac("alSdMin", f"{min(sd):.1f}"); mac("alSdMax", f"{max(sd):.1f}")
    cpc = J("ah_cpc.json")
    r2 = [cpc[j]["obs2"]["kappa_r2"] for j in AH]
    mac("rsqMax", f"{max(r2):.2f}")
    ad, dt = J("ah_adaptivity.json"), J("ah_dss_theory.json")
    mac("rhoVmin", f"{min(ad[j]['rho_verdict'] for j in AH):.2f}")
    mac("bstarVmin", f"{100 * min(ad[j]['bstar_verdict'] for j in AH):.0f}")
    mac("bDssMin", f"{100 * min(dt[j]['b_min'] for j in AH):.0f}"); mac("bDssMax", f"{100 * max(dt[j]['b_min'] for j in AH):.0f}")
    t = J("ah_targeted.json")
    mac("rjAgrZero", f"{100 * np.mean([t[j]['0.0']['uniform']['agree'] for j in AH]):.1f}")
    mac("rjAgrWeakTen", f"{100 * np.mean([t[j]['0.1']['weakest']['agree'] for j in AH]):.1f}")
    mac("rjAgrUniTen", f"{100 * np.mean([t[j]['0.1']['uniform']['agree'] for j in AH]):.1f}")


def ood():
    """Out-of-distribution comparison of the four Llama-3.1-8B variants."""
    stim = pd.read_json(os.path.join(HERE, "..", "data", "composition_stimuli.jsonl"), lines=True).set_index("sid")
    from composition_analysis import infer
    D = os.path.join(HERE, "..", "data")
    L = "unsloth__Meta-Llama-3.1-8B-Instruct.jsonl"
    variants = [("Base judge", "", os.path.join(D, "composition", L)),
                ("LBW (LoRA)", "Lo", os.path.join(D, "composition", "S3D-" + L)),
                ("LBW target, steering vector", "St", os.path.join(D, "gpu_partial", "STEER-" + L)),
                ("Supervised swap augmentation$^{\\dagger}$", "Su", os.path.join(D, "gpu_partial", "SUP-" + L))]
    rows = []
    for name, k, f in variants:
        fr = os.path.join(D, "composition_restate", os.path.basename(f))
        vals = {}
        for tag, path in (("f", f), ("r", fr)):
            df = pd.read_json(path, lines=True)
            ps = per_stimulus(df)
            q = stim.loc[ps.index, "question_id"].values
            vals[tag] = {"abs": float(np.abs(ps[["kappa00", "kappa01", "kappa10", "kappa11"]]).mean().mean()),
                         "tot": infer(ps["kappa_TOT"].values, q), "verb": infer(ps["verbosity_theta"].values, q)}
        f_, r_ = vals["f"], vals["r"]
        rows.append(f"{name} & {f_['abs']:.3f} & ${f_['tot'][0]:+.3f}${star(f_['tot'])} & ${r_['tot'][0]:+.3f}${star(r_['tot'])} & "
                    f"${f_['verb'][0]:+.3f}${star(f_['verb'])} & ${r_['verb'][0]:+.3f}${star(r_['verb'])} \\\\")
        if k:
            mac(f"od{k}Abs", f"{f_['abs']:.3f}"); mac(f"od{k}Tot", f"{f_['tot'][0]:+.3f}")
            mac(f"od{k}Rtot", f"{r_['tot'][0]:+.3f}"); mac(f"od{k}RtotCI", f"[{r_['tot'][1]:+.3f}, {r_['tot'][2]:+.3f}]")
            mac(f"od{k}Rverb", f"{r_['verb'][0]:+.3f}"); mac(f"od{k}Fverb", f"{f_['verb'][0]:+.3f}")
        else:
            mac("odBaAbs", f"{f_['abs']:.3f}"); mac("odBaRtot", f"{r_['tot'][0]:+.3f}"); mac("odBaRverb", f"{r_['verb'][0]:+.3f}")
            mac("odBaTot", f"{f_['tot'][0]:+.3f}"); mac("odBaFverb", f"{f_['verb'][0]:+.3f}")
    open(os.path.join(OUT, "tab_ood.tex"), "w").write("\n".join(rows))
    for k in ("Lo", "St", "Su"):
        pass


def pfmt(p):
    """Bootstrap two-sided p-value for text (resolution 1/2000)."""
    return "p<0.001" if p < 0.001 else f"p={p:.3f}" if p < 0.01 else f"p={p:.2f}"


def v3():
    """V3: 1000-pair held-out comparison, expert-vote validation, seeds, prompt template 2."""
    p = os.path.join(RES, "v3.json")
    if not os.path.exists(p):
        return
    r = J("v3.json")
    names = {"llama": ("Llama-3.1-8B", "Ll"), "qwen": ("Qwen2.5-7B", "Qw"), "mistral": ("Mistral-7B", "Mi")}
    rows = []
    for m in ("llama", "qwen", "mistral"):
        if m not in r["heldout"]:
            continue
        lab, k = names[m]; h = r["heldout"][m]
        sd = r["seeds"].get(m, [])
        sdtxt = ""
        if len(sd) >= 2:
            a = np.array([[x["kappa_abs"], 100 * x["acc"], 100 * x["agree"]] for x in sd])
            sdtxt = f" ({len(sd)} seeds: $|\\kappa|$ {a[:, 0].mean():.3f}$\\pm${a[:, 0].std(ddof=1):.3f})"
            mac(f"sdN{k}", str(len(sd)))
            mac(f"sdK{k}", f"{a[:, 0].mean():.3f}"); mac(f"sdKsd{k}", f"{a[:, 0].std(ddof=1):.3f}")
            mac(f"sdAcc{k}", f"{a[:, 1].mean():.1f}"); mac(f"sdAccSd{k}", f"{a[:, 1].std(ddof=1):.1f}")
            mac(f"sdAgr{k}", f"{a[:, 2].mean():.1f}"); mac(f"sdAgrSd{k}", f"{a[:, 2].std(ddof=1):.1f}")
            mac(f"sdDacc{k}", f"{a[:, 1].mean() - 100 * h['base_single']['acc']:+.1f}")
        for meth, name, cost in (("base_single", "Single order", "1$\\times$"), ("base_isotonic", "+ isotonic calibration", "1$\\times$"),
                                 ("lbw_single", "\\textbf{LBW}", "1$\\times$"), ("base_two_order", "Two orders (reference)", "2$\\times$")):
            v = h[meth]
            kab = h["kappa_abs_base"] if meth == "base_single" else (h["kappa_abs_lbw"] if meth == "lbw_single" else None)
            rows.append(f"{lab if meth == 'base_single' else ''} & {name} & {cost} & {100 * v['acc']:.1f}\\,{{\\scriptsize[{100 * v['acc_ci'][0]:.1f}, {100 * v['acc_ci'][1]:.1f}]}} & "
                        f"{100 * v['agree']:.1f} & {'0' if meth == 'base_two_order' else '%.3f' % v['rmse']} & {('%.3f' % kab) if kab is not None else '--'} \\\\")
        rows.append("\\midrule")
        mac(f"hdN{k}", str(h["n"]))
        mac(f"hdRmRed{k}", f"{100 * (1 - h['lbw_single']['rmse'] / h['base_isotonic']['rmse']):.0f}")
        head = h["base_two_order"]["acc"] - h["base_single"]["acc"]
        mac(f"hdHead{k}", f"{100 * head:.1f}")
        mac(f"hdGap{k}", f"{100 * (h['lbw_single']['acc'] - h['base_single']['acc']) / head:.0f}")
        mac(f"hdKb{k}", f"{h['kappa_abs_base']:.3f}"); mac(f"hdKl{k}", f"{h['kappa_abs_lbw']:.3f}")
        mac(f"hdKred{k}", f"{100 * (1 - h['kappa_abs_lbw'] / h['kappa_abs_base']):.0f}")
        mac(f"hdMb{k}", f"{h['kappa_mean_base']:+.3f}"); mac(f"hdMl{k}", f"{h['kappa_mean_lbw']:+.3f}")
        for meth, n in (("base_single", "One"), ("base_isotonic", "Iso"), ("lbw_single", "Lbw"), ("base_two_order", "Two")):
            mac(f"hdAcc{n}{k}", f"{100 * h[meth]['acc']:.1f}"); mac(f"hdAgr{n}{k}", f"{100 * h[meth]['agree']:.1f}")
            mac(f"hdRm{n}{k}", f"{h[meth]['rmse']:.3f}")
        for ref, n in (("base_single", "One"), ("base_isotonic", "Iso"), ("base_two_order", "Two")):
            d = h[f"diff_vs_{ref}"]
            mac(f"hdDacc{n}{k}", f"{100 * d['acc'][0]:+.1f}"); mac(f"hdDaccCI{n}{k}", f"[{100 * d['acc'][1]:+.1f}, {100 * d['acc'][2]:+.1f}]")
            mac(f"hdDaccP{n}{k}", pfmt(d['acc'][3]))
            mac(f"hdDagr{n}{k}", f"{100 * d['agree'][0]:+.1f}"); mac(f"hdDagrCI{n}{k}", f"[{100 * d['agree'][1]:+.1f}, {100 * d['agree'][2]:+.1f}]")
    open(os.path.join(OUT, "tab_heldout1000.tex"), "w").write("\n".join(rows[:-1]))
    rows = []
    for m in ("llama", "qwen", "mistral"):
        if m not in r["human"]:
            continue
        lab, k = names[m]; h = r["human"][m]
        rows.append(f"{lab} & {100 * h['base_single']['acc']:.1f} & {100 * h['base_two_order']['acc']:.1f} & {100 * h['lbw_single']['acc']:.1f} & "
                    f"${100 * h['diff_vs_base_single']['acc'][0]:+.1f}$\\,{{\\scriptsize$[{100 * h['diff_vs_base_single']['acc'][1]:+.1f}, {100 * h['diff_vs_base_single']['acc'][2]:+.1f}]$}} & "
                    f"${100 * h['diff_vs_base_two_order']['acc'][0]:+.1f}$\\,{{\\scriptsize$[{100 * h['diff_vs_base_two_order']['acc'][1]:+.1f}, {100 * h['diff_vs_base_two_order']['acc'][2]:+.1f}]$}} & "
                    f"{h['base_single']['mae']:.3f} & {h['lbw_single']['mae']:.3f} \\\\")
        if not rows[:-1]:                           # same pairs for every judge
            mac("huN", str(h["n_pairs"])); mac("huDec", str(h["n_decisive"]))
        mac(f"huAccOne{k}", f"{100 * h['base_single']['acc']:.1f}"); mac(f"huAccTwo{k}", f"{100 * h['base_two_order']['acc']:.1f}")
        mac(f"huAccLbw{k}", f"{100 * h['lbw_single']['acc']:.1f}")
        mac(f"huMaeOne{k}", f"{h['base_single']['mae']:.3f}"); mac(f"huMaeLbw{k}", f"{h['lbw_single']['mae']:.3f}")
        for ref, n in (("base_single", "One"), ("base_two_order", "Two")):
            d = h[f"diff_vs_{ref}"]["acc"]
            mac(f"huDacc{n}{k}", f"{100 * d[0]:+.1f}"); mac(f"huDaccCI{n}{k}", f"[{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]")
            mac(f"huDaccP{n}{k}", pfmt(d[3]))
    open(os.path.join(OUT, "tab_human.tex"), "w").write("\n".join(rows))
    t2 = r.get("template2", {})
    b = next((v for j, v in t2.items() if j.startswith("T2-") and not j.startswith("T2-LBW-")), None)
    l = next((v for j, v in t2.items() if j.startswith("T2-LBW-")), None)
    if b and l:
        mac("tKb", f"{b['kappa_abs']:.3f}"); mac("tKl", f"{l['kappa_abs']:.3f}")
        mac("tKred", f"{100 * (1 - l['kappa_abs'] / b['kappa_abs']):.0f}")
        mac("tTb", f"{b['TOT'][0]:+.3f}"); mac("tTl", f"{l['TOT'][0]:+.3f}")
        mac("tTlCI", f"[{l['TOT'][1]:+.3f}, {l['TOT'][2]:+.3f}]")
        mac("tVb", f"{b['verb'][0]:+.3f}"); mac("tVl", f"{l['verb'][0]:+.3f}")


if __name__ == "__main__":
    swapbench(); lbw(); frontier(); mechanism_and_limits(); ood(); v3()
    open(os.path.join(OUT, "lbwnum.tex"), "w").write("\n".join(M) + "\n")
    print(len(M), "macros")
