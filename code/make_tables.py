"""Generate every LaTeX table and in-text macro of the paper from results/*.json.
Output: v2/paper/tables/*.tex and v2/paper/tables/numbers.tex (\newcommand macros)."""
import json, os

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "paper", "tables")
os.makedirs(OUT, exist_ok=True)
ORDER = ["GPT-4-Turbo", "Llama-3-70B", "Claude-3-Opus", "Claude-3.5-Sonnet",
         "Gemini-1.5-Pro", "GPT-4.1", "Gemini-2.5"]
J = lambda f: json.load(open(os.path.join(RES, f)))
macros = []


def mac(name, val):
    val = str(val)
    # signed numbers and intervals must be typeset in math mode (true minus sign)
    if "$" not in val and any(ch.isdigit() for ch in val) and "," not in val.replace(", ", ";"):
        val = f"\\ensuremath{{{val}}}"
    macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def f3(x):
    return f"{x:+.3f}".replace("+", "$+$").replace("-", "$-$") if False else (f"${x:+.3f}$")


def ci(t, d=3, scale=1.0):
    m, lo, hi = (v * scale for v in t[:3])
    return f"${m:+.{d}f}$ {{\\scriptsize$[{lo:+.{d}f}, {hi:+.{d}f}]$}}"


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def t_frontier():
    a, mt = J("ah_analysis.json")["judges"], J("mtbench.json")
    rows = []
    for j in ORDER:
        v = a[j]
        ver = "v0.1" if "v0.1" in v["version"] else "v2.0"
        rows.append(f"{j} & {ver} & {v['n_pairs']:,} & {v['n_prompts']} & {v['n_models']} & {v['tie_rate']:.3f} & "
                    f"{ci(v['kappa_5'])} & {ci(v['kappa_3'])} & {ci(v['kappa_slot'])} \\\\")
    rows.append("\\midrule")
    rows.append(f"GPT-4 (MT-Bench) & turn 1 & {mt['n_pairs']:,} & {mt['n_questions']} & {mt['n_models']} & {mt['tie_rate']:.3f} & --- & "
                f"{ci(mt['kappa'])} & {ci(mt['kappa_slot'])} \\\\")
    open(os.path.join(OUT, "tab_frontier.tex"), "w").write("\n".join(rows))
    mx = max(a[j]["tie_identity_maxerr"] for j in ORDER)
    mac("tieIdentityMaxErr", f"{mx:.1e}".replace("e-", "\\times10^{-") + "}" if mx > 0 else "0")
    mac("nPairsTotal", f"{sum(a[j]['n_pairs'] for j in ORDER):,}")
    mac("nPromptsVone", str(a["GPT-4-Turbo"]["n_prompts"]))
    mac("nPromptsVtwo", str(a["GPT-4.1"]["n_prompts"]))
    for j in ORDER:
        k = j.replace("-", "").replace(".", "").replace("3", "Three").replace("4", "Four").replace("1", "One").replace("5", "Five").replace("7", "Seven").replace("0", "Zero").replace("2", "Two")
        for cod in ("5", "3", "slot"):
            mac(f"kap{cod.replace('5','F').replace('3','T').replace('slot','S')}{k}", f"{a[j]['kappa_'+cod][0]:+.3f}")
        q = a[j]["kappa5_by_tot_q"]
        mac(f"kapQone{k}", f"{q[0][0]:+.3f}"); mac(f"kapQfive{k}", f"{q[4][0]:+.3f}")
        for var in ("tot", "agap"):
            t = a[j]["dpl"][var]
            mac(f"dpl{var}{k}", f"{t[0]:+.2f}"); mac(f"dpl{var}CI{k}", f"[{t[1]:+.2f}, {t[2]:+.2f}]")
            t = a[j]["fe_kappa5"][var]
            mac(f"fe{var}{k}", f"{t[0]:+.3f}"); mac(f"fe{var}CI{k}", f"[{t[1]:+.3f}, {t[2]:+.3f}]")
    pdl = J("ah_analysis.json")["pooled_dpl"]
    mac("dplPooledTot", f"{pdl['tot'][0]:+.2f}"); mac("dplPooledTotCI", f"[{pdl['tot'][1]:+.2f}, {pdl['tot'][2]:+.2f}]")
    mac("dplPooledAgap", f"{pdl['agap'][0]:+.2f}"); mac("dplPooledAgapCI", f"[{pdl['agap'][1]:+.2f}, {pdl['agap'][2]:+.2f}]")
    # MT-Bench
    mac("mtKappa", f"{mt['kappa'][0]:+.3f}"); mac("mtKappaSlot", f"{mt['kappa_slot'][0]:+.3f}")
    mac("mtKappaQone", f"{mt['kappa_by_tot_q'][0][0]:+.3f}"); mac("mtKappaQfive", f"{mt['kappa_by_tot_q'][4][0]:+.3f}")
    mac("mtKappaQfiveCI", f"[{mt['kappa_by_tot_q'][4][1]:+.3f}, {mt['kappa_by_tot_q'][4][2]:+.3f}]")
    mac("mtDplTot", f"{mt['dpl']['tot'][0]:+.2f}"); mac("mtDplTotCI", f"[{mt['dpl']['tot'][1]:+.2f}, {mt['dpl']['tot'][2]:+.2f}]")
    mac("mtDplAgap", f"{mt['dpl']['agap'][0]:+.2f}"); mac("mtDplAgapCI", f"[{mt['dpl']['agap'][1]:+.2f}, {mt['dpl']['agap'][2]:+.2f}]")
    h = mt["human"]
    mac("hN", str(h["n_pairs"])); mac("hVotes", str(h["n_votes"]))
    mac("hMaeOne", f"{h['single_m1_first']['mae']:.3f}"); mac("hMaeTwo", f"{h['single_m1_second']['mae']:.3f}")
    mac("hMaeBoth", f"{h['two_order']['mae']:.3f}")
    g = h["mae_gain_two_vs_single"]
    mac("hGain", f"{g[0]:.3f}"); mac("hGainCI", f"[{g[1]:.3f}, {g[2]:.3f}]")
    gt = h["gain_by_tot_tercile"]
    mac("hGainShort", f"{gt[0]:.3f}"); mac("hGainLong", f"{(gt[1]+gt[2])/2:.3f}")
    mac("hBrierOne", f"{h['single_m1_first']['brier']:.3f}"); mac("hBrierBoth", f"{h['two_order']['brier']:.3f}")


def t_dpl_appendix():
    a = J("ah_analysis.json")["judges"]
    rows = []
    for j in ORDER:
        v = a[j]
        rows.append(f"{j} & {v['dpl']['n_pairs']:,} & {ci(v['dpl']['tot'],2)} & {ci(v['dpl']['agap'],2)} & "
                    f"{ci(v['dpl_words']['tot'],2)} & {ci(v['dpl_nomundlak']['tot'],2)} & {ci(v['fe_kappa5']['tot'],3)} \\\\")
    open(os.path.join(OUT, "tab_dpl.tex"), "w").write("\n".join(rows))


def t_correction():
    r = J("ah_cpc.json")
    rows = []
    for j in ORDER:
        v = r[j]["obs2"]
        cells = []
        for k in ("none", "const", "cpc", "random", "random_cpc"):
            cells.append(f"{v[k]['mae']:.2f}")
        for k in ("const", "cpc"):
            cells.append(f"${v[k]['err_vs_verbosity_r']:+.2f}$")
        cells.append(f"{v['random']['item_rmse']:.4f}")
        cells.append(f"{v['random_cpc']['item_rmse']:.4f}")
        cells.append(f"{v['impute']['mae']:.2f}")
        cells.append(f"{v['impute']['item_rmse']:.4f}")
        rows.append(j + " & " + " & ".join(cells) + " \\\\")
    open(os.path.join(OUT, "tab_correction.tex"), "w").write("\n".join(rows))
    import numpy as np
    c = np.mean([r[j]["obs2"]["const"]["err_vs_verbosity_r"] for j in ORDER])
    p = np.mean([r[j]["obs2"]["cpc"]["err_vs_verbosity_r"] for j in ORDER])
    mac("rVconstMean", f"{c:+.2f}"); mac("rVcpcMean", f"{p:+.2f}")
    mc = np.mean([r[j]["obs2"]["const"]["mae"] for j in ORDER]); mp = np.mean([r[j]["obs2"]["cpc"]["mae"] for j in ORDER])
    mac("maeConstMean", f"{mc:.2f}"); mac("maeCpcMean", f"{mp:.2f}"); mac("maeRedPct", f"{100*(1-mp/mc):.0f}")
    for j, k in (("GPT-4-Turbo", "Gt"), ("Llama-3-70B", "Ll"), ("GPT-4.1", "Gf")):
        v = r[j]["obs2"]
        mac(f"rVconst{k}", f"{v['const']['err_vs_verbosity_r']:+.2f}"); mac(f"rVcpc{k}", f"{v['cpc']['err_vs_verbosity_r']:+.2f}")
        mac(f"maeConst{k}", f"{v['const']['mae']:.2f}"); mac(f"maeCpc{k}", f"{v['cpc']['mae']:.2f}")
        mac(f"rmseRand{k}", f"{v['random']['item_rmse']:.4f}"); mac(f"rmseRcpc{k}", f"{v['random_cpc']['item_rmse']:.4f}")
        mac(f"kappaRsq{k}", f"{v['kappa_r2']:.3f}")
    f = J("ah_filter.json")
    for j, k in (("GPT-4.1", "Gf"), ("GPT-4-Turbo", "Gt")):
        q = f[j]["retention_by_tot_q"]
        mac(f"retQone{k}", f"{q[0]:.2f}"); mac(f"retQfive{k}", f"{q[4]:.2f}")


def t_sim():
    s = J("sim_theory.json")
    names = {"curvature_only": "curvature only ($\\alpha_1{=}0$, closeness varies)",
             "latent_interaction": "latent interaction ($\\alpha_1{=}0.25$)",
             "latent_interaction_probit": "\\quad + probit link (DPL misspecified)",
             "latent_interaction_5grade": "\\quad + 5-grade verdicts",
             "both": "latent interaction + curvature"}
    rows = []
    for k, lab in names.items():
        v = s["S1"][k]
        rows.append(f"{lab} & {v['true_a1']:.2f} & ${v['naive_kappa_slope'][0]:+.3f}$ ({v['naive_kappa_slope'][1]:.3f}) & "
                    f"${v['dpl_a1'][0]:+.3f}$ ({v['dpl_a1'][1]:.3f}) \\\\")
    open(os.path.join(OUT, "tab_sim1.tex"), "w").write("\n".join(rows))
    rows = []
    lab = {"k=0": "$k\\equiv0$", "k=const": "$k\\equiv\\bar\\kappa$", "k=E[kappa|z]": "$k=\\E[\\kappa\\mid Z]$",
           "k=misspecified": "$k$ misspecified"}
    for k, l in lab.items():
        a, b = s["S2"][f"fixed|{k}"], s["S2"][f"random|{k}"]
        rows.append(f"{l} & ${a['bias']:+.2f}$ & ${a['contrast_bias']:+.2f}$ & ${b['bias']:+.2f}$ & ${b['contrast_bias']:+.2f}$ & "
                    f"{b['contrast_sd']:.2f} & {b['item_rmse']:.4f} \\\\")
    open(os.path.join(OUT, "tab_sim2.tex"), "w").write("\n".join(rows))
    s3 = s["S3"]
    mac("sThreeSdOne", f"{s3['1']['sd']:.3f}"); mac("sThreeSdThree", f"{s3['3']['sd']:.3f}"); mac("sThreeSdExact", f"{s3['exact']['sd']:.4f}")


def t_controlled():
    p = os.path.join(RES, "composition.json")
    if not os.path.exists(p):
        return
    r = J("composition.json")
    rows = []
    for j, v in r.items():
        name = j.split("/")[-1]
        rows.append(f"{name} & {v['n_stimuli']} & ${v['kappa_cells']['00']:+.3f}$ & {ci(v['kappa_TOT'])} & {ci(v['kappa_GAP'])} & "
                    f"{ci(v['alpha_TOT'],2)} & {ci(v['alpha_GAP'],2)} \\\\")
    open(os.path.join(OUT, "tab_controlled.tex"), "w").write("\n".join(rows))
    rows = []
    for j, v in r.items():
        name = j.split("/")[-1]
        rows.append(f"{name} & {ci(v['padA'],2)} & {ci(v['padB'],2)} & {ci(v['padA_minus_padB'],2)} & {ci(v['verbosity_theta'],3)} & "
                    f"{ci(v['kappa_SSIT1'])} & {v['sd_exact_SSIT1']:.4f} & {v['sd_sampled_m1']:.4f} & {v['sd_sampled_m3']:.4f} \\\\")
    open(os.path.join(OUT, "tab_controlled2.tex"), "w").write("\n".join(rows))
    mac("nLocalJudges", str(len(r)))
    import numpy as np
    ratio = np.mean([v["sd_sampled_m1"] / v["sd_exact_SSIT1"] for v in r.values()])
    mac("rbRatio", f"{ratio:.1f}")
    mac("rbEquivM", f"{np.mean([(v['sd_sampled_m1'] / v['sd_exact_SSIT1'])**2 for v in r.values()]):.0f}")
    ntot_pos = sum(1 for v in r.values() if v["kappa_TOT"][1] > 0)
    ngap_sig = sum(1 for v in r.values() if v["kappa_GAP"][1] > 0 or v["kappa_GAP"][2] < 0)
    mac("nTotPos", str(ntot_pos)); mac("nGapSig", str(ngap_sig))
    v = next(iter(r.values()))       # the (first) exact-probability judge
    c3 = lambda t, d=3: f"{t[0]:+.{d}f}"
    cI = lambda t, d=3: f"$[{t[1]:+.{d}f}, {t[2]:+.{d}f}]$"
    mac("ctlN", str(v["n_stimuli"])); mac("ctlQ", str(v["n_questions"]))
    mac("ctlKzero", f"{v['kappa_cells']['00']:+.3f}"); mac("ctlKboth", f"{v['kappa_cells']['11']:+.3f}")
    mac("ctlKone", f"{(v['kappa_cells']['10'] + v['kappa_cells']['01']) / 2:+.3f}")
    for k, n in (("kappa_TOT", "Tot"), ("kappa_GAP", "Gap"), ("kappa_SSIT1", "One"), ("alpha_TOT", "ATot"),
                 ("alpha_GAP", "AGap"), ("padA", "PadA"), ("padB", "PadB"), ("verbosity_theta", "Verb"),
                 ("latent_verbosity", "LVerb")):
        d = 2 if n in ("ATot", "AGap", "PadA", "PadB", "LVerb") else 3
        mac("ctl" + n, c3(v[k], d)); mac("ctl" + n + "CI", cI(v[k], d)); mac("ctl" + n + "P", pv(v[k][3]))
    mac("ctlIdErr", f"{v['padid_maxerr']:.0e}".replace("e-", "\\times10^{-") + "}")
    mac("ctlSE", f"{v['sd_exact_SSIT1']:.4f}"); mac("ctlSDone", f"{v['sd_sampled_m1']:.4f}"); mac("ctlSDthree", f"{v['sd_sampled_m3']:.4f}")
    mac("ctlMass", f"{v['verdict_mass']:.2f}"); mac("ctlTie", f"{v['tie_mass']:.3f}")


def t_rejudge():
    p1, p2, p3 = (os.path.join(RES, f) for f in ("ah_targeted.json", "ah_sod.json", "ah_adaptivity.json"))
    if not all(os.path.exists(p) for p in (p1, p2, p3)):
        return
    import numpy as np
    t, s, a = J("ah_targeted.json"), J("ah_sod.json"), J("ah_adaptivity.json")
    rows = []
    for j in ORDER:
        r = [j, f"{100 * t[j]['0.0']['uniform']['agree']:.1f}"]
        for b in ("0.1", "0.2"):
            r += [f"{100 * t[j][b]['uniform']['agree']:.1f}", f"{100 * t[j][b]['weakest']['agree']:.1f}",
                  f"{100 * t[j][b]['flip']['agree']:.1f}"]
        r += [f"{s[j]['0.2']['subsample']['mae']:.2f}", f"{s[j]['0.2']['sod']['mae']:.2f}",
              f"{a[j]['rho_verdict']:.2f}", f"{100 * a[j]['bstar_verdict']:.0f}\\%",
              f"{a[j]['rho_oracle']:.2f}", f"{100 * a[j]['bstar_oracle']:.0f}\\%"]
        rows.append(" & ".join(r) + r" \\")
    open(os.path.join(OUT, "tab_rejudge.tex"), "w").write("\n".join(rows))
    m = lambda b, k: np.mean([t[j][b][k]["agree"] for j in ORDER]) * 100
    mac("agrZero", f"{m('0.0', 'uniform'):.1f}")
    mac("agrUniTen", f"{m('0.1', 'uniform'):.1f}"); mac("agrWeakTen", f"{m('0.1', 'weakest'):.1f}")
    mac("agrUniTwenty", f"{m('0.2', 'uniform'):.1f}"); mac("agrWeakTwenty", f"{m('0.2', 'weakest'):.1f}")
    mac("agrUniFifty", f"{m('0.5', 'uniform'):.1f}")
    mac("agrWeakTenMin", f"{min(t[j]['0.1']['weakest']['agree'] for j in ORDER) * 100:.1f}")
    mac("agrWeakTwentyMin", f"{min(t[j]['0.2']['weakest']['agree'] for j in ORDER) * 100:.1f}")
    mac("errRedTen", f"{100 * (1 - (100 - m('0.1', 'weakest')) / (100 - m('0.0', 'uniform'))):.0f}")
    mac("maeSubTwenty", f"{np.mean([s[j]['0.2']['subsample']['mae'] for j in ORDER]):.2f}")
    mac("maeSodTwenty", f"{np.mean([s[j]['0.2']['sod']['mae'] for j in ORDER]):.2f}")
    mac("maeWeakTwenty", f"{np.mean([t[j]['0.2']['weakest']['mae'] for j in ORDER]):.2f}")
    mac("rhoVmin", f"{min(a[j]['rho_verdict'] for j in ORDER):.2f}"); mac("rhoVmax", f"{max(a[j]['rho_verdict'] for j in ORDER):.2f}")
    mac("bstarVmin", f"{100 * min(a[j]['bstar_verdict'] for j in ORDER):.0f}"); mac("bstarVmax", f"{100 * max(a[j]['bstar_verdict'] for j in ORDER):.0f}")
    mac("rhoOmin", f"{min(a[j]['rho_oracle'] for j in ORDER):.2f}"); mac("rhoOmax", f"{max(a[j]['rho_oracle'] for j in ORDER):.2f}")
    mac("bstarOmin", f"{100 * min(a[j]['bstar_oracle'] for j in ORDER):.0f}"); mac("bstarOmax", f"{100 * max(a[j]['bstar_oracle'] for j in ORDER):.0f}")


def t_limits():
    """Stratified two-phase (DSS), swap reconstruction (SPSR), cross-judge alpha."""
    import numpy as np
    pd_, pt, ps = (os.path.join(RES, f) for f in ("ah_dss.json", "ah_dss_theory.json", "spsr.json"))
    if not all(os.path.exists(p) for p in (pd_, pt, ps)):
        return
    d, t, s = J("ah_dss.json"), J("ah_dss_theory.json"), J("spsr.json")
    rows = []
    for j in ORDER:
        rows.append(f"{j} & {t[j]['psi']:.2f} & {t[j]['rho_S']:.3f} & {100 * t[j]['b_min']:.0f}\\% & "
                    + " & ".join(f"{d[j][b]['uniform']['mae']:.2f} / {d[j][b]['dss_grade']['mae']:.2f}"
                                 for b in ("0.1", "0.2", "0.3")) + r" \\")
    open(os.path.join(OUT, "tab_dss.tex"), "w").write("\n".join(rows))
    mac("psiMin", f"{min(t[j]['psi'] for j in ORDER):.2f}"); mac("psiMax", f"{max(t[j]['psi'] for j in ORDER):.2f}")
    mac("bDssMin", f"{100 * min(t[j]['b_min'] for j in ORDER):.0f}"); mac("bDssMax", f"{100 * max(t[j]['b_min'] for j in ORDER):.0f}")
    mac("maeDssTwenty", f"{np.mean([d[j]['0.2']['dss_grade']['mae'] for j in ORDER]):.2f}")
    mac("maeUniTwentyD", f"{np.mean([d[j]['0.2']['uniform']['mae'] for j in ORDER]):.2f}")
    sd = [v["alpha_sd"] for v in s.values()]
    mac("alphaSdMin", f"{min(sd):.1f}"); mac("alphaSdMax", f"{max(sd):.1f}")
    rr = [v["rmse"]["spsr_z"] / v["rmse"]["single"] for v in s.values()]
    mac("spsrRatioMin", f"{min(rr):.2f}"); mac("spsrRatioMax", f"{max(rr):.2f}")
    mac("nSpsrJudges", str(len(s)))


def t_s3d():
    """S3D results (held-out UltraFeedback comparison) and mechanism macros."""
    import glob
    names = {"s3d_llama": "Llama-3.1-8B", "s3d_qwen7b": "Qwen2.5-7B"}
    rows = []
    for tag, label in names.items():
        p = os.path.join(RES, f"s3d_compare_{tag}.json")
        if not os.path.exists(p):
            continue
        d = J(f"s3d_compare_{tag}.json")
        M = d["methods"]
        key = "Ll" if "llama" in tag else "Qw"
        for m, lab in (("base_single", "base, one order"), ("base_offset", "base + constant offset"),
                       ("base_isotonic", "base + isotonic calibration"), ("s3d_single", "\\textbf{S3D, one order}"),
                       ("base_two_order", "base, two orders ($2\\times$)")):
            v = M[m]
            rows.append(f"{label if m == 'base_single' else ''} & {lab} & {100 * v['acc']:.1f} {{\\scriptsize$[{100 * v['acc_ci'][0]:.1f}, {100 * v['acc_ci'][1]:.1f}]$}} & "
                        f"{100 * v['agree_two_order']:.1f} & {v['rmse_two_order']:.3f} \\\\")
        rows.append("\\midrule")
        mac(f"sKabsBase{key}", f"{d['kappa_abs_base']:.3f}"); mac(f"sKabsS{key}", f"{d['kappa_abs_s3d']:.3f}")
        mac(f"sKred{key}", f"{100 * (1 - d['kappa_abs_s3d'] / d['kappa_abs_base']):.0f}")
        mac(f"sKmeanBase{key}", f"{d['kappa_mean_base']:+.3f}"); mac(f"sKmeanS{key}", f"{d['kappa_mean_s3d']:+.3f}")
        for m, n in (("base_single", "Single"), ("base_isotonic", "Iso"), ("s3d_single", "Sthree"), ("base_two_order", "Two")):
            mac(f"sAcc{n}{key}", f"{100 * M[m]['acc']:.1f}"); mac(f"sAgr{n}{key}", f"{100 * M[m]['agree_two_order']:.1f}")
            mac(f"sRmse{n}{key}", f"{M[m]['rmse_two_order']:.3f}")
        for ref, n in (("base_single", "Single"), ("base_isotonic", "Iso"), ("base_two_order", "Two")):
            dd = d[f"diff_s3d_vs_{ref}"]
            mac(f"sDacc{n}{key}", f"{100 * dd['acc'][0]:+.1f}"); mac(f"sDaccCI{n}{key}", f"[{100 * dd['acc'][1]:+.1f}, {100 * dd['acc'][2]:+.1f}]")
            mac(f"sDagr{n}{key}", f"{100 * dd['agree'][0]:+.1f}"); mac(f"sDagrCI{n}{key}", f"[{100 * dd['agree'][1]:+.1f}, {100 * dd['agree'][2]:+.1f}]")
        mac(f"sRmseRed{key}", f"{100 * (1 - M['s3d_single']['rmse_two_order'] / M['base_isotonic']['rmse_two_order']):.0f}")
    if rows:
        open(os.path.join(OUT, "tab_s3d.tex"), "w").write("\n".join(rows[:-1]))
    mp = os.path.join(RES, "mechanism.json")
    if os.path.exists(mp):
        m = J("mechanism.json")
        v = next(iter(m.values()))["upper"]
        mac("mDilA", f"{-100 * v['rdilA'][0]:.1f}"); mac("mDilB", f"{-100 * v['rdilB'][0]:.1f}")
        mac("mDilDiff", f"{100 * v['rdilA_minus_rdilB'][0]:.1f}")
        mac("mDilDiffCI", f"[{100 * v['rdilA_minus_rdilB'][1]:.1f}, {100 * v['rdilA_minus_rdilB'][2]:.1f}]")
        mac("mShareNone", f"{100 * v['shareA_none'][0]:.1f}"); mac("mShareBoth", f"{100 * v['shareA_both'][0]:.1f}")
        mac("mCorr", f"{v['corr_attn_asym_vs_verdict_asym']:.2f}"); mac("mCorrCI", f"[{v['corr_ci'][0]:.2f}, {v['corr_ci'][1]:.2f}]")


def t_appendix_extra():
    r, f = J("ah_cpc.json"), J("ah_filter.json")
    L = []
    L.append(r"""\begin{table}[h]
\centering
\caption{Single-order corrections with the evaluated model shown \emph{second}
(mirror of \cref{tab:correction}). Columns as in \cref{tab:correction}.}
\label{tab:correction_mirror}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccccccc}
\toprule
& \multicolumn{5}{c}{MAE (points)} & \multicolumn{2}{c}{$r_V$} & \multicolumn{2}{c}{item RMSE}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Judge & none & const. & CPC & random & R-CPC & const. & CPC & random & R-CPC\\
\midrule""")
    for j in ORDER:
        v = r[j]["obs1"]
        L.append(j + " & " + " & ".join(f"{v[k]['mae']:.2f}" for k in ("none", "const", "cpc", "random", "random_cpc")) +
                 " & " + " & ".join(f"${v[k]['err_vs_verbosity_r']:+.2f}$" for k in ("const", "cpc")) +
                 " & " + " & ".join(f"{v[k]['item_rmse']:.4f}" for k in ("random", "random_cpc")) + r" \\")
    L.append(r"""\bottomrule
\end{tabular}}
\end{table}

\begin{table}[h]
\centering
\caption{Consistency filtering on Arena-Hard: fraction of pairs kept (same
strict winner in both orders) overall and by quintile of total length, mean
pair length (characters) before and after filtering, and the share of
decisive labels that favour the longer response before and after.}
\label{tab:filter}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccccccc}
\toprule
Judge & kept & Q1 & Q2 & Q3 & Q4 & Q5 & length (all) & length (kept) & longer wins (all) & longer wins (kept)\\
\midrule""")
    for j in ORDER:
        v = f[j]
        L.append(f"{j} & {v['retention']:.3f} & " + " & ".join(f"{x:.3f}" for x in v["retention_by_tot_q"]) +
                 f" & {v['mean_chars_all']:,.0f} & {v['mean_chars_kept']:,.0f} & {v['longer_wins_all_decisive']:.3f} & {v['longer_wins_kept']:.3f} \\\\")
    L.append(r"""\bottomrule
\end{tabular}}
\end{table}""")
    if os.path.exists(os.path.join(RES, "dpl_cuts.json")):
        dc = J("dpl_cuts.json")
        L.append(r"""
\begin{table}[h]
\centering
\caption{DPL specification check: within-prompt total-length slope of
latent primacy estimated separately at each cut of the five-grade scale
(standard errors in parentheses). Cut $j$ dichotomises the evaluated
model's grade at ``at least grade $j$'' (1: better than B$\gg$A; 4: A$\gg$B
for the model). Under \cref{ass:ologit} all cuts estimate the same slope.}
\label{tab:dplcuts}
\small
\begin{tabular}{lcccc}
\toprule
Judge & cut 1 & cut 2 & cut 3 & cut 4\\
\midrule""")
        for j in ORDER:
            L.append(j + " & " + " & ".join(f"${r['tot']:+.2f}$ ({r['se']:.2f})" for r in dc[j]) + r" \\")
        L.append(r"""\bottomrule
\end{tabular}
\end{table}""")
    p = os.path.join(RES, "composition.json")
    if os.path.exists(p):
        c = J("composition.json")
        L.append(r"""
\begin{table}[h]
\centering
\caption{Local judges: stimuli completed, mean prompt length (tokens),
probability mass on the three verdict letters before renormalisation, and
mean renormalised tie probability.}
\label{tab:localjudges}
\small
\begin{tabular}{lcccc}
\toprule
Judge & stimuli & tokens & verdict mass & tie probability\\
\midrule""")
        for j, v in c.items():
            L.append(f"\\texttt{{{j}}} & {v['n_stimuli']} & {v['mean_tokens']:.0f} & {v['verdict_mass']:.3f} & {v['tie_mass']:.3f} \\\\")
        L.append(r"""\bottomrule
\end{tabular}
\end{table}""")
    open(os.path.join(HERE, "..", "paper", "appendix_extra.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    t_frontier(); t_dpl_appendix(); t_correction(); t_sim(); t_controlled(); t_rejudge(); t_limits(); t_s3d(); t_appendix_extra()
    open(os.path.join(OUT, "numbers.tex"), "w").write("\n".join(macros) + "\n")
    print(len(macros), "macros")
