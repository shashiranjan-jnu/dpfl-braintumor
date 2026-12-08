"""Phase 7 figures for the rewritten paper (D91). CPU only, under a minute.

    python scripts/phase7_figures.py

Reads only frozen v2 tables in results/tables and writes figures/p7_*.{png,pdf} and figures/figure_data/p7_*.csv
(the numbers behind every plotted mark). The v1 figures (scripts/make_figures.py) are left untouched.

p7_privacy_utility  primary-set balanced accuracy of the tuned central runs (week18_tuned) against the stated
                    epsilon (a) and against the per-patient epsilon of the median patient (b, week17_stem_eps, Figshare
                    id stems as patients); v1 runs at lr 0.02 dashed for reference
p7_slice_cap        Step 7.4 arms on the k_max 32 data at per-patient epsilon 16 and 32 (week18_tuned)
p7_canary           one-run canary audit, 95% lower bound on epsilon from 100 pooled guesses (week19_canary)
p7_explanations     DP minus accuracy-matched control, Grad-CAM mask IoU and cross-seed consistency
                    (week20_xai_matched), 95% intervals, Holm-adjusted significance
With --primary (D95), from the week23_primary tables of scripts/primary_rescore.py:
p7_client_count     client count on the primary set (replaces fig4_h5_noise)
p7_xai_earlier      consistency against epsilon and accuracy on the primary images (replaces fig3_explanations)
p7_lira_roc         LiRA ROC with primary non-members and stem persons, needs --results (replaces fig2_lira_roc)
Intervals: t-based 95% over seeds 1 to 5 (D34) unless stated.
"""
from __future__ import annotations

import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "STIXGeneral"
matplotlib.rcParams["mathtext.fontset"] = "stix"
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, MUTED, GRID, FAINT = "#0b0b0b", "#52514e", "#e4e3dc", "#9a998f"


def style(ax):
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


class Out:
    def __init__(self, root: str):
        self.fig = os.path.join(root, "figures")
        self.data = os.path.join(self.fig, "figure_data")
        os.makedirs(self.data, exist_ok=True)

    def save(self, fig, name: str, rows: pd.DataFrame):
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(self.fig, f"{name}.{ext}"), dpi=300)
        plt.close(fig)
        rows.to_csv(os.path.join(self.data, f"{name}.csv"), index=False)
        print(f"figures/{name}.png ({len(rows)} rows of figure data)")


def eps_of(arm: str) -> float:
    m = re.search(r"eps (\d+(?:\.\d+)?)", arm)
    return float(m.group(1)) if m else np.nan


# ---------------------------------------------------------------- privacy-utility
def privacy_utility(tables: str, out: Out):
    t = pd.read_csv(os.path.join(tables, "week18_tuned.csv"))
    t = t[t.grid == "week16_central_lr_seeds"]
    stem = pd.read_csv(os.path.join(tables, "week17_stem_eps.csv"))
    med = {}
    for _, r in stem.iterrows():
        m = re.match(r"v1 (patient sampling|record level), eps (\d+)", r.arm)
        if m:
            med[(m.group(1), float(m.group(2)))] = r.median_eps
    sc = pd.read_csv(os.path.join(tables, "week17_screened_clean_recal.csv"))
    nodp = sc[sc.regime == "Central, no DP"].iloc[0]
    rows = []
    for _, r in t.iterrows():
        unit = "patient sampling" if r.arm.startswith("patient") else "record level"
        e = eps_of(r.arm)
        rows.append({"unit": unit, "arm": r.arm, "which": r.which, "lr": r.lr, "stated_epsilon": e,
                     "median_patient_epsilon": med.get((unit, e), np.nan), "bal_acc_primary": r.primary,
                     "lo": r.primary_lo, "hi": r.primary_hi, "n_seeds": r.n_seeds})
    d = pd.DataFrame(rows)
    rows.append({"unit": "no DP", "arm": "central, no DP", "which": "v1", "lr": 0.02, "stated_epsilon": np.inf,
                 "median_patient_epsilon": np.inf, "bal_acc_primary": nodp.clean_L4_and_stem,
                 "lo": nodp.clean_L4_and_stem_lo, "hi": nodp.clean_L4_and_stem_hi, "n_seeds": nodp.n_seeds})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True, constrained_layout=True)
    for ax, xcol, xlabel, panel in ((axs[0], "stated_epsilon", r"Stated $\varepsilon$ (per image or per patient)", "a"),
                                    (axs[1], "median_patient_epsilon",
                                     r"Per-patient $\varepsilon$, median patient", "b")):
        style(ax)
        for unit, col in (("record level", S1), ("patient sampling", S2)):
            for which, ls, alpha in (("v1 lr 0.02", "--", 0.45), ("selected", "-", 1.0)):
                g = d[(d.unit == unit) & (d.which == which) & np.isfinite(d.stated_epsilon)].sort_values(xcol)
                if which == "v1 lr 0.02":   # configurations whose pick was 0.02 have no separate v1 row
                    g = pd.concat([g, d[(d.unit == unit) & (d.which == "selected") & (d.lr == 0.02)
                                        & np.isfinite(d.stated_epsilon)]]).sort_values(xcol)
                if g.empty:
                    continue
                x, y = g[xcol].values, g.bal_acc_primary.values
                lab = (f"{'Record-level' if unit == 'record level' else 'Patient-level'} DP"
                       + (", tuned lr" if which == "selected" else ", lr 0.02 (v1)"))
                ax.plot(x, y, color=col, ls=ls, lw=1.8 if which == "selected" else 1.2, alpha=alpha, label=lab,
                        zorder=3)
                if which == "selected":
                    ax.errorbar(x, y, yerr=[y - g.lo.values, g.hi.values - y], color=col, ls="none", marker="o",
                                ms=5, mec="white", mew=1.2, elinewidth=1.1, capsize=0, zorder=4)
                else:
                    ax.plot(x, y, color=col, ls="none", marker="o", ms=3.5, alpha=alpha, zorder=3)
        ax.axhline(nodp.clean_L4_and_stem, color=INK, lw=1, ls=":")
        ax.axhline(0.25, color=FAINT, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel, fontsize=9, color=INK)
        ax.text(0.02, 0.97, f"({panel})", transform=ax.transAxes, fontsize=10, va="top", color=INK)
    axs[0].set_xticks([1, 3, 8, 16, 32, 64])
    axs[0].set_xticklabels(["1", "3", "8", "16", "32", "64"])
    axs[1].set_xticks([3, 10, 30, 100, 300])
    axs[1].set_xticklabels(["3", "10", "30", "100", "300"])
    for ax in axs:
        ax.minorticks_off()
    axs[1].text(330, nodp.clean_L4_and_stem - 0.035, "no DP", ha="right", fontsize=7.5, color=INK)
    axs[1].text(330, 0.262, "chance", ha="right", fontsize=7.5, color=MUTED)
    axs[0].set_ylabel("Balanced accuracy, primary test set", fontsize=9, color=INK)
    axs[0].set_ylim(0.2, 0.95)
    axs[0].legend(fontsize=7, frameon=False, loc="lower right")
    out.save(fig, "p7_privacy_utility", pd.DataFrame(rows))


# ---------------------------------------------------------------- slice cap
def slice_cap(tables: str, out: Out):
    t = pd.read_csv(os.path.join(tables, "week18_tuned.csv"))
    t = t[t.grid == "week17_slicecap_lr_all_seeds"].copy()
    t["per_patient_eps"] = np.where(t.arm.str.startswith("patient"), t.arm.map(eps_of),
                                    t.patient_epsilon_worst.round(0))

    def label(a):
        if a.startswith("patient"):
            return "Patient sampling"
        if a.startswith("record"):
            return r"Record level ($m \geq k_{\max}$)"
        return f"Slice cap $m$ = {re.search(r'm (\d+)', a).group(1)}"

    def order(a):
        if a.startswith("patient"):
            return 0
        if a.startswith("record"):
            return 99
        return int(re.search(r"m (\d+)", a).group(1))

    t["label"], t["order"] = t.arm.map(label), t.arm.map(order)
    labels = [lab for _, lab in sorted({(o, lab) for o, lab in zip(t.order, t.label)})]
    fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
    style(ax)
    rows = []
    for e, col, dy in ((32.0, S2, -0.12), (16.0, S1, 0.12)):
        g = t[np.isclose(t.per_patient_eps, e)]
        for _, r in g.iterrows():
            yv = labels.index(r.label) + dy
            ax.errorbar([r.primary], [yv], xerr=[[r.primary - r.primary_lo], [r.primary_hi - r.primary]], color=col,
                        marker="o", ms=5, mec="white", mew=1.2, elinewidth=1.1, capsize=0, ls="none",
                        label=rf"per-patient $\varepsilon$ = {e:g}" if r.order == 0 else None, zorder=4)
            rows.append({"method": r.label, "arm": r.arm, "per_patient_eps": e, "lr": r.lr,
                         "bal_acc_primary": r.primary, "lo": r.primary_lo, "hi": r.primary_hi, "n_seeds": r.n_seeds})
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Balanced accuracy, primary test set", fontsize=9, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    out.save(fig, "p7_slice_cap", pd.DataFrame(rows))


# ---------------------------------------------------------------- canary
def canary(tables: str, out: Out):
    c = pd.read_csv(os.path.join(tables, "week19_canary.csv"))
    from scripts.canary_audit import lower_bound
    r_max = int(c.r_k10.max())
    design_max = lower_bound(r_max, r_max)        # every guess correct: the largest bound the design can return
    accounted = {"Central, no DP": "none", "Central, record eps 8": r"$\varepsilon$ = 8 per image",
                 "Central, patient eps 16": r"$\varepsilon$ = 16 per patient",
                 "FedAvg natural3, weight noise 0.003": "unclipped, no guarantee"}
    names = {"Central, no DP": "Central, no DP", "Central, record eps 8": "Central, record-level DP",
             "Central, patient eps 16": "Central, patient-level DP",
             "FedAvg natural3, weight noise 0.003": "FedAvg, weight noise s = 0.003"}
    fig, ax = plt.subplots(figsize=(5.2, 2.9), constrained_layout=True)
    style(ax)
    cols = {"Central, no DP": INK, "FedAvg natural3, weight noise 0.003": S5}
    rows = []
    for i, (_, r) in enumerate(c.iterrows()):
        ax.barh(i, r.eps_lb_k10, color=cols.get(r.config, S1), height=0.55, zorder=3)
        ax.text(max(r.eps_lb_k10, 0) + 0.05, i, f"{r.correct_k10:.0f}/{r.r_k10:.0f} correct", va="center",
                fontsize=7.5, color=INK)
        rows.append({"config": r.config, "accounted": accounted.get(r.config, ""), "correct": r.correct_k10,
                     "guesses": r.r_k10, "eps_lower_bound_95": r.eps_lb_k10, "canary_auc_mean": r.auc_mean,
                     "n_runs": r.n_runs, "design_max": design_max})
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels([f"{names.get(n, n)}\n({accounted.get(n, '')})" for n in c.config], fontsize=8)
    ax.invert_yaxis()
    if design_max:
        ax.axvline(design_max, color=MUTED, lw=1, ls="--")
        ax.text(design_max - 0.05, 2, "largest bound\nthe design can show", ha="right", va="center", fontsize=7,
                color=MUTED)
    ax.set_xlabel(r"Empirical lower bound on $\varepsilon$ (95%)", fontsize=9, color=INK)
    ax.set_xlim(0, (design_max or c.eps_lb_k10.max()) * 1.15)
    out.save(fig, "p7_canary", pd.DataFrame(rows))


# ---------------------------------------------------------------- explanations
def explanations(tables: str, out: Out):
    x = pd.read_csv(os.path.join(tables, "week20_xai_matched.csv"))
    arms = list(dict.fromkeys(x.arm))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True, layout="constrained")
    for ax, metric, title in ((axs[0], "iou", "Mask IoU (top 15%)"), (axs[1], "consistency", "Cross-seed consistency")):
        style(ax)
        for ctrl, col, dy in (("early stopping", S1, -0.15), ("data fraction", S3, 0.15)):
            g = x[(x.metric == metric) & (x.control == ctrl)]
            for _, r in g.iterrows():
                yv = arms.index(r.arm) + dy
                filled = bool(r.within_tolerance)
                ax.errorbar([r["diff"]], [yv], xerr=[[r["diff"] - r.lo95], [r.hi95 - r["diff"]]], color=col,
                            marker="o", ms=5, mfc=col if filled else "white", mec=col, mew=1.2, elinewidth=1.1,
                            capsize=0, ls="none", zorder=4)
                if r.p_holm < 0.05:
                    ax.text(r.hi95, yv, " *", va="center", fontsize=9, color=INK)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("DP minus matched control", fontsize=9, color=INK)
    axs[0].set_yticks(range(len(arms)))
    axs[0].set_yticklabels([a.replace("eps", "ε =") for a in arms], fontsize=8)
    axs[0].invert_yaxis()
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=S1, marker="o", ls="none", ms=5, label="control: early stopping"),
               Line2D([], [], color=S3, marker="o", ls="none", ms=5, label="control: data fraction"),
               Line2D([], [], color=MUTED, marker="o", ls="none", ms=5, label="accuracy matched within tolerance"),
               Line2D([], [], color=MUTED, marker="o", mfc="white", ls="none", ms=5,
                      label="outside tolerance"),
               Line2D([], [], color=INK, marker="$*$", ls="none", ms=6, label="Holm p < 0.05")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=7, frameon=False)
    keep = ["arm", "control", "metric", "match", "val_gap", "within_tolerance", "dp_mean", "control_mean", "diff",
            "lo95", "hi95", "p", "p_holm"]
    out.save(fig, "p7_explanations", x[keep])


# ---------------------------------------------------------------- earlier analyses on the primary set (D95)
def tci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    from scipy import stats
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, v.mean() + h


def client_count(tables: str, out: Out):
    d = pd.read_csv(os.path.join(tables, "week23_primary_per_run.csv"))
    h = pd.read_csv(os.path.join(tables, "week05_h5_mechanism.csv"))
    noise = {(int(r.K), r.regime): r.agg_noise_std for r in h.itertuples()}
    f = d[(d["cfg.fl.mode"] == "federated") & (d["cfg.fl.algorithm"] == "fedavg")
          & d["cfg.data.scenario"].str.match(r"dir0\.5_k\d+$") & d.regime.isin(["eps 8", "eps 3"])
          & (d["cfg.train.seed"] >= 1)].copy()
    f["K"] = f["cfg.data.scenario"].str.extract(r"_k(\d+)").astype(int)
    rows = []
    fig, ax = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
    style(ax)
    for (reg, lr), col, ls in ((("eps 8", 0.01), S1, "-"), (("eps 8", 0.003), S1, "--"), (("eps 3", 0.003), S2, "-")):
        g = f[(f.regime == reg) & (f["cfg.optim.lr"] == lr)]
        pts = []
        for k, gg in g.groupby("K"):
            mu, lo, hi = tci(gg["primary.bal_acc"])
            pts.append((noise[(k, reg)], mu, lo, hi, k))
            rows.append({"regime": reg, "lr": lr, "K": k, "agg_noise_std": noise[(k, reg)],
                         "bal_acc_primary": mu, "lo": lo, "hi": hi, "n_seeds": len(gg)})
        pts.sort()
        xx, mu, lo, hi, ks = map(np.array, zip(*pts))
        ax.plot(xx, mu, color=col, lw=1.8, ls=ls, label=rf"$\varepsilon$ = {reg.split()[1]}, lr {lr:g}")
        ax.errorbar(xx, mu, yerr=[mu - lo, hi - mu], color=col, ls="none", marker="o", ms=5, mec="white", mew=1.2,
                    elinewidth=1.1)
        if lr == 0.01 or reg == "eps 3":
            for a, b, k in zip(xx, mu, ks):
                ax.annotate(f"K={k}", (a, b), textcoords="offset points", xytext=(6, 4), fontsize=7, color=INK)
    ax.set_xlabel(r"Aggregated noise s.d. $s_{\mathrm{agg}}=\sigma C\sqrt{K}/(qN)$", fontsize=9, color=INK)
    ax.set_ylabel("Balanced accuracy, primary test set", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=7.5)
    out.save(fig, "p7_client_count", pd.DataFrame(rows))


def lira_roc(results: str, out: Out):
    from sklearn.metrics import roc_curve
    from scripts import make_shadow_grid as msg
    from scripts.make_figures import yaml_presets
    from scripts.mia_tables import lira_fit, lira_scores, load_phi
    from scripts.run_grid import expand
    from src.data.data import person_units, shadow_members
    from src.run import deep_update, resolve, run_id
    root = os.path.dirname(results)
    sp = pd.read_csv(os.path.join(root, "data_manifest", "splits_v1.csv"))
    y = sp.label_id.values.astype(int)
    excl = set(open(os.path.join(results, "screen", "recal_img", "excluded_test_stem.txt")).read().splitlines())
    te_mask = (sp.split.values == "test") & ~sp.image_id.isin(excl).values
    tr, te = np.flatnonzero(sp.split.values == "train"), np.flatnonzero(te_mask)
    src, person = sp.source.values, person_units(sp)
    wn = yaml_presets(os.path.join(root, "configs", "grids", "week07_wn_seeds.yaml"))
    targets = [("No DP", INK, msg.LIRA_TARGETS[0]), (r"$\varepsilon$ = 8", S1, msg.LIRA_TARGETS[1]),
               (r"$\varepsilon$ = 3", S2, msg.LIRA_TARGETS[2]), (r"$\varepsilon$ = 1", S3, msg.LIRA_TARGETS[3]),
               ("Weight noise s = 0.003", S5, [p for p in wn if p["fl"]["weight_noise"] == 0.003][0])]
    grid = np.logspace(-3, 0, 200)
    rows, curves, n_pat = [], {}, None
    for name, col, t in targets:
        sh = expand(msg.shadow_grid("x", msg.shadow_presets([t], results), ""))
        phis, ins = [], []
        for c in sh:
            p = load_phi(results, run_id(resolve(c)), y)
            if p is not None:
                phis.append(p)
                ins.append(shadow_members(sp, c["data"]["shadow"]["seed"], c["data"]["shadow"]["frac"]))
        fit = lira_fit(np.stack(phis), np.stack(ins))
        img, pat = [], []
        for seed in (1, 2, 3, 4, 5):
            tp = load_phi(results, run_id(resolve(deep_update(t, {"train": {"seed": seed}}))), y)
            on, _, valid = lira_scores(tp, fit)
            a, b = tr[valid[tr]], te[valid[te]]
            fp, tpr, _ = roc_curve(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[on[a], on[b]])
            img.append(np.interp(grid, fp, tpr))
            per = lambda rows_: np.array([on[rows_[(src[rows_] == "figshare") & (person[rows_] == u)]].sum()
                                          for u in np.unique(person[rows_][src[rows_] == "figshare"])])
            pa, pb = per(a), per(b)
            n_pat = (len(pa), len(pb))
            fp, tpr, _ = roc_curve(np.r_[np.ones(len(pa)), np.zeros(len(pb))], np.r_[pa, pb])
            pat.append(np.interp(grid, fp, tpr))
        curves[name] = (col, np.mean(img, 0), np.mean(pat, 0))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), constrained_layout=True)
    for ax, k, panel, floor in ((axes[0], 1, "(a) Image level", 1 / len(te)), (axes[1], 2, "(b) Patient level",
                                                                                1 / n_pat[1])):
        style(ax)
        ax.plot(grid, grid, color=FAINT, lw=1, ls="--", label="random guess")
        for name, v in curves.items():
            ok = grid >= floor
            ax.plot(grid[ok], np.maximum(v[k][ok], 1e-3), color=v[0], lw=1.8, label=name)
            for g_, t_ in zip(grid, v[k]):
                rows.append({"level": "image" if k == 1 else "patient", "target": name, "fpr": g_, "tpr": t_,
                             "n_members": len(tr) if k == 1 else n_pat[0],
                             "n_nonmembers": len(te) if k == 1 else n_pat[1]})
        ax.axvspan(1e-3, floor, color=GRID, alpha=0.6, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-3, 1)
        ax.set_ylim(1e-3, 1)
        ax.set_xlabel("False-positive rate", fontsize=9, color=INK)
        ax.set_title(panel, loc="left", fontsize=9, color=INK)
    axes[0].set_ylabel("True-positive rate, mean of five targets", fontsize=9, color=INK)
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    out.save(fig, "p7_lira_roc", pd.DataFrame(rows))


def xai_earlier(tables: str, out: Out):
    x = pd.read_csv(os.path.join(tables, "week23_primary_xai_per_run.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True)
    rows = []
    ax = axes[0]
    style(ax)
    inf_x = 200.0
    ex = lambda reg: inf_x if reg.endswith("no DP") else (float(reg.split("eps ")[1]) if "eps " in reg else np.nan)
    for name, col, m in (("Central, record-level", S1, (x["mode"] == "central") & ~x.regime.str.startswith("patient")),
                         ("Central, patient-level", S2, (x["mode"] == "central")
                          & (x.regime.str.startswith("patient") | (x.regime == "no DP")))):
        g = x[m & ~x.regime.str.contains("clip")]
        pts = []
        for reg, gg in g.groupby("regime"):
            mu, lo, hi = tci(gg.consistency)
            pts.append((ex(reg.replace("patient ", "")), mu, lo, hi))
            rows.append({"panel": "a", "series": name, "regime": reg, "consistency": mu, "lo": lo, "hi": hi})
        pts.sort()
        xx, mu, lo, hi = map(np.array, zip(*pts))
        ax.plot(xx, mu, color=col, lw=1.8, label=name)
        ax.errorbar(xx, mu, yerr=[mu - lo, hi - mu], color=col, ls="none", marker="o", ms=5, mec="white", mew=1.2,
                    elinewidth=1.1)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 8, 16, 32, 64, inf_x])
    ax.set_xticklabels(["1", "3", "8", "16", "32", "64", "no DP"])
    ax.minorticks_off()
    ax.set_xlabel(r"$\varepsilon$ (learning rate 0.02)", fontsize=9, color=INK)
    ax.set_ylabel("Grad-CAM consistency across seeds", fontsize=9, color=INK)
    ax.set_ylim(0, 0.8)
    ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, fontsize=10, va="top", color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax = axes[1]
    style(ax)
    for name, col, m in (("Central, record-level", S1, (x["mode"] == "central") & ~x.regime.str.startswith("patient")),
                         ("Central, patient-level", S2, (x["mode"] == "central") & x.regime.str.startswith("patient")),
                         ("FedAvg", S3, x["mode"] == "federated")):
        g = x[m].dropna(subset=["consistency", "primary.bal_acc"])
        ax.scatter(g["primary.bal_acc"], g.consistency, s=18, color=col, edgecolor="white", lw=0.7, label=name)
        for rid, a_, c_ in zip(g.run_id, g["primary.bal_acc"], g.consistency):
            rows.append({"panel": "b", "series": name, "run_id": rid, "bal_acc_primary": a_, "consistency": c_})
    ax.set_xlabel("Balanced accuracy, primary test set", fontsize=9, color=INK)
    ax.text(0.02, 0.97, "(b)", transform=ax.transAxes, fontsize=10, va="top", color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.06, 1.0))
    out.save(fig, "p7_xai_earlier", pd.DataFrame(rows))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=os.path.join(ROOT, "results", "tables"))
    ap.add_argument("--out-root", default=ROOT)
    ap.add_argument("--results", default=None, help="results folder with runs and audit logits (p7_lira_roc)")
    ap.add_argument("--primary", action="store_true", help="also draw the D95 figures from week23_primary tables")
    a = ap.parse_args(argv)
    out = Out(a.out_root)
    for f in (privacy_utility, slice_cap, canary, explanations):
        f(a.tables, out)
    if a.primary:
        client_count(a.tables, out)
        xai_earlier(a.tables, out)
        if a.results:
            lira_roc(a.results, out)


if __name__ == "__main__":
    main()
