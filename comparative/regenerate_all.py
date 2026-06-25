#!/usr/bin/env python3
"""Regenerate all fairness-dependent figures for the FairWave paper.

Matches the calibrated heterogeneous validator profiles from profiles.py
(N=50, pareto_raw, seed=0xC0FFEE).

Output directory: FireWave-Paper/figures/
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---- project imports --------------------------------------------------------
_SIM_DIR = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(_SIM_DIR.parent))
from comparative import config, metrics, profiles, rules, distributions

# ---- output dir -------------------------------------------------------------
_REPO = _SIM_DIR.parent.parent  # /home/syariful/AI/romusha-agent
_OUT_DIR = _REPO / "FireWave-Paper" / "figures"
_OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- constants --------------------------------------------------------------
N = 50
SEED = 142
DIST = "pareto_raw"
MULT = 12000
PROFILE_DEFS = dict(profiles.PROFILE_DEFS)
RULES_ORDERED = ["PurePoS", "SRSW", "LSW", "DAG-BFT-v2"]
PALETTE = {
    "PurePoS":    "#9e9e9e",
    "SRSW":       "#1f77b4",
    "LSW":        "#2ca02c",
    "DAG-BFT-v2": "#d62728",
}
DISPLAY = {
    "PurePoS":    "Pure-PoS",
    "SRSW":       "SRSW",
    "LSW":        "LSW",
    "DAG-BFT-v2": "FairWave",
}
PROFILE_ORDER = ["whale-good", "whale-bad", "medium-good", "small-good", "small-bad"]

# ---- helpers ----------------------------------------------------------------
def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(_OUT_DIR / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    print(f"  saved {name}")

def _build_profiled():
    """Build stakes, U, L, Rep arrays for heterogeneous run."""
    rng = np.random.default_rng(SEED)
    stakes = 5000 + rng.pareto(1.5, N) * MULT
    order = np.argsort(stakes)

    quals = {p: PROFILE_DEFS[p]["U"] for p in PROFILE_DEFS}  # U=L=Rep
    U_arr = np.empty(N); L_arr = np.empty(N); Rep_arr = np.empty(N)
    cursor = 0
    for pname in sorted(quals, key=lambda k: PROFILE_DEFS[k]["stake_mult"]):
        cnt = profiles.PROFILE_COUNTS[N].get(pname, 0)
        if cnt == 0: continue
        idx = order[cursor:cursor+cnt]
        q = quals[pname]
        U_arr[idx] = q; L_arr[idx] = q; Rep_arr[idx] = q
        cursor += cnt
    return stakes, U_arr, L_arr, Rep_arr, order, quals

def _reward_share(rule, stakes, U, L, Rep):
    if rule == "DAG-BFT-v2":
        w = rules.reward_weights_profiled("DAG-BFT-v2", stakes, U, L, Rep)
    elif rule in ("PurePoS", "SRSW", "LSW"):
        w = rules.reward_weights(rule, stakes)
    else:
        w = rules.reward_weights(rule, stakes)
    return rules.normalised(w)

def _profile_metrics(share, stakes, order, quals):
    """Return per-profile average reward share and per-validator ROI."""
    cursor = 0
    profile_data = {}
    for pname in sorted(quals, key=lambda k: PROFILE_DEFS[k]["stake_mult"]):
        cnt = profiles.PROFILE_COUNTS[N].get(pname, 0)
        if cnt == 0: continue
        idx = order[cursor:cursor+cnt]
        profile_data[pname] = {
            "share": share[idx].mean(),
            "stakes": stakes[idx],
            "rewards": share[idx],
        }
        cursor += cnt
    return profile_data


# ======== FIG 10: Lorenz curves =============================================
def fig_lorenz():
    print("[FIG10] Lorenz curves...")
    stakes, U, L, Rep, order, quals = _build_profiled()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Equality")

    for rule in RULES_ORDERED:
        share = _reward_share(rule, stakes, U, L, Rep)
        pop, cum = metrics.lorenz_curve(share)
        ax.plot(pop, cum, color=PALETTE[rule], lw=1.5, label=DISPLAY[rule])

    ax.set_xlabel("Cumulative validator share"); ax.set_ylabel("Cumulative reward share")
    ax.set_title("Lorenz curves (N=50, heterogeneous profiles)")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, "fig10_fairness_lorenz")


# ======== FIG 11: Gini comparison ===========================================
def fig_gini():
    print("[FIG11] Gini comparison...")
    stakes, U, L, Rep, order, quals = _build_profiled()

    fig, ax = plt.subplots(figsize=(5, 4))
    values = []
    labels = []
    colors = []
    for rule in RULES_ORDERED:
        share = _reward_share(rule, stakes, U, L, Rep)
        m = metrics.all_metrics(share, stakes)
        values.append(m["gini"]); labels.append(DISPLAY[rule]); colors.append(PALETTE[rule])

    bars = ax.bar(range(len(values)), values, color=colors, edgecolor="black")
    ax.set_xticks(range(len(values))); ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("Gini coefficient"); ax.set_title("Gini coefficient per rule (N=50, heterogeneous)")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"{val:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, max(values) * 1.15)
    _save(fig, "fig11_fairness_gini")


# ======== FIG 12: Cumulative reward per profile (FairWave only) =============
def fig_cumulative():
    print("[FIG12] Cumulative reward...")
    stakes, U, L, Rep, order, quals = _build_profiled()

    n_epochs = 10000
    rate = 5e-5
    cumul = np.zeros(N)
    f_stakes = stakes.copy()

    for _ in range(n_epochs):
        w = rules.reward_weights_profiled("DAG-BFT-v2", f_stakes, U, L, Rep)
        ts = f_stakes.sum()
        reward = (w / w.sum()) * ts * rate
        f_stakes += reward
        cumul += reward

    fig, ax = plt.subplots(figsize=(5, 4))
    cursor = 0
    profile_rewards = []
    profile_labels = []
    profile_colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    for pi, pname in enumerate(sorted(quals, key=lambda k: PROFILE_DEFS[k]["stake_mult"])):
        cnt = profiles.PROFILE_COUNTS[N].get(pname, 0)
        if cnt == 0: continue
        idx = order[cursor:cursor+cnt]
        profile_rewards.append(cumul[idx].mean())
        profile_labels.append(pname)
        cursor += cnt

    bars = ax.bar(range(len(profile_rewards)), profile_rewards, color=profile_colors, edgecolor="black")
    ax.set_xticks(range(len(profile_rewards))); ax.set_xticklabels(profile_labels, rotation=20, fontsize=8)
    ax.set_ylabel("Cumulative reward (arb. units)"); ax.set_title(f"Cumulative reward after {n_epochs} epochs")
    _save(fig, "fig12_fairness_cumulative")


# ======== FIG 13: ROI per profile ===========================================
def fig_roi():
    print("[FIG13] ROI analysis...")
    stakes, U, L, Rep, order, quals = _build_profiled()

    rules_to_plot = ["PurePoS", "SRSW", "LSW", "DAG-BFT-v2"]
    profile_colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]

    fig, ax = plt.subplots(figsize=(7, 3))

    cursor = 0
    profile_order_list = sorted(quals, key=lambda k: PROFILE_DEFS[k]["stake_mult"])
    profile_labels = [p for p in profile_order_list if profiles.PROFILE_COUNTS[N].get(p, 0) > 0]

    total_stake = stakes.sum()
    x_labels = []
    all_vals = []
    all_colors = []

    for rule in rules_to_plot:
        share = _reward_share(rule, stakes, U, L, Rep)
        cursor = 0
        for pi, pname in enumerate(sorted(quals, key=lambda k: PROFILE_DEFS[k]["stake_mult"])):
            cnt = profiles.PROFILE_COUNTS[N].get(pname, 0)
            if cnt == 0: continue
            idx = order[cursor:cursor+cnt]
            roi = (share[idx].sum() / cnt) / (stakes[idx].sum() / total_stake / cnt)
            x_labels.append(f"{DISPLAY[rule]}\n{pname}")
            all_vals.append(roi)
            all_colors.append(PALETTE.get(rule, "#333"))
            cursor += cnt

    x_pos = np.arange(len(all_vals))
    bars = ax.bar(x_pos, all_vals, color=all_colors, edgecolor="black")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("ROI (reward share / stake share)")
    ax.set_title("Return-on-Investment per rule × profile")

    bar_types = rules_to_plot
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=PALETTE[r], label=DISPLAY[r]) for r in bar_types]
    ax.legend(handles=legend_patches, fontsize=7)
    _save(fig, "fig13_fairness_roi")


# ======== FIG 14a: Decentralization Nakamoto ================================
def fig_nakamoto():
    print("[FIG14a] Nakamoto coefficient...")
    NS = [10, 50, 100]
    seeds_nak = range(30)

    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(len(NS))
    width = 0.2

    for ri, rule in enumerate(RULES_ORDERED):
        vals = []
        for n_ in NS:
            row_vals = []
            for s in seeds_nak:
                rng = np.random.default_rng(SEED ^ s)
                st = 5000 + rng.pareto(1.5, n_) * MULT
                U_arr = np.ones(n_); L_arr = np.ones(n_); Rep_arr = np.ones(n_)
                share = _reward_share(rule, st, U_arr, L_arr, Rep_arr)
                m = metrics.all_metrics(share, st)
                row_vals.append(m["nakamoto"])
            vals.append(np.mean(row_vals))
        bars = ax.bar(x + ri * width, vals, width, color=PALETTE[rule], label=DISPLAY[rule], edgecolor="black")

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([f"N={n}" for n in NS])
    ax.set_ylabel("Nakamoto coefficient (1/3 threshold)")
    ax.legend(fontsize=8)
    ax.set_title("Nakamoto Coefficient by Rule and Network Size")
    _save(fig, "fig14a_decentralization_nakamoto")


# ======== FIG 25a-c: Longitudinal HHI / Gini / Top-1 ========================
def fig_longitudinal():
    print("[FIG25a-c] Longitudinal trajectories...")
    stakes_base, U, L, Rep, order, quals = _build_profiled()
    n_epochs = 50000
    rate = 5e-5
    sample_every = 500

    # FairWave
    f_stakes = stakes_base.copy()
    traj = {"epoch": [], "gini": [], "hhi": [], "top1": []}
    for ep in range(n_epochs + 1):
        if ep % sample_every == 0 or ep == n_epochs:
            m = metrics.all_metrics(f_stakes, f_stakes)
            traj["epoch"].append(ep)
            traj["gini"].append(m["gini"])
            traj["hhi"].append(m["hhi"])
            traj["top1"].append(np.sort(f_stakes)[-1] / f_stakes.sum())
        if ep == n_epochs: break
        w = rules.reward_weights_profiled("DAG-BFT-v2", f_stakes, U, L, Rep)
        ts = f_stakes.sum()
        f_stakes += (w / w.sum()) * ts * rate
        # keep stake bounds
        f_stakes = np.clip(f_stakes, config.MIN_STAKE, config.MAX_STAKE * 2)

    # PurePoS
    p_stakes = stakes_base.copy()
    traj_p = {"epoch": [], "gini": [], "hhi": [], "top1": []}
    for ep in range(n_epochs + 1):
        if ep % sample_every == 0 or ep == n_epochs:
            m = metrics.all_metrics(p_stakes, p_stakes)
            traj_p["epoch"].append(ep)
            traj_p["gini"].append(m["gini"])
            traj_p["hhi"].append(m["hhi"])
            traj_p["top1"].append(np.sort(p_stakes)[-1] / p_stakes.sum())
        if ep == n_epochs: break
        w = rules.reward_weights("PurePoS", p_stakes)
        ts = p_stakes.sum()
        p_stakes += (w / w.sum()) * ts * rate
        p_stakes = np.clip(p_stakes, config.MIN_STAKE, config.MAX_STAKE * 2)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    ax = axes[0]
    ax.plot(traj["epoch"], traj["hhi"], color=PALETTE["DAG-BFT-v2"], label="FairWave", lw=1.5)
    ax.plot(traj_p["epoch"], traj_p["hhi"], color=PALETTE["PurePoS"], label="Pure-PoS", lw=1.5)
    ax.axhline(1/N, color="black", ls="--", lw=0.8, label=f"1/N = {1/N:.4f}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("HHI")
    ax.set_title("HHI Trajectory"); ax.legend(fontsize=7)

    ax = axes[1]
    ax.plot(traj["epoch"], traj["gini"], color=PALETTE["DAG-BFT-v2"], label="FairWave", lw=1.5)
    ax.plot(traj_p["epoch"], traj_p["gini"], color=PALETTE["PurePoS"], label="Pure-PoS", lw=1.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Gini")
    ax.set_title("Gini Trajectory"); ax.legend(fontsize=7)

    ax = axes[2]
    ax.plot(traj["epoch"], traj["top1"], color=PALETTE["DAG-BFT-v2"], label="FairWave", lw=1.5)
    ax.plot(traj_p["epoch"], traj_p["top1"], color=PALETTE["PurePoS"], label="Pure-PoS", lw=1.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Top-1 stake share")
    ax.set_title("Top-1 Share Trajectory"); ax.legend(fontsize=7)

    fig.suptitle(f"Longitudinal concentration over {n_epochs} epochs (N=50)", fontsize=11)
    fig.tight_layout()
    sub_names = ["fig25a_hhi_trajectory", "fig25b_gini_trajectory", "fig25c_top1_trajectory"]
    # Save full figure
    _save(fig, "fig25_longitudinal")
    # Also save individual subplots for LaTeX
    for i, (ax_idx, name) in enumerate(zip(axes, sub_names)):
        fig_single, ax_single = plt.subplots(figsize=(4, 3))
        for line in ax_idx.get_lines():
            ax_single.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), lw=1.5, label=line.get_label())
        ax_single.set_xlabel("Epoch"); ax_single.legend(fontsize=7)
        _save(fig_single, name)
    plt.close(fig)


# ======== FIG 26: Profile growth =============================================
def fig_profile_growth():
    print("[FIG26] Profile growth...")
    stakes_base, U, L, Rep, order, quals = _build_profiled()
    n_epochs = 50000
    rate = 5e-5

    f_stakes = stakes_base.copy()
    for _ in range(n_epochs):
        w = rules.reward_weights_profiled("DAG-BFT-v2", f_stakes, U, L, Rep)
        ts = f_stakes.sum()
        f_stakes += (w / w.sum()) * ts * rate
        f_stakes = np.clip(f_stakes, config.MIN_STAKE, config.MAX_STAKE * 2)

    # Growth factors
    cursor = 0
    labels = []; growths = []; colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    for pi, pname in enumerate(sorted(quals, key=lambda k: PROFILE_DEFS[k]["stake_mult"])):
        cnt = profiles.PROFILE_COUNTS[N].get(pname, 0)
        if cnt == 0: continue
        idx = order[cursor:cursor+cnt]
        gf = f_stakes[idx].mean() / stakes_base[idx].mean()
        labels.append(pname); growths.append(gf)
        cursor += cnt

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(range(len(growths)), growths, color=colors, edgecolor="black")
    ax.set_xticks(range(len(growths))); ax.set_xticklabels(labels, rotation=20, fontsize=9)
    ax.set_ylabel("Stake growth factor"); ax.set_yscale("log")
    ax.set_title(f"Stake growth after {n_epochs:,} epochs (FairWave)")
    for bar, val in zip(bars, growths):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.05, f"{val:.1f}×", ha="center", fontsize=8)
    _save(fig, "fig26_profile_growth")


# ======== FIG 08: Reward histogram ===========================================
def fig_reward_hist():
    print("[FIG08] Reward histogram...")
    stakes, U, L, Rep, order, quals = _build_profiled()
    n_rules_subset = ["PurePoS", "SRSW", "LSW", "DAG-BFT-v2"]

    rows = (len(n_rules_subset) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(8, 3 * rows))
    axes = axes.flatten()

    for i, rule in enumerate(n_rules_subset):
        ax = axes[i]
        share = _reward_share(rule, stakes, U, L, Rep)
        ax.hist(share, bins=30, color=PALETTE[rule], edgecolor="white", alpha=0.8)
        ax.axvline(1/N, color="black", ls="--", lw=1, label=f"1/N = {1/N:.4f}")
        ax.set_title(DISPLAY[rule]); ax.set_xlabel("Reward share"); ax.set_ylabel("Count")
        ax.legend(fontsize=7)

    for i in range(len(n_rules_subset), len(axes)):
        fig.delaxes(axes[i])
    fig.suptitle("Reward Share Distribution (N=50, heterogeneous profiles)", fontsize=11)
    fig.tight_layout()
    _save(fig, "fig08_reward_hist")


# ======== FIG Anchor Top-K ===================================================
def fig_anchor_topk():
    print("[FIG09] Anchor top-K...")
    stakes, U, L, Rep, order, quals = _build_profiled()
    n_waves = 10000

    # selection weights for FairWave
    sel_w = rules.selection_weights_profiled("DAG-BFT-v2", stakes, U, L, Rep)
    sel_share = rules.normalised(sel_w)

    # Reward share (PurePoS = stake share => votes proportional)
    pw_share = stakes / stakes.sum()

    # FairWave reward
    fw_share = _reward_share("DAG-BFT-v2", stakes, U, L, Rep)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, share, title in [
        (axes[0], pw_share, "Pure-PoS (stake share)"),
        (axes[1], sel_share, "FairWave Selection"),
        (axes[2], fw_share, "FairWave Reward"),
    ]:
        sorted_shares = np.sort(share)[::-1][:15]
        ax.bar(range(1, len(sorted_shares)+1), sorted_shares, color=PALETTE["DAG-BFT-v2"], edgecolor="black")
        ax.set_xlabel("Validator rank"); ax.set_ylabel("Share")
        ax.set_title(title)

    fig.suptitle(f"Anchor/Share distribution (N=50, heterogeneous)", fontsize=11)
    fig.tight_layout()
    _save(fig, "fig09_anchor_top_k")


# ======== MAIN ===============================================================
if __name__ == "__main__":
    print(f"Output dir: {_OUT_DIR}")
    fig_lorenz()
    fig_gini()
    fig_cumulative()
    fig_roi()
    fig_nakamoto()
    fig_longitudinal()
    fig_profile_growth()
    fig_reward_hist()
    fig_anchor_topk()
    print("\nDONE. All figures regenerated.")
