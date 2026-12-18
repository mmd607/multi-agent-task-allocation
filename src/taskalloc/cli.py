"""`python -m taskalloc benchmark [--quick] [--only STAGE ...]` writes docs/results.json and docs/benchmark.png."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import STAGES, run  # noqa: E402

COL = {"Hungarian": "#111827", "greedy": "#ea580c", "auction (eps-scaling)": "#2563eb",
       "Contract Net (online)": "#9333ea", "sequential greedy": "#ea580c", "CBBA (ring network)": "#2563eb",
       "random": "#9ca3af", "marginal": "#16a34a", "share": "#2563eb", "selfish": "#dc2626"}


def plot(res, path):
    fig, axs = plt.subplots(2, 3, figsize=(17, 9.8))
    if "matching" in res:
        m = res["matching"]
        ax = axs[0, 0]
        for k in ("greedy", "auction (eps-scaling)", "Contract Net (online)"):
            y = np.array([m["rows"][str(n)][k]["ratio"] for n in m["sizes"]])
            ax.plot(m["sizes"], y.mean(1), "o-", color=COL[k], label=k)
            ax.fill_between(m["sizes"], y.min(1), y.max(1), color=COL[k], alpha=0.15, lw=0)
        ax.axhline(1, color="k", lw=1, ls="--", label="Hungarian (exact)")
        ax.axhline(0.5, color="#ea580c", lw=1, ls=":", label="greedy guarantee (1/2)")
        ax.set(xscale="log", xlabel="agents = tasks", ylabel="team welfare / optimum", ylim=(0.45, 1.02),
               title="(a) one task per agent: welfare vs the optimum")
        ax.legend(fontsize=8, loc="lower left")
        ax = axs[1, 0]
        for k in ("Hungarian", "greedy", "auction (eps-scaling)"):
            y = np.array([m["rows"][str(n)][k]["seconds"] for n in m["sizes"]])
            ax.plot(m["sizes"], np.median(y, 1), "o-", color=COL[k], label=k)
        ax.set(xscale="log", yscale="log", xlabel="agents = tasks", ylabel="seconds (median)",
               title="(d) runtime (auction: pure-Python bids)")
        ax.legend(fontsize=8)
    if "auction" in res:
        a = res["auction"]
        ax = axs[0, 1]
        eps = np.array(a["eps"])
        g = np.array(a["plain"]["gap"])
        ax.plot(eps, np.maximum(g.max(1), 1e-7), "o-", color="#2563eb", label="worst gap (1e-7 = exact)")
        ax.plot(eps, np.maximum(g.mean(1), 1e-7), "s--", color="#2563eb", alpha=0.5, label="mean gap")
        ax.plot(eps, 2 * a["n"] * eps, "k--", lw=1, label=r"bound $(n+m)\varepsilon$")
        ax.set(xscale="log", yscale="log", xlabel=r"bid increment $\varepsilon$", ylabel="optimum - auction welfare",
               title=f"(b) auction: gap stays below (n+m)·ε (n=m={a['n']})")
        ax2 = ax.twinx()
        ax2.plot(eps, np.mean(a["plain"]["bids"], 1), "^-", color="#9333ea", label="bids, plain")
        ax2.plot(eps, np.mean(a["scaled"]["bids"], 1), "v-", color="#16a34a", label="bids, ε-scaling")
        ax2.set(yscale="log", ylabel="bids (messages)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")
    if "bundles" in res:
        b = res["bundles"]
        ax = axs[0, 2]
        keys = list(b["ratio"])
        bp = ax.boxplot([b["ratio"][k] for k in keys], patch_artist=True, widths=0.55)
        for patch, k in zip(bp["boxes"], keys):
            patch.set_facecolor(COL[k])
            patch.set_alpha(0.5)
        ax.set_xticks(range(1, len(keys) + 1), [k.replace(" (", "\n(") for k in keys], fontsize=8)
        ax.axhline(1, color="k", ls="--", lw=1)
        ax.axhline(0.5, color="#ea580c", ls=":", lw=1, label="CBBA / greedy guarantee for submodular scores")
        ax.set(ylabel="welfare / exact DP optimum",
               title=f"(c) {b['N']} agents, {b['M']} tasks, ≤{b['L']} each (routes, discounted)")
        ax.legend(fontsize=8, loc="lower left")
    if "cbba" in res:
        c = res["cbba"]
        ax = axs[1, 1]
        for k, v in c["topologies"].items():
            ax.scatter(np.array(v["diameter"]) + np.random.default_rng(0).normal(0, 0.06, len(v["diameter"])),
                       v["rounds"], s=14, alpha=0.6, label=f"{k} ({np.mean(v['messages']):.0f} msgs)")
        ax.set(xlabel="network diameter (hops)", ylabel="rounds to agreement",
               title=f"(e) CBBA: {c['N']} agents agree in rounds ∝ diameter")
        ax.legend(fontsize=8, title="topology (mean messages)", title_fontsize=8)
    if "games" in res:
        gm = res["games"]
        ax = axs[1, 2]
        keys = list(gm["utilities"])
        pos = np.arange(len(keys))
        for x, k in zip(pos, keys):
            v = gm["utilities"][k]
            poa, pst = np.array(v["poa"]), np.array(v["pos"])
            ax.boxplot([poa[np.isfinite(poa)]], positions=[x - 0.18], widths=0.3, patch_artist=True,
                       boxprops=dict(facecolor=COL[k], alpha=0.5))
            ax.boxplot([pst[np.isfinite(pst)]], positions=[x + 0.18], widths=0.3, patch_artist=True,
                       boxprops=dict(facecolor=COL[k], alpha=0.2))
            ax.plot(x - 0.18, v["adversarial_poa"], "kv", ms=8)
        ax.plot([], [], "kv", label="worst game found by search")
        ax.axhline(0.5, color="k", ls=":", lw=1, label="Vetta bound for marginal pay (1/2)")
        ax.set_xticks(pos, [f"{k}\nworst NE | best NE" for k in keys], fontsize=8)
        d = gm["dynamics"]
        ax.set(ylabel="welfare / optimum", ylim=(0, 1.05),
               title=f"(f) selfish agents ({gm['N']} agents, {gm['M']} tasks):\nprice of anarchy | price of stability")
        ax.text(0.5, 0.30, "marginal pay, reaching the optimum:\n"
                f"log-linear learning {np.mean(np.array(d['log-linear learning']) > 1 - 1e-9):.0%}, "
                f"best response {np.mean(np.array(d['best response']) > 1 - 1e-9):.0%}",
                transform=ax.transAxes, ha="center", fontsize=8.5,
                bbox=dict(fc="white", ec="#d1d5db"))
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("Multi-agent task allocation: exact optima, auctions, consensus and games", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="taskalloc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--only", nargs="*", choices=list(STAGES))
    b.add_argument("--out", default="docs")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "results.json")
    old = json.load(open(jp)) if (a.only and os.path.exists(jp)) else {}
    res = run(a.only, a.quick)
    secs = {**old.get("seconds", {}), **res.pop("seconds")}
    old.update(res)
    old["seconds"] = secs
    with open(jp, "w") as f:
        json.dump(old, f)
    plot(old, os.path.join(a.out, "benchmark.png"))
    print("wrote", jp)
    return 0
