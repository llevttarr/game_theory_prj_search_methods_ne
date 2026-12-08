"""Make figures + summary tables from results/*.csv  ->  figures/, results/summary.md"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})
TIMEOUTS = {"exp1": 10, "exp2": 10, "exp3": 30, "exp4": 10, "exp5": 20, "exp6": 30}
summary = []


def load(name):
    p = os.path.join(RES, f"{name}.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    df["utime"] = np.where(df.solved == 1, df.time, TIMEOUTS[name])   # unconditional
    return df


def dist_order(df):
    return sorted(df.dist.unique(), key=lambda d: (not d.startswith("D"),
                                                  int(d.split()[0][1:]) if d.startswith("D") else 99))


def paired_dots(ax, df, algs, colors, stat, ylabel, log=True, title=""):
    dists = dist_order(df)
    x = np.arange(len(dists))
    for k, (alg, c) in enumerate(zip(algs, colors)):
        vals = [stat(df[(df.dist == d) & (df.alg == alg)]) for d in dists]
        ax.scatter(x + (k - (len(algs) - 1) / 2) * 0.18, vals, s=42, color=c, label=alg,
                   edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xticks(x, dists, rotation=40, ha="right")
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK)


def md_table(df, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------- exp1
df = load("exp1")
if df is not None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    paired_dots(axes[0], df, ["Alg1", "LH"], [BLUE, ORANGE], lambda s: s.utime.median(),
                "seconds (log)", title="(a) Unconditional median runtime")
    paired_dots(axes[1], df, ["Alg1", "LH"], [BLUE, ORANGE], lambda s: 100 * s.solved.mean(),
                "% solved", log=False, title="(b) Instances solved")
    axes[1].set_ylim(-5, 105)
    paired_dots(axes[2], df, ["Alg1", "LH"], [BLUE, ORANGE],
                lambda s: s[s.solved == 1].time.mean() if s.solved.any() else np.nan,
                "seconds (log)", title="(c) Average runtime on solved instances")
    fig.suptitle("2 players, 50 actions, 20 games per distribution, 10 s cap",
                 x=0.01, ha="left", color=INK2, fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.savefig(os.path.join(FIG, "fig1abc_two_player_distributions.png"))
    plt.close(fig)

    g = df.groupby(["dist", "alg"]).agg(median_s=("utime", "median"), solved=("solved", "mean"),
                                        cond_mean_s=("time", lambda t: np.nan)).reset_index()
    rows = []
    for d in dist_order(df):
        r = {"distribution": d}
        for a in ["Alg1", "LH"]:
            s = df[(df.dist == d) & (df.alg == a)]
            r[f"{a} median s"] = f"{s.utime.median():.4f}"
            r[f"{a} solved"] = f"{100 * s.solved.mean():.0f}%"
        r["Alg1 faster (median)"] = "yes" if float(r["Alg1 median s"]) < float(r["LH median s"]) else "no"
        rows.append(r)
    t = pd.DataFrame(rows)
    summary.append("## Exp 1 - two-player distributions (Fig. 1a-c)\n\n" + md_table(t, list(t.columns)))

    # support sizes of the equilibria Alg 1 found
    a1 = df[(df.alg == "Alg1") & (df.solved == 1)].copy()

    def bucket(s):
        x, y = map(int, s.split("x"))
        return "1x1 (pure)" if x == y == 1 else "2x2" if x == y == 2 else \
            "3x3" if x == y == 3 else "larger / unbalanced"
    a1["bucket"] = a1.support_sizes.map(bucket)
    cats = ["1x1 (pure)", "2x2", "3x3", "larger / unbalanced"]
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    dists = dist_order(df)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    left = np.zeros(len(dists))
    for c, col in zip(cats, cols):
        frac = np.array([100 * (a1[a1.dist == d].bucket == c).mean() if (a1.dist == d).any() else 0
                         for d in dists])
        ax.barh(dists, frac, left=left, color=col, label=c, height=0.62,
                edgecolor="white", linewidth=2)
        left += frac
    ax.invert_yaxis()
    ax.set_xlabel("% of equilibria found by Alg 1 (solved instances)")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(FIG, "fig_support_sizes.png"))
    plt.close(fig)

    ct = pd.crosstab(a1.dist, a1.bucket, normalize="index").mul(100).round(0).astype(int)
    ct = ct.reindex(index=[d for d in dists if d in ct.index], columns=[c for c in cats if c in ct.columns]).reset_index()
    summary.append("### Support sizes of the NE found by Alg 1 (% of solved)\n\n" + md_table(ct, list(ct.columns)))

# ------------------------------------------------------------- exp2
df = load("exp2")
if df is not None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for alg, c, mk in [("Alg1", BLUE, "o"), ("LH", ORANGE, "s")]:
        s = df[df.alg == alg]
        y = np.where(s.solved == 1, s.time, TIMEOUTS["exp2"] * 1.15)  # capped -> drawn above cap
        ax.scatter(s.rho, y, s=26, color=c, marker=mk, label=alg, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axhline(TIMEOUTS["exp2"], color=INK2, lw=1, ls="--")
    ax.text(1.0, TIMEOUTS["exp2"] * 0.75, "10 s cap (unsolved runs drawn just above the line)",
            color=INK2, fontsize=9, ha="right", va="top")
    ax.set_yscale("log")
    ax.set_xlabel("covariance ρ between the players' payoffs")
    ax.set_ylabel("seconds (log)")
    ax.set_title("(d) Covariance games, 2 players, 30 actions", loc="left", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    fig.savefig(os.path.join(FIG, "fig1d_covariance_sweep.png"))
    plt.close(fig)
    bins = [-1, -0.6, -0.3, 0, 0.3, 1.0001]
    df["rho bin"] = pd.cut(df.rho, bins, right=False).astype(str)
    t = df.pivot_table(index="rho bin", columns="alg", values="solved", aggfunc="mean").mul(100).round(0)
    t2 = df.pivot_table(index="rho bin", columns="alg", values="utime", aggfunc="median").round(4)
    t = pd.concat([t.add_suffix(" solved %"), t2.add_suffix(" median s")], axis=1).reset_index()
    summary.append("## Exp 2 - covariance sweep (Fig. 1d)\n\n" + md_table(t, list(t.columns)))

# ------------------------------------------------------------- exp3
df = load("exp3")
if df is not None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for alg, c in [("Alg1", BLUE), ("LH", ORANGE)]:
        s = df[df.alg == alg].groupby("actions").utime.mean()
        ax.plot(s.index, s.values, color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5)
        ax.annotate(alg, (s.index[-1], s.values[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("actions per player")
    ax.set_ylabel("mean unconditional seconds (log)")
    ax.set_title("(e) Uniformly random games: scaling, 30 s cap", loc="left")
    fig.savefig(os.path.join(FIG, "fig1e_scaling_actions.png"))
    plt.close(fig)
    t = df.pivot_table(index="actions", columns="alg", values="utime", aggfunc="mean").round(4)
    t = pd.concat([t.add_suffix(" mean s"),
                   df.pivot_table(index="actions", columns="alg", values="solved",
                                  aggfunc="mean").mul(100).round(0).add_suffix(" solved %")], axis=1).reset_index()
    summary.append("## Exp 3 - scaling in #actions (Fig. 1e)\n\n" + md_table(t, list(t.columns)))

# ------------------------------------------------------------- exp4
df = load("exp4")
if df is not None:
    variants = list(dict.fromkeys(df.alg))
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    dists = list(dict.fromkeys(df.dist))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    w = 0.19
    for k, (v, c) in enumerate(zip(variants, cols)):
        for j, (ax, col, lab) in enumerate([(axes[0], "feas_calls", "feasibility programs solved (mean, log)"),
                                           (axes[1], "utime", "unconditional seconds (mean, log)")]):
            vals = [df[(df.dist == d) & (df.alg == v)][col].mean() for d in dists]
            ax.bar(np.arange(len(dists)) + (k - 1.5) * w, vals, width=w - 0.02, color=c,
                   label=v if j == 0 else None)
            ax.set_yscale("log")
            ax.set_ylabel(lab)
    for ax in axes:
        ax.set_xticks(np.arange(len(dists)),
                      [f"{d}\n({df[df.dist == d].actions.iloc[0]} actions)" for d in dists])
        ax.grid(axis="x", visible=False)
    fig.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.05, 1.08))
    fig.savefig(os.path.join(FIG, "fig_ablation_heuristics.png"))
    plt.close(fig)
    t = df.groupby(["dist", "alg"], sort=False).agg(
        mean_feas_calls=("feas_calls", "mean"), mean_supports_visited=("supports_visited", "mean"),
        mean_s=("utime", "mean"), solved_pct=("solved", lambda s: round(100 * s.mean()))).reset_index()
    t["mean_s"] = t.mean_s.round(4)
    t["mean_feas_calls"] = t.mean_feas_calls.round(1)
    t["mean_supports_visited"] = t.mean_supports_visited.round(1)
    summary.append("## Exp 4 - ablation of Alg 1 heuristics\n\n" + md_table(t, list(t.columns)))

# ------------------------------------------------------------- exp5
df = load("exp5")
if df is not None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    algs = ["Alg2", "Alg2 no IRSDS"]
    paired_dots(axes[0], df, algs, [BLUE, ORANGE], lambda s: s.utime.median(), "seconds (log)",
                title="(a) Unconditional median runtime")
    paired_dots(axes[1], df, algs, [BLUE, ORANGE], lambda s: 100 * s.solved.mean(), "% solved",
                log=False, title="(b) Instances solved")
    axes[1].set_ylim(-5, 105)
    fig.suptitle("4 players, 4 actions, 10 games per distribution, 20 s cap",
                 x=0.01, ha="left", color=INK2, fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.savefig(os.path.join(FIG, "fig2ab_n_player_distributions.png"))
    plt.close(fig)
    t = df.groupby(["dist", "alg"]).agg(median_s=("utime", "median"),
                                        solved_pct=("solved", lambda s: round(100 * s.mean())),
                                        median_feas_calls=("feas_calls", "median")).reset_index()
    t["median_s"] = t.median_s.round(4)
    summary.append("## Exp 5 - n-player distributions (Fig. 2a-c)\n\n" + md_table(t, list(t.columns)))

# ------------------------------------------------------------- exp6
df = load("exp6")
if df is not None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for r, d in enumerate(["D18 Uniform", "D7 Cov rho=0"]):
        for alg, c in [("Alg2", BLUE), ("Alg2 no IRSDS", ORANGE)]:
            s = df[(df.dist == d) & (df.alg == alg)].groupby("players")
            for ax, vals in [(axes[r, 0], s.utime.mean()), (axes[r, 1], 100 * s.solved.mean())]:
                ax.plot(vals.index, vals.values, color=c, lw=2, marker="o", ms=7, mec="white",
                        mew=1.5, label=alg)
        axes[r, 0].set_yscale("log")
        axes[r, 0].set_ylabel("mean unconditional s (log)")
        axes[r, 1].set_ylabel("% solved (30 s cap)")
        axes[r, 1].set_ylim(-5, 105)
        axes[r, 0].set_title(f"{d}: runtime", loc="left")
        axes[r, 1].set_title(f"{d}: instances solved", loc="left")
    for ax in axes[1]:
        ax.set_xlabel("number of players (3 actions each)")
        ax.set_xticks(sorted(df.players.unique()))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.savefig(os.path.join(FIG, "fig2d_scaling_players.png"))
    plt.close(fig)
    t = df.pivot_table(index=["dist", "players"], columns="alg", values="utime", aggfunc="mean").round(3)
    t2 = df.pivot_table(index=["dist", "players"], columns="alg", values="solved",
                        aggfunc="mean").mul(100).round(0)
    a2 = df[df.alg == "Alg2"].copy()
    a2["pure"] = a2.support_sizes.fillna("").str.fullmatch(r"(1x)*1")
    t3 = a2.groupby(["dist", "players"]).pure.mean().mul(100).round(0).rename("Alg2 found pure NE %")
    t = pd.concat([t.add_suffix(" mean s"), t2.add_suffix(" solved %"), t3], axis=1).reset_index()
    summary.append("## Exp 6 - scaling in #players (Fig. 2d)\n\n" + md_table(t, list(t.columns)))

with open(os.path.join(RES, "summary.md"), "w") as f:
    f.write("# Results summary (auto-generated by experiments/make_plots.py)\n\n" + "\n\n".join(summary) + "\n")
print("figures ->", FIG)
