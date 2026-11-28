"""Analysis of the rag_energy.py results: tables, Pareto plot and CO2 estimates.

    python analyze.py results/A results/B --out analysis

Each folder holds the JSON files (one per reader model) of one Kaggle session. A reader that was run in more
than one session is taken from the first folder that has it for the main tables; its runs in the other folders
are only used to compare sessions (different machines, same GPU model). Writes CSV tables, figures (PNG and
PDF) and checks.txt to --out. Energy per question is reported as total GPU energy and as the part above idle
power (total - idle power x run time), where idle power is the mean of the reader's idle measurements (start
and end).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

# CO2 intensity of electricity, g CO2e per kWh.
# - Strubell et al. (2019), eq. 2: CO2e = 0.954 p_t (pounds per kWh, US average from EPA 2018).
# - Ember (2026), lifecycle carbon intensity of electricity generation, year 2025, as published by Our World in
#   Data (grapher "carbon-intensity-electricity", downloaded 2026-11-28). Lifecycle values include upstream
#   emissions, so they are not directly comparable with the EPA number.
CARBON = {"US 2018, EPA (Strubell et al.)": 0.954 * 453.59237,
          "World 2025, Ember lifecycle": 458.29,
          "Sweden 2025, Ember lifecycle": 35.26}
PUE = 1.0      # GPU energy only, no data-centre overhead (Strubell et al. used 1.58)

# Colours (fixed order per model size) and text inks
SIZE_COLORS = {"0.5B": "#257de0", "1.5B": "#f47230", "3B": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SYSTEM_MARKERS = {"closed_book": "s", "dense": "o", "iterative": "D"}
DATASET_NAMES = {"squad": "SQuAD (single-hop)", "hotpot": "HotpotQA (multi-hop)"}


def load(folders):
    runs, metas = [], []
    for folder in folders:
        session = os.path.basename(os.path.normpath(folder))
        for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
            res = json.load(open(path, encoding="utf-8"))
            meta = res["meta"]
            gpu = meta["gpu_index"]
            idle_w = float(np.mean([i["watts"][gpu] for i in res["idle"]]))
            other_idle_w = float(np.mean([sum(w for j, w in enumerate(i["watts"]) if j != gpu)
                                          for i in res["idle"]]))
            primary = not any(m["label"] == meta["label"] for m in metas)
            metas.append(dict(session=session, label=meta["label"], primary=primary,
                              quantization=meta["quantization"], gpu=meta["gpu_name"], idle_w=idle_w,
                              idle_values=[i["watts"][gpu] for i in res["idle"]], other_idle_w=other_idle_w,
                              minutes=meta.get("total_seconds", np.nan) / 60))
            for r in res["runs"]:
                row = {k: v for k, v in r.items() if k != "energy_all_gpus_j"}
                row["other_gpu_j"] = sum(r["energy_all_gpus_j"]) - r["energy_j"]
                row["idle_w"], row["other_idle_w"] = idle_w, other_idle_w
                row["session"], row["primary"] = session, primary
                runs.append(row)
    df = pd.DataFrame(runs)
    parts = df.label.str.split("-")
    df["size"], df["precision"] = parts.str[0], parts.str[1]
    df["family"] = df.system.str.replace(r"_r\d+$", "", regex=True)       # iterative_r3 -> iterative
    tokens = df.prompt_tokens + df.completion_tokens
    df["j_per_q"] = df.energy_j / df.n
    df["dyn_j_per_q"] = (df.energy_j - df.idle_w * df.seconds) / df.n
    df["s_per_q"] = df.seconds / df.n
    df["tok_per_q"] = tokens / df.n
    df["j_per_1k_tok"] = 1000 * df.energy_j / tokens
    df["avg_w"] = df.energy_j / df.seconds
    df["other_gpu_w"] = df.other_gpu_j / df.seconds
    return df, pd.DataFrame(metas)


CONFIG = ["label", "size", "precision", "dataset", "system", "family", "k"]


def aggregate(df, mode):
    """Mean and spread over the repetitions of each configuration in one mode."""
    d = df[df["mode"] == mode]
    g = d.groupby(CONFIG, sort=False)
    out = g[["acc", "em", "f1", "ret_all", "j_per_q", "dyn_j_per_q", "s_per_q", "tok_per_q", "j_per_1k_tok",
             "avg_w"]].mean()
    out["j_per_q_sd"] = g.j_per_q.std(ddof=1)
    out["j_per_q_cv"] = out.j_per_q_sd / out.j_per_q
    out["reps"] = g.size()
    out["acc_same_all_reps"] = g.preds.agg(lambda ps: all(p == ps.iloc[0] for p in ps))
    return out.reset_index()


def pareto(points):
    """Indices of the points not dominated in (higher accuracy, lower energy)."""
    order = points.sort_values(["j_per_q", "acc"], ascending=[True, False])
    best, keep = -1.0, []
    for i, r in order.iterrows():
        if r.acc > best:
            keep.append(i)
            best = r.acc
    return keep


def seq_vs_batch(df, n_seq):
    b, s = aggregate(df, f"batch{n_seq}"), aggregate(df, f"seq{n_seq}")
    m = b.merge(s, on=CONFIG, suffixes=("_batch", "_seq"))
    m["energy_ratio_seq_over_batch"] = m.j_per_q_seq / m.j_per_q_batch
    m["time_ratio_seq_over_batch"] = m.s_per_q_seq / m.s_per_q_batch
    # identical answers between one-at-a-time and batched inference on the same questions (all repetitions)
    agree = []
    for key, grp in df[df["mode"].isin([f"batch{n_seq}", f"seq{n_seq}"])].groupby(CONFIG, sort=False):
        same = tot = 0
        for _, sr in grp[grp["mode"] == f"seq{n_seq}"].iterrows():
            br = grp[(grp["mode"] == f"batch{n_seq}") & (grp.rep == sr.rep)]
            if len(br):
                bp = br.iloc[0].preds
                same += sum(bp[q] == p for q, p in sr.preds.items())
                tot += len(sr.preds)
        agree.append(dict(zip(CONFIG, key), answers_identical=same / tot if tot else np.nan))
    m = m.merge(pd.DataFrame(agree), on=CONFIG)
    lat = df[df["mode"] == f"seq{n_seq}"].groupby(CONFIG, sort=False)[["latency_p50_ms", "latency_p95_ms"]].mean()
    return m.merge(lat.reset_index(), on=CONFIG)


def across_sessions(df):
    """Readers run in more than one session: batched energy, accuracy and answers per session."""
    multi = df.groupby("label").session.nunique()
    d = df[df.label.isin(multi[multi > 1].index) & (df["mode"] == "batch")]
    if d.empty:
        return pd.DataFrame()
    rows = []
    for key, grp in d.groupby(CONFIG, sort=False):
        per = grp.groupby("session", sort=False).agg(j_per_q=("j_per_q", "mean"), acc=("acc", "mean"))
        first = {s: g.sort_values("rep").iloc[0].preds for s, g in grp.groupby("session", sort=False)}
        ref = next(iter(first.values()))
        same = min(np.mean([p[q] == ref[q] for q in ref]) for p in first.values())
        rows.append(dict(zip(CONFIG, key), sessions=",".join(per.index),
                         j_per_q=" / ".join(f"{v:.3f}" for v in per.j_per_q),
                         j_per_q_max_over_min=per.j_per_q.max() / per.j_per_q.min(),
                         acc=" / ".join(f"{v:.3f}" for v in per.acc), answers_identical=same))
    return pd.DataFrame(rows)


def co2_table(main):
    t = main[CONFIG + ["acc", "j_per_q", "pareto"]].copy()
    for name, g_per_kwh in CARBON.items():
        # g CO2e per 1,000 questions = J/q x 1000 / 3.6e6 J per kWh x PUE x g/kWh
        t[f"g_co2_per_1000q [{name}]"] = t.j_per_q * 1000 / 3.6e6 * PUE * g_per_kwh
    return t


def label_pareto_points(fig, axes, datasets, main):
    """Direct labels on the Pareto points only. Size and precision are already shown by colour and fill, so a
    label only names the retrieval setting, and closed book (square marker) needs none. Each label sits up and to
    the left of its point: no marker can be there, because a point with less energy and higher accuracy would
    dominate it. Labels that would overlap a label placed before are moved further up."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    renderer = fig.canvas.get_renderer()
    r_px = 4 * fig.dpi / 72                                   # half the marker size, in pixels
    for ax, ds in zip(axes, datasets):
        d = main[main.dataset == ds]
        front = d[d.pareto & (d.family != "closed_book")].sort_values("j_per_q")
        others = [Bbox.from_bounds(px - r_px, py - r_px, 2 * r_px, 2 * r_px)
                  for i, (px, py) in zip(d.index, ax.transData.transform(np.c_[d.j_per_q, 100 * d.acc]))
                  if i not in front.index]
        placed = []
        for _, r in front.iterrows():
            txt = "iter." if r.family == "iterative" else f"k={r.k}"
            dy = 2
            while True:
                a = ax.annotate(txt, (r.j_per_q, 100 * r.acc), textcoords="offset points", xytext=(-3, dy),
                                ha="right", va="bottom", fontsize=6.5, color=INK)
                a.update_positions(renderer)                     # place it before measuring
                bb = Text.get_window_extent(a, renderer)          # the text only
                if dy > 40 or not any(bb.overlaps(p) for p in placed + others):
                    break
                a.remove()
                dy += 3
            placed.append(bb)


def plot_pareto(main, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "font.family": "DejaVu Sans"})
    datasets = [d for d in DATASET_NAMES if d in set(main.dataset)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.6 * len(datasets), 3.0), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        d = main[main.dataset == ds]
        front = d[d.pareto].sort_values("j_per_q")
        ax.step(front.j_per_q, 100 * front.acc, where="post", color=INK2, lw=1, zorder=1)
        for _, r in d.iterrows():
            c = SIZE_COLORS.get(r["size"], INK2)
            filled = r.precision == "FP16"
            ax.errorbar(r.j_per_q, 100 * r.acc, xerr=r.j_per_q_sd if r.reps > 1 else None, fmt="none",
                        ecolor=c, elinewidth=1, zorder=2)
            ax.plot(r.j_per_q, 100 * r.acc, SYSTEM_MARKERS.get(r.family, "o"), ms=6, mew=1.5, mec=c,
                    mfc=c if filled else "white", zorder=3)
        ax.set_xscale("log")
        ax.set_ylim(top=100 * d.acc.max() + 6)                 # room for the labels above the highest points
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if str(v)[0] in "25" else ""))
        ax.set_title(DATASET_NAMES[ds], fontsize=9, color=INK)
        ax.set_xlabel("GPU energy per question (J, log scale)")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("accuracy (%)")
    # three titled legends, so that the same marker shape cannot be read as two different things
    groups = [
        ("Model size", [Line2D([], [], ls="", marker="o", ms=6, mfc=c, mec=c, label=s)
                        for s, c in SIZE_COLORS.items() if s in set(main["size"])]),
        ("Precision", [Line2D([], [], ls="", marker="o", ms=6, mfc=INK2, mec=INK2, label="FP16"),
                       Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=INK2, mew=1.5, label="AWQ 4-bit")]),
        ("System", [Line2D([], [], ls="", marker=m, ms=6, mfc=INK2, mec=INK2,
                           label={"closed_book": "closed book", "dense": "dense RAG", "iterative": "iterative RAG"}[f])
                    for f, m in SYSTEM_MARKERS.items() if f in set(main.family)]
         + [Line2D([], [], color=INK2, lw=1, label="Pareto front")]),
    ]
    x = 0.02
    for title, handles in groups:
        leg = fig.legend(handles=handles, title=title, loc="lower left", ncol=len(handles), frameon=False,
                         fontsize=7, title_fontsize=7, bbox_to_anchor=(x, -0.04), handletextpad=0.3,
                         columnspacing=0.8)
        leg._legend_box.align = "left"            # title left-aligned (works on older matplotlib too)
        fig.canvas.draw()
        x += leg.get_window_extent().width / fig.bbox.width + 0.03
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    label_pareto_points(fig, axes[0], datasets, main)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", nargs="+", help="folders with the JSON files written by rag_energy.py, one per "
                                               "session; the first folder that has a reader is used for it")
    ap.add_argument("--out", default="analysis")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    df_all, meta = load(args.results)
    df = df_all[df_all.primary].copy()
    n_seq = int(df[df["mode"].str.startswith("seq")]["mode"].iloc[0][3:])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    xs = across_sessions(df_all)
    if len(xs):
        xs.to_csv(os.path.join(args.out, "across_sessions.csv"), index=False)

    main_t = aggregate(df, "batch")
    main_t["pareto"] = False
    for ds in main_t.dataset.unique():
        main_t.loc[pareto(main_t[main_t.dataset == ds]), "pareto"] = True
    main_t.to_csv(os.path.join(args.out, "main_batch.csv"), index=False)
    svb = seq_vs_batch(df, n_seq)
    svb.to_csv(os.path.join(args.out, "seq_vs_batch.csv"), index=False)
    co2 = co2_table(main_t)
    co2.to_csv(os.path.join(args.out, "co2.csv"), index=False)
    plot_pareto(main_t, os.path.join(args.out, "pareto_batch"))

    lines = ["Readers:", meta.round(2).to_string(index=False), ""]
    lines += ["Main table (batched, all questions; mean over repetitions):",
              main_t[["label", "dataset", "system", "k", "acc", "f1", "ret_all", "j_per_q", "j_per_q_cv",
                      "dyn_j_per_q", "s_per_q", "tok_per_q", "j_per_1k_tok", "avg_w", "pareto"]]
              .round(3).to_string(index=False), ""]
    lines += [f"One question at a time vs batched, first {n_seq} questions:",
              svb[["label", "dataset", "system", "k", "j_per_q_batch", "j_per_q_seq", "energy_ratio_seq_over_batch",
                   "time_ratio_seq_over_batch", "answers_identical", "latency_p50_ms"]].round(3).to_string(index=False),
              ""]
    cv = df.groupby(CONFIG + ["mode"]).j_per_q.agg(lambda x: x.std(ddof=1) / x.mean()).rename("cv").reset_index()
    lines += ["Spread of energy per question over repetitions (coefficient of variation), by mode:",
              cv.groupby("mode").cv.describe()[["count", "50%", "max"]].round(3).to_string(), ""]
    worst = cv.sort_values("cv", ascending=False).head(5)
    lines += ["Largest spreads:", worst.round(3).to_string(index=False), ""]
    lines += ["Checks:",
              f"  other GPUs during runs: {df.other_gpu_w.median():.1f} W median, {df.other_gpu_w.max():.1f} W max "
              f"(their idle: {meta.other_idle_w.mean():.1f} W)",
              f"  answers identical over repetitions (batched): {main_t.acc_same_all_reps.mean():.0%} of configurations",
              f"  passes per run: median {df.passes.median():.0f}, max {df.passes.max():.0f}",
              f"  GPU temperature: {df.temp_start_c.min()}-{df.temp_end_c.max()} C; SM clock "
              f"{df.sm_clock_end_mhz.min()}-{df.sm_clock_end_mhz.max()} MHz at the end of runs",
              f"  truncated contexts: {df.truncated_contexts.sum():.0f}"]
    if len(xs):
        lines += ["", "Same reader in different sessions (batched, all questions; values per session in the "
                      "order given):",
                  xs[["label", "dataset", "system", "k", "sessions", "j_per_q", "j_per_q_max_over_min", "acc",
                      "answers_identical"]].round(3).to_string(index=False)]
    text = "\n".join(lines)
    open(os.path.join(args.out, "checks.txt"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
