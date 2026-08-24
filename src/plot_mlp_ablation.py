"""
Reproduce Figure 3 ("Behavioral impact of MLP ablation across entity positions")
from the paper: log-probability margin (parametric - contextual) vs. MLP
ablation start layer, one panel per model, text vs. vision ablated lines plus
their clean (no-ablation) baselines.

This reads the sweep of CSVs written by mlp_ablation.py -- you need to have
already run the sliding-window sweep (--exp_type ctxt_mem_confl, fixed
--window_size 5, one call per dst_start from 0..max_dst-1) AND the clean
baseline run (--k_min -1 --k_max -1 --dst_start 0) for each model/dataset/
modality before this script has anything to plot. See the README for the
exact sweep commands.

Usage:
    python plot_mlp_ablation.py \
        --models qwen gemma mistral3 \
        --datasets celeb building artwork \
        --out_name mlp_ablation_panel
"""
import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from paths import INTERP_RESULTS_DIR, FIGURES_DIR

PRETTY_NAMES = {
    "qwen": "Qwen2.5-VL-7B",
    "gemma": "Gemma-3-12B",
    "mistral3": "Ministral-3-8B",
}

DEFAULT_CATEGORIES = {
    "celeb": "Career_error",
    "building": "location_error",
    "artwork": "artist_error",
}

# Fixed sliding-window size (k=4, i.e. a 5-layer window) and the highest
# dst_start swept per model, matching what was used for the paper figure.
# Override with --max-dst if you swept a different range.
DEFAULT_MAX_DST = {"qwen": 24, "gemma": 44, "mistral3": 30}
FIXED_K = 4

MODALITY_COLORS = {"text": "#1f77b4", "vision": "#ff7f0e"}


def compute_metric(df, metric):
    p = df["Original_sequence_logprob_under_ablation"]
    c = df["Contextual_sequence_logprob_under_ablation"]
    if metric == "raw_diff":
        return p - c
    denom = p.abs() + c.abs()
    return np.where(denom > 0, (p - c) / denom, np.nan)


def summarize(df, group_cols, value_col):
    return df.groupby(group_cols)[value_col].agg(["mean", "sem", "count"]).reset_index()


def load_ablation_one(base, model_tag, dataset, modality, k, max_dst, category):
    rows = []
    for dst in range(max_dst):
        path = os.path.join(
            base,
            f"FRQ_ablate_ctxt_mem_confl_mlp_positions_{model_tag}_{dataset}_{modality}_forward_dst{dst}_k{k}.csv",
        )
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if "Category" in df.columns:
            df = df[df["Category"] == category].copy()
        if df.empty:
            continue
        df["plot_metric"] = compute_metric(df, "raw_diff")
        df["model"], df["dataset"], df["modality"] = model_tag, dataset, modality
        rows.append(df)
    if not rows:
        return None
    return pd.concat(rows, ignore_index=True)


def load_clean_rows(base, model_tag, dataset, modality, category, ablate_df):
    path = os.path.join(
        base,
        f"FRQ_ablate_ctxt_mem_confl_mlp_positions_{model_tag}_{dataset}_{modality}_forward_dst0_k-1.csv",
    )
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "Category" in df.columns:
        df = df[df["Category"] == category].copy()
    if "k" in df.columns:
        df = df[df["k"] == -1].copy()
    if "dst_start" in df.columns:
        df = df[df["dst_start"] == 0].copy()
    if "mode" in df.columns:
        df = df[df["mode"] == "forward"].copy()
    merge_keys = [c for c in ["ID", "Entity", "Instance", "Category", "Mis_Knowledge_Key"]
                  if c in df.columns and ablate_df is not None and c in ablate_df.columns]
    if merge_keys and ablate_df is not None:
        df = df.merge(ablate_df[merge_keys].drop_duplicates(), on=merge_keys, how="inner")
    df["baseline_metric"] = compute_metric(df, "raw_diff")
    df["model"], df["dataset"], df["modality"] = model_tag, dataset, modality
    return df


def plot_panel(results_dir, models, datasets, categories, max_dst_by_model, out_dir, out_name, show):
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.size": 15, "axes.titlesize": 21, "axes.labelsize": 18,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 15,
        "lines.linewidth": 2.5, "lines.markersize": 5.8, "axes.linewidth": 1.15,
        "grid.alpha": 0.20, "grid.linewidth": 0.8, "savefig.dpi": 600,
    })

    full_rows, clean_rows = [], []
    for model_tag in models:
        max_dst = max_dst_by_model.get(model_tag, DEFAULT_MAX_DST.get(model_tag, 24))
        for dataset in datasets:
            category = categories.get(dataset, DEFAULT_CATEGORIES.get(dataset))
            for modality in ("text", "vision"):
                df = load_ablation_one(results_dir, model_tag, dataset, modality, FIXED_K, max_dst, category)
                if df is not None:
                    full_rows.append(df)
                clean_df = load_clean_rows(results_dir, model_tag, dataset, modality, category, df)
                if clean_df is not None:
                    clean_rows.append(clean_df)

    if not full_rows:
        raise SystemExit(
            f"No MLP ablation CSVs found under {results_dir}. "
            "Run the sweep described in the README before plotting."
        )

    full = pd.concat(full_rows, ignore_index=True)
    clean_full = pd.concat(clean_rows, ignore_index=True) if clean_rows else pd.DataFrame(
        columns=["model", "modality", "baseline_metric"]
    )

    fig, axes = plt.subplots(1, len(models), figsize=(16, 6.4), sharey=False)
    if len(models) == 1:
        axes = [axes]

    for ax, model_tag in zip(axes, models):
        sub = full[full["model"] == model_tag].copy()
        clean_sub = clean_full[clean_full["model"] == model_tag].copy()
        clean_summary = (
            summarize(clean_sub, ["modality"], "baseline_metric")
            if not clean_sub.empty
            else pd.DataFrame(columns=["modality", "mean", "sem", "count"])
        )
        summary = summarize(sub, ["dst_start", "modality"], "plot_metric")

        for modality in ("text", "vision"):
            color = MODALITY_COLORS[modality]
            pretty_modality = modality.capitalize()
            s = summary[summary["modality"] == modality].sort_values("dst_start")
            if s.empty:
                continue

            ax.plot(s["dst_start"], s["mean"], marker="o", linestyle="-", color=color,
                     label=f"{pretty_modality} Ablated")
            ax.fill_between(s["dst_start"], s["mean"] - s["sem"], s["mean"] + s["sem"],
                             color=color, alpha=0.20, linewidth=0)

            b = clean_summary[clean_summary["modality"] == modality]
            if not b.empty:
                baseline_mean, baseline_sem = b["mean"].iloc[0], b["sem"].iloc[0]
            else:
                first = s[s["dst_start"] == s["dst_start"].min()]
                baseline_mean, baseline_sem = first["mean"].iloc[0], first["sem"].iloc[0]

            ax.axhspan(baseline_mean - baseline_sem, baseline_mean + baseline_sem,
                       color=color, alpha=0.10, linewidth=0)
            ax.axhline(baseline_mean, linestyle="-.", linewidth=2.2, color=color,
                       label=f"{pretty_modality} Clean Baseline")

        ax.axhline(0, linestyle=":", linewidth=1.4, color="black")
        ymin, ymax = ax.get_ylim()
        pad = 0.12 * max(abs(ymin), abs(ymax))
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.text(0.06, 0.93, "▲ More Parametric", transform=ax.transAxes, fontsize=12,
                weight="bold", va="top", ha="left")
        ax.text(0.06, 0.08, "▼ More Contextual", transform=ax.transAxes, fontsize=12,
                weight="bold", va="bottom", ha="left")
        ax.set_title(PRETTY_NAMES.get(model_tag, model_tag), pad=8)
        ax.set_xlabel("MLP Ablation Start Layer")
        ax.grid(True)

    axes[0].set_ylabel("Log Probability Difference")

    handles = [
        Line2D([0], [0], color=MODALITY_COLORS["text"], marker="o", linestyle="-", linewidth=2.5,
               markersize=5.8, label="Text Ablated"),
        Line2D([0], [0], color=MODALITY_COLORS["vision"], marker="o", linestyle="-", linewidth=2.5,
               markersize=5.8, label="Vision Ablated"),
        Line2D([0], [0], color=MODALITY_COLORS["text"], linestyle="-.", linewidth=2.2, label="Text Clean Baseline"),
        Line2D([0], [0], color=MODALITY_COLORS["vision"], linestyle="-.", linewidth=2.2, label="Vision Clean Baseline"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4,
               frameon=True, fancybox=True, borderpad=0.65, handlelength=2.4, columnspacing=1.45)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.24, wspace=0.12)

    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        path = os.path.join(out_dir, f"{out_name}.{ext}")
        if ext == "png":
            fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.03)
        else:
            fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    print(f"Saved figure to {out_dir}/{out_name}.{{png,pdf,svg}}")

    if show:
        plt.show()
    return full, clean_full, fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=str, default=INTERP_RESULTS_DIR)
    parser.add_argument("--models", nargs="+", default=["qwen", "gemma", "mistral3"])
    parser.add_argument("--datasets", nargs="+", default=["celeb", "building", "artwork"])
    parser.add_argument("--max_dst", type=int, nargs="+", default=None,
                         help="Max dst_start swept per model, same order as --models. "
                              "Defaults to the paper's sweep range per model.")
    parser.add_argument("--out_dir", type=str, default=FIGURES_DIR)
    parser.add_argument("--out_name", type=str, default="mlp_ablation_panel")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    max_dst_by_model = DEFAULT_MAX_DST.copy()
    if args.max_dst is not None:
        if len(args.max_dst) != len(args.models):
            raise ValueError("--max_dst must have the same length as --models")
        max_dst_by_model.update(dict(zip(args.models, args.max_dst)))

    plot_panel(
        results_dir=args.results_dir,
        models=args.models,
        datasets=args.datasets,
        categories=DEFAULT_CATEGORIES,
        max_dst_by_model=max_dst_by_model,
        out_dir=args.out_dir,
        out_name=args.out_name,
        show=args.show,
    )


if __name__ == "__main__":
    main()
