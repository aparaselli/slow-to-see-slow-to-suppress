"""
Reproduce Figure 4 ("Effect on preference margin when masking attention from
entity tokens to the retrieved context") from the paper: log-probability
margin vs. attention-block cutoff layer, 2 rows (text/vision) x N model
columns, comparing "masked attention" against the causal-mediation control
"masked attention + clean MLP", with the (unmasked) clean baseline as a
horizontal reference line.

Requires CSVs already written by attention_block.py:
  - the masking sweep:            --block_ctxt_only (writes "entity_to_contextonly")
  - the causal-mediation control:  add --keep_original_mlps to the same sweep
  - the clean baseline:            the corresponding mlp_ablation.py
                                    "--k_min -1 --k_max -1 --dst_start 0" run
                                    (used here purely as the unablated/unmasked
                                    reference -- no MLP ablation is actually
                                    happening in the baseline you're comparing
                                    against, so its clean output is exactly
                                    what "no intervention" looks like).

Usage:
    python plot_attention_block.py --models qwen gemma mistral3
"""
import argparse
import glob
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from paths import INTERP_RESULTS_DIR, FIGURES_DIR

PRETTY_MODELS = {"qwen": "Qwen2.5-VL-7B", "gemma": "Gemma-3-12B", "mistral3": "Ministral-3-8B"}
PRETTY_MODALITIES = {"text": "Text", "vision": "Vision"}
MODALITY_COLORS = {"text": "#1f77b4", "vision": "#ff7f0e"}
DEFAULT_CATEGORIES = {"celeb": "Career_error", "building": "location_error", "artwork": "artist_error"}


def compute_metric(df, p_col, c_col):
    p, c = df[p_col], df[c_col]
    return p - c


def find_block_file(base, model_tag, dataset, modality, keep=False):
    keep_str = "_keeporigmlp" if keep else ""
    pattern = os.path.join(
        base,
        f"FRQ_block_attn_entity_to_contextonly{keep_str}_ctxt_mem_confl_"
        f"{model_tag}_{dataset}_{modality}_dst*_stride*.csv",
    )
    matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else None


def clean_path(base, model_tag, dataset, modality):
    return os.path.join(
        base, f"FRQ_ablate_ctxt_mem_confl_mlp_positions_{model_tag}_{dataset}_{modality}_forward_dst0_k-1.csv"
    )


def filter_category(df, dataset, categories):
    category = categories.get(dataset)
    if category is not None and "Category" in df.columns:
        return df[df["Category"] == category].copy()
    return df


def load_block_one(base, model_tag, dataset, modality, categories, keep=False):
    path = find_block_file(base, model_tag, dataset, modality, keep=keep)
    if path is None:
        return None
    df = pd.read_csv(path)
    df = filter_category(df, dataset, categories)
    if df.empty:
        return None
    df["plot_metric"] = compute_metric(
        df, "Original_sequence_logprob_under_block", "Contextual_sequence_logprob_under_block"
    )
    df["model"], df["dataset"], df["modality"] = model_tag, dataset, modality
    df["condition"] = "Masked attention + clean MLP" if keep else "Masked attention"
    return df


def load_clean_rows(base, model_tag, dataset, modality, categories, block_df):
    path = clean_path(base, model_tag, dataset, modality)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df = filter_category(df, dataset, categories)
    if "k" in df.columns:
        df = df[df["k"] == -1].copy()
    if "dst_start" in df.columns:
        df = df[df["dst_start"] == 0].copy()
    if "mode" in df.columns:
        df = df[df["mode"] == "forward"].copy()
    if df.empty:
        return None
    merge_keys = [c for c in ["ID", "Entity", "Instance", "Category", "Mis_Knowledge_Key"]
                  if block_df is not None and c in df.columns and c in block_df.columns]
    if merge_keys and block_df is not None:
        df = df.merge(block_df[merge_keys].drop_duplicates(), on=merge_keys, how="inner")
    df["baseline_metric"] = compute_metric(
        df, "Original_sequence_logprob_under_ablation", "Contextual_sequence_logprob_under_ablation"
    )
    df["model"], df["dataset"], df["modality"] = model_tag, dataset, modality
    return df


def gather(results_dir, models, datasets, categories):
    full_rows, clean_rows = [], []
    for model_tag in models:
        for dataset in datasets:
            for modality in ("text", "vision"):
                block_df = load_block_one(results_dir, model_tag, dataset, modality, categories, keep=False)
                keep_df = load_block_one(results_dir, model_tag, dataset, modality, categories, keep=True)
                for d in (block_df, keep_df):
                    if d is not None:
                        full_rows.append(d)
                clean_df = load_clean_rows(results_dir, model_tag, dataset, modality, categories, block_df)
                if clean_df is not None:
                    clean_rows.append(clean_df)
    full = pd.concat(full_rows, ignore_index=True) if full_rows else pd.DataFrame()
    clean_full = pd.concat(clean_rows, ignore_index=True) if clean_rows else pd.DataFrame()
    return full, clean_full


def summarize(df, group_cols, value_col):
    return df.groupby(group_cols)[value_col].agg(["mean", "sem", "count"]).reset_index()


def plot_panel(results_dir, models, datasets, categories, out_dir, out_name, show):
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.size": 15, "axes.titlesize": 20, "axes.labelsize": 17,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
        "lines.linewidth": 2.5, "lines.markersize": 5.5, "axes.linewidth": 1.15,
        "grid.alpha": 0.20, "grid.linewidth": 0.8, "savefig.dpi": 600,
    })

    full, clean_full = gather(results_dir, models, datasets, categories)
    if full.empty:
        raise SystemExit(
            f"No attention-block CSVs found under {results_dir}. "
            "Run attention_block.py (with and without --keep_original_mlps) first."
        )

    summary = summarize(full, ["model", "cutoff_layer", "modality", "condition"], "plot_metric")
    clean_summary = summarize(clean_full, ["model", "modality"], "baseline_metric") if not clean_full.empty else \
        pd.DataFrame(columns=["model", "modality", "mean", "sem", "count"])

    fig, axes = plt.subplots(2, len(models), figsize=(16, 8.6), sharex=False, sharey=False)
    if len(models) == 1:
        axes = np.array(axes).reshape(2, 1)

    ylims_by_model = {}
    for model_tag in models:
        vals = []
        ms = summary[summary["model"] == model_tag]
        mc = clean_summary[clean_summary["model"] == model_tag]
        if not ms.empty:
            vals += (ms["mean"] - ms["sem"]).tolist() + (ms["mean"] + ms["sem"]).tolist()
        if not mc.empty:
            vals += (mc["mean"] - mc["sem"]).tolist() + (mc["mean"] + mc["sem"]).tolist()
        if vals:
            ymin, ymax = min(vals), max(vals)
            pad = (0.12 * (ymax - ymin) if ymax > ymin else 0.1) + 1.3
            ylims_by_model[model_tag] = (ymin - pad, ymax + pad)

    for col, model_tag in enumerate(models):
        for row, modality in enumerate(("text", "vision")):
            ax = axes[row, col]
            color = MODALITY_COLORS[modality]

            for condition, linestyle, shade_alpha, marker in [
                ("Masked attention", "-", 0.22, "o"),
                ("Masked attention + clean MLP", "--", 0.14, "s"),
            ]:
                s = summary[(summary["model"] == model_tag) & (summary["modality"] == modality) &
                            (summary["condition"] == condition)].sort_values("cutoff_layer")
                if s.empty:
                    continue
                ax.plot(s["cutoff_layer"], s["mean"], marker=marker, linestyle=linestyle,
                        color=color, linewidth=2.6, markersize=5.3)
                ax.fill_between(s["cutoff_layer"], s["mean"] - s["sem"], s["mean"] + s["sem"],
                                color=color, alpha=shade_alpha, linewidth=0)

            b = clean_summary[(clean_summary["model"] == model_tag) & (clean_summary["modality"] == modality)]
            if not b.empty:
                bm, bs = b["mean"].iloc[0], b["sem"].iloc[0]
                ax.axhspan(bm - bs, bm + bs, color=color, alpha=0.06, linewidth=0, zorder=0)
                ax.axhline(bm, linestyle="-", linewidth=1.8, color=color, alpha=0.65, zorder=1)

            ax.axhline(0, linestyle=":", linewidth=1.3, color="black", alpha=0.85)
            if model_tag in ylims_by_model:
                ax.set_ylim(*ylims_by_model[model_tag])
            if row == 0:
                ax.set_title(PRETTY_MODELS.get(model_tag, model_tag), pad=10)
            if col == 0:
                ax.set_ylabel(f"{PRETTY_MODALITIES[modality]}\nLog Probability Difference")
            if row == 1:
                ax.set_xlabel("Attention Block Cutoff Layer")
            ax.text(0.04, 0.93, "▲ More Parametric", transform=ax.transAxes, fontsize=10.5,
                    weight="bold", va="top", ha="left")
            ax.text(0.04, 0.07, "▼ More Contextual", transform=ax.transAxes, fontsize=10.5,
                    weight="bold", va="bottom", ha="left")
            ax.grid(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles = [
        Line2D([0], [0], color=MODALITY_COLORS["text"], marker="o", linestyle="-", linewidth=2.5,
               label="Text: Masked Attention"),
        Line2D([0], [0], color=MODALITY_COLORS["vision"], marker="o", linestyle="-", linewidth=2.5,
               label="Vision: Masked Attention"),
        Line2D([0], [0], color="black", marker="s", linestyle="--", linewidth=2.4,
               label="Masked Attention + Clean MLP"),
        Line2D([0], [0], color="black", linestyle="-", alpha=0.55, linewidth=1.8, label="Clean Baseline"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=4,
               frameon=True, fancybox=True, borderpad=0.65, handlelength=2.6, columnspacing=1.35)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.90, bottom=0.16, wspace=0.16, hspace=0.30)

    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        path = os.path.join(out_dir, f"{out_name}.{ext}")
        fig.savefig(path, dpi=600 if ext == "png" else None, bbox_inches="tight", pad_inches=0.03)
    print(f"Saved figure to {out_dir}/{out_name}.{{png,pdf,svg}}")

    if show:
        plt.show()
    return full, clean_full, fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=str, default=INTERP_RESULTS_DIR)
    parser.add_argument("--models", nargs="+", default=["qwen", "gemma", "mistral3"])
    parser.add_argument("--datasets", nargs="+", default=["celeb", "building", "artwork"])
    parser.add_argument("--out_dir", type=str, default=FIGURES_DIR)
    parser.add_argument("--out_name", type=str, default="attention_block_panel")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    plot_panel(
        results_dir=args.results_dir,
        models=args.models,
        datasets=args.datasets,
        categories=DEFAULT_CATEGORIES,
        out_dir=args.out_dir,
        out_name=args.out_name,
        show=args.show,
    )


if __name__ == "__main__":
    main()
