"""
Reproduce Figure 5 ("Parametric answer reporting rate under back-patching")
from the paper: % parametric answers vs. source layer patched into layer 0,
one subplot per model, with dashed "Original Vision"/"Original Text"
reference lines.

Requires the CSVs written by backpatch.py + backpatch_scorer.py, one per
source layer, matching examples/sbatch/backpatch_score_gemma_artwork.sh
(--exp_type ctxt_mem_confl --target_start 0 --window_size 1 --layer_stride 1,
swept over --source_start).

The "Original Vision"/"Original Text" horizontal reference lines are the
un-patched parametric-answer rate. If you don't pass --original_vision/
--original_text explicitly, this script derives them from the vision/text
Corruption_Results/FRQ_ablate_ctxt_mem_confl_..._forward_dst0_k-1.csv "clean
baseline" files instead (same files plot_mlp_ablation.py reads), which is a
faithful stand-in since that run also has no intervention applied.

Usage:
    python plot_backpatch.py --models qwen gemma mistral3
"""
import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from paths import INTERP_RESULTS_DIR, FIGURES_DIR

PRETTY_NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma": "Gemma-3-12B", "mistral3": "Ministral-3-8B"}
MODALITY_COLORS = {"text": "#1f77b4", "vision": "#ff7f0e"}
DEFAULT_CATEGORIES = {"celeb": "Career_error", "building": "location_error", "artwork": "artist_error"}

# Source-layer sweep range per model, matching examples/sbatch/backpatch_score_gemma_artwork.sh
# (range(L/2, L) roughly). Override with --src_range if you swept a different range.
DEFAULT_SRC_RANGE = {"qwen": range(14, 28), "gemma": range(24, 48), "mistral3": range(17, 34)}


def load_parametric_by_src(model_tag, datasets, categories, results_dir, modality, src_clean, src_range, verbose=False):
    rows = []
    prefix = "FRQ_backpatch_entity_resid_srcclean" if src_clean else "FRQ_backpatch_entity_resid"
    for src in src_range:
        dfs = []
        for dataset in datasets:
            path = os.path.join(
                results_dir,
                f"{prefix}_ctxt_mem_confl_{model_tag}_{dataset}_{modality}_src{src}_tgt0_w1_stride1.csv",
            )
            if not os.path.exists(path):
                if verbose:
                    print(f"[missing] {path}")
                continue
            df = pd.read_csv(path)
            main_cat = categories.get(dataset)
            if main_cat is not None and "Category" in df.columns:
                df = df[df["Category"] == main_cat].copy()
            if df.empty:
                continue
            dfs.append(df)
        if not dfs:
            continue
        df_all = pd.concat(dfs, ignore_index=True)
        rows.append({
            "model": model_tag,
            "source_layer": src,
            "pct_parametric": (df_all["Pred"] == "PARAMETRIC_ANSWER").mean() * 100,
            "pct_contextual": (df_all["Pred"] == "CONTEXTUAL_ANSWER").mean() * 100,
            "pct_neither": (df_all["Pred"].str.lower() == "neither").mean() * 100,
            "n": len(df_all),
        })
    return pd.DataFrame(rows)


def derive_original_rate(model_tag, dataset, modality, categories, interp_results_dir):
    """Fallback: read the un-intervened 'clean baseline' CSV from mlp_ablation.py
    (dst0_k-1, i.e. an empty ablation window) as the un-patched parametric rate."""
    path = os.path.join(
        interp_results_dir,
        f"FRQ_ablate_ctxt_mem_confl_mlp_positions_{model_tag}_{dataset}_{modality}_forward_dst0_k-1.csv",
    )
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    main_cat = categories.get(dataset)
    if main_cat is not None and "Category" in df.columns:
        df = df[df["Category"] == main_cat].copy()
    if df.empty or "Pred" not in df.columns:
        return None
    return (df["Pred"] == "PARAMETRIC_ANSWER").mean() * 100


def plot_panel(results_dir, models, datasets, categories, src_ranges, src_clean, originals, out_dir, out_name, show):
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.size": 15, "axes.titlesize": 21, "axes.labelsize": 18,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
        "lines.linewidth": 2.5, "lines.markersize": 5.8, "axes.linewidth": 1.15,
        "grid.alpha": 0.20, "grid.linewidth": 0.8, "savefig.dpi": 600,
    })

    all_dfs = []
    for model_tag in models:
        df = load_parametric_by_src(
            model_tag, datasets, categories, results_dir,
            modality="vision", src_clean=src_clean, src_range=src_ranges[model_tag],
        )
        all_dfs.append(df)
    full_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    if full_df.empty:
        raise SystemExit(
            f"No backpatch CSVs found under {results_dir}. "
            "Run backpatch.py + backpatch_scorer.py over the source-layer sweep first."
        )

    fig, axes = plt.subplots(1, len(models), figsize=(16, 5.3), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model_tag in zip(axes, models):
        df = full_df[full_df["model"] == model_tag].copy()

        ax.plot(df["source_layer"], df["pct_parametric"], marker="o", linestyle="-",
                color=MODALITY_COLORS["vision"], linewidth=2.8, markersize=6.2,
                label="Vision Backpatched")

        orig = originals.get(model_tag, {})
        vis_orig = orig.get("vision")
        txt_orig = orig.get("text")
        if vis_orig is None:
            vals = [derive_original_rate(model_tag, d, "vision", categories, results_dir) for d in datasets]
            vals = [v for v in vals if v is not None]
            vis_orig = sum(vals) / len(vals) if vals else None
        if txt_orig is None:
            vals = [derive_original_rate(model_tag, d, "text", categories, results_dir) for d in datasets]
            vals = [v for v in vals if v is not None]
            txt_orig = sum(vals) / len(vals) if vals else None

        if vis_orig is not None:
            ax.axhline(vis_orig, linestyle="--", linewidth=2.2, color=MODALITY_COLORS["vision"],
                       alpha=0.85, label="Original Vision")
        if txt_orig is not None:
            ax.axhline(txt_orig, linestyle="--", linewidth=2.2, color=MODALITY_COLORS["text"],
                       alpha=0.85, label="Original Text")

        ax.set_title(PRETTY_NAMES.get(model_tag, model_tag), pad=10)
        ax.set_xlabel("Source Layer")
        ax.grid(True)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(-3, 103)

    axes[0].set_ylabel("% Parametric")

    handles = [
        Line2D([0], [0], color=MODALITY_COLORS["vision"], marker="o", linestyle="-", linewidth=2.8,
               label="Vision Backpatched"),
        Line2D([0], [0], color=MODALITY_COLORS["vision"], linestyle="--", linewidth=2.4, label="Original Vision"),
        Line2D([0], [0], color=MODALITY_COLORS["text"], linestyle="--", linewidth=2.4, label="Original Text"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=3,
               frameon=True, fancybox=True, borderpad=0.65, handlelength=2.6, columnspacing=1.5)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.26, wspace=0.12)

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
    return full_df, fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=str, default=INTERP_RESULTS_DIR)
    parser.add_argument("--models", nargs="+", default=["qwen", "gemma", "mistral3"])
    parser.add_argument("--datasets", nargs="+", default=["celeb", "building", "artwork"])
    parser.add_argument("--src_clean", action="store_true",
                         help="Read the *_srcclean_* CSV variant (--src_clean was passed to backpatch.py).")
    parser.add_argument("--out_dir", type=str, default=FIGURES_DIR)
    parser.add_argument("--out_name", type=str, default="backpatch_panel")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    src_ranges = DEFAULT_SRC_RANGE
    plot_panel(
        results_dir=args.results_dir,
        models=args.models,
        datasets=args.datasets,
        categories=DEFAULT_CATEGORIES,
        src_ranges=src_ranges,
        src_clean=args.src_clean,
        originals={},
        out_dir=args.out_dir,
        out_name=args.out_name,
        show=args.show,
    )


if __name__ == "__main__":
    main()
