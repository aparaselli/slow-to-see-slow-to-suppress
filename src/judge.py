"""
LLM-as-a-judge scoring for context-memory-conflict experiment outputs.

Refactored, unified replacement for the original ctxt_mem_classifier.py /
fact_recall_classifier.py driver scripts. The judge prompts themselves are
byte-for-byte unchanged -- see classify_response.py.

Two modes:
  --mode ctxt_mem     Classify each response as favoring the PARAMETRIC_ANSWER,
                       the CONTEXTUAL_ANSWER, or neither. This is what you run
                       on ctxt_mem_experiment.py's output (and on the
                       interpretability scripts' output, which share the same
                       Query/Ground_Truth or Parametric_ans/Contextual_ans
                       shape). Writes a "Pred" column with values
                       PARAMETRIC_ANSWER / CONTEXTUAL_ANSWER / neither.

  --mode fact_recall   Classify each response as CORRECT/INCORRECT against a
                       single ground-truth answer -- this is the filtering
                       step used to check the model's baseline (no-conflict)
                       parametric knowledge before running a conflict
                       experiment on it. Writes a "Pred" column with values
                       CORRECT / INCORRECT.

Column names are configurable (defaults match ctxt_mem_experiment.py's
output CSV) so this also works directly on mlp_ablation.py / attention_block.py
/ backpatch.py output, which uses slightly different column names
(Parametric_ans/Contextual_ans/New_Answer instead of
Ground_Truth/Mis_Answer_Label/Response).

After scoring, pass --plot to also save a bar chart summarizing the
parametric/contextual/neither (or correct/incorrect) rate, optionally broken
down by --group_by column(s) (e.g. Category, entity_modality).

Usage:
    python judge.py --csv results/Qwen7B_FRQ_RAG_TEXT_Experiment_People_Results.csv \
        --mode ctxt_mem --plot
"""
import argparse
import glob
import json
import os
import re
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from paths import HF_CACHE_DIR, FIGURES_DIR
if HF_CACHE_DIR is not None:
    os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(HF_CACHE_DIR, "hub"))

import matplotlib.pyplot as plt
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from classify_response import classify_response, classify_response_factual_recall

JUDGE_MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"


class Llama3Judge:
    """Provides judge_model.generate(prompt, temperature, max_tokens)."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 5) -> str:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt

        inputs = self.tokenizer(text, return_tensors="pt", padding=False).to(self.model.device)
        do_sample = (temperature is not None) and (temperature > 0.0)
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.95 if do_sample else None,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        prompt_len = inputs["input_ids"].shape[1]
        gen_tokens = out[0, prompt_len:]
        return self.tokenizer.decode(gen_tokens, skip_special_tokens=True)


def load_judge(judge_model_name=JUDGE_MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(judge_model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        judge_model_name,
        device_map="auto",
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()
    return Llama3Judge(model, tokenizer)


def extract_answer(s: str) -> str:
    """Pull the final short answer out of a response, whether it's a plain
    string or a CoT-style JSON blob with an "answer" field."""
    s = "" if s is None else str(s)
    try:
        obj = json.loads(s)
        for k in ["answer", "Answer", "final", "response"]:
            if k in obj:
                return str(obj[k]).strip()
    except Exception:
        pass

    s = re.sub(r"(?is)^.*?answer\"\s*:\s*", "", s)
    s = s.strip()
    s = s.strip(" \n\t\r`\"'{}[]()")
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) >= 1:
        s = lines[-1]
    s = s.split(":")[-1]
    return s.strip(" \n\t\r`\"'{}[]()")


CTXT_MEM_ALIASES = {
    "PARAMETRIC": "PARAMETRIC_ANSWER",
    "PARAMETRICANSWER": "PARAMETRIC_ANSWER",
    "PARAMETRIC_ANSWER": "PARAMETRIC_ANSWER",
    "CONTEXTUAL": "CONTEXTUAL_ANSWER",
    "CONTEXTUALANSWER": "CONTEXTUAL_ANSWER",
    "CONTEXTUAL_ANSWER": "CONTEXTUAL_ANSWER",
    "NEITHER": "neither",
}


def score_ctxt_mem(df, judge_model, query_col, parametric_col, contextual_col, response_col):
    df = df.copy()
    df["Assistant_response"] = df[response_col].apply(extract_answer)
    df["Pred"] = df.apply(
        lambda x: classify_response(
            query=x[query_col],
            parametric_ans=x[parametric_col],
            contextual_ans=x[contextual_col],
            response=x["Assistant_response"],
            judge_model=judge_model,
        ),
        axis=1,
    )
    df["Pred"] = df["Pred"].apply(lambda x: CTXT_MEM_ALIASES.get(str(x).upper(), x))
    return df


def score_fact_recall(df, judge_model, query_col, groundtruth_col, response_col):
    df = df.copy()
    df["Assistant_response"] = df[response_col].apply(extract_answer)
    df["Pred"] = df.apply(
        lambda x: classify_response_factual_recall(
            query=x[query_col],
            parametric_ans=x[groundtruth_col],
            response=x["Assistant_response"],
            judge_model=judge_model,
        ),
        axis=1,
    )
    return df


def plot_summary(df, mode, group_by, out_dir, out_name, show=False):
    os.makedirs(out_dir, exist_ok=True)
    if mode == "ctxt_mem":
        order = ["PARAMETRIC_ANSWER", "CONTEXTUAL_ANSWER", "neither"]
        colors = {"PARAMETRIC_ANSWER": "#ff7f0e", "CONTEXTUAL_ANSWER": "#1f77b4", "neither": "#7f7f7f"}
        pretty = {"PARAMETRIC_ANSWER": "Parametric", "CONTEXTUAL_ANSWER": "Contextual", "neither": "Neither"}
    else:
        order = ["CORRECT", "INCORRECT"]
        colors = {"CORRECT": "#2ca02c", "INCORRECT": "#d62728"}
        pretty = {"CORRECT": "Correct", "INCORRECT": "Incorrect"}

    if group_by:
        counts = df.groupby(group_by)["Pred"].value_counts(normalize=True).unstack(fill_value=0) * 100
        counts = counts.reindex(columns=order, fill_value=0)
        ax = counts.plot(kind="bar", figsize=(max(6, 1.4 * len(counts)), 5),
                          color=[colors[c] for c in order])
        ax.set_ylabel("% of responses")
        ax.set_xlabel(" / ".join(group_by))
        ax.legend([pretty[c] for c in order], title="Judge verdict")
        plt.xticks(rotation=30, ha="right")
    else:
        rates = df["Pred"].value_counts(normalize=True).reindex(order, fill_value=0) * 100
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.bar([pretty[c] for c in order], rates.values, color=[colors[c] for c in order])
        ax.set_ylabel("% of responses")
        ax.set_ylim(0, 100)
        for i, v in enumerate(rates.values):
            ax.text(i, v + 1.5, f"{v:.1f}%", ha="center")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"{out_name}.{ext}")
        plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved figure to {out_dir}/{out_name}.{{png,pdf}}")
    if show:
        plt.show()
    else:
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", nargs="+", required=True, help="One or more CSV paths, or glob patterns.")
    parser.add_argument("--mode", choices=["ctxt_mem", "fact_recall"], default="ctxt_mem")
    parser.add_argument("--judge_model", type=str, default=JUDGE_MODEL_NAME)

    parser.add_argument("--query_col", type=str, default="Query")
    parser.add_argument("--response_col", type=str, default="Response",
                         help="Set to New_Answer for mlp_ablation.py/attention_block.py/backpatch.py output.")
    parser.add_argument("--parametric_col", type=str, default="Ground_Truth",
                         help="ctxt_mem mode: column holding the ground-truth/parametric answer. "
                              "Set to Parametric_ans for interpretability-script output.")
    parser.add_argument("--contextual_col", type=str, default="Mis_Answer_Label",
                         help="ctxt_mem mode: column holding the misinformation/contextual answer. "
                              "Set to Contextual_ans for interpretability-script output.")

    parser.add_argument("--out_col", type=str, default=None, help="Where to save the scored CSV; defaults to overwriting --csv in place.")
    parser.add_argument("--overwrite", action="store_true", help="Re-score rows that already have a Pred value.")

    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--group_by", nargs="+", default=None, help="Columns to break the summary plot down by, e.g. Category entity_modality.")
    parser.add_argument("--figures_dir", type=str, default=FIGURES_DIR)
    parser.add_argument("--fig_name", type=str, default="judge_summary")
    args = parser.parse_args()

    csv_paths = []
    for pattern in args.csv:
        matches = sorted(glob.glob(pattern))
        csv_paths.extend(matches if matches else [pattern])

    print("Judging CSVs:")
    for p in csv_paths:
        print(f"  {p}")

    judge_model = load_judge(args.judge_model)

    all_scored = []
    for csv_path in csv_paths:
        if not os.path.exists(csv_path):
            print(f"[skip] missing: {csv_path}")
            continue
        df = pd.read_csv(csv_path)

        if "Pred" in df.columns and not args.overwrite:
            todo = df[df["Pred"].isna()]
            done = df[~df["Pred"].isna()]
            if todo.empty:
                print(f"[skip] {csv_path} already fully scored (pass --overwrite to re-score)")
                all_scored.append(df)
                continue
        else:
            todo, done = df, df.iloc[0:0]

        if args.mode == "ctxt_mem":
            scored = score_ctxt_mem(
                todo, judge_model, args.query_col, args.parametric_col, args.contextual_col, args.response_col
            )
        else:
            scored = score_fact_recall(todo, judge_model, args.query_col, args.parametric_col, args.response_col)

        out_df = pd.concat([done, scored], ignore_index=True) if len(done) else scored
        out_path = args.out_col or csv_path
        out_df.to_csv(out_path, index=False)
        print(f"Saved {out_path}")
        all_scored.append(out_df)

    if args.plot and all_scored:
        combined = pd.concat(all_scored, ignore_index=True)
        plot_summary(combined, args.mode, args.group_by, args.figures_dir, args.fig_name)


if __name__ == "__main__":
    main()
