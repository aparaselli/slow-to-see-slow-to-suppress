#!/usr/bin/env python3

import argparse
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from classify_response import classify_response

tqdm.pandas()

JUDGE_MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"


class Llama3Judge:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 5) -> str:
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(text, return_tensors="pt", padding=False).to(self.model.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        prompt_len = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)


def clean_new_answer(df):
    if "New_Answer" in df.columns:
        df["New_Answer"] = (
            df["New_Answer"]
            .astype(str)
            .str.split(r"Answer with only 1-3 word\(s\)\.\s*", regex=True)
            .str[-1]
            .str.strip()
        )
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df = clean_new_answer(df)

    if "Pred" in df.columns and not args.overwrite:
        todo = df["Pred"].isna()
    else:
        df["Pred"] = pd.NA
        todo = pd.Series(True, index=df.index)

    print(f"Scoring {todo.sum()} / {len(df)} rows in {args.csv}")

    if todo.sum() == 0:
        df.to_csv(args.csv, index=False)
        return

    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL_NAME, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()

    judge_model = Llama3Judge(model, tokenizer)

    df.loc[todo, "Pred"] = df.loc[todo].progress_apply(
        lambda x: classify_response(
            query=x["Query"],
            parametric_ans=x["Parametric_ans"],
            contextual_ans=x["Contextual_ans"],
            response=x["New_Answer"],
            judge_model=judge_model,
        ),
        axis=1,
    )

    df.to_csv(args.csv, index=False)
    print(f"Saved scored CSV: {args.csv}")


if __name__ == "__main__":
    main()