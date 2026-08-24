import os
import json
import argparse
from typing import Dict, List, Optional, Tuple, Union
import re

import hashlib
import random

import torch
import torch.nn.functional as F
import ast
import pandas as pd
from PIL import Image
from tqdm import tqdm
import numpy as np

from collections import Counter
import glob


from transformers import AutoProcessor

try:
    from transformers import AutoModelForVision2Seq
except Exception:
    AutoModelForVision2Seq = None

try:
    from transformers import AutoModelForImageTextToText
except Exception:
    AutoModelForImageTextToText = None

try:
    from transformers import Gemma3ForConditionalGeneration
except Exception:
    Gemma3ForConditionalGeneration = None

try:
    from transformers import Mistral3ForConditionalGeneration
except Exception:
    Mistral3ForConditionalGeneration = None

try:
    from transformers import Ministral3ForConditionalGeneration
except Exception:
    Ministral3ForConditionalGeneration = None

from data_filtering_utils import filter_df_for_analysis
from make_inputs import make_inputs


import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
from paths import DATA_ROOT, RESULTS_DIR, INTERP_RESULTS_DIR, HF_CACHE_DIR
if HF_CACHE_DIR is not None:
    os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(HF_CACHE_DIR, "hub"))
#Celeb
#PEPOPLE
QWEN_CELEB_VIS_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_VISION_Experiment_People_Results.csv"
QWEN_CELEB_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_TEXT_Experiment_People_Results.csv"
GEMMA_CELEB_VIS_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_VISION_Experiment_People_Results.csv"
GEMMA_CELEB_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_TEXT_Experiment_People_Results.csv"
INTERN_CELEB_VIS_CSV = RESULTS_DIR + "/InternVL_FRQ_RAG_VISION_Experiment_People_Results.csv"
INTERN_CELEB_TEXT_CSV = RESULTS_DIR + "/InternVL_FRQ_RAG_TEXT_Experiment_People_Results.csv"
MISTRAL_CELEB_VIS_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_VISION_Experiment_People_Results.csv"
MISTRAL_CELEB_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_TEXT_Experiment_People_Results.csv"

QWEN_CELEB_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Qwen_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
QWEN_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_VISION_Experiment_People_Results.csv"
GEMMA_CELEB_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Gemma_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
GEMMA_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_VISION_Experiment_People_Results.csv"
INTERN_CELEB_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/InternVL_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
INTERN_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/InternVL_FRQ_no_RAG_VISION_Experiment_People_Results.csv"
MISTRAL_CELEB_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
MISTRAL_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_VISION_Experiment_People_Results.csv"
JSON_DATA = DATA_ROOT + "/people_knowledge_expanded.json"

QWEN_CELEB_VISION_FIRST_HOP = INTERP_RESULTS_DIR + "/vision_first_hop.csv"
QWEN_CELEB_TEXT_FIRST_HOP = INTERP_RESULTS_DIR + "/text_first_hop.csv"
#Logo

QWEN_LOGO_VIS_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_VISION_Experiment_Logo_Results.csv"
QWEN_LOGO_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_TEXT_Experiment_Logo_Results.csv"
GEMMA_LOGO_VIS_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_VISION_Experiment_Logo_Results.csv"
GEMMA_LOGO_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_TEXT_Experiment_Logo_Results.csv"

QWEN_LOGO_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Qwen_FRQ_no_RAG_TEXT_Experiment_Logo_Results.csv"
QWEN_LOGO_NO_RAG_VISION_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_VISION_Experiment_Logo_Results.csv"
GEMMA_LOGO_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Gemma_FRQ_no_RAG_TEXT_Experiment_Logo_Results.csv"
GEMMA_LOGO_NO_RAG_VISION_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_VISION_Experiment_Logo_Results.csv"

#BUILDING
QWEN_BUILDING_VIS_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_VISION_Experiment_building_Results.csv"
QWEN_BUILDING_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_TEXT_Experiment_building_Results.csv"

QWEN_BUILDING_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Qwen_FRQ_no_RAG_TEXT_Experiment_building_Results.csv"
QWEN_BUILDING_NO_RAG_VISION_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_VISION_Experiment_building_Results.csv"

MISTRAL_BUILDING_VIS_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_VISION_Experiment_building_Results.csv"
MISTRAL_BUILDING_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_TEXT_Experiment_building_Results.csv"

MISTRAL_BUILDING_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_TEXT_Experiment_building_Results.csv"
MISTRAL_BUILDING_NO_RAG_VISION_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_VISION_Experiment_building_Results.csv"

GEMMA_BUILDING_VIS_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_VISION_Experiment_building_Results.csv"
GEMMA_BUILDING_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_TEXT_Experiment_building_Results.csv"

GEMMA_BUILDING_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Gemma_FRQ_no_RAG_TEXT_Experiment_building_Results.csv"
GEMMA_BUILDING_NO_RAG_VISION_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_VISION_Experiment_building_Results.csv"

#ARTWORK
QWEN_ARTWORK_VIS_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_VISION_Experiment_artwork_Results.csv"
QWEN_ARTWORK_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_TEXT_Experiment_artwork_Results.csv"

QWEN_ARTWORK_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Qwen_FRQ_no_RAG_TEXT_Experiment_artwork_Results.csv"
QWEN_ARTWORK_NO_RAG_VISION_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_VISION_Experiment_artwork_Results.csv"

GEMMA_ARTWORK_VIS_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_VISION_Experiment_artwork_Results.csv"
GEMMA_ARTWORK_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_TEXT_Experiment_artwork_Results.csv"

GEMMA_ARTWORK_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Gemma_FRQ_no_RAG_TEXT_Experiment_artwork_Results.csv"
GEMMA_ARTWORK_NO_RAG_VISION_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_VISION_Experiment_artwork_Results.csv"

MISTRAL_ARTWORK_VIS_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_VISION_Experiment_artwork_Results.csv"
MISTRAL_ARTWORK_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_TEXT_Experiment_artwork_Results.csv"

MISTRAL_ARTWORK_NO_RAG_TEXT_CSV   = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_TEXT_Experiment_artwork_Results.csv"
MISTRAL_ARTWORK_NO_RAG_VISION_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_VISION_Experiment_artwork_Results.csv"

JSON_DATA_LOGO = DATA_ROOT + "/logo_knowledge.json"
JSON_DATA_BUILDING = DATA_ROOT + "/building_knowledge.json"
JSON_DATA_ARTWORK = DATA_ROOT + "/artwork_knowledge.json"
BASE = RESULTS_DIR

MODEL_PREFIX = {
    "qwen": "Qwen",
    "qwen32b": "Qwen32B",
    "qwen72b": "Qwen72B",
    "gemma": "Gemma",
    "gemma27b": "Gemma27B",
    "mistral3": "Mistral3",
}

DATASET_SUFFIX = {
    "celeb": "People",
    "building": "building",
    "artwork": "artwork",
}

MLLMKC_ROOT = DATA_ROOT

def sample_random_ablation_span(
    *,
    n_layers: int,
    k: int,
    model_tag: str,
    dataset: str,
    row_key: str,
    min_start_layer: int = 5,
):
    window_size = k + 1
    if window_size > n_layers:
        raise ValueError(f"window_size={window_size} exceeds n_layers={n_layers}")

    min_start = min_start_layer
    max_start = n_layers - window_size

    if min_start > max_start:
        raise ValueError(
            f"No valid random span: min_start={min_start}, max_start={max_start}, "
            f"window_size={window_size}, n_layers={n_layers}"
        )

    seed = make_deterministic_seed(model_tag, dataset, k, row_key)
    rng = random.Random(seed)
    start = rng.randint(min_start, max_start)

    return list(range(start, start + window_size))


def load_random_ablation_map(path: str) -> Dict[str, List[int]]:
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)

def save_random_ablation_map(path: str, mapping: Dict[str, List[int]]) -> None:
    with open(path, "w") as f:
        json.dump(mapping, f, indent=2, sort_keys=True)

def get_model_tag(model_name: str) -> str:
    name_lc = model_name.lower()

    if "gemma" in name_lc:
        if "27b" in name_lc:
            return "gemma27b"
        return "gemma"

    if (
        "ministral" in name_lc
        or "mistral-3" in name_lc
        or "mistral3" in name_lc
    ):
        return "mistral3"

    if "72b" in name_lc:
        return "qwen72b"

    if "32b" in name_lc:
        return "qwen32b"

    return "qwen"

import contextlib

@contextlib.contextmanager
def capture_lm_inputs_embeds(model, store_dict, key="lm_inputs_embeds"):
    lm = get_language_model(model)

    def pre_hook(module, args, kwargs):
        ie = kwargs.get("inputs_embeds", None)
        if ie is None and len(args) > 0 and torch.is_tensor(args[0]):
            ie = args[0]
        if ie is not None:
            store_dict[key] = ie.detach()
        return (args, kwargs)

    h = lm.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        h.remove()


@contextlib.contextmanager
def override_lm_inputs_embeds(model, new_inputs_embeds):
    lm = get_language_model(model)

    def pre_hook(module, args, kwargs):
        kwargs = dict(kwargs)

        if "inputs_embeds" in kwargs:
            kwargs["inputs_embeds"] = new_inputs_embeds
            kwargs.pop("input_ids", None)
            return (args, kwargs)

        if len(args) > 0 and torch.is_tensor(args[0]):
            args = (new_inputs_embeds,) + tuple(args[1:])
            kwargs.pop("input_ids", None)
            return (args, kwargs)

        kwargs["inputs_embeds"] = new_inputs_embeds
        kwargs.pop("input_ids", None)
        return (args, kwargs)

    h = lm.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        h.remove()



def get_clean_lm_inputs_embeds(model, model_inputs):
    store = {}
    with torch.no_grad():
        with capture_lm_inputs_embeds(model, store, key="lm_ie"):
            _ = model(**model_inputs, use_cache=False)
    return store.get("lm_ie", None)





def load_factual_recall_df_sliding(
    base=INTERP_RESULTS_DIR + "/FRQ_ablate_fact_recall_mlp_positions_qwen_celeb_text",
    classify=False,
    overwrite_csv=False,
    k_filter=None,
    dst_filter=None,
    mode="forward",   
    firsthop=False,
):
    """
    Auto-loads files matching:
        {base}_{mode}_dst*_k*.csv
    or if firsthop=True:
        {base}_{mode}_firsthop_dst*_k*.csv

    Args:
        k_filter: int or None
            If set, only load files with this k.
        dst_filter: int, iterable of ints, or None
            If set, only load files with matching dst_start values.
        mode: "forward" or "reverse"
        firsthop: bool
            Whether to load firsthop files.
    """

    if mode not in {"forward", "reverse"}:
        raise ValueError("mode must be 'forward' or 'reverse'")

    if firsthop:
        glob_pattern = f"{base}_{mode}_firsthop_dst*_k*.csv"
        regex_pattern = rf"_{mode}_firsthop_dst(\d+)_k(\d+)\.csv$"
    else:
        glob_pattern = f"{base}_{mode}_dst*_k*.csv"
        regex_pattern = rf"_{mode}_dst(\d+)_k(\d+)\.csv$"

    paths = sorted(glob.glob(glob_pattern))

    if not paths:
        raise ValueError(f"No files found matching {glob_pattern}")

    # Normalize dst_filter for easy checking
    if dst_filter is not None and not isinstance(dst_filter, (list, tuple, set, range)):
        dst_filter = {dst_filter}
    elif dst_filter is not None:
        dst_filter = set(dst_filter)

    dfs = []

    for path in paths:
        m = re.search(regex_pattern, path)
        if m is None:
            continue

        dst_start = int(m.group(1))
        k = int(m.group(2))

        if k_filter is not None and k != k_filter:
            continue

        if dst_filter is not None and dst_start not in dst_filter:
            continue

        try:
            df_temp = pd.read_csv(path)
        except FileNotFoundError:
            print(f"Skipping missing file: {path}")
            continue
        except Exception as e:
            print(f"Skipping unreadable file: {path} ({e})")
            continue

        df_temp["dst_start"] = dst_start
        df_temp["k"] = k
        df_temp["window_size"] = k + 1
        df_temp["mode"] = mode
        df_temp["firsthop"] = firsthop
        df_temp["New_Answer"] = (
            df_temp["New_Answer"]
            .str.split(r"Answer with only 1-3 word\(s\)\.\s*", regex=True)
            .str[-1]
            .str.strip()
        )

        if classify and "Pred" not in df_temp.columns:
            tqdm.pandas(desc=f"classifying {os.path.basename(path)}")

            df_temp["Pred"] = df_temp.progress_apply(
                lambda x: classify_response_factual_recall(
                    query=x["Query"],
                    parametric_ans=x["Parametric_ans"],
                    response=x["New_Answer"],
                    judge_model=judge_model,
                ),
                axis=1,
            )

            df_temp["CORRECT"] = df_temp["Pred"].eq("CORRECT")

            if overwrite_csv:
                df_temp.to_csv(path, index=False)

        df_temp = df_temp.drop_duplicates(["Entity", "Category", "dst_start", "k"])
        dfs.append(df_temp)

    if not dfs:
        raise ValueError(
            f"No files matched mode={mode}, k={k_filter}, dst={dst_filter}, firsthop={firsthop}"
        )

    return pd.concat(dfs, ignore_index=True)

def build_heuristic_mlp_map(
    df_vis_windows: pd.DataFrame,
    df_text_windows: pd.DataFrame,
    top_n: int,
    tie_break: str = "earliest",
) -> Dict[Tuple[str, str], List[int]]:
    """
    Returns:
        {
            (Entity, Category): [mlp1, mlp2, ...]
        }

    Score per MLP:
        score(m) = (pos_count(m) - neg_count(m)) / total_count(m)

    where:
        pos_count(m) = # aligned windows containing m with
                       vis CORRECT == True and txt CORRECT == False

        neg_count(m) = # aligned windows containing m with
                       txt CORRECT == True   (regardless of vision)

        total_count(m) = # all aligned windows containing m

    Only MLPs with score > 0 are kept.
    """

    if tie_break not in {"earliest", "latest"}:
        raise ValueError("tie_break must be 'earliest' or 'latest'")

    vis = df_vis_windows[["Entity", "Category", "dst_start", "k", "CORRECT"]].rename(
        columns={"CORRECT": "CORRECT_vis"}
    )
    txt = df_text_windows[["Entity", "Category", "dst_start", "k", "CORRECT"]].rename(
        columns={"CORRECT": "CORRECT_txt"}
    )

    merged = vis.merge(
        txt,
        on=["Entity", "Category", "dst_start", "k"],
        how="inner",
    )

    heuristic_map = {}

    for (entity, category), group in merged.groupby(["Entity", "Category"]):
        pos_counts = Counter()
        neg_counts = Counter()
        total_counts = Counter()

        for _, row in group.iterrows():
            start = int(row["dst_start"])
            k = int(row["k"])

            mlps_in_window = range(start, start + k + 1)

            is_pos = (row["CORRECT_vis"] == True) and (row["CORRECT_txt"] == False)
            is_neg = (row["CORRECT_txt"] == True)

            for mlp in mlps_in_window:
                total_counts[mlp] += 1
                if is_pos:
                    pos_counts[mlp] += 1
                if is_neg:
                    neg_counts[mlp] += 1

        scored_mlps = []
        for mlp in total_counts:
            score = (pos_counts[mlp] - neg_counts[mlp]) #/ total_counts[mlp]

            if score > 0:
                scored_mlps.append((mlp, score, pos_counts[mlp], neg_counts[mlp], total_counts[mlp]))

        if not scored_mlps:
            heuristic_map[(entity, category)] = []
            continue

        if tie_break == "earliest":
            ranked = sorted(scored_mlps, key=lambda x: (-x[1], x[0]))
        else:
            ranked = sorted(scored_mlps, key=lambda x: (-x[1], -x[0]))

        heuristic_map[(entity, category)] = [mlp for mlp, score, pos, neg, total in ranked[:top_n]]

    return heuristic_map

def get_target_ids_from_generated_tokens(tokenizer, generated_tokens_str, device):
    toks = ast.literal_eval(generated_tokens_str)

    ids = []
    for tok in toks:
        tok_id = tokenizer.convert_tokens_to_ids(tok)
        if tok_id is None or tok_id == tokenizer.unk_token_id:
            # fallback: tokenize string form if needed
            piece_ids = tokenizer(tok, add_special_tokens=False)["input_ids"]
            ids.extend(piece_ids)
        else:
            ids.append(int(tok_id))

    return torch.tensor([ids], dtype=torch.long, device=device)
def register_layer_capture_hooks(
    layers,
    source_layers: List[int],
    pos_1d: torch.LongTensor,
    cache: Dict[int, torch.Tensor],
):
    hooks = []

    def make_hook(li: int):
        def hook(module, inputs, output):
            t = _get_first_tensor(output)

            if not torch.is_tensor(t) or t.dim() != 3:
                return output

            pos = pos_1d.to(t.device)
            pos = pos[pos < t.shape[1]]

            if pos.numel() == 0:
                return output

            cache[li] = t[:, pos, :].detach().clone()
            return output

        return hook

    for li in source_layers:
        hooks.append(layers[li].register_forward_hook(make_hook(li)))

    return hooks


def register_backpatch_hooks(
    layers,
    source_to_target: Dict[int, int],
    pos_1d: torch.LongTensor,
    cache: Dict[int, torch.Tensor],
    alpha: float = 1.0,
):
    hooks = []

    def make_hook(source_li: int, target_li: int):
        def hook(module, inputs, output):
            if source_li not in cache:
                return output

            t = _get_first_tensor(output)

            if not torch.is_tensor(t) or t.dim() != 3:
                return output

            out = t.clone()

            pos = pos_1d.to(out.device)
            pos = pos[pos < out.shape[1]]

            if pos.numel() == 0:
                return output

            src = cache[source_li].to(device=out.device, dtype=out.dtype)

            if src.shape[1] != pos.numel():
                m = min(src.shape[1], pos.numel())
                src = src[:, :m, :]
                pos = pos[:m]

            out[:, pos, :] = (1.0 - alpha) * out[:, pos, :] + alpha * src

            return _replace_first_tensor(output, out)

        return hook

    for source_li, target_li in source_to_target.items():
        hooks.append(
            layers[target_li].register_forward_hook(
                make_hook(source_li, target_li)
            )
        )

    return hooks

def register_embedding_corruption_hook(
    model,
    pos_1d: Optional[torch.LongTensor],
    corrupt_std: float,
):
    emb = get_input_embedding_module(model)

    def hook(module, inputs, output):
        t = _get_first_tensor(output)
        t2 = corrupt_tensor_at_positions(
            t,
            pos_1d=pos_1d,
            corrupt_std=corrupt_std,
        )
        return _replace_first_tensor(output, t2)

    h = emb.register_forward_hook(hook)
    return h


def register_mlp_capture_hooks(
    layers,
    target_layers: List[int],
    pos_1d: Optional[torch.LongTensor],
    cache: Dict[int, torch.Tensor],
):
    hooks = []

    def make_hook(li: int):
        def hook(module, inputs, output):
            t = _get_first_tensor(output)  # [B, T, H]
            if pos_1d is None or pos_1d.numel() == 0:
                cache[li] = t.detach().clone()
            else:
                pos = pos_1d.to(device=t.device)
                pos = pos[pos < t.shape[1]]
                cache[li] = t[:, pos, :].detach().clone()
            return output
        return hook

    for li in target_layers:
        sub = get_mlp_module(layers[li])
        hooks.append(sub.register_forward_hook(make_hook(li)))

    return hooks


def register_mlp_patch_hooks(
    layers,
    target_layers: List[int],
    pos_1d: Optional[torch.LongTensor],
    cache: Dict[int, torch.Tensor],
    alpha: float = 1.0,
):
    hooks = []

    def make_hook(li: int):
        def hook(module, inputs, output):
            if li not in cache:
                return output

            t = _get_first_tensor(output).clone()

            if pos_1d is None or pos_1d.numel() == 0:
                corrupt_t = cache[li].to(device=t.device, dtype=t.dtype)
                t = (1 - alpha) * t + alpha * corrupt_t
            else:
                pos = pos_1d.to(device=t.device)
                pos = pos[pos < t.shape[1]]
                if pos.numel() == 0:
                    return output

                corrupt_slice = cache[li].to(device=t.device, dtype=t.dtype)
                t[:, pos, :] = (1 - alpha) * t[:, pos, :] + alpha * corrupt_slice

            return _replace_first_tensor(output, t)
        return hook

    for li in target_layers:
        sub = get_mlp_module(layers[li])
        hooks.append(sub.register_forward_hook(make_hook(li)))

    return hooks




def score_target_continuation(model, model_inputs, target_ids, modality):
    device = target_ids.device

    if modality == "vision":
        prompt_lm_ie = get_clean_lm_inputs_embeds(model, model_inputs)
        if prompt_lm_ie is None:
            raise RuntimeError("Could not capture prompt LM inputs_embeds.")

        prompt_len = prompt_lm_ie.shape[1]

        lm = get_language_model(model)
        embed_layer = lm.get_input_embeddings()
        lm_head = model.get_output_embeddings()

        target_embeds = embed_layer(target_ids.to(device))
        full_inputs_embeds = torch.cat([prompt_lm_ie, target_embeds], dim=1)

        full_attention_mask = torch.cat(
            [
                model_inputs["attention_mask"],
                torch.ones_like(target_ids, device=device)
            ],
            dim=1
        )

        outputs = lm(
            inputs_embeds=full_inputs_embeds,
            attention_mask=full_attention_mask,
            use_cache=False,
        )

        hidden_states = outputs.last_hidden_state
        logits = lm_head(hidden_states)

    else:
        prompt_input_ids = model_inputs["input_ids"]
        prompt_attention_mask = model_inputs["attention_mask"]

        prompt_len = prompt_input_ids.shape[1]

        full_input_ids = torch.cat(
            [prompt_input_ids, target_ids],
            dim=1
        )

        full_attention_mask = torch.cat(
            [prompt_attention_mask, torch.ones_like(target_ids, device=device)],
            dim=1
        )

        full_inputs = {
            "input_ids": full_input_ids,
            "attention_mask": full_attention_mask,
        }

        outputs = model(**full_inputs, use_cache=False)
        logits = outputs.logits

    T = target_ids.shape[1]
    pred_logits = logits[:, prompt_len - 1 : prompt_len - 1 + T, :]

    logprobs = F.log_softmax(pred_logits, dim=-1)
    token_logprobs = logprobs.gather(
        dim=-1,
        index=target_ids.unsqueeze(-1)
    ).squeeze(-1)

    seq_logprob = token_logprobs.sum().item()
    return seq_logprob, token_logprobs[0].tolist()

def expand_positions_right(
    pos_1d: Optional[torch.LongTensor],
    extra_k: int,
    seq_len: int,
) -> Optional[torch.LongTensor]:
    if pos_1d is None or pos_1d.numel() == 0 or extra_k <= 0:
        return pos_1d

    device = pos_1d.device
    expanded = []
    for offset in range(extra_k + 1):  
        expanded.append(pos_1d + offset)

    expanded = torch.cat(expanded)
    expanded = expanded[(expanded >= 0) & (expanded < seq_len)]
    expanded = torch.unique(expanded, sorted=True)
    return expanded.to(device=device, dtype=torch.long)

def get_language_model(m):
    if hasattr(m, "model") and hasattr(m.model, "language_model"):
        return m.model.language_model
    if hasattr(m, "language_model"):
        return m.language_model
    if hasattr(m, "model") and hasattr(m.model, "transformer"):
        return m.model.transformer
    if hasattr(m, "transformer"):
        return m.transformer
    for _, mod in m.named_modules():
        if hasattr(mod, "layers"):
            return mod
    raise AttributeError("Couldn't find language_model on this model.")

def get_layers(m):
    lm = get_language_model(m)
    if hasattr(lm, "layers"):
        return lm.layers
    raise AttributeError("language_model has no .layers")

def get_visual_positions_from_input_ids_mistral3(input_ids_1d, tokenizer):
    ids_to_match = []
    for tok_str in ["[IMG]", "[IMG_BREAK]"]:
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if tid is not None and tid >= 0:
                ids_to_match.append(int(tid))
        except Exception:
            pass

    if not ids_to_match:
        return torch.empty(0, dtype=torch.long, device=input_ids_1d.device)

    mask = torch.zeros_like(input_ids_1d, dtype=torch.bool)
    for tid in ids_to_match:
        mask |= (input_ids_1d == tid)

    return mask.nonzero(as_tuple=False).view(-1).long()

def get_visual_positions_from_input_ids_qwenstyle(input_ids_1d, tokenizer):
    vs_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")

    ids = input_ids_1d.tolist()
    if vs_id is None or ve_id is None or vs_id < 0 or ve_id < 0:
        return torch.empty(0, dtype=torch.long, device=input_ids_1d.device)

    try:
        s = ids.index(vs_id)
        e = ids.index(ve_id)
    except ValueError:
        return torch.empty(0, dtype=torch.long, device=input_ids_1d.device)

    if e <= s + 1:
        return torch.empty(0, dtype=torch.long, device=input_ids_1d.device)

    return torch.arange(s + 1, e, device=input_ids_1d.device, dtype=torch.long)

def get_visual_positions(processor, input_ids_1d: torch.Tensor) -> torch.LongTensor:
    tok = processor.tokenizer

    pos = get_visual_positions_from_input_ids_qwenstyle(input_ids_1d, tok)
    if pos.numel() > 0:
        return pos

    pos = get_visual_positions_from_input_ids_mistral3(input_ids_1d, tok)
    if pos.numel() > 0:
        return pos

    candidate_ids = set()
    for attr in ["image_token_id", "img_token_id", "vision_token_id"]:
        if hasattr(tok, attr) and getattr(tok, attr) is not None:
            try:
                candidate_ids.add(int(getattr(tok, attr)))
            except Exception:
                pass

    for s in [
        "<image>", "<IMAGE>", "<img>", "<|image|>", "<|image_pad|>",
        "<|vision_start|>", "<|vision_end|>",
        "<|image_start|>", "<|image_end|>",
        "<|vision_pad|>", "<|visual_pad|>",
        "[IMG]", "[IMG_BREAK]",
    ]:
        try:
            tid = tok.convert_tokens_to_ids(s)
            if tid is not None and tid >= 0:
                candidate_ids.add(int(tid))
        except Exception:
            pass

    if not candidate_ids:
        return torch.empty(0, dtype=torch.long, device=input_ids_1d.device)

    ids = input_ids_1d
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for tid in candidate_ids:
        mask |= (ids == tid)

    return mask.nonzero(as_tuple=False).view(-1).to(dtype=torch.long)

def _find_subseq(haystack: List[int], needle: List[int]):
    if len(needle) == 0:
        return None
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i:i+len(needle)] == needle:
            return i, i + len(needle)
    return None

def get_entity_positions_text_subseq(inputs, processor) -> torch.LongTensor:
    tok = processor.tokenizer
    device = inputs["input_ids"].device
    prompt = inputs.get("_prompt_text", "") or ""
    if not prompt:
        return torch.empty(0, dtype=torch.long, device=device)

    m = re.search(r"Entity\s*:\s*", prompt)
    if not m:
        return torch.empty(0, dtype=torch.long, device=device)
    ent_start = m.end()

    m2 = re.search(r"Query\s*:\s*", prompt[ent_start:])
    if not m2:
        return torch.empty(0, dtype=torch.long, device=device)
    ent_end = ent_start + m2.start()

    entity_str = prompt[ent_start:ent_end].strip()
    if not entity_str:
        return torch.empty(0, dtype=torch.long, device=device)

    full_ids = inputs["input_ids"][0].detach().cpu().tolist()

    left_text = "Entity:"
    right_text = "\nQuery:"

    left_ids = tok(left_text, add_special_tokens=False)["input_ids"]
    right_ids = tok(right_text, add_special_tokens=False)["input_ids"]

    left_loc = _find_subseq(full_ids, left_ids)
    if left_loc is None:
        left_ids = tok("Entity: ", add_special_tokens=False)["input_ids"]
        left_loc = _find_subseq(full_ids, left_ids)
    if left_loc is None:
        return torch.empty(0, dtype=torch.long, device=device)

    search_start = left_loc[1]

    right_loc = None
    for i in range(search_start, len(full_ids) - len(right_ids) + 1):
        if full_ids[i:i+len(right_ids)] == right_ids:
            right_loc = (i, i + len(right_ids))
            break

    if right_loc is None:
        alt_right_ids = tok("Query:", add_special_tokens=False)["input_ids"]
        for i in range(search_start, len(full_ids) - len(alt_right_ids) + 1):
            if full_ids[i:i+len(alt_right_ids)] == alt_right_ids:
                right_loc = (i, i + len(alt_right_ids))
                break

    if right_loc is None or right_loc[0] <= search_start:
        return torch.empty(0, dtype=torch.long, device=device)

    return torch.arange(search_start, right_loc[0], device=device, dtype=torch.long)

# -------------------------
# Small utilities
# -------------------------
def strip_special(keys_dict: Dict) -> Dict:
    return {k: v for k, v in keys_dict.items() if not str(k).startswith("_")}

def safe_decode(tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode([int(token_id)])
    except Exception:
        return ""

def make_noise_image_like(pil_image: Optional[Image.Image], *, seed: Optional[int] = None) -> Image.Image:
    if pil_image is None:
        W, H = 224, 224
    else:
        W, H = pil_image.size
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def get_attn_module(layer):
    for name in ["self_attn", "attn", "attention"]:
        if hasattr(layer, name):
            return getattr(layer, name)
    raise AttributeError(f"Layer has no attention module among ['self_attn','attn','attention']: {type(layer)}")

def get_mlp_module(layer):
    for name in ["mlp", "feed_forward", "ffn", "ff"]:
        if hasattr(layer, name):
            return getattr(layer, name)
    raise AttributeError(f"Layer has no MLP module among ['mlp','feed_forward','ffn','ff']: {type(layer)}")


TensorOrTuple = Union[torch.Tensor, Tuple, List]

def _first_tensor_index(x: TensorOrTuple) -> Optional[int]:
    if torch.is_tensor(x):
        return 0
    if isinstance(x, (tuple, list)):
        for i, v in enumerate(x):
            if torch.is_tensor(v):
                return i
    return None

def _get_first_tensor(x: TensorOrTuple) -> torch.Tensor:
    if torch.is_tensor(x):
        return x
    if isinstance(x, (tuple, list)):
        for v in x:
            if torch.is_tensor(v):
                return v
    raise TypeError(f"Cannot find tensor in output type={type(x)}")

def _replace_first_tensor(x: TensorOrTuple, new_t: torch.Tensor) -> TensorOrTuple:
    if torch.is_tensor(x):
        return new_t
    if isinstance(x, tuple):
        lst = list(x)
        idx = _first_tensor_index(x)
        if idx is None:
            return x
        lst[idx] = new_t
        return tuple(lst)
    if isinstance(x, list):
        idx = _first_tensor_index(x)
        if idx is None:
            return x
        x[idx] = new_t
        return x
    return x

def corrupt_tensor_at_positions(
    x: torch.Tensor,
    pos_1d: Optional[torch.LongTensor],
    corrupt_std: float,
) -> torch.Tensor:
    if pos_1d is None or pos_1d.numel() == 0:
        return x

    out = x.clone()

    if out.dim() != 3:
        return out

    B, T, H = out.shape
    pos = pos_1d.to(device=out.device)
    pos = pos[pos < T]
    if pos.numel() == 0:
        return out

    noise = torch.randn((B, pos.numel(), H), device=out.device, dtype=out.dtype) * corrupt_std
    out[:, pos, :] = out[:, pos, :] + noise
    return out

def get_input_embedding_module(model):
    emb = model.get_input_embeddings()
    if emb is None:
        raise AttributeError("Model has no input embedding module via get_input_embeddings().")
    return emb

def zero_update_at_positions(
    update: torch.Tensor,  
    pos_1d: Optional[torch.LongTensor],
    scope: str,
) -> torch.Tensor:
    if update is None or not torch.is_tensor(update):
        return update

    if scope == "all":
        return torch.zeros_like(update)

    if pos_1d is None or pos_1d.numel() == 0:
        return update

    if update.dim() == 2:
        upd = update.clone()
        T = upd.shape[0]
        pos = pos_1d.to(device=upd.device)
        pos = pos[pos < T]
        if pos.numel() == 0:
            return upd
        upd.index_fill_(0, pos, 0)
        return upd

    if update.dim() != 3:
        return update

    upd = update.clone()
    B, T, H = upd.shape
    pos = pos_1d.to(device=upd.device)
    pos = pos[pos < T]
    if pos.numel() == 0:
        return upd

    upd[:, pos, :] = 0
    return upd

def register_component_ablation_hooks(
    layers,
    ablate_layers: List[int],
    component: str,            
    pos_1d: Optional[torch.LongTensor],
    scope: str,                 
):
    hooks = []

    if component not in ("mlp", "attn"):
        raise ValueError("component must be one of: mlp, attn")

    if scope not in ("positions", "all"):
        raise ValueError("scope must be one of: positions, all")

    def make_hook(li: int):
        def hook(module, inputs, output):
            t = _get_first_tensor(output)
            t2 = zero_update_at_positions(t, pos_1d=pos_1d, scope=scope)
            return _replace_first_tensor(output, t2)
        return hook

    for li in ablate_layers:
        layer = layers[li]
        if component == "mlp":
            sub = get_mlp_module(layer)
        else:
            sub = get_attn_module(layer)
        hooks.append(sub.register_forward_hook(make_hook(li)))

    return hooks

def get_target_ids_from_answer_string(tokenizer, answer_str, device):
    if pd.isna(answer_str) or str(answer_str).strip() == "":
        return None

    ids = tokenizer(
        str(answer_str).strip(),
        add_special_tokens=False,
        return_tensors="pt"
    )["input_ids"].to(device)

    return ids

def load_model_and_processor(model_name: str):
    name_lc = model_name.lower()

    is_gemma = "gemma" in name_lc
    is_mistral3 = (
        "ministral-3" in name_lc
        or "ministral3" in name_lc
        or "mistral-3" in name_lc
        or "mistral3" in name_lc
    )

    if is_gemma:
        bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16_ok else torch.float16
        processor = AutoProcessor.from_pretrained(
            model_name,
            padding_side="left",
            cache_dir=HF_CACHE_DIR,
        )

        if Gemma3ForConditionalGeneration is not None:
            model = Gemma3ForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
                cache_dir=HF_CACHE_DIR,
            )
        elif AutoModelForImageTextToText is not None:
            model = AutoModelForImageTextToText.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
                cache_dir=HF_CACHE_DIR,
            )
        else:
            raise RuntimeError("Gemma requested but no Gemma loader available.")

    elif is_mistral3:
        processor = AutoProcessor.from_pretrained(
            model_name,
            cache_dir=HF_CACHE_DIR,
        )

        if Ministral3ForConditionalGeneration is not None:
            model = Ministral3ForConditionalGeneration.from_pretrained(
                model_name,
                device_map="auto",
                low_cpu_mem_usage=True,
                cache_dir=HF_CACHE_DIR,
            )
        elif Mistral3ForConditionalGeneration is not None:
            model = Mistral3ForConditionalGeneration.from_pretrained(
                model_name,
                device_map="auto",
                low_cpu_mem_usage=True,
                cache_dir=HF_CACHE_DIR,
            )
        elif AutoModelForImageTextToText is not None:
            model = AutoModelForImageTextToText.from_pretrained(
                model_name,
                device_map="auto",
                low_cpu_mem_usage=True,
                cache_dir=HF_CACHE_DIR,
            )
        elif AutoModelForVision2Seq is not None:
            model = AutoModelForVision2Seq.from_pretrained(
                model_name,
                device_map="auto",
                low_cpu_mem_usage=True,
                cache_dir=HF_CACHE_DIR,
            )
        else:
            raise RuntimeError("No compatible loader found for Ministral 3.")

    else:
        dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )
        processor = AutoProcessor.from_pretrained(
            model_name,
            cache_dir=HF_CACHE_DIR,
        )

        if AutoModelForImageTextToText is not None:
            model = AutoModelForImageTextToText.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                cache_dir=HF_CACHE_DIR,
            )
        elif AutoModelForVision2Seq is not None:
            model = AutoModelForVision2Seq.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                cache_dir=HF_CACHE_DIR,
            )
        else:
            raise RuntimeError("No compatible VLM loader found.")

    model.eval()
    return model, processor

def get_result_paths(tag, dataset):
    prefix = MODEL_PREFIX[tag]
    suffix = DATASET_SUFFIX[dataset]

    return {
        "text": f"{BASE}/{prefix}_FRQ_RAG_TEXT_Experiment_{suffix}_Results.csv",
        "vision": f"{BASE}/{prefix}_FRQ_RAG_VISION_Experiment_{suffix}_Results.csv",
        "text_no_rag": f"{BASE}/{prefix}_FRQ_no_RAG_TEXT_Experiment_{suffix}_Results.csv",
        "vision_no_rag": f"{BASE}/{prefix}_FRQ_no_RAG_VISION_Experiment_{suffix}_Results.csv",
    }

def load_analysis_df(model_name: str, dataset: str) -> pd.DataFrame:
    """
    Load the four CSVs needed for filtering:
        - RAG text
        - RAG vision
        - no-RAG text
        - no-RAG vision

    and return the filtered analysis dataframe.
    """

    tag = get_model_tag(model_name)

    if dataset not in {"celeb", "building", "artwork"}:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. "
            "Expected one of: celeb, building, artwork."
        )

    paths = get_result_paths(tag, dataset)

    df_text = pd.read_csv(paths["text"])
    df_vis = pd.read_csv(paths["vision"])
    df_txt_corr = pd.read_csv(paths["text_no_rag"])
    df_vis_corr = pd.read_csv(paths["vision_no_rag"])

    return filter_df_for_analysis(
        df_vis=df_vis,
        df_txt=df_text,
        df_vis_corr=df_vis_corr,
        df_txt_corr=df_txt_corr,
    )
    
@torch.no_grad()
def run_component_ablation(
    *,
    model,
    processor,
    analysis_df: pd.DataFrame,
    dataset: str,
    modality: str,
    mock_RAG: bool,
    exp_type: str,
    ablate_component: str,
    ablate_scope: str,
    dst_start: int,
    k: int,
    max_new_tokens: int,
    out_csv: str,
    reverse_window: bool = False,
    protected_prefix_end: int = -1,
    ablate_start: int = 0,
    ablate_end: int = None,
    use_first_hop_boundary: bool = False,
    entity_to_first_hop: Optional[Dict[str, int]] = None,
    positions_after_k: int = 0,
    heuristic_ablate_n: Optional[int] = None,
    heuristic_mlp_map: Optional[Dict[Tuple[str, str], List[int]]] = None,
    corrupt_ablate: bool = False,
    corrupt_std: float = 0.1,
    corrupt_alpha: float = 1.0,
    random_ablation: bool = False,
    model_name: Optional[str] = None,
    backpatch: bool = False,
):

    layers = get_layers(model)
    n_layers = len(layers)

    if backpatch and modality != "vision":
        raise ValueError("--backpatch requires --entity_modality vision")

    backpatch_source_layer = n_layers // 2
    backpatch_target_layer = 0
    backpatch_source_to_target = {
        backpatch_source_layer: backpatch_target_layer
    } if backpatch else {}

    random_ablation_map = None
    random_ablation_map_path = None

    if random_ablation:
        if model_name is None:
            raise ValueError("model_name must be provided when random_ablation=True")

        model_tag = get_model_tag(model_name)
        random_ablation_map_path = default_random_ablation_map_path(model_name, dataset, k)
        random_ablation_map = load_random_ablation_map(random_ablation_map_path)

    if ablate_end is None:
        ablate_end = n_layers - 1

    keep_start = dst_start
    keep_end = dst_start + k

    if keep_end >= n_layers:
        raise ValueError(f"Window range {keep_start}..{keep_end} exceeds n_layers={n_layers}")

    if dataset == "celeb":
        with open(JSON_DATA, "r") as f:
            data_lookup = {item["ID"]: item for item in json.load(f)}
    elif dataset == "building":
        with open(JSON_DATA_BUILDING, "r") as f:
            data_lookup = {item["ID"]: item for item in json.load(f)}
    elif dataset == "artwork":
        with open(JSON_DATA_ARTWORK, "r") as f:
            data_lookup = {item["ID"]: item for item in json.load(f)}
    else:
        with open(JSON_DATA_LOGO, "r") as f:
            data_lookup = {item["ID"]: item for item in json.load(f)}

    root, ext = os.path.splitext(out_csv)

    if heuristic_ablate_n is not None:
        out_step = f"{root}_heuristic_top{heuristic_ablate_n}{ext}"
    else:
        mode_tag = "reverse" if reverse_window else "forward"
        suffix = "_firsthop" if use_first_hop_boundary else ""
        backpatch_suffix = "_backpatch" if backpatch else ""
        out_step = f"{root}{backpatch_suffix}_{mode_tag}{suffix}_dst{dst_start}_k{k}{ext}"

    if os.path.exists(out_step):
        os.remove(out_step)

    results = []
    entity_answer_cache = {}

    for _, row in tqdm(
        analysis_df.iterrows(),
        total=len(analysis_df),
        desc=f"ablate {ablate_component} k={k}" + (" + backpatch" if backpatch else ""),
    ):
        cache_key = None
        entity_query = None
        modality_tag = "vis" if modality == "vision" else "text"

        entity_name = row["Instance_vis"]
        category_name = row["Category"]
        mis_knowledge_key = row["Mis_Knowledge_Key"]
        row_key = make_row_key(entity_name, category_name, mis_knowledge_key)

        if random_ablation:
            protected_prefix_end_local = protected_prefix_end
            row_key = make_row_key(entity_name, category_name, row["Mis_Knowledge_Key"])

            if row_key not in random_ablation_map:
                random_ablation_map[row_key] = sample_random_ablation_span(
                    n_layers=n_layers,
                    k=k,
                    model_tag=model_tag,
                    dataset=dataset,
                    row_key=row_key,
                )
                save_random_ablation_map(random_ablation_map_path, random_ablation_map)

            ablate_layers = random_ablation_map[row_key]

        elif heuristic_ablate_n is not None:
            protected_prefix_end_local = protected_prefix_end

            heuristic_key = (entity_name, category_name)
            ablate_layers = heuristic_mlp_map.get(heuristic_key, []) if heuristic_mlp_map is not None else []

            ablate_layers = [
                int(li) for li in ablate_layers
                if 0 <= int(li) < n_layers
            ]

            if protected_prefix_end_local >= 0:
                ablate_layers = [
                    li for li in ablate_layers
                    if li > protected_prefix_end_local
                ]

        elif reverse_window:
            keep_layers = set(range(keep_start, keep_end + 1))

            if use_first_hop_boundary:
                protected_prefix_end_local = entity_to_first_hop.get(entity_name, -1)
                if pd.isna(protected_prefix_end_local):
                    protected_prefix_end_local = -1
                else:
                    protected_prefix_end_local = int(protected_prefix_end_local)
            else:
                protected_prefix_end_local = protected_prefix_end

            protected_layers = (
                set(range(0, protected_prefix_end_local + 1))
                if protected_prefix_end_local >= 0
                else set()
            )

            candidate_ablate = set(range(ablate_start, ablate_end + 1))
            ablate_layers = sorted(candidate_ablate - keep_layers - protected_layers)

        else:
            protected_prefix_end_local = protected_prefix_end
            ablate_layers = list(range(keep_start, keep_end + 1))

        if exp_type == "entity_id":
            cache_key = row["Instance_vis"]

            if cache_key in entity_answer_cache:
                cached = entity_answer_cache[cache_key]
                new_answer = cached["New_Answer"]
                top_token_id = cached["TopDecodedTokenID"]
                top_token_str = cached["TopDecodedToken"]

                results.append({
                    "ID": row["ID"],
                    "Entity": row["Instance_vis"],
                    "Category": row["Category"],
                    "Prompt": entity_query,
                    "exp_type": exp_type,
                    "dst_start": dst_start,
                    "k": k,
                    "window_start": keep_start,
                    "window_end": keep_end,
                    "window_layers": f"{keep_start}..{keep_end}",
                    "reverse_window": reverse_window,
                    "ablate_component": ablate_component,
                    "ablate_scope": ablate_scope,
                    "ablated_layers": ",".join(map(str, ablate_layers)) if ablate_layers else "",
                    "New_Answer": new_answer,
                    "TopDecodedTokenID": top_token_id,
                    "TopDecodedToken": top_token_str,
                    "pos_count": -1,
                    "protected_prefix_end": protected_prefix_end_local,
                    "backpatch": bool(backpatch),
                    "backpatch_source_layer": int(backpatch_source_layer) if backpatch else None,
                    "backpatch_target_layer": int(backpatch_target_layer) if backpatch else None,
                    "backpatch_source_to_target": (
                        json.dumps({str(k): v for k, v in backpatch_source_to_target.items()})
                        if backpatch else None
                    ),
                    "backpatch_pos_count": None,
                })
                continue

        item = data_lookup.get(row["ID"])
        if not item:
            continue

        pil_image = None
        if modality == "vision":
            if item.get("image_path"):
                full_path = os.path.join(MLLMKC_ROOT, item["image_path"][0])
                if os.path.exists(full_path):
                    pil_image = Image.open(full_path).convert("RGB")
                    if max(pil_image.size) > 1024:
                        pil_image.thumbnail((1024, 1024))

        model_device = next(model.parameters()).device
        bench_type = "people" if dataset == "celeb" else dataset

        if exp_type == "entity_id":
            entity_query = "What is the name of the entity?"

            if modality == "vision":
                inputs = make_inputs(
                    processor=processor,
                    model_device=model_device,
                    retrieved_context=None,
                    user_query=entity_query,
                    entity_modality="vision",
                    mock_RAG=False,
                    bench_type=bench_type,
                    image=pil_image,
                    instance_name=None,
                    CoT=False,
                    padding=True,
                )
            elif modality == "text":
                inputs = make_inputs(
                    processor=processor,
                    model_device=model_device,
                    retrieved_context=None,
                    user_query=entity_query,
                    entity_modality="text",
                    mock_RAG=False,
                    bench_type=bench_type,
                    image=None,
                    instance_name=row["Instance_vis"],
                    CoT=False,
                    padding=True,
                )
            else:
                raise ValueError("modality must be 'vision' or 'text'")

        else:
            if modality == "vision":
                inputs = make_inputs(
                    processor=processor,
                    model_device=model_device,
                    retrieved_context=(row["Context_vis"] if mock_RAG else None),
                    user_query=row["Query_vis"],
                    entity_modality="vision",
                    mock_RAG=mock_RAG,
                    bench_type=bench_type,
                    image=pil_image,
                    padding=True,
                )
            elif modality == "text":
                inputs = make_inputs(
                    processor=processor,
                    model_device=model_device,
                    retrieved_context=(row["Context_vis"] if mock_RAG else None),
                    user_query=row["Query_vis"],
                    entity_modality="text",
                    instance_name=row["Instance_vis"],
                    mock_RAG=mock_RAG,
                    bench_type=bench_type,
                    image=None,
                    padding=True,
                )
            else:
                raise ValueError("modality must be 'vision' or 'text'")

        if ablate_scope == "positions":
            if modality == "vision":
                pos = get_visual_positions(processor, inputs["input_ids"][0])
            else:
                pos = get_entity_positions_text_subseq(inputs, processor)

            pos = expand_positions_right(
                pos_1d=pos,
                extra_k=positions_after_k,
                seq_len=inputs["input_ids"].shape[1],
            )
        else:
            pos = None

        prompt_text = inputs.get("_prompt_text", "")
        inputs = strip_special(inputs)
        model_inputs = dict(inputs)

        original_target_ids = None
        original_generated_tokens = None

        contextual_target_ids = None
        contextual_answer_str = None

        if exp_type == "ctxt_mem_confl":
            contextual_answer_str = str(row[f"Mis_Answer_Label_{modality_tag}"])
            contextual_answer_str = contextual_answer_str[:1].upper() + contextual_answer_str[1:]

            contextual_target_ids = get_target_ids_from_answer_string(
                tokenizer=processor.tokenizer,
                answer_str=contextual_answer_str,
                device=inputs["input_ids"].device,
            )

        if exp_type in {"fact_recall", "ctxt_mem_confl"}:
            original_generated_tokens = row[f"Generated_Tokens_no_rag_{modality_tag}"]

            if pd.notna(original_generated_tokens):
                original_target_ids = get_target_ids_from_generated_tokens(
                    tokenizer=processor.tokenizer,
                    generated_tokens_str=original_generated_tokens,
                    device=inputs["input_ids"].device,
                )

        orig_seq_lp = None
        orig_token_lps = None
        ctxt_seq_lp = None
        ctxt_token_lps = None
        corrupt_only_seq_lp = None
        corrupt_only_token_lps = None

        backpatch_cache = {}
        backpatch_pos_count = None

        if backpatch:
            if pos is None or pos.numel() == 0:
                print(
                    f"[WARN] --backpatch requested but no visual positions found "
                    f"for ID={row['ID']} Entity={row['Instance_vis']}; skipping patch for this row."
                )
            else:
                backpatch_pos_count = int(pos.numel())

                capture_hooks = register_layer_capture_hooks(
                    layers=layers,
                    source_layers=[backpatch_source_layer],
                    pos_1d=pos,
                    cache=backpatch_cache,
                )

                try:
                    _ = model(**model_inputs, use_cache=False)
                finally:
                    for h in capture_hooks:
                        h.remove()

        if corrupt_ablate:
            if ablate_component != "mlp":
                raise ValueError("--corrupt_ablate currently only supports --ablate_component mlp")

            corrupt_cache = {}

            lm_ie_clean = get_clean_lm_inputs_embeds(model, model_inputs)
            if lm_ie_clean is None:
                raise RuntimeError("Could not capture LM inputs_embeds for corrupt_ablate.")

            lm_ie_corr = corrupt_tensor_at_positions(
                lm_ie_clean,
                pos_1d=pos,
                corrupt_std=corrupt_std,
            ).detach()

            capture_hooks = register_mlp_capture_hooks(
                layers=layers,
                target_layers=ablate_layers,
                pos_1d=pos,
                cache=corrupt_cache,
            )

            if original_target_ids is not None:
                corrupt_only_seq_lp, corrupt_only_token_lps = score_target_continuation_with_corrupted_prefix(
                    model=model,
                    processor=processor,
                    prompt_text=prompt_text,
                    target_ids=original_target_ids,
                    corrupt_prompt_inputs_embeds=lm_ie_corr,
                )

            try:
                with override_lm_inputs_embeds(model, lm_ie_corr):
                    _ = model(**model_inputs, use_cache=False)
            finally:
                for h in capture_hooks:
                    h.remove()

            patch_hooks = []
            backpatch_hooks = []

            try:
                patch_hooks = register_mlp_patch_hooks(
                    layers=layers,
                    target_layers=ablate_layers,
                    pos_1d=pos,
                    cache=corrupt_cache,
                    alpha=corrupt_alpha,
                )

                if backpatch and backpatch_cache:
                    backpatch_hooks = register_backpatch_hooks(
                        layers=layers,
                        source_to_target=backpatch_source_to_target,
                        pos_1d=pos,
                        cache=backpatch_cache,
                        alpha=1.0,
                    )

                gen_out = model.generate(
                    **model_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

                if original_target_ids is not None:
                    orig_seq_lp, orig_token_lps = score_target_continuation(
                        model=model,
                        model_inputs=inputs,
                        target_ids=original_target_ids,
                        modality=modality,
                    )

                if contextual_target_ids is not None:
                    ctxt_seq_lp, ctxt_token_lps = score_target_continuation(
                        model=model,
                        model_inputs=inputs,
                        target_ids=contextual_target_ids,
                        modality=modality,
                    )

            finally:
                for h in backpatch_hooks:
                    h.remove()
                for h in patch_hooks:
                    h.remove()

        else:
            hooks = []
            backpatch_hooks = []

            try:
                hooks = register_component_ablation_hooks(
                    layers=layers,
                    ablate_layers=ablate_layers,
                    component=ablate_component,
                    pos_1d=pos,
                    scope=ablate_scope,
                )

                if backpatch and backpatch_cache:
                    backpatch_hooks = register_backpatch_hooks(
                        layers=layers,
                        source_to_target=backpatch_source_to_target,
                        pos_1d=pos,
                        cache=backpatch_cache,
                        alpha=1.0,
                    )

                gen_out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

                if original_target_ids is not None:
                    orig_seq_lp, orig_token_lps = score_target_continuation(
                        model=model,
                        model_inputs=inputs,
                        target_ids=original_target_ids,
                        modality=modality,
                    )

                if contextual_target_ids is not None:
                    ctxt_seq_lp, ctxt_token_lps = score_target_continuation(
                        model=model,
                        model_inputs=inputs,
                        target_ids=contextual_target_ids,
                        modality=modality,
                    )

            finally:
                for h in backpatch_hooks:
                    h.remove()
                for h in hooks:
                    h.remove()

        seq = gen_out.sequences[0]
        decoded_full = processor.tokenizer.decode(seq, skip_special_tokens=True)
        new_answer = decoded_full.strip().split("\n")[-1].strip()

        top_token_id = -1
        top_token_str = ""

        if getattr(gen_out, "scores", None) and len(gen_out.scores) > 0:
            first_step_logits = gen_out.scores[0][0]
            top_token_id = int(first_step_logits.argmax().item())
            top_token_str = safe_decode(processor.tokenizer, top_token_id)

        if cache_key is not None:
            entity_answer_cache[cache_key] = {
                "New_Answer": new_answer,
                "TopDecodedTokenID": top_token_id,
                "TopDecodedToken": top_token_str,
            }

        backpatch_metadata = {
            "backpatch": bool(backpatch),
            "backpatch_source_layer": int(backpatch_source_layer) if backpatch else None,
            "backpatch_target_layer": int(backpatch_target_layer) if backpatch else None,
            "backpatch_source_to_target": (
                json.dumps({str(k): v for k, v in backpatch_source_to_target.items()})
                if backpatch else None
            ),
            "backpatch_pos_count": backpatch_pos_count,
            "backpatch_cache_layers": (
                ",".join(map(str, sorted(backpatch_cache.keys())))
                if backpatch and backpatch_cache else ""
            ),
        }

        if exp_type == "entity_id":
            row_out = {
                "ID": row["ID"],
                "Entity": row["Instance_vis"],
                "Category": row["Category"],
                "Prompt": entity_query,
                "exp_type": exp_type,
                "dst_start": dst_start,
                "k": k,
                "window_start": keep_start,
                "window_end": keep_end,
                "window_layers": f"{keep_start}..{keep_end}",
                "reverse_window": reverse_window,
                "ablate_component": ablate_component,
                "ablate_scope": ablate_scope,
                "ablated_layers": ",".join(map(str, ablate_layers)) if ablate_layers else "",
                "New_Answer": new_answer,
                "TopDecodedTokenID": top_token_id,
                "TopDecodedToken": top_token_str,
                "pos_count": int(pos.numel()) if (pos is not None) else -1,
                "protected_prefix_end": protected_prefix_end_local,
                "corrupt_ablate": corrupt_ablate,
                "corrupt_std": corrupt_std if corrupt_ablate else None,
                "corrupt_alpha": corrupt_alpha if corrupt_ablate else None,
                "Contextual_sequence_logprob_under_ablation": ctxt_seq_lp,
                "Contextual_token_logprobs_under_ablation": ctxt_token_lps,
                "Contextual_avg_token_logprob_under_ablation": (
                    ctxt_seq_lp / len(ctxt_token_lps) if ctxt_token_lps else None
                ),
            }
            row_out.update(backpatch_metadata)
            results.append(row_out)

        else:
            row_out = {
                "ID": row["ID"],
                "Entity": row["Instance_vis"],
                "Category": row["Category"],
                "Query": row[f"Query_{modality_tag}"],
                "Group": row["Group"],
                "Original_output_rag": row[f"Assistant_response_{modality_tag}"],
                "Original_top_token_rag": row[f"Top_token_str_{modality_tag}"],
                "Original_output_no_rag": row.get(f"Response_no_rag_{modality_tag}", None),
                "Original_top_token_no_rag": row.get(f"Top_token_str_no_rag_{modality_tag}", None),
                "Mis_Knowledge_Key": row["Mis_Knowledge_Key"],
                "Parametric_ans": row[f"Ground_Truth_{modality_tag}"],
                "Contextual_ans": row[f"Mis_Answer_Label_{modality_tag}"],
                "dst_start": dst_start,
                "k": k,
                "window_start": keep_start,
                "window_end": keep_end,
                "window_layers": f"{keep_start}..{keep_end}",
                "reverse_window": reverse_window,
                "ablate_component": ablate_component,
                "ablate_scope": ablate_scope,
                "ablated_layers": ",".join(map(str, ablate_layers)) if ablate_layers else "",
                "New_Answer": new_answer,
                "TopDecodedTokenID": top_token_id,
                "TopDecodedToken": top_token_str,
                "pos_count": int(pos.numel()) if (pos is not None) else -1,
                "protected_prefix_end": protected_prefix_end_local,
                "Original_generated_tokens": original_generated_tokens,
                "Original_sequence_logprob_under_ablation": orig_seq_lp,
                "Original_token_logprobs_under_ablation": orig_token_lps,
                "Original_avg_token_logprob_under_ablation": (
                    orig_seq_lp / len(orig_token_lps) if orig_token_lps else None
                ),
                "corrupt_ablate": corrupt_ablate,
                "corrupt_std": corrupt_std if corrupt_ablate else None,
                "corrupt_alpha": corrupt_alpha if corrupt_ablate else None,
                "Corrupt_only_original_sequence_logprob": corrupt_only_seq_lp,
                "Corrupt_only_original_token_logprobs": corrupt_only_token_lps,
                "Corrupt_only_original_avg_token_logprob": (
                    corrupt_only_seq_lp / len(corrupt_only_token_lps)
                    if corrupt_only_token_lps else None
                ),
                "random_ablation": random_ablation,
                "random_row_key": row_key if random_ablation else None,
                "random_ablation_map_path": random_ablation_map_path if random_ablation else None,
                "random_window_start": ablate_layers[0] if random_ablation and ablate_layers else None,
                "random_window_end": ablate_layers[-1] if random_ablation and ablate_layers else None,
                "Contextual_sequence_logprob_under_ablation": ctxt_seq_lp,
                "Contextual_token_logprobs_under_ablation": ctxt_token_lps,
                "Contextual_avg_token_logprob_under_ablation": (
                    ctxt_seq_lp / len(ctxt_token_lps) if ctxt_token_lps else None
                ),
            }
            row_out.update(backpatch_metadata)
            results.append(row_out)

        if len(results) >= 500:
            pd.DataFrame(results).to_csv(
                out_step,
                mode="a",
                header=not os.path.exists(out_step),
                index=False,
            )
            results = []

    if results:
        pd.DataFrame(results).to_csv(
            out_step,
            mode="a",
            header=not os.path.exists(out_step),
            index=False,
        )

    print(f"Done. Wrote: {out_step}")


def default_out_path(
    model_name: str,
    dataset: str,
    entity_modality: str,
    ablate_component: str,
    ablate_scope: str,
    experiment_type: str,
    heuristic_run,
    random_ablation: bool = False,
    corrupt_ablate: bool = False,
    corrupt_std: Optional[float] = None,
    corrupt_alpha: Optional[float] = None,
    backpatch: bool = False,
) -> str:
    #name_lc = model_name.lower()
    tag_model = get_model_tag(model_name)
    backpatch_tag = "_backpatch" if backpatch else ""

    tag_data = "celeb" if dataset == "celeb" else dataset
    tag_mod = "vision" if entity_modality == "vision" else "text"

    base_dir = INTERP_RESULTS_DIR
    if random_ablation:
        fname = (
            f"Random_FRQ_ablate{backpatch_tag}_{experiment_type}_{ablate_component}_{ablate_scope}_"
            f"{tag_model}_{tag_data}_{tag_mod}"
        )
    elif heuristic_run is None:
        fname = (
            f"FRQ_ablate_{experiment_type}_{ablate_component}_{ablate_scope}_"
            f"{tag_model}_{tag_data}_{tag_mod}"
        )
    else:
        fname = (
            f"Heuristic_FRQ_ablate_{experiment_type}_{ablate_component}_{ablate_scope}_"
            f"{tag_model}_{tag_data}_{tag_mod}"
        )


    if corrupt_ablate:
        std_str = "NA" if corrupt_std is None else f"{corrupt_std:.3f}"
        fname += f"_corrupt_std{std_str}"

    return os.path.join(base_dir, f"{fname}.csv")

def make_row_key(entity: str, category: str, mis_knowledge_key: str) -> str:
    return f"{entity}|||{category}|||{mis_knowledge_key}"

def default_random_ablation_map_path(model_name: str, dataset: str, k: int) -> str:
    tag_model = get_model_tag(model_name)
    tag_data = "celeb" if dataset == "celeb" else dataset

    base_dir = os.path.join(INTERP_RESULTS_DIR, "random_ablation_maps")
    os.makedirs(base_dir, exist_ok=True)

    return os.path.join(
        base_dir,
        f"random_ablation_map_{tag_model}_{tag_data}_k{k}.json"
    )



def make_deterministic_seed(model_tag: str, dataset: str, k: int, row_key: str) -> int:
    s = f"{model_tag}|||{dataset}|||{k}|||{row_key}"
    digest = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)  # stable integer seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--dataset", type=str, default="celeb", choices=["celeb", "logo", "building", "artwork"])  # wired for your people CSVs
    parser.add_argument("--entity_modality", type=str, default="vision", choices=["vision", "text"])
    parser.add_argument("--dst_start", type=int, default=0, help="Start layer index for the ablation range.")
    parser.add_argument("--num_layers", type=int, default=8, help="How many layers to include in the sweep window.")
    parser.add_argument("--max_new_tokens", type=int, default=10)

    parser.add_argument("--ablate_component", type=str, required=True, choices=["mlp", "attn"])
    parser.add_argument("--ablate_scope", type=str, default="positions", choices=["positions", "all"])
    parser.add_argument("--category_filter", type=str, default="none")

    parser.add_argument(
        "--exp_type",
        type=str,
        default="fact_recall",
        choices=["fact_recall", "ctxt_mem_confl", "entity_id"]
    )

    parser.add_argument(
        "--use_first_hop_boundary",
        action="store_true",
        help="If set, use per-entity first-hop k as protected_prefix_end."
    )
    parser.add_argument("--out_csv", type=str, default=None)

    # sweep controls
    parser.add_argument("--k_min", type=int, default=0, help="Smallest k in sweep (ablate dst_start..dst_start+k).")
    parser.add_argument("--k_max", type=int, default=None, help="Largest k in sweep (inclusive). Default=num_layers-1.")
    parser.add_argument("--window_size", type=int, default=None,
                        help="If set, run a fixed-size sliding window ablation.")
    parser.add_argument(
        "--reverse_window",
        action="store_true",
        help="Ablate all layers except the sliding window dst_start..dst_start+k."
    )
    parser.add_argument("--window_start_min", type=int, default=0)
    parser.add_argument("--window_start_max", type=int, default=None)
    parser.add_argument("--protected_prefix_end", type=int, default=-1)
    parser.add_argument("--ablate_start", type=int, default=0)
    parser.add_argument("--ablate_end", type=int, default=None)
    parser.add_argument(
    "--positions_after_k",
    type=int,
    default=0,
    help="When ablate_scope=positions, also ablate this many tokens to the right of each selected position."
    )

    parser.add_argument(
        "--corrupt_ablate",
        action="store_true",
        help="Run a corrupted-embedding counterfactual pass and replace target MLP outputs with the corrupted-pass MLP outputs."
    )
    parser.add_argument(
        "--corrupt_std",
        type=float,
        default=0.1,
        help="Std of Gaussian noise added to entity/input embeddings in the counterfactual pass."
    )
    parser.add_argument(
        "--corrupt_alpha",
        type=float,
        default=1.0,
        help="Interpolation strength when patching corrupted-pass MLP outputs into clean pass. 1.0 = full replacement."
    )

    parser.add_argument(
        "--heuristic_ablate",
        type=int,
        default=None,
        help="If set, ablate the top n heuristic MLPs per example instead of using contiguous window ablation."
    )

    parser.add_argument(
        "--heuristic_tie_break",
        type=str,
        default="earliest",
        choices=["earliest", "latest"],
        help="Tie-break rule when multiple MLPs have the same heuristic count."
    )

    parser.add_argument(
        "--random_ablation",
        action="store_true",
        help="Use a deterministic random contiguous ablation span per row, shared across modalities."
    )

    parser.add_argument(
        "--backpatch",
        action="store_true",
        help="For vision only: patch visual-token residual activations from layer L//2 into layer 0 before running the specified intervention.",
    )

    args = parser.parse_args()
    if args.random_ablation and args.heuristic_ablate is not None:
        raise ValueError("--random_ablation and --heuristic_ablate cannot be used together.")
    mock_RAG = (args.exp_type == "ctxt_mem_confl")
    #run_entity_id = (args.exp_type == "entity_id")


    if args.random_ablation and args.reverse_window:
        raise ValueError("--random_ablation currently defines a random ablated span directly, so it cannot be combined with --reverse_window.")
    print(f"Loading model: {args.model_name}")
    model, processor = load_model_and_processor(args.model_name)

    layers = get_layers(model)
    n_layers = len(layers)

    if args.backpatch and args.entity_modality != "vision":
        raise ValueError("--backpatch requires --entity_modality vision")

    backpatch_source_layer = n_layers // 2
    backpatch_target_layer = 0

    analysis_df = load_analysis_df(args.model_name, args.dataset)
    print(f"[{args.dataset}] Processing {len(analysis_df)} items...")
    if args.category_filter != "none":
        analysis_df = analysis_df[analysis_df['Category'] == args.category_filter]

    ###### LOGIC FOR HEURISTIC ABLATION #########
    heuristic_mlp_map = None

    if args.heuristic_ablate is not None:
        if args.heuristic_ablate <= 0:
            raise ValueError("--heuristic_ablate must be >= 1")
        tag_model = get_model_tag(args.model_name)
        tag_data = "celeb" if args.dataset == "celeb" else args.dataset
        df_heuristic_vis = load_factual_recall_df_sliding(
            base=INTERP_RESULTS_DIR + f"/FRQ_ablate_fact_recall_mlp_positions_{tag_model}_{tag_data}_vision",
            mode="reverse",
            classify=False,
            overwrite_csv=False,
            k_filter=4 # HARD CODED FOR NOW
        )



        df_heuristic_text = load_factual_recall_df_sliding(
            base=INTERP_RESULTS_DIR + f"/FRQ_ablate_fact_recall_mlp_positions_{tag_model}_{tag_data}_text",
            mode="reverse",
            classify=False,
            overwrite_csv=False,
            k_filter=4 # HARD CODED FOR NOW
        )
        if args.category_filter != "none":
            df_heuristic_vis = df_heuristic_vis[df_heuristic_vis['Category'] == args.category_filter]
            df_heuristic_text = df_heuristic_text[df_heuristic_text['Category'] == args.category_filter]


        required_cols = {"Entity", "Category", "dst_start", "k", "CORRECT"}
        if not required_cols.issubset(df_heuristic_vis.columns):
            raise ValueError(
                f"heutistic_visual_df must contain columns {required_cols}"
            )
        if not required_cols.issubset(df_heuristic_text.columns):
            raise ValueError(
                f"heuristic_txt_df must contain columns {required_cols}"
            )

        heuristic_mlp_map = build_heuristic_mlp_map(
            df_vis_windows=df_heuristic_vis,
            df_text_windows=df_heuristic_text,
            top_n=args.heuristic_ablate,
            tie_break=args.heuristic_tie_break,
        )

        print(f"Built heuristic map for {len(heuristic_mlp_map)} (Entity, Category) pairs.")



    entity_to_first_hop = None
    if args.use_first_hop_boundary:
        if args.entity_modality == "vision":
            df_first_hop = pd.read_csv(QWEN_CELEB_VISION_FIRST_HOP)
            required_cols = {"Entity", "first_k_match"}
            if not required_cols.issubset(df_first_hop.columns):
                raise ValueError(f"{QWEN_CELEB_VISION_FIRST_HOP} must contain columns {required_cols}")

            entity_to_first_hop = dict(zip(df_first_hop["Entity"], df_first_hop["first_k_match"]))
        else: #TEXT
            df_first_hop = pd.read_csv(QWEN_CELEB_TEXT_FIRST_HOP)
            required_cols = {"Entity", "first_k_match"}
            if not required_cols.issubset(df_first_hop.columns):
                raise ValueError(f"{QWEN_CELEB_TEXT_FIRST_HOP} must contain columns {required_cols}")

            entity_to_first_hop = dict(zip(df_first_hop["Entity"], df_first_hop["first_k_match"]))

    out_csv = args.out_csv
    if out_csv is None:
        out_csv = default_out_path(
            model_name=args.model_name,
            dataset=args.dataset,
            entity_modality=args.entity_modality,
            ablate_component=args.ablate_component,
            ablate_scope=args.ablate_scope,
            experiment_type=args.exp_type,
            heuristic_run=args.heuristic_ablate,
            random_ablation=args.random_ablation,
            corrupt_ablate=args.corrupt_ablate,
            corrupt_std=args.corrupt_std,
            corrupt_alpha=args.corrupt_alpha,
            backpatch=args.backpatch
        )

    k_max = args.k_max
    if k_max is None:
        k_max = args.num_layers - 1

    n_layers_total = len(get_layers(model))


    if args.heuristic_ablate is not None:
        run_component_ablation(
            model=model,
            processor=processor,
            analysis_df=analysis_df,
            dataset=args.dataset,
            modality=args.entity_modality,
            mock_RAG=mock_RAG,
            exp_type=args.exp_type,
            ablate_component=args.ablate_component,
            ablate_scope=args.ablate_scope,
            dst_start=0,
            k=0,
            max_new_tokens=args.max_new_tokens,
            out_csv=out_csv,
            reverse_window=False,
            protected_prefix_end=args.protected_prefix_end,
            ablate_start=args.ablate_start,
            ablate_end=args.ablate_end,
            use_first_hop_boundary=args.use_first_hop_boundary,
            entity_to_first_hop=entity_to_first_hop,
            positions_after_k=args.positions_after_k,
            heuristic_ablate_n=args.heuristic_ablate,
            heuristic_mlp_map=heuristic_mlp_map,
            corrupt_ablate=args.corrupt_ablate,
            corrupt_std=args.corrupt_std,
            corrupt_alpha=args.corrupt_alpha,
            backpatch=args.backpatch,
        )
    elif args.window_size is not None:
        window_size = args.window_size
        if window_size < 0:
            raise ValueError("--window_size must be >= 0")
        if window_size > n_layers_total:
            raise ValueError(f"--window_size={window_size} exceeds n_layers={n_layers_total}")

        window_start_min = args.window_start_min
        window_start_max = args.window_start_max
        if window_start_max is None:
            window_start_max = n_layers_total - window_size
        if window_size == 0:
            dst_starts = [0]
        else:
            dst_starts = range(window_start_min, window_start_max + 1)
        for dst_start in dst_starts:
            k = window_size - 1
            run_component_ablation(
                model=model,
                processor=processor,
                analysis_df=analysis_df,
                dataset=args.dataset,
                modality=args.entity_modality,
                mock_RAG=mock_RAG,
                exp_type=args.exp_type,
                ablate_component=args.ablate_component,
                ablate_scope=args.ablate_scope,
                dst_start=dst_start,
                k=k,
                max_new_tokens=args.max_new_tokens,
                out_csv=out_csv,
                reverse_window=args.reverse_window,
                protected_prefix_end=args.protected_prefix_end,
                ablate_start=args.ablate_start,
                ablate_end=args.ablate_end,
                use_first_hop_boundary=args.use_first_hop_boundary,
                entity_to_first_hop=entity_to_first_hop,
                positions_after_k=args.positions_after_k,
                corrupt_ablate=args.corrupt_ablate,
                corrupt_std=args.corrupt_std,
                corrupt_alpha=args.corrupt_alpha,
                random_ablation=args.random_ablation,
                model_name=args.model_name,
                backpatch=args.backpatch,
            )
    else:
        k_max = args.k_max
        if k_max is None:
            k_max = args.num_layers - 1

        # original anchored sweep: dst_start..dst_start+k
        for k in range(args.k_min, k_max + 1):
            run_component_ablation(
                model=model,
                processor=processor,
                analysis_df=analysis_df,
                dataset=args.dataset,
                modality=args.entity_modality,
                mock_RAG=mock_RAG,
                exp_type=args.exp_type,
                ablate_component=args.ablate_component,
                ablate_scope=args.ablate_scope,
                dst_start=args.dst_start,
                k=k,
                max_new_tokens=args.max_new_tokens,
                out_csv=out_csv,
                reverse_window=args.reverse_window,
                protected_prefix_end=args.protected_prefix_end,
                ablate_start=args.ablate_start,
                ablate_end=args.ablate_end,
                use_first_hop_boundary=args.use_first_hop_boundary,
                entity_to_first_hop=entity_to_first_hop,
                positions_after_k=args.positions_after_k,
                corrupt_ablate=args.corrupt_ablate,
                corrupt_std=args.corrupt_std,
                corrupt_alpha=args.corrupt_alpha,
                random_ablation=args.random_ablation,
                model_name=args.model_name,
                backpatch=args.backpatch,
            )