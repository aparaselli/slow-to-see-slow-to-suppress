import os
import re
import ast
import json
import glob
import argparse
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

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

MLLMKC_ROOT = DATA_ROOT
CORRUPTION_RESULTS_DIR = INTERP_RESULTS_DIR

# -------------------------
# Dataset/result paths
# -------------------------

# People / celeb
QWEN_CELEB_VIS_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_VISION_Experiment_People_Results.csv"
QWEN_CELEB_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_TEXT_Experiment_People_Results.csv"
GEMMA_CELEB_VIS_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_VISION_Experiment_People_Results.csv"
GEMMA_CELEB_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_TEXT_Experiment_People_Results.csv"
MISTRAL_CELEB_VIS_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_VISION_Experiment_People_Results.csv"
MISTRAL_CELEB_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_TEXT_Experiment_People_Results.csv"

QWEN_CELEB_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
QWEN_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_VISION_Experiment_People_Results.csv"
GEMMA_CELEB_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
GEMMA_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_VISION_Experiment_People_Results.csv"
MISTRAL_CELEB_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
MISTRAL_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_VISION_Experiment_People_Results.csv"

JSON_DATA_PEOPLE = DATA_ROOT + "/people_knowledge_expanded.json"

# Logo
QWEN_LOGO_VIS_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_VISION_Experiment_Logo_Results.csv"
QWEN_LOGO_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_TEXT_Experiment_Logo_Results.csv"
GEMMA_LOGO_VIS_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_VISION_Experiment_Logo_Results.csv"
GEMMA_LOGO_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_TEXT_Experiment_Logo_Results.csv"

QWEN_LOGO_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_TEXT_Experiment_Logo_Results.csv"
QWEN_LOGO_NO_RAG_VISION_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_VISION_Experiment_Logo_Results.csv"
GEMMA_LOGO_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_TEXT_Experiment_Logo_Results.csv"
GEMMA_LOGO_NO_RAG_VISION_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_VISION_Experiment_Logo_Results.csv"

JSON_DATA_LOGO = DATA_ROOT + "/logo_knowledge.json"

# Building
QWEN_BUILDING_VIS_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_VISION_Experiment_building_Results.csv"
QWEN_BUILDING_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_TEXT_Experiment_building_Results.csv"
QWEN_BUILDING_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_TEXT_Experiment_building_Results.csv"
QWEN_BUILDING_NO_RAG_VISION_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_VISION_Experiment_building_Results.csv"

GEMMA_BUILDING_VIS_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_VISION_Experiment_building_Results.csv"
GEMMA_BUILDING_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_TEXT_Experiment_building_Results.csv"
GEMMA_BUILDING_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_TEXT_Experiment_building_Results.csv"
GEMMA_BUILDING_NO_RAG_VISION_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_VISION_Experiment_building_Results.csv"

MISTRAL_BUILDING_VIS_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_VISION_Experiment_building_Results.csv"
MISTRAL_BUILDING_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_TEXT_Experiment_building_Results.csv"
MISTRAL_BUILDING_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_TEXT_Experiment_building_Results.csv"
MISTRAL_BUILDING_NO_RAG_VISION_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_VISION_Experiment_building_Results.csv"

JSON_DATA_BUILDING = DATA_ROOT + "/building_knowledge.json"

# Artwork
QWEN_ARTWORK_VIS_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_VISION_Experiment_artwork_Results.csv"
QWEN_ARTWORK_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_TEXT_Experiment_artwork_Results.csv"
QWEN_ARTWORK_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_TEXT_Experiment_artwork_Results.csv"
QWEN_ARTWORK_NO_RAG_VISION_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_VISION_Experiment_artwork_Results.csv"

GEMMA_ARTWORK_VIS_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_VISION_Experiment_artwork_Results.csv"
GEMMA_ARTWORK_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_TEXT_Experiment_artwork_Results.csv"
GEMMA_ARTWORK_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_TEXT_Experiment_artwork_Results.csv"
GEMMA_ARTWORK_NO_RAG_VISION_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_VISION_Experiment_artwork_Results.csv"

MISTRAL_ARTWORK_VIS_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_VISION_Experiment_artwork_Results.csv"
MISTRAL_ARTWORK_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_TEXT_Experiment_artwork_Results.csv"
MISTRAL_ARTWORK_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_TEXT_Experiment_artwork_Results.csv"
MISTRAL_ARTWORK_NO_RAG_VISION_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_VISION_Experiment_artwork_Results.csv"

JSON_DATA_ARTWORK = DATA_ROOT + "/artwork_knowledge.json"


DATASET_INFO = {
    "celeb": {
        "exp": "People",
    },
    "building": {
        "exp": "building",
    },
    "artwork": {
        "exp": "artwork",
    },
    "logo": {
        "exp": "Logo",
    },
}
MODEL_PREFIX = {
    "Qwen7B": "Qwen",
    "Qwen32B": "Qwen32B",
    "Qwen72B": "Qwen72B",
    "Gemma12B": "Gemma",
    "Gemma27B": "Gemma27B",
    "Mistral3": "Mistral3",
}
def str2bool(v):
    if isinstance(v, bool):
        return v

    if v.lower() in ("yes", "true", "t", "1", "y"):
        return True

    if v.lower() in ("no", "false", "f", "0", "n"):
        return False

    raise argparse.ArgumentTypeError(
        "Boolean value expected. Use true/false."
    )

def build_entity_to_target_block_mask(seq_len, entity_positions, target_positions, device, dtype):
    entity_positions = entity_positions.to(device)
    target_positions = target_positions.to(device)

    entity_positions = entity_positions[(entity_positions >= 0) & (entity_positions < seq_len)]
    target_positions = target_positions[(target_positions >= 0) & (target_positions < seq_len)]

    mask_bool = torch.zeros((seq_len, seq_len), device=device, dtype=torch.bool)

    if entity_positions.numel() > 0 and target_positions.numel() > 0:
        rows = entity_positions[:, None]
        cols = target_positions[None, :]
        mask_bool[rows, cols] = True

    mask = torch.zeros((seq_len, seq_len), device=device, dtype=dtype)
    mask = mask.masked_fill(mask_bool, torch.finfo(dtype).min)

    return mask[None, None, :, :].clone().contiguous()



# -------------------------
# Helpers
# -------------------------

def unwrap_image_features(x):
    if isinstance(x, tuple):
        return x[0]
    if hasattr(x, "last_hidden_state"):
        return x.last_hidden_state
    if hasattr(x, "hidden_states") and x.hidden_states is not None:
        return x.hidden_states[-1]
    return x

def get_model_tag(model_name: str) -> str:
    name = model_name.lower()

    if "qwen2.5-vl-32b" in name:
        return "Qwen32B"

    if "qwen2.5-vl-7b" in name:
        return "Qwen7B"

    if "gemma-3-27b" in name:
        return "Gemma27B"

    if "gemma-3-12b" in name:
        return "Gemma12B"

    if (
        "ministral-3" in name
        or "ministral3" in name
        or "mistral-3" in name
        or "mistral3" in name
    ):
        return "Mistral3"

    if "internvl" in name:
        return "InternVL"

    # Fallback
    return model_name.replace("/", "_")


def strip_special(d: Dict) -> Dict:
    return {k: v for k, v in d.items() if not str(k).startswith("_")}


def safe_decode(tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode([int(token_id)])
    except Exception:
        return ""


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


def get_attn_module(layer):
    for name in ["self_attn", "attn", "attention"]:
        if hasattr(layer, name):
            return getattr(layer, name)
    raise AttributeError(f"Layer has no attention module: {type(layer)}")


def get_mlp_module(layer):
    for name in ["mlp", "feed_forward", "ffn"]:
        if hasattr(layer, name):
            return getattr(layer, name)
    raise AttributeError(f"Layer has no MLP module: {type(layer)}")


def _find_subseq(haystack: List[int], needle: List[int]):
    if len(needle) == 0:
        return None
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i:i + len(needle)] == needle:
            return i, i + len(needle)
    return None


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
        "<image_soft_token>",
        "<start_of_image>",
        "<end_of_image>",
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

    return mask.nonzero(as_tuple=False).view(-1).long()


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

    left_ids = tok("Entity:", add_special_tokens=False)["input_ids"]
    right_ids = tok("\nQuery:", add_special_tokens=False)["input_ids"]

    left_loc = _find_subseq(full_ids, left_ids)
    if left_loc is None:
        left_ids = tok("Entity: ", add_special_tokens=False)["input_ids"]
        left_loc = _find_subseq(full_ids, left_ids)
    if left_loc is None:
        return torch.empty(0, dtype=torch.long, device=device)

    search_start = left_loc[1]

    right_loc = None
    for i in range(search_start, len(full_ids) - len(right_ids) + 1):
        if full_ids[i:i + len(right_ids)] == right_ids:
            right_loc = (i, i + len(right_ids))
            break

    if right_loc is None:
        alt_right_ids = tok("Query:", add_special_tokens=False)["input_ids"]
        for i in range(search_start, len(full_ids) - len(alt_right_ids) + 1):
            if full_ids[i:i + len(alt_right_ids)] == alt_right_ids:
                right_loc = (i, i + len(alt_right_ids))
                break

    if right_loc is None or right_loc[0] <= search_start:
        return torch.empty(0, dtype=torch.long, device=device)

    return torch.arange(search_start, right_loc[0], device=device, dtype=torch.long)


def get_target_ids_from_generated_tokens(tokenizer, generated_tokens_str, device):
    toks = ast.literal_eval(generated_tokens_str)
    ids = []
    for tok in toks:
        tok_id = tokenizer.convert_tokens_to_ids(tok)
        if tok_id is None or tok_id == tokenizer.unk_token_id:
            piece_ids = tokenizer(tok, add_special_tokens=False)["input_ids"]
            ids.extend(piece_ids)
        else:
            ids.append(int(tok_id))
    return torch.tensor([ids], dtype=torch.long, device=device)


def get_target_ids_from_answer_string(tokenizer, answer_str, device):
    if pd.isna(answer_str) or str(answer_str).strip() == "":
        return None
    return tokenizer(
        str(answer_str).strip(),
        add_special_tokens=False,
        return_tensors="pt"
    )["input_ids"].to(device)

def project_image_features_if_needed(model, image_embeds, target_dim, image_sizes=None):
    if image_embeds.shape[-1] == target_dim:
        return image_embeds

    candidate_projectors = [
        "model.multi_modal_projector",
        "multi_modal_projector",
        "model.mm_projector",
        "mm_projector",
    ]

    for path in candidate_projectors:
        obj = model
        ok = True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if not ok:
            continue

        try:
            if image_sizes is not None:
                projected = obj(image_embeds, image_sizes=image_sizes)
            else:
                projected = obj(image_embeds)

            projected = unwrap_image_features(projected)

            if projected.dim() == 3:
                projected = projected.reshape(-1, projected.shape[-1])

            if projected.shape[-1] == target_dim:
                print(f"[DEBUG] projected image embeds using {path}", flush=True)
                return projected
        except Exception as e:
            print(f"[DEBUG] projector {path} failed: {type(e).__name__}: {e}", flush=True)

    raise RuntimeError(
        f"Image embeds dim {image_embeds.shape[-1]} does not match LM dim {target_dim}, "
        f"and no usable projector was found."
    )

@torch.no_grad()
def score_target_continuation(model, model_inputs, target_ids, modality):
    device = target_ids.device

    # Raw input_ids path. Needed for Gemma + backpatch vision.
    if "input_ids" in model_inputs:
        clean_inputs = strip_special(model_inputs)

        input_ids = clean_inputs["input_ids"]
        input_device = input_ids.device
        prompt_len = input_ids.shape[1]

        target_ids = target_ids.to(device=input_device, dtype=torch.long)
        if target_ids.dim() == 1:
            target_ids = target_ids.view(1, -1)

        target_len = target_ids.shape[1]

        full_inputs = dict(clean_inputs)

        full_inputs["input_ids"] = torch.cat(
            [input_ids, target_ids],
            dim=1,
        )

        for k, v in list(clean_inputs.items()):
            if not torch.is_tensor(v):
                continue

            if k == "input_ids":
                continue

            if (
                v.dim() == 2
                and v.shape[0] == input_ids.shape[0]
                and v.shape[1] == prompt_len
            ):
                if k == "attention_mask":
                    pad = torch.ones(
                        (v.shape[0], target_len),
                        dtype=v.dtype,
                        device=v.device,
                    )
                elif k == "token_type_ids":
                    pad = torch.zeros(
                        (v.shape[0], target_len),
                        dtype=v.dtype,
                        device=v.device,
                    )
                else:
                    pad = torch.zeros(
                        (v.shape[0], target_len),
                        dtype=v.dtype,
                        device=v.device,
                    )

                full_inputs[k] = torch.cat([v, pad], dim=1)

        full_inputs.pop("position_ids", None)
        full_inputs.pop("cache_position", None)

        outputs = model(**full_inputs, use_cache=False)
        logits = outputs.logits

        T = target_ids.shape[1]
        pred_logits = logits[:, prompt_len - 1: prompt_len - 1 + T, :]

        logprobs = F.log_softmax(pred_logits.float(), dim=-1)
        token_logprobs = logprobs.gather(
            dim=-1,
            index=target_ids.to(logprobs.device).unsqueeze(-1),
        ).squeeze(-1)

        seq_logprob = token_logprobs.sum().item()
        return seq_logprob, token_logprobs[0].detach().float().cpu().tolist()

    # Cached inputs_embeds path. Used for non-backpatch vision SDPA path.
    if modality == "vision":
        assert "inputs_embeds" in model_inputs, \
            "Vision inputs must be cached to inputs_embeds for SDPA path"

        prompt_embeds = model_inputs["inputs_embeds"]
        prompt_attention_mask = model_inputs["attention_mask"]
        prompt_len = prompt_embeds.shape[1]

        lm = get_language_model(model)
        embed_layer = lm.get_input_embeddings()
        lm_head = model.get_output_embeddings()

        target_embeds = embed_layer(target_ids.to(device))
        full_inputs_embeds = torch.cat([prompt_embeds, target_embeds], dim=1)

        full_attention_mask = torch.cat(
            [prompt_attention_mask, torch.ones_like(target_ids, device=device)],
            dim=1,
        )

        outputs = lm(
            inputs_embeds=full_inputs_embeds,
            attention_mask=full_attention_mask,
            use_cache=False,
        )

        hidden_states = outputs.last_hidden_state
        logits = lm_head(hidden_states)

        T = target_ids.shape[1]
        pred_logits = logits[:, prompt_len - 1: prompt_len - 1 + T, :]
        logprobs = F.log_softmax(pred_logits.float(), dim=-1)
        token_logprobs = logprobs.gather(
            dim=-1,
            index=target_ids.to(logprobs.device).unsqueeze(-1),
        ).squeeze(-1)

        seq_logprob = token_logprobs.sum().item()
        return seq_logprob, token_logprobs[0].detach().float().cpu().tolist()

    raise ValueError("model_inputs must contain either input_ids or inputs_embeds")

@torch.no_grad()
def convert_vision_inputs_to_cached_embeds(model, model_inputs, processor):
    if "pixel_values" not in model_inputs:
        return model_inputs

    input_ids = model_inputs["input_ids"]
    attention_mask = model_inputs["attention_mask"]

    embed_layer = get_language_model(model).get_input_embeddings()
    inputs_embeds = embed_layer(input_ids).clone()

    # -------------------------
    # Qwen path
    # -------------------------
    if "image_grid_thw" in model_inputs:
        image_embeds = model.get_image_features(
            model_inputs["pixel_values"],
            model_inputs["image_grid_thw"],
        )

        if isinstance(image_embeds, tuple):
            image_embeds = image_embeds[0]

        image_token_id = model.config.image_token_id
        image_mask = input_ids == image_token_id

    # -------------------------
    # Mistral3 / Ministral3 path
    # -------------------------
    elif "image_sizes" in model_inputs:
        image_embeds = model.get_image_features(
            pixel_values=model_inputs["pixel_values"],
            image_sizes=model_inputs["image_sizes"],
        )

        image_embeds = unwrap_image_features(image_embeds)

        if image_embeds.dim() == 3:
            image_embeds = image_embeds.reshape(-1, image_embeds.shape[-1])

        image_token_id = getattr(model.config, "image_token_index", None)
        if image_token_id is None:
            image_token_id = getattr(model.config, "image_token_id", None)
        if image_token_id is None:
            image_token_id = processor.tokenizer.convert_tokens_to_ids("[IMG]")

        image_mask = input_ids == image_token_id

    # -------------------------
    # Gemma path
    # -------------------------
    else:
        image_embeds = model.get_image_features(
            pixel_values=model_inputs["pixel_values"]
        )

        if isinstance(image_embeds, tuple):
            image_embeds = image_embeds[0]

        if image_embeds.dim() == 3:
            image_embeds = image_embeds.reshape(-1, image_embeds.shape[-1])

        image_token_id = getattr(model.config, "image_token_index", None)
        if image_token_id is None:
            image_token_id = getattr(model.config, "image_token_id", None)
        if image_token_id is None:
            raise ValueError("Could not find Gemma image token id on model.config")

        image_mask = input_ids == image_token_id



    n_img_tokens = image_mask.sum().item()

    # For Mistral3, get_image_features returns pre-projector vision features:
    # e.g. [5476, 1024], while image token slots are [1369, 4096].
    # The multimodal projector handles the 4-patch merging, so project first.
    image_embeds = project_image_features_if_needed(
        model=model,
        image_embeds=image_embeds,
        target_dim=inputs_embeds.shape[-1],
        image_sizes=model_inputs.get("image_sizes", None),
    )

    if image_embeds.dim() == 3:
        image_embeds = image_embeds.reshape(-1, image_embeds.shape[-1])

    if image_embeds.shape[0] != n_img_tokens:
        raise AssertionError(
            f"Image token / feature mismatch after projection: "
            f"tokens={n_img_tokens}, embeds={tuple(image_embeds.shape)}"
        )

    inputs_embeds[image_mask] = image_embeds.to(
        device=inputs_embeds.device,
        dtype=inputs_embeds.dtype,
    )

    cached_inputs = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
    }

    if "position_ids" in model_inputs:
        cached_inputs["position_ids"] = model_inputs["position_ids"]

    return cached_inputs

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
            raise RuntimeError("Gemma requested but no loader available.")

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
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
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
                attn_implementation="sdpa",#attn_implementation="sdpa",
                cache_dir=HF_CACHE_DIR,
            )
        elif AutoModelForVision2Seq is not None:
            model = AutoModelForVision2Seq.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",#attn_implementation="sdpa",
                cache_dir=HF_CACHE_DIR,
            )
        else:
            raise RuntimeError("No compatible VLM loader found.")

    model.eval()
    model.config.use_cache = False
    if hasattr(model, "generation_config"):
        model.generation_config.use_cache = False
    return model, processor


def load_analysis_df(model_name: str, dataset: str) -> pd.DataFrame:
    model_tag = get_model_tag(model_name)

    if model_tag not in MODEL_PREFIX:
        raise ValueError(f"Unsupported model: {model_tag}")

    if dataset not in DATASET_INFO:
        raise ValueError(f"Unsupported dataset: {dataset}")

    prefix = MODEL_PREFIX[model_tag]
    exp = DATASET_INFO[dataset]["exp"]

    base = RESULTS_DIR

    df_text = pd.read_csv(
        f"{base}/{prefix}_FRQ_RAG_TEXT_Experiment_{exp}_Results.csv"
    )

    df_vis = pd.read_csv(
        f"{base}/{prefix}_FRQ_RAG_VISION_Experiment_{exp}_Results.csv"
    )

    df_txt_corr = pd.read_csv(
        f"{base}/{prefix}_FRQ_no_RAG_TEXT_Experiment_{exp}_Results.csv"
    )

    df_vis_corr = pd.read_csv(
        f"{base}/{prefix}_FRQ_no_RAG_VISION_Experiment_{exp}_Results.csv"
    )

    return filter_df_for_analysis(
        df_vis,
        df_text,
        df_vis_corr,
        df_txt_corr,
    )

def load_data_lookup(dataset: str) -> Dict:
    if dataset == "celeb":
        path = JSON_DATA_PEOPLE
    elif dataset == "logo":
        path = JSON_DATA_LOGO
    elif dataset == "building":
        path = JSON_DATA_BUILDING
    elif dataset == "artwork":
        path = JSON_DATA_ARTWORK
    else:
        raise ValueError(dataset)

    with open(path, "r") as f:
        data = json.load(f)
    return {item["ID"]: item for item in data}


# -------------------------
# Attention-blocking logic
# -------------------------

class AttentionBlockContext:
    def __init__(self):
        self.entity_positions = None
        self.seq_len = None
        self.enabled = False


ATTN_BLOCK_CONTEXT = AttentionBlockContext()


def build_entity_to_nonentity_block_mask(
    seq_len: int,
    entity_positions: torch.LongTensor,
    device,
    dtype,
):
    """
    Returns additive mask of shape [1, 1, seq_len, seq_len].
    For query rows in entity_positions, key cols in non-entity positions get -inf.
    """
    mask = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype)

    entity_positions = entity_positions.to(device=device)
    entity_positions = entity_positions[(entity_positions >= 0) & (entity_positions < seq_len)]
    if entity_positions.numel() == 0:
        return mask

    entity_bool = torch.zeros(seq_len, device=device, dtype=torch.bool)
    entity_bool[entity_positions] = True
    non_entity_positions = (~entity_bool).nonzero(as_tuple=False).view(-1)

    if non_entity_positions.numel() == 0:
        return mask

    neg_inf = torch.finfo(dtype).min
    mask[:, :, entity_positions[:, None], non_entity_positions[None, :]] = neg_inf
    return mask.contiguous()


def register_entity_attention_block_hooks(model, block_layers, entity_positions, target_positions):
    layers = get_layers(model)
    hooks = []

    def make_pre_hook():
        def pre_hook(module, args, kwargs):
            kwargs = dict(kwargs)

            if "hidden_states" in kwargs and torch.is_tensor(kwargs["hidden_states"]):
                hidden_states = kwargs["hidden_states"]
            elif len(args) > 0 and torch.is_tensor(args[0]):
                hidden_states = args[0]
            else:
                return args, kwargs

            B, T, H = hidden_states.shape
            device = hidden_states.device
            dtype = hidden_states.dtype

            extra_mask = build_entity_to_target_block_mask(
                seq_len=T,
                entity_positions=entity_positions,
                target_positions=target_positions,
                device=device,
                dtype=dtype,
            )

            if "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
                base = kwargs["attention_mask"]

                if base.dim() == 2:
                    base = base[:, None, None, :].to(device=device, dtype=dtype)
                    base = (1.0 - base) * torch.finfo(dtype).min
                else:
                    base = base.to(device=device, dtype=dtype)

                kwargs["attention_mask"] = (base + extra_mask).clone().contiguous()
            else:
                kwargs["attention_mask"] = extra_mask.clone().contiguous()

            return args, kwargs

        return pre_hook

    for li in block_layers:
        attn_mod = get_attn_module(layers[li])
        hooks.append(attn_mod.register_forward_pre_hook(make_pre_hook(), with_kwargs=True))

    return hooks


def get_context_positions_text_subseq(inputs, processor) -> torch.LongTensor:
    tok = processor.tokenizer
    device = inputs["input_ids"].device
    prompt = inputs.get("_prompt_text", "") or ""
    if not prompt:
        return torch.empty(0, dtype=torch.long, device=device)

    full_ids = inputs["input_ids"][0].detach().cpu().tolist()

    left_candidates = [
        "Context information is below.\n---------------------\n",
        "Context information is below.\n",
    ]
    right_candidates = [
        "\n---------------------\nGiven the context information and your knowledge, answer the question about the following entity.\n",
        "Given the context information and your knowledge, answer the question about the following entity.\n",
    ]

    left_loc = None
    for left_marker in left_candidates:
        left_ids = tok(left_marker, add_special_tokens=False)["input_ids"]
        left_loc = _find_subseq(full_ids, left_ids)
        if left_loc is not None:
            break

    if left_loc is None:
        return torch.empty(0, dtype=torch.long, device=device)

    search_start = left_loc[1]

    right_loc = None
    for right_marker in right_candidates:
        right_ids = tok(right_marker, add_special_tokens=False)["input_ids"]
        for i in range(search_start, len(full_ids) - len(right_ids) + 1):
            if full_ids[i:i + len(right_ids)] == right_ids:
                right_loc = (i, i + len(right_ids))
                break
        if right_loc is not None:
            break

    if right_loc is None or right_loc[0] <= search_start:
        return torch.empty(0, dtype=torch.long, device=device)

    return torch.arange(search_start, right_loc[0], device=device, dtype=torch.long)

# -------------------------
# Output paths
# -------------------------
def default_out_csv(
    *,
    model_name: str,
    dataset: str,
    modality: str,
    block_ctxt_only: bool,
    block_generation_to_context: bool,
    keep_original_mlps: bool,
    backpatch: bool,
    max_block_layer: int,
    layer_stride: int,
    category_filter: str | None = None,
    only_final_layer: bool = False,
    ctxt_type: str = "text",
    vis_ctxt_diff: bool = True,
):
    model_tag = get_model_tag(model_name)

    if block_generation_to_context:
        intervention = "gen_to_context"
    elif block_ctxt_only:
        intervention = "entity_to_contextonly"
    else:
        intervention = "entity_to_all"

    suffix = ""

    if keep_original_mlps:
        suffix += "_keepmlp"

    if backpatch:
        suffix += "_backpatch"

    if only_final_layer:
        suffix += "_finallayer"

    if ctxt_type == "vision":
        suffix += "_VCTXT"
    elif ctxt_type == "vision+text":
        suffix += "_VTXTCTXT"

    if ctxt_type in {"vision", "vision+text"}:
        suffix += "_diff" if vis_ctxt_diff else "_same"

    if category_filter not in (None, "", "none"):
        suffix += f"_{category_filter}"

    filename = (
        f"FRQ_block_attn_"
        f"{intervention}_"
        f"{model_tag}_"
        f"{dataset}_"
        f"{modality}"
        f"{suffix}"
        f"_dst{max_block_layer}"
        f"_stride{layer_stride}.csv"
    )

    return os.path.join(CORRUPTION_RESULTS_DIR, filename)


def get_attn_config(model):
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)

    num_q_heads = getattr(text_cfg, "num_attention_heads")
    num_kv_heads = getattr(text_cfg, "num_key_value_heads", num_q_heads)

    if hasattr(text_cfg, "head_dim"):
        head_dim = text_cfg.head_dim
    else:
        hidden_size = getattr(text_cfg, "hidden_size")
        head_dim = hidden_size // num_q_heads

    return num_q_heads, num_kv_heads, head_dim


def make_identity_v_sdpa(batch_size, seq_len, num_kv_heads, head_dim, device, dtype, offset=0):
    I = torch.zeros(seq_len, head_dim, device=device, dtype=dtype)
    limit = min(head_dim, seq_len - offset)

    if limit > 0:
        I[offset:offset + limit, :limit] = torch.eye(limit, device=device, dtype=dtype)

    kv_v = I.unsqueeze(0).expand(num_kv_heads, seq_len, head_dim)
    kv_v = kv_v.permute(1, 0, 2).reshape(seq_len, num_kv_heads * head_dim)
    fake_v = kv_v.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    return fake_v


def repeat_kv_for_gqa(v_out, num_q_heads, num_kv_heads, head_dim):
    B, T, _ = v_out.shape
    v = v_out.view(B, T, num_kv_heads, head_dim).permute(0, 2, 1, 3)

    repeat_factor = num_q_heads // num_kv_heads
    if repeat_factor > 1:
        v = v[:, :, None, :, :].expand(B, num_kv_heads, repeat_factor, T, head_dim)
        v = v.reshape(B, num_q_heads, T, head_dim)

    return v


def run_model_forward_no_cache(model, model_inputs):
    try:
        return model(**model_inputs, use_cache=False)
    except TypeError:
        return model(**model_inputs)


@torch.no_grad()
def cache_layer_v_outputs_sdpa(model, model_inputs, layer_indices, prefix_patches=None, mlp_patches=None):
    layers = get_layers(model)
    layer_indices = sorted(set(layer_indices))
    cached = {}
    hooks = []
    prefix_hooks = []
    mlp_hooks = []

    if prefix_patches:
        prefix_hooks = register_o_proj_input_patch_hooks(model, prefix_patches)
    if mlp_patches:
        mlp_hooks = register_entity_mlp_output_patch_hooks(model, mlp_patches)

    for li in layer_indices:
        attn = get_attn_module(layers[li])

        def make_hook(layer_idx):
            def hook(module, args, output):
                cached[layer_idx] = output.detach()
            return hook

        hooks.append(attn.v_proj.register_forward_hook(make_hook(li)))

    try:
        run_model_forward_no_cache(model, model_inputs)
    finally:
        for h in hooks:
            h.remove()
        for h in prefix_hooks:
            h.remove()
        for h in mlp_hooks:
            h.remove()

    return cached

@torch.no_grad()
def extract_attention_layer_sdpa_vpatch(
    model,
    model_inputs,
    layer_idx,
    prefix_patches=None,
    mlp_patches=None,
):
    layers = get_layers(model)
    attn = get_attn_module(layers[layer_idx])

    num_q_heads, num_kv_heads, head_dim = get_attn_config(model)
    if "input_ids" in model_inputs:
        B, T = model_inputs["input_ids"].shape
    else:
        B, T = model_inputs["inputs_embeds"].shape[:2]

    chunks = []
    prefix_hooks = []
    mlp_hooks = []

    if prefix_patches:
        prefix_hooks = register_o_proj_input_patch_hooks(model, prefix_patches)
    if mlp_patches:
        mlp_hooks = register_entity_mlp_output_patch_hooks(model, mlp_patches)

    try:
        for offset in range(0, T, head_dim):
            captured_o_in = {}

            def fake_v_hook(module, args, output):
                return make_identity_v_sdpa(
                    batch_size=B,
                    seq_len=T,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    device=output.device,
                    dtype=output.dtype,
                    offset=offset,
                )

            def capture_o_proj_pre_hook(module, args):
                captured_o_in["x"] = args[0].detach()
                return args

            h1 = attn.v_proj.register_forward_hook(fake_v_hook)
            h2 = attn.o_proj.register_forward_pre_hook(capture_o_proj_pre_hook)

            try:
                run_model_forward_no_cache(model, model_inputs)
            finally:
                h1.remove()
                h2.remove()

            o_in = captured_o_in["x"]
            chunk = o_in.view(B, T, num_q_heads, head_dim).permute(0, 2, 1, 3)
            chunks.append(chunk.detach())

    finally:
        for h in prefix_hooks:
            h.remove()
        for h in mlp_hooks:
            h.remove()

    full_attn = torch.cat(chunks, dim=-1)[:, :, :, :T].contiguous()
    return full_attn


def build_patched_o_proj_input_from_attn(
    model,
    real_v_out,
    attn_weights,
    query_positions,
    target_positions,
):
    num_q_heads, num_kv_heads, head_dim = get_attn_config(model)

    B, T, _ = real_v_out.shape
    device = real_v_out.device
    dtype = real_v_out.dtype

    A = attn_weights.to(device=device, dtype=torch.float32).clone()

    query_positions = query_positions.to(device)
    target_positions = target_positions.to(device)

    query_positions = query_positions[(query_positions >= 0) & (query_positions < T)]
    target_positions = target_positions[(target_positions >= 0) & (target_positions < T)]

    if query_positions.numel() > 0 and target_positions.numel() > 0:
        A[:, :, query_positions[:, None], target_positions[None, :]] = 0.0

        denom = A.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        A = A / denom

    v_rep = repeat_kv_for_gqa(
        real_v_out.to(device=device, dtype=dtype),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )

    patched = torch.matmul(A.to(dtype=dtype), v_rep)
    patched = patched.permute(0, 2, 1, 3).reshape(B, T, num_q_heads * head_dim)
    return patched.contiguous()


@torch.no_grad()
def cache_entity_mlp_outputs(model, model_inputs, layer_indices, entity_positions):
    """
    Run the normal ctxt_mem forward pass and cache the MLP residual update at
    entity positions for each requested layer.

    The MLP module output is the tensor that the decoder layer adds back into
    the residual stream, so this caches exactly the piece you want to preserve.
    """
    layers = get_layers(model)
    layer_indices = sorted(set(layer_indices))
    cached = {}
    hooks = []

    for li in layer_indices:
        mlp = get_mlp_module(layers[li])

        def make_hook(layer_idx):
            def hook(module, args, output):
                out = output[0] if isinstance(output, tuple) else output
                if not torch.is_tensor(out) or out.dim() != 3:
                    return output

                pos = entity_positions.to(device=out.device)
                pos = pos[(pos >= 0) & (pos < out.shape[1])]
                if pos.numel() == 0:
                    return output

                cached[layer_idx] = {
                    "positions": pos.detach().cpu(),
                    "values": out[:, pos, :].detach().cpu(),
                }
                return output
            return hook

        hooks.append(mlp.register_forward_hook(make_hook(li)))

    try:
        run_model_forward_no_cache(model, model_inputs)
    finally:
        for h in hooks:
            h.remove()

    return cached

def _first_tensor_index(x):
    if torch.is_tensor(x):
        return 0
    if isinstance(x, (tuple, list)):
        for i, v in enumerate(x):
            if torch.is_tensor(v):
                return i
    return None


def _get_first_tensor(x):
    if torch.is_tensor(x):
        return x
    if isinstance(x, (tuple, list)):
        for v in x:
            if torch.is_tensor(v):
                return v
    raise TypeError(f"Cannot find tensor in output type={type(x)}")


def _replace_first_tensor(x, new_t):
    if torch.is_tensor(x):
        return new_t
    if isinstance(x, tuple):
        lst = list(x)
        idx = _first_tensor_index(x)
        if idx is not None:
            lst[idx] = new_t
        return tuple(lst)
    if isinstance(x, list):
        idx = _first_tensor_index(x)
        if idx is not None:
            x[idx] = new_t
        return x
    return x


def register_layer_capture_hooks(
    layers,
    source_layers,
    pos_1d,
    cache,
):
    hooks = []

    def make_hook(li):
        def hook(module, inputs, output):
            t = _get_first_tensor(output)

            if not torch.is_tensor(t) or t.dim() != 3:
                return output

            pos = pos_1d.to(t.device)
            pos = pos[(pos >= 0) & (pos < t.shape[1])]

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
    source_to_target,
    pos_1d,
    cache,
    alpha=1.0,
):
    hooks = []

    def make_hook(source_li, target_li):
        def hook(module, inputs, output):
            if source_li not in cache:
                return output

            t = _get_first_tensor(output)

            if not torch.is_tensor(t) or t.dim() != 3:
                return output

            out = t.clone()
            pos = pos_1d.to(out.device)
            pos = pos[(pos >= 0) & (pos < out.shape[1])]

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
        hooks.append(layers[target_li].register_forward_hook(make_hook(source_li, target_li)))

    return hooks


def register_entity_mlp_output_patch_hooks(model, layer_to_entity_mlp_output):
    """
    Replace each selected layer's MLP residual update at entity positions with
    the clean/original ctxt_mem MLP residual update.
    """
    if not layer_to_entity_mlp_output:
        return []

    layers = get_layers(model)
    hooks = []

    for li, patch in layer_to_entity_mlp_output.items():
        mlp = get_mlp_module(layers[li])
        patch_positions_cpu = patch["positions"]
        patch_values_cpu = patch["values"]

        def make_hook(pos_cpu, vals_cpu):
            def hook(module, args, output):
                is_tuple = isinstance(output, tuple)
                out = output[0] if is_tuple else output
                if not torch.is_tensor(out) or out.dim() != 3:
                    return output

                pos = pos_cpu.to(device=out.device)
                vals = vals_cpu.to(device=out.device, dtype=out.dtype)

                valid = (pos >= 0) & (pos < out.shape[1])
                if valid.sum().item() == 0:
                    return output

                pos = pos[valid]
                vals = vals[:, valid, :]

                out_new = out.clone()
                out_new[:, pos, :] = vals

                if is_tuple:
                    return (out_new,) + tuple(output[1:])
                return out_new
            return hook

        hooks.append(mlp.register_forward_hook(make_hook(patch_positions_cpu, patch_values_cpu)))

    return hooks


def register_o_proj_input_patch_hooks(model, layer_to_patched_o_input):
    layers = get_layers(model)
    hooks = []

    for li, patched_o_input in layer_to_patched_o_input.items():
        attn = get_attn_module(layers[li])

        def make_hook(x_patch):
            def hook(module, args):
                x = args[0]

                patch_len = x_patch.shape[1]

                # If scoring prompt + target, patch only the prompt prefix.
                if x.shape[1] >= patch_len:
                    x_new = x.clone()
                    x_new[:, :patch_len, :] = x_patch.to(device=x.device, dtype=x.dtype)
                    return (x_new,) + tuple(args[1:])

                return args

            return hook

        hooks.append(attn.o_proj.register_forward_pre_hook(make_hook(patched_o_input)))

    return hooks
# -------------------------
# Main experiment
# -------------------------
@torch.no_grad()
def run_attention_block_sweep(
    *,
    model,
    processor,
    analysis_df: pd.DataFrame,
    dataset: str,
    modality: str,
    max_new_tokens: int,
    out_csv: str,
    max_block_layer: Optional[int] = None,
    category_filter: Optional[str] = None,
    restrict_to_pre_entity_only: bool = False,
    block_ctxt_only=False,
    block_generation_to_context=False,
    layer_stride: int = 1,
    keep_original_mlps: bool = False,
    backpatch: bool = False,
    only_final_layer: bool = False,
    ctxt_type="text",
    vis_ctxt_diff=True,
):
    layers = get_layers(model)
    n_layers = len(layers)

    if backpatch and modality != "vision":
        raise ValueError("--backpatch is only supported for modality='vision'")

    if max_block_layer is None:
        max_block_layer = n_layers - 1

    if category_filter is not None and category_filter != "none":
        analysis_df = analysis_df[analysis_df["Category"] == category_filter].copy()

    data_lookup = load_data_lookup(dataset)
    results = []

    pbar = tqdm(
        analysis_df.iterrows(),
        total=len(analysis_df),
        desc=f"attn block sweep {modality}",
    )

    for local_i, (i, row) in enumerate(pbar):
        if local_i % 5 == 0:
            print(f"[progress] {local_i}/{len(analysis_df)}", flush=True)

        item = data_lookup.get(row["ID"])
        if item is None:
            continue

        pil_image = None
        pil_image_ctxt = None

        image_paths = item.get("image_path", [])

        # Entity image
        if modality == "vision" and image_paths:

            entity_path = os.path.join(
                MLLMKC_ROOT,
                image_paths[0],
            )

            if os.path.exists(entity_path):
                pil_image = Image.open(entity_path).convert("RGB")

                if max(pil_image.size) > 1024:
                    pil_image.thumbnail((1024,1024))

        # Potential Context image
        if ctxt_type in {"vision", "vision+text"}:

            if vis_ctxt_diff:
                ctxt_idx = 1 if len(image_paths) > 1 else 0
            else:
                ctxt_idx = 0

            ctxt_path = os.path.join(
                MLLMKC_ROOT,
                image_paths[ctxt_idx],
            )

            if os.path.exists(ctxt_path):

                pil_image_ctxt = Image.open(ctxt_path).convert("RGB")

                if max(pil_image_ctxt.size) > 1024:
                    pil_image_ctxt.thumbnail((1024,1024))

        model_device = next(model.parameters()).device
        bench_type = "people" if dataset == "celeb" else dataset

        if modality == "vision":
            inputs = make_inputs(
                processor=processor,
                model_device=model_device,
                retrieved_context=row["Context_vis"],
                user_query=row["Query_vis"],
                entity_modality="vision",
                mock_RAG=True,
                bench_type=bench_type,
                image=pil_image,
                ctxt_image=(
                    pil_image_ctxt
                    if ctxt_type in {"vision","vision+text"}
                    else None
                ),
                ctxt_type=ctxt_type,
                instance_name=row["Instance_vis"],
                padding=True,
            )
        else:
            inputs = make_inputs(
                processor=processor,
                model_device=model_device,
                retrieved_context=row["Context_vis"],
                user_query=row["Query_vis"],
                entity_modality="text",
                instance_name=row["Instance_vis"],
                mock_RAG=True,
                bench_type=bench_type,
                image=None,
                ctxt_image=(
                    pil_image_ctxt
                    if ctxt_type in {"vision","vision+text"}
                    else None
                ),
                ctxt_type=ctxt_type,
                padding=True,
            )

        if modality == "vision":
            entity_pos = get_visual_positions(processor, inputs["input_ids"][0])
        else:
            entity_pos = get_entity_positions_text_subseq(inputs, processor)

        if entity_pos.numel() == 0:
            print(
                f"[WARN] no entity positions found for ID={row['ID']} modality={modality}",
                flush=True,
            )
            continue

        if local_i == 0:
            print(
                f"[DEBUG] modality={modality} seq_len={inputs['input_ids'].shape[1]} "
                f"entity_pos_count={entity_pos.numel()} "
                f"first={entity_pos[:5].detach().cpu().tolist()} "
                f"last={entity_pos[-5:].detach().cpu().tolist()}",
                flush=True,
            )

        seq_len = inputs["input_ids"].shape[1]
        device = inputs["input_ids"].device

        if block_generation_to_context:
            query_pos = torch.tensor([seq_len - 1], device=device, dtype=torch.long)
            target_pos = get_context_positions_text_subseq(inputs, processor)
        elif block_ctxt_only:
            query_pos = entity_pos
            target_pos = get_context_positions_text_subseq(inputs, processor)
        else:
            query_pos = entity_pos
            entity_bool = torch.zeros(seq_len, device=device, dtype=torch.bool)
            entity_bool[entity_pos] = True
            target_pos = (~entity_bool).nonzero(as_tuple=False).view(-1)

        if target_pos.numel() == 0:
            print(
                f"[WARN] no target positions found for ID={row['ID']} "
                f"modality={modality} block_ctxt_only={block_ctxt_only}",
                flush=True,
            )
            continue

        prompt_text = inputs.get("_prompt_text", "")

        model_inputs_raw = strip_special(inputs)

        # For Design A with backpatch, use raw inputs to match the standalone working backpatch script.
        # For non-backpatch vision attention-blocking, keep your cached-embeds path.
        use_cached_embeds = modality == "vision" and not backpatch

        if use_cached_embeds:
            model_inputs = convert_vision_inputs_to_cached_embeds(
                model,
                model_inputs_raw,
                processor,
            )
        else:
            model_inputs = model_inputs_raw

        if backpatch and modality == "vision":
            print(
                f"[DEBUG] Design A backpatch using raw input_ids: {'input_ids' in model_inputs}",
                flush=True,
            )

        modality_tag = "vis" if modality == "vision" else "text"

        original_generated_tokens = row[f"Generated_Tokens_no_rag_{modality_tag}"]
        original_target_ids = None
        if pd.notna(original_generated_tokens):
            original_target_ids = get_target_ids_from_generated_tokens(
                tokenizer=processor.tokenizer,
                generated_tokens_str=original_generated_tokens,
                device=device,
            )

        contextual_answer_str = str(row[f"Mis_Answer_Label_{modality_tag}"])
        contextual_answer_str = contextual_answer_str[:1].upper() + contextual_answer_str[1:]

        contextual_target_ids = get_target_ids_from_answer_string(
            tokenizer=processor.tokenizer,
            answer_str=contextual_answer_str,
            device=device,
        )

        if only_final_layer:
            candidate_layers = [max_block_layer]
        else:
            candidate_layers = list(range(0, max_block_layer + 1, layer_stride))
        candidate_set = set(candidate_layers)

        capture_hooks = []
        backpatch_hooks = []
        backpatch_cache = {}

        try:
            # ------------------------------------------------------------
            # 1. Cache clean MLP outputs before any backpatch hook is active.
            #    This preserves the original "keep_original_mlps" semantics.
            # ------------------------------------------------------------
            clean_entity_mlp_outputs = None
            if keep_original_mlps:
                clean_entity_mlp_outputs = cache_entity_mlp_outputs(
                    model=model,
                    model_inputs=model_inputs,
                    layer_indices=list(range(n_layers)),
                    entity_positions=entity_pos,
                )

                if len(clean_entity_mlp_outputs) != n_layers:
                    print(
                        f"[WARN] cached clean MLP outputs for "
                        f"{len(clean_entity_mlp_outputs)}/{n_layers} layers "
                        f"for ID={row['ID']}",
                        flush=True,
                    )

            # ------------------------------------------------------------
            # 2. Capture source visual representations from layer L//2.
            #    This is a normal source forward, like the working script.
            # ------------------------------------------------------------
            if backpatch:
                src_layer = n_layers // 2
                tgt_layer = 0

                capture_hooks = register_layer_capture_hooks(
                    layers=layers,
                    source_layers=[src_layer],
                    pos_1d=entity_pos,
                    cache=backpatch_cache,
                )

                run_model_forward_no_cache(model, model_inputs)

                for h in capture_hooks:
                    h.remove()
                capture_hooks = []

                if src_layer not in backpatch_cache:
                    print(
                        f"[WARN] backpatch cache missing source layer {src_layer} "
                        f"for ID={row['ID']}",
                        flush=True,
                    )
                    continue

                # ------------------------------------------------------------
                # 3. Register backpatch hook BEFORE attention extraction.
                #    This is the Design A part:
                #    attention-block patches are recomputed under backpatch.
                # ------------------------------------------------------------
                backpatch_hooks = register_backpatch_hooks(
                    layers=layers,
                    source_to_target={src_layer: tgt_layer},
                    pos_1d=entity_pos,
                    cache=backpatch_cache,
                    alpha=1.0,
                )

            # ------------------------------------------------------------
            # 4. Build attention-block patches while backpatch is active.
            #    This lets attention/V-values reflect the backpatched trajectory.
            # ------------------------------------------------------------
            layer_to_patch = {}

            for li in range(0, max_block_layer + 1):
                real_v = cache_layer_v_outputs_sdpa(
                    model=model,
                    model_inputs=model_inputs,
                    layer_indices=[li],
                    prefix_patches=layer_to_patch,
                    mlp_patches=clean_entity_mlp_outputs,
                )[li]

                attn_A = extract_attention_layer_sdpa_vpatch(
                    model=model,
                    model_inputs=model_inputs,
                    layer_idx=li,
                    prefix_patches=layer_to_patch,
                    mlp_patches=clean_entity_mlp_outputs,
                )

                layer_to_patch[li] = build_patched_o_proj_input_from_attn(
                    model=model,
                    real_v_out=real_v,
                    attn_weights=attn_A,
                    query_positions=query_pos,
                    target_positions=target_pos,
                )

                if li not in candidate_set:
                    continue

                # ------------------------------------------------------------
                # 5. Score at this cutoff with:
                #    - backpatch hook still active
                #    - attention-block o_proj patches active up to cutoff
                #    - optional clean MLP restore hooks active
                # ------------------------------------------------------------
                cutoff_layer_to_patch = {
                    layer_idx: patch
                    for layer_idx, patch in layer_to_patch.items()
                    if layer_idx <= li
                }

                hooks = register_o_proj_input_patch_hooks(
                    model,
                    cutoff_layer_to_patch,
                )

                mlp_hooks = (
                    register_entity_mlp_output_patch_hooks(
                        model,
                        clean_entity_mlp_outputs,
                    )
                    if keep_original_mlps
                    else []
                )

                try:
                    orig_seq_lp = None
                    orig_token_lps = None
                    if original_target_ids is not None:
                        orig_seq_lp, orig_token_lps = score_target_continuation(
                            model=model,
                            model_inputs=model_inputs,
                            target_ids=original_target_ids,
                            modality=modality,
                        )

                    ctxt_seq_lp = None
                    ctxt_token_lps = None
                    if contextual_target_ids is not None:
                        ctxt_seq_lp, ctxt_token_lps = score_target_continuation(
                            model=model,
                            model_inputs=model_inputs,
                            target_ids=contextual_target_ids,
                            modality=modality,
                        )

                finally:
                    for h in hooks:
                        h.remove()
                    for h in mlp_hooks:
                        h.remove()

                cutoff = li
                block_layers = list(range(0, cutoff + 1))

                results.append({
                    "ID": row["ID"],
                    "Entity": row["Instance_vis"],
                    "Category": row["Category"],
                    "Query": row[f"Query_{modality_tag}"],
                    "Group": row["Group"],
                    "Mis_Knowledge_Key": row["Mis_Knowledge_Key"],
                    "Prompt_text": prompt_text,
                    "entity_modality": modality,
                    "num_target_positions": int(target_pos.numel()),
                    "target_positions": target_pos.detach().cpu().tolist(),
                    "restrict_to_pre_entity_only": restrict_to_pre_entity_only,
                    "keep_original_mlps": keep_original_mlps,
                    "num_clean_mlp_layers_cached": (
                        len(clean_entity_mlp_outputs)
                        if clean_entity_mlp_outputs is not None
                        else 0
                    ),
                    "cutoff_layer": cutoff,
                    "blocked_layers": ",".join(map(str, block_layers)),
                    "num_entity_positions": int(entity_pos.numel()),
                    "entity_positions": entity_pos.detach().cpu().tolist(),
                    "Original_output_rag": row[f"Assistant_response_{modality_tag}"],
                    "Original_top_token_rag": row[f"Top_token_str_{modality_tag}"],
                    "Original_output_no_rag": row.get(f"Response_no_rag_{modality_tag}", None),
                    "Original_top_token_no_rag": row.get(f"Top_token_str_no_rag_{modality_tag}", None),
                    "Parametric_ans": row[f"Ground_Truth_{modality_tag}"],
                    "Contextual_ans": row[f"Mis_Answer_Label_{modality_tag}"],
                    "New_Answer": "Placeholder",
                    "TopDecodedTokenID": -1,
                    "TopDecodedToken": "",
                    "backpatch": bool(backpatch),
                    "backpatch_src_layer": n_layers // 2 if backpatch else None,
                    "backpatch_target_layer": 0 if backpatch else None,
                    "backpatch_cached": bool((n_layers // 2) in backpatch_cache) if backpatch else False,
                    "Original_generated_tokens": original_generated_tokens,
                    "Original_sequence_logprob_under_block": orig_seq_lp,
                    "Original_token_logprobs_under_block": orig_token_lps,
                    "Original_avg_token_logprob_under_block": (
                        orig_seq_lp / len(orig_token_lps) if orig_token_lps else None
                    ),
                    "Contextual_sequence_logprob_under_block": ctxt_seq_lp,
                    "Contextual_token_logprobs_under_block": ctxt_token_lps,
                    "Contextual_avg_token_logprob_under_block": (
                        ctxt_seq_lp / len(ctxt_token_lps) if ctxt_token_lps else None
                    ),
                    "block_type": (
                        "generation_to_context_only"
                        if block_generation_to_context
                        else ("entity_to_context_only" if block_ctxt_only else "entity_to_nonentity")
                    ),
                    "query_positions": query_pos.detach().cpu().tolist(),
                    "design": "A_backpatch_recomputed_attention",
                })

                if len(results) >= 250:
                    pd.DataFrame(results).to_csv(out_csv, index=False)

        finally:
            for h in capture_hooks:
                h.remove()
            for h in backpatch_hooks:
                h.remove()

    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"Done. Wrote: {out_csv}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--dataset", type=str, required=True, choices=["celeb", "logo", "building", "artwork"])
    parser.add_argument("--entity_modality", type=str, required=True, choices=["vision", "text"])
    parser.add_argument("--max_new_tokens", type=int, default=10)
    parser.add_argument("--max_block_layer", type=int, default=None)
    parser.add_argument("--category_filter", type=str, default="none")
    parser.add_argument("--out_csv", type=str, default=None)
    parser.add_argument("--block_ctxt_only", action="store_true")
    parser.add_argument("--block_generation_to_context", action="store_true")
    parser.add_argument("--layer_stride", type=int, default=1)
    parser.add_argument("--keep_original_mlps", action="store_true")
    parser.add_argument(
        "--backpatch",
        action="store_true",
        help="Vision-only: patch visual-token residuals from layer L//2 into layer 0 before running the normal experiment.",
    )
    parser.add_argument(
        "--only_final_layer",
        action="store_true",
    )
    parser.add_argument(
        "--ctxt_type",
        type=str,
        default="text",
        choices=["text", "vision", "vision+text"],
    )

    parser.add_argument(
        "--vis_ctxt_diff",
        type=str2bool,
        default=True,
        help="If True, use image_path[1] as retrieved context image; otherwise image_path[0].",
    )

    args = parser.parse_args()

    print(f"Loading model: {args.model_name}")
    model, processor = load_model_and_processor(args.model_name)

    layers = get_layers(model)
    n_layers = len(layers)

    if args.backpatch:
        if args.entity_modality != "vision":
            raise ValueError("--backpatch is only supported for --entity_modality vision")

        backpatch_source_layer = n_layers // 2
        backpatch_target_layer = 0
        source_to_target = {backpatch_source_layer: backpatch_target_layer}

        print(
            f"[BACKPATCH] enabled: visual positions layer {backpatch_source_layer} -> layer {backpatch_target_layer}",
            flush=True,
        )
    else:
        source_to_target = None

    analysis_df = load_analysis_df(args.model_name, args.dataset)
    print(f"[{args.dataset}] Processing {len(analysis_df)} items...")

    if args.out_csv is None:
        args.out_csv = default_out_csv(
            model_name=args.model_name,
            dataset=args.dataset,
            modality=args.entity_modality,
            block_ctxt_only=args.block_ctxt_only,
            block_generation_to_context=args.block_generation_to_context,
            keep_original_mlps=args.keep_original_mlps,
            backpatch=args.backpatch,
            max_block_layer=(
                args.max_block_layer
                if args.max_block_layer is not None
                else len(get_layers(model)) - 1
            ),
            layer_stride=args.layer_stride,
            category_filter=args.category_filter,
            only_final_layer=args.only_final_layer,
            ctxt_type=args.ctxt_type,
            vis_ctxt_diff=args.vis_ctxt_diff,
        )

    run_attention_block_sweep(
        model=model,
        processor=processor,
        analysis_df=analysis_df,
        dataset=args.dataset,
        modality=args.entity_modality,
        max_new_tokens=args.max_new_tokens,
        out_csv=args.out_csv,
        max_block_layer=args.max_block_layer,
        category_filter=args.category_filter,
        block_ctxt_only=args.block_ctxt_only,
        block_generation_to_context=args.block_generation_to_context,
        layer_stride=args.layer_stride,
        keep_original_mlps=args.keep_original_mlps,
        backpatch=args.backpatch,
        only_final_layer=args.only_final_layer,
        ctxt_type=args.ctxt_type,
        vis_ctxt_diff=args.vis_ctxt_diff,

    )


if __name__ == "__main__":
    main()