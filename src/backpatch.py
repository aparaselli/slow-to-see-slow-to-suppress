import os
import json
import argparse
import re
import ast
from typing import Dict, List, Optional, Tuple, Union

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


# -------------------------
# Paths
# -------------------------
MLLMKC_ROOT = DATA_ROOT

JSON_DATA = DATA_ROOT + "/people_knowledge_expanded.json"
JSON_DATA_BUILDING = DATA_ROOT + "/building_knowledge.json"
JSON_DATA_ARTWORK = DATA_ROOT + "/artwork_knowledge.json"
JSON_DATA_LOGO = DATA_ROOT + "/logo_knowledge.json"

QWEN_CELEB_VIS_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_VISION_Experiment_People_Results.csv"
QWEN_CELEB_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_RAG_TEXT_Experiment_People_Results.csv"
QWEN_CELEB_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
QWEN_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/Qwen_FRQ_no_RAG_VISION_Experiment_People_Results.csv"

GEMMA_CELEB_VIS_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_VISION_Experiment_People_Results.csv"
GEMMA_CELEB_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_RAG_TEXT_Experiment_People_Results.csv"
GEMMA_CELEB_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
GEMMA_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/Gemma_FRQ_no_RAG_VISION_Experiment_People_Results.csv"

MISTRAL_CELEB_VIS_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_VISION_Experiment_People_Results.csv"
MISTRAL_CELEB_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_RAG_TEXT_Experiment_People_Results.csv"
MISTRAL_CELEB_NO_RAG_TEXT_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_TEXT_Experiment_People_Results.csv"
MISTRAL_CELEB_NO_RAG_VISION_CSV = RESULTS_DIR + "/Mistral3_FRQ_no_RAG_VISION_Experiment_People_Results.csv"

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

# -------------------------
# Model helpers
# -------------------------
def get_model_tag(model_name: str) -> str:
    name_lc = model_name.lower()
    if "gemma" in name_lc:
        return "gemma"
    if "ministral" in name_lc or "mistral-3" in name_lc or "mistral3" in name_lc:
        return "mistral3"
    return "qwen"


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
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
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
            raise RuntimeError("Gemma requested but no compatible loader available.")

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
            raise RuntimeError("No compatible loader found for Mistral3/Ministral3.")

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

def get_mlp_module(layer):
    for name in ["mlp", "feed_forward", "ffn", "ff"]:
        if hasattr(layer, name):
            return getattr(layer, name)
    raise AttributeError(f"Layer has no MLP module: {type(layer)}")


def register_source_mlp_zero_hooks(layers, target_layers, pos_1d):
    hooks = []

    def make_hook(li):
        def hook(module, inputs, output):
            t = _get_first_tensor(output)
            if not torch.is_tensor(t) or t.dim() != 3:
                return output

            out = t.clone()
            pos = pos_1d.to(out.device)
            pos = pos[pos < out.shape[1]]

            if pos.numel() == 0:
                return output

            out[:, pos, :] = 0
            return _replace_first_tensor(output, out)

        return hook

    for li in target_layers:
        hooks.append(get_mlp_module(layers[li]).register_forward_hook(make_hook(li)))

    return hooks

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
    raise AttributeError("Could not find language model.")


def get_layers(m):
    lm = get_language_model(m)
    if hasattr(lm, "layers"):
        return lm.layers
    raise AttributeError("language_model has no .layers")


def get_output_embeddings(model):
    out = model.get_output_embeddings()
    if out is not None:
        return out
    lm = get_language_model(model)
    out = lm.get_output_embeddings()
    if out is None:
        raise AttributeError("Could not find output embeddings / lm_head.")
    return out


# -------------------------
# Data loading
# -------------------------
def load_analysis_df(model_name: str, dataset: str) -> pd.DataFrame:
    tag = get_model_tag(model_name)

    if dataset == "celeb":
        if tag == "gemma":
            df_text = pd.read_csv(GEMMA_CELEB_TEXT_CSV)
            df_vis = pd.read_csv(GEMMA_CELEB_VIS_CSV)
            df_txt_corr = pd.read_csv(GEMMA_CELEB_NO_RAG_TEXT_CSV)
            df_vis_corr = pd.read_csv(GEMMA_CELEB_NO_RAG_VISION_CSV)
        elif tag == "mistral3":
            df_text = pd.read_csv(MISTRAL_CELEB_TEXT_CSV)
            df_vis = pd.read_csv(MISTRAL_CELEB_VIS_CSV)
            df_txt_corr = pd.read_csv(MISTRAL_CELEB_NO_RAG_TEXT_CSV)
            df_vis_corr = pd.read_csv(MISTRAL_CELEB_NO_RAG_VISION_CSV)
        else:
            df_text = pd.read_csv(QWEN_CELEB_TEXT_CSV)
            df_vis = pd.read_csv(QWEN_CELEB_VIS_CSV)
            df_txt_corr = pd.read_csv(QWEN_CELEB_NO_RAG_TEXT_CSV)
            df_vis_corr = pd.read_csv(QWEN_CELEB_NO_RAG_VISION_CSV)

    elif dataset == "building":
        if tag == "gemma":
            df_text = pd.read_csv(GEMMA_BUILDING_TEXT_CSV)
            df_vis = pd.read_csv(GEMMA_BUILDING_VIS_CSV)
            df_txt_corr = pd.read_csv(GEMMA_BUILDING_NO_RAG_TEXT_CSV)
            df_vis_corr = pd.read_csv(GEMMA_BUILDING_NO_RAG_VISION_CSV)
        elif tag == "mistral3":
            df_text = pd.read_csv(MISTRAL_BUILDING_TEXT_CSV)
            df_vis = pd.read_csv(MISTRAL_BUILDING_VIS_CSV)
            df_txt_corr = pd.read_csv(MISTRAL_BUILDING_NO_RAG_TEXT_CSV)
            df_vis_corr = pd.read_csv(MISTRAL_BUILDING_NO_RAG_VISION_CSV)
        else:
            df_text = pd.read_csv(QWEN_BUILDING_TEXT_CSV)
            df_vis = pd.read_csv(QWEN_BUILDING_VIS_CSV)
            df_txt_corr = pd.read_csv(QWEN_BUILDING_NO_RAG_TEXT_CSV)
            df_vis_corr = pd.read_csv(QWEN_BUILDING_NO_RAG_VISION_CSV)

    elif dataset == "artwork":
        if tag == "gemma":
            df_text = pd.read_csv(GEMMA_ARTWORK_TEXT_CSV)
            df_vis = pd.read_csv(GEMMA_ARTWORK_VIS_CSV)
            df_txt_corr = pd.read_csv(GEMMA_ARTWORK_NO_RAG_TEXT_CSV)
            df_vis_corr = pd.read_csv(GEMMA_ARTWORK_NO_RAG_VISION_CSV)
        elif tag == "mistral3":
            df_text = pd.read_csv(MISTRAL_ARTWORK_TEXT_CSV)
            df_vis = pd.read_csv(MISTRAL_ARTWORK_VIS_CSV)
            df_txt_corr = pd.read_csv(MISTRAL_ARTWORK_NO_RAG_TEXT_CSV)
            df_vis_corr = pd.read_csv(MISTRAL_ARTWORK_NO_RAG_VISION_CSV)
        else:
            df_text = pd.read_csv(QWEN_ARTWORK_TEXT_CSV)
            df_vis = pd.read_csv(QWEN_ARTWORK_VIS_CSV)
            df_txt_corr = pd.read_csv(QWEN_ARTWORK_NO_RAG_TEXT_CSV)
            df_vis_corr = pd.read_csv(QWEN_ARTWORK_NO_RAG_VISION_CSV)

    else:
        raise NotImplementedError("Logo paths are not fully wired here. Add them if needed.")

    return filter_df_for_analysis(df_vis, df_text, df_vis_corr, df_txt_corr)


def load_data_lookup(dataset: str):
    if dataset == "celeb":
        path = JSON_DATA
    elif dataset == "building":
        path = JSON_DATA_BUILDING
    elif dataset == "artwork":
        path = JSON_DATA_ARTWORK
    elif dataset == "logo":
        path = JSON_DATA_LOGO
    else:
        raise ValueError(dataset)

    with open(path, "r") as f:
        return {item["ID"]: item for item in json.load(f)}


# -------------------------
# Tensor helpers
# -------------------------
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
        if idx is not None:
            lst[idx] = new_t
        return tuple(lst)
    if isinstance(x, list):
        idx = _first_tensor_index(x)
        if idx is not None:
            x[idx] = new_t
        return x
    return x


# -------------------------
# Position helpers
# -------------------------
def _find_subseq(haystack: List[int], needle: List[int]):
    if len(needle) == 0:
        return None
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i:i + len(needle)] == needle:
            return i, i + len(needle)
    return None

def build_inputs_for_row(
    *,
    processor,
    model_device,
    row,
    bench_type,
    modality,
    pil_image,
    mock_RAG,
):
    retrieved_context = row["Context_vis"] if mock_RAG else None

    if modality == "vision":
        return make_inputs(
            processor=processor,
            model_device=model_device,
            retrieved_context=retrieved_context,
            user_query=row["Query_vis"],
            entity_modality="vision",
            mock_RAG=mock_RAG,
            bench_type=bench_type,
            image=pil_image,
            padding=True,
        )

    if modality == "text":
        return make_inputs(
            processor=processor,
            model_device=model_device,
            retrieved_context=retrieved_context,
            user_query=row["Query_vis"],
            entity_modality="text",
            instance_name=row["Instance_vis"],
            mock_RAG=mock_RAG,
            bench_type=bench_type,
            image=None,
            padding=True,
        )

    raise ValueError("modality must be vision or text")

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
        mask |= input_ids_1d == tid

    return mask.nonzero(as_tuple=False).view(-1).long()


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
        "<image_soft_token>",      # important for Gemma
        "<start_of_image>",        # possible Gemma-style marker
        "<end_of_image>",
        "[IMG]", "[IMG_BREAK]",
    ]:
        try:
            tid = tok.convert_tokens_to_ids(s)
            if tid is not None and tid >= 0:
                candidate_ids.add(int(tid))
        except Exception:
            pass

    mask = torch.zeros_like(input_ids_1d, dtype=torch.bool)
    for tid in candidate_ids:
        mask |= input_ids_1d == tid

    return mask.nonzero(as_tuple=False).view(-1).long()


def expand_positions_right(pos_1d, extra_k: int, seq_len: int):
    if pos_1d is None or pos_1d.numel() == 0 or extra_k <= 0:
        return pos_1d

    expanded = []
    for offset in range(extra_k + 1):
        expanded.append(pos_1d + offset)

    expanded = torch.cat(expanded)
    expanded = expanded[(expanded >= 0) & (expanded < seq_len)]
    return torch.unique(expanded, sorted=True).long().to(pos_1d.device)


# -------------------------
# Backpatch hooks
# -------------------------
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

            if t.dim() != 3:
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

            if t.dim() != 3:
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
        hooks.append(layers[target_li].register_forward_hook(make_hook(source_li, target_li)))

    return hooks
def debug_token_span(processor, input_ids_1d, pos, label="ENTITY/VISION", max_tokens=80):
    tok = processor.tokenizer
    ids = input_ids_1d.detach().cpu().tolist()
    pos_list = pos.detach().cpu().tolist() if pos is not None else []

    print("\n" + "=" * 80)
    print(f"[DEBUG] {label} span")
    print(f"seq_len={len(ids)}")
    print(f"pos_count={len(pos_list)}")

    if len(pos_list) > 0:
        print(f"first_pos={pos_list[0]}, last_pos={pos_list[-1]}")
        print(f"first 30 positions={pos_list[:30]}")
        print(f"last 30 positions={pos_list[-30:]}")

        lo = max(0, pos_list[0] - 10)
        hi = min(len(ids), pos_list[-1] + 11)

        print("\n[DEBUG] decoded neighborhood:")
        for i in range(lo, hi):
            marker = "<<<" if i in set(pos_list) else "   "
            piece = tok.decode([ids[i]], skip_special_tokens=False)
            print(f"{i:5d} {marker} id={ids[i]:8d} tok={repr(piece)}")
    else:
        print("[DEBUG] EMPTY POSITIONS")
        print("\n[DEBUG] first tokens:")
        for i, tid in enumerate(ids[:max_tokens]):
            piece = tok.decode([tid], skip_special_tokens=False)
            print(f"{i:5d} id={tid:8d} tok={repr(piece)}")

    print("=" * 80 + "\n")

# -------------------------
# Scoring helpers
# -------------------------
def strip_special(keys_dict: Dict) -> Dict:
    return {k: v for k, v in keys_dict.items() if not str(k).startswith("_")}


def safe_decode(tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode([int(token_id)])
    except Exception:
        return ""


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

    ids = tokenizer(
        str(answer_str).strip(),
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].to(device)

    return ids


@torch.no_grad()
def score_target_continuation(
    model,
    model_inputs=None,
    inputs=None,
    target_ids=None,
    generated_tokens_str=None,
    tokenizer=None,
    max_score_tokens: Optional[int] = None,
    **kwargs,
):
    if inputs is None:
        inputs = model_inputs
    if inputs is None:
        raise ValueError("score_target_continuation requires inputs or model_inputs")

    clean_inputs = strip_special(inputs)

    if "input_ids" not in clean_inputs:
        raise ValueError("inputs/model_inputs must contain input_ids")

    input_ids = clean_inputs["input_ids"]
    input_device = input_ids.device
    prompt_len = input_ids.shape[1]

    if target_ids is None:
        if generated_tokens_str is None:
            raise ValueError("Need either target_ids or generated_tokens_str")
        if tokenizer is None:
            raise ValueError("tokenizer is required when using generated_tokens_str")

        target_ids = get_target_ids_from_generated_tokens(
            tokenizer=tokenizer,
            generated_tokens_str=generated_tokens_str,
            device=input_device,
        )

    if target_ids is None:
        return float("nan"), []

    if not torch.is_tensor(target_ids):
        target_ids = torch.tensor(target_ids, dtype=torch.long, device=input_device)

    target_ids = target_ids.to(device=input_device, dtype=torch.long).view(-1)

    if max_score_tokens is not None and max_score_tokens > 0:
        target_ids = target_ids[:max_score_tokens]

    if target_ids.numel() == 0:
        return float("nan"), []

    target_len = target_ids.numel()

    full_inputs = dict(clean_inputs)

    # Extend input_ids
    full_inputs["input_ids"] = torch.cat(
        [input_ids, target_ids.view(1, -1)],
        dim=1,
    )

    # Extend every batch x seq_len tensor, not just attention_mask.
    # This fixes Qwen token_type_ids length mismatch.
    for k, v in list(clean_inputs.items()):
        if not torch.is_tensor(v):
            continue

        if k == "input_ids":
            continue

        if v.dim() == 2 and v.shape[0] == input_ids.shape[0] and v.shape[1] == prompt_len:
            if k == "attention_mask":
                pad = torch.ones(
                    (v.shape[0], target_len),
                    dtype=v.dtype,
                    device=v.device,
                )
            elif k == "token_type_ids":
                # Appended answer tokens are text tokens.
                pad = torch.zeros(
                    (v.shape[0], target_len),
                    dtype=v.dtype,
                    device=v.device,
                )
            else:
                # Usually safest for misc seq masks/ids.
                pad = torch.zeros(
                    (v.shape[0], target_len),
                    dtype=v.dtype,
                    device=v.device,
                )

            full_inputs[k] = torch.cat([v, pad], dim=1)

    # Do NOT pass stale position_ids if present; let Qwen/Gemma recompute.
    full_inputs.pop("position_ids", None)
    full_inputs.pop("cache_position", None)

    outputs = model(**full_inputs, use_cache=False)
    logits = outputs.logits

    start = prompt_len - 1
    end = start + target_len
    continuation_logits = logits[:, start:end, :]

    usable_len = min(continuation_logits.shape[1], target_len)
    if usable_len <= 0:
        return float("nan"), []

    continuation_logits = continuation_logits[:, :usable_len, :]
    target_ids = target_ids[:usable_len]

    logprobs = F.log_softmax(continuation_logits.float(), dim=-1)

    gather_ids = target_ids.to(
        device=logprobs.device,
        dtype=torch.long,
    ).view(1, usable_len, 1)

    token_logprobs = logprobs.gather(
        dim=-1,
        index=gather_ids,
    ).squeeze(0).squeeze(-1)

    token_logprobs_cpu = token_logprobs.detach().float().cpu()

    return float(token_logprobs_cpu.sum().item()), token_logprobs_cpu.tolist()


# -------------------------
# Main experiment
# -------------------------
@torch.no_grad()
def run_backpatch_experiment(
    *,
    model,
    processor,
    analysis_df: pd.DataFrame,
    dataset: str,
    modality: str,
    exp_type: str,
    source_start: int,
    target_start: int,
    window_size: int,
    layer_stride: int,
    max_new_tokens: int,
    positions_after_k: int,
    alpha: float,
    out_csv: str,
    src_clean: bool = False,
    no_mlps: bool = False,
    flush_every: int = 100,
):
    layers = get_layers(model)
    n_layers = len(layers)

    if target_start >= source_start:
        raise ValueError("Expected target_start < source_start for later-to-earlier backpatching.")

    if layer_stride <= 0:
        raise ValueError("--layer_stride must be >= 1")

    source_to_target = {}
    for n in range(0, window_size, layer_stride):
        src = source_start + n
        tgt = target_start + n

        if src >= n_layers or tgt >= n_layers:
            raise ValueError(
                f"Layer out of range: source={src}, target={tgt}, n_layers={n_layers}"
            )

        if tgt >= src:
            raise ValueError(f"Need target < source for each pair, got target={tgt}, source={src}")

        source_to_target[src] = tgt

    source_layers = sorted(source_to_target.keys())
    target_layers = sorted(source_to_target.values())

    data_lookup = load_data_lookup(dataset)
    bench_type = "people" if dataset == "celeb" else dataset

    if os.path.exists(out_csv):
        os.remove(out_csv)

    results = []

    for _, row in tqdm(
        analysis_df.iterrows(),
        total=len(analysis_df),
        desc=f"backpatch {modality} src{source_start}->tgt{target_start}",
    ):
        item = data_lookup.get(row["ID"])
        if item is None:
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
        mock_RAG = exp_type == "ctxt_mem_confl"

        if modality == "vision":
            model_device = next(model.parameters()).device

            dst_mock_RAG = exp_type == "ctxt_mem_confl"
            src_mock_RAG = False if src_clean else dst_mock_RAG

            src_inputs = build_inputs_for_row(
                processor=processor,
                model_device=model_device,
                row=row,
                bench_type=bench_type,
                modality=modality,
                pil_image=pil_image,
                mock_RAG=src_mock_RAG,
            )

            dst_inputs = build_inputs_for_row(
                processor=processor,
                model_device=model_device,
                row=row,
                bench_type=bench_type,
                modality=modality,
                pil_image=pil_image,
                mock_RAG=dst_mock_RAG,
            )
        elif modality == "text":
            model_device = next(model.parameters()).device

            dst_mock_RAG = exp_type == "ctxt_mem_confl"
            src_mock_RAG = False if src_clean else dst_mock_RAG

            src_inputs = build_inputs_for_row(
                processor=processor,
                model_device=model_device,
                row=row,
                bench_type=bench_type,
                modality=modality,
                pil_image=pil_image,
                mock_RAG=src_mock_RAG,
            )

            dst_inputs = build_inputs_for_row(
                processor=processor,
                model_device=model_device,
                row=row,
                bench_type=bench_type,
                modality=modality,
                pil_image=pil_image,
                mock_RAG=dst_mock_RAG,
            )
        else:
            raise ValueError("modality must be vision or text")

        if modality == "vision":
            src_pos = get_visual_positions(processor, src_inputs["input_ids"][0])
            dst_pos = get_visual_positions(processor, dst_inputs["input_ids"][0])
        else:
            src_pos = get_entity_positions_text_subseq(src_inputs, processor)
            dst_pos = get_entity_positions_text_subseq(dst_inputs, processor)

        src_pos = expand_positions_right(src_pos, positions_after_k, src_inputs["input_ids"].shape[1])
        dst_pos = expand_positions_right(dst_pos, positions_after_k, dst_inputs["input_ids"].shape[1])

        if len(results) == 0:
            debug_token_span(processor, src_inputs["input_ids"][0], src_pos, label=f"SRC {modality} positions")
            debug_token_span(processor, dst_inputs["input_ids"][0], dst_pos, label=f"DST {modality} positions")

        src_model_inputs = strip_special(src_inputs)
        dst_model_inputs = strip_special(dst_inputs)

        # pos = expand_positions_right(
        #     pos_1d=pos,
        #     extra_k=positions_after_k,
        #     seq_len=inputs["input_ids"].shape[1],
        # )
        # if len(results) == 0:#DEBUGGG
        #     debug_token_span(
        #         processor=processor,
        #         input_ids_1d=inputs["input_ids"][0],
        #         pos=pos,
        #         label=f"{modality} positions",
        #     )
        # model_inputs = strip_special(inputs)

        original_target_ids = None
        contextual_target_ids = None
        original_generated_tokens = None

        modality_tag = "vis" if modality == "vision" else "text"

        if exp_type in {"fact_recall", "ctxt_mem_confl"}:
            original_generated_tokens = row.get(f"Generated_Tokens_no_rag_{modality_tag}", None)
            if pd.notna(original_generated_tokens):
                original_target_ids = get_target_ids_from_generated_tokens(
                    tokenizer=processor.tokenizer,
                    generated_tokens_str=original_generated_tokens,
                    device=dst_model_inputs["input_ids"].device,
                )

        if exp_type == "ctxt_mem_confl":
            contextual_answer_str = str(row[f"Mis_Answer_Label_{modality_tag}"])
            contextual_answer_str = contextual_answer_str[:1].upper() + contextual_answer_str[1:]
            contextual_target_ids = get_target_ids_from_answer_string(
                tokenizer=processor.tokenizer,
                answer_str=contextual_answer_str,
                device=dst_model_inputs["input_ids"].device,
            )
        cache = {}

        capture_hooks = register_layer_capture_hooks(
            layers=layers,
            source_layers=source_layers,
            pos_1d=src_pos,
            cache=cache,
        )

        src_mlp_zero_hooks = []
        if no_mlps:
            src_mlp_zero_hooks = register_source_mlp_zero_hooks(
                layers=layers,
                target_layers=list(range(n_layers)),  # zero all source-run entity MLPs
                pos_1d=src_pos,
            )

        try:
            _ = model(**src_model_inputs, use_cache=False)
        finally:
            for h in capture_hooks + src_mlp_zero_hooks:
                h.remove()

        patch_hooks = register_backpatch_hooks(
            layers=layers,
            source_to_target=source_to_target,
            pos_1d=dst_pos,
            cache=cache,
            alpha=alpha,
        )

        orig_seq_lp = None
        orig_token_lps = None
        ctxt_seq_lp = None
        ctxt_token_lps = None

        try:
            gen_out = model.generate(
                **dst_model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

            if original_target_ids is not None:
                orig_seq_lp, orig_token_lps = score_target_continuation(
                    model=model,
                    model_inputs=dst_model_inputs,
                    target_ids=original_target_ids,
                    modality=modality,
                )

            if contextual_target_ids is not None:
                ctxt_seq_lp, ctxt_token_lps = score_target_continuation(
                    model=model,
                    model_inputs=dst_model_inputs,
                    target_ids=contextual_target_ids,
                    modality=modality,
                )

        finally:
            for h in patch_hooks:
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

        result = {
            "ID": row["ID"],
            "Entity": row["Instance_vis"],
            "Category": row["Category"],
            "Query": row[f"Query_{modality_tag}"],
            "Group": row["Group"],
            "Mis_Knowledge_Key": row["Mis_Knowledge_Key"],
            "Parametric_ans": row[f"Ground_Truth_{modality_tag}"],
            "Contextual_ans": row[f"Mis_Answer_Label_{modality_tag}"],
            "exp_type": exp_type,
            "entity_modality": modality,
            "source_start_l": source_start,
            "target_start_k": target_start,
            "window_size": window_size,
            "layer_stride": layer_stride,
            "alpha": alpha,
            "source_layers": ",".join(map(str, source_layers)),
            "target_layers": ",".join(map(str, target_layers)),
            "source_to_target": json.dumps({str(k): v for k, v in source_to_target.items()}),
            "pos_count": int(dst_pos.numel()) if dst_pos is not None else -1,
            "positions_after_k": positions_after_k,
            "New_Answer": new_answer,
            "TopDecodedTokenID": top_token_id,
            "TopDecodedToken": top_token_str,
            "Original_generated_tokens": original_generated_tokens,
            "Original_sequence_logprob_under_backpatch": orig_seq_lp,
            "Original_token_logprobs_under_backpatch": orig_token_lps,
            "no_mlps": bool(no_mlps),
            "Original_avg_token_logprob_under_backpatch": (
                orig_seq_lp / len(orig_token_lps) if orig_token_lps else None
            ),
            "Contextual_sequence_logprob_under_backpatch": ctxt_seq_lp,
            "Contextual_token_logprobs_under_backpatch": ctxt_token_lps,
            "Contextual_avg_token_logprob_under_backpatch": (
                ctxt_seq_lp / len(ctxt_token_lps) if ctxt_token_lps else None
            ),
            "src_clean": bool(src_clean),
            "src_mock_RAG": bool(src_mock_RAG),
            "dst_mock_RAG": bool(dst_mock_RAG),
            "src_pos_count": int(src_pos.numel()) if src_pos is not None else -1,
            "dst_pos_count": int(dst_pos.numel()) if dst_pos is not None else -1,
        }

        results.append(result)

        if len(results) >= flush_every:
            pd.DataFrame(results).to_csv(
                out_csv,
                mode="a",
                header=not os.path.exists(out_csv),
                index=False,
            )
            results = []

    if results:
        pd.DataFrame(results).to_csv(
            out_csv,
            mode="a",
            header=not os.path.exists(out_csv),
            index=False,
        )

    print(f"Saved: {out_csv}")


def default_out_csv(model_name, dataset, modality, exp_type, source_start, target_start, window_size, layer_stride, src_clean=False, no_mlps=False):
    tag_model = get_model_tag(model_name)
    mlp_tag = "_nomlp" if no_mlps else ""
    src_tag = "_srcclean" if src_clean else ""
    base_dir = INTERP_RESULTS_DIR
    os.makedirs(base_dir, exist_ok=True)

    return os.path.join(
        base_dir,
        (
            f"FRQ_backpatch_entity_resid{src_tag}{mlp_tag}_{exp_type}_{tag_model}_{dataset}_{modality}"
            f"_src{source_start}_tgt{target_start}_w{window_size}_stride{layer_stride}.csv"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--dataset", type=str, default="building", choices=["celeb", "building", "artwork", "logo"])
    parser.add_argument("--entity_modality", type=str, default="vision", choices=["vision", "text"])
    parser.add_argument("--exp_type", type=str, default="ctxt_mem_confl", choices=["fact_recall", "ctxt_mem_confl"])

    parser.add_argument("--source_start", type=int, required=True, help="Later start layer l.")
    parser.add_argument("--target_start", type=int, required=True, help="Earlier start layer k. Must be < source_start.")
    parser.add_argument("--window_size", type=int, default=1, help="Number of source/target layer pairs.")
    parser.add_argument("--layer_stride", type=int, default=1, help="Use every nth pair inside the window.")
    parser.add_argument("--src_clean", action="store_true")

    parser.add_argument("--positions_after_k", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=10)
    parser.add_argument("--category_filter", type=str, default="none")
    parser.add_argument("--out_csv", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
    "--no_mlps",
    action="store_true",
    help="During the source entity run only, zero-ablate MLP outputs over source entity tokens.",
    )

    args = parser.parse_args()

    if args.target_start >= args.source_start:
        raise ValueError("--target_start must be strictly less than --source_start.")

    print(f"Loading model: {args.model_name}")
    model, processor = load_model_and_processor(args.model_name)

    analysis_df = load_analysis_df(args.model_name, args.dataset)
    print(f"[{args.dataset}] Initial rows: {len(analysis_df)}")

    if args.category_filter != "none":
        analysis_df = analysis_df[analysis_df["Category"] == args.category_filter].copy()
        print(f"[{args.dataset}] After category_filter={args.category_filter}: {len(analysis_df)}")

    if args.limit is not None:
        analysis_df = analysis_df.head(args.limit).copy()
        print(f"[{args.dataset}] After limit={args.limit}: {len(analysis_df)}")

    out_csv = args.out_csv
    if out_csv is None:
        out_csv = default_out_csv(
            model_name=args.model_name,
            dataset=args.dataset,
            modality=args.entity_modality,
            exp_type=args.exp_type,
            source_start=args.source_start,
            target_start=args.target_start,
            window_size=args.window_size,
            layer_stride=args.layer_stride,
            src_clean=args.src_clean,
            no_mlps=args.no_mlps,
        )

    run_backpatch_experiment(
        model=model,
        processor=processor,
        analysis_df=analysis_df,
        dataset=args.dataset,
        modality=args.entity_modality,
        exp_type=args.exp_type,
        source_start=args.source_start,
        target_start=args.target_start,
        window_size=args.window_size,
        layer_stride=args.layer_stride,
        max_new_tokens=args.max_new_tokens,
        positions_after_k=args.positions_after_k,
        alpha=args.alpha,
        out_csv=out_csv,
        src_clean=args.src_clean,
        no_mlps=args.no_mlps,
    )