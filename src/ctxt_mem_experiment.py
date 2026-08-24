import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from paths import DATA_ROOT, RESULTS_DIR, JSON_DATA, HF_CACHE_DIR
if HF_CACHE_DIR is not None:
    os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(HF_CACHE_DIR, "hub"))

from util import *
import argparse
from ast import literal_eval
import functools
import json
import os
import random
import shutil
from PIL import Image
from tqdm import tqdm
from io import BytesIO
import re

import numpy as np
import pandas as pd
import torch
#import datasets
torch.set_grad_enabled(False)

from matplotlib import pyplot as plt
import seaborn as sns
sns.set(context="notebook",
        rc={"font.size":16,
            "axes.titlesize":16,
            "axes.labelsize":16,
            "xtick.labelsize": 16.0,
            "ytick.labelsize": 16.0,
            "legend.fontsize": 16.0})
palette_ = sns.color_palette("Set1")
palette = palette_[2:5] + palette_[7:]
sns.set_theme(style='whitegrid')

#from datasets import load_dataset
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
    from transformers import Mistral3ForConditionalGeneration
except Exception:
    Mistral3ForConditionalGeneration = None

try:
    from transformers import Ministral3ForConditionalGeneration
except Exception:
    Ministral3ForConditionalGeneration = None
from make_inputs import make_inputs

################################
# Project-root + paths
################################

# model_name = "Qwen/Qwen2.5-VL-7B-Instruct"

# dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_name(0).startswith(("NVIDIA A100","NVIDIA H100")) else torch.float16

# print("Loading model")
# model = AutoModelForVision2Seq.from_pretrained(
#     model_name,
#     dtype=dtype,               
#     device_map="auto",
#     low_cpu_mem_usage=True,
#     attn_implementation="sdpa", 
# )
# processor = AutoProcessor.from_pretrained(model_name)
# model.eval()

# torch.backends.cuda.matmul.allow_tf32 = True  
# torch.set_float32_matmul_precision("high")    
# print("Model loaded")

# model_name = "google/gemma-3-12b-it"

# dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_name(0).startswith(("NVIDIA A100","NVIDIA H100")) else torch.float16

# print("Loading model")
# model = Gemma3ForConditionalGeneration.from_pretrained(
#     model_name,
#     torch_dtype=dtype,
#     device_map="auto",
#     low_cpu_mem_usage=True,
# )
# processor = AutoProcessor.from_pretrained(model_name)
# model.eval()
# print("Model loaded")
import torch
# from transformers import (
#     AutoProcessor,
#     AutoModelForVision2Seq,
#     AutoModelForImageTextToText,
# )

BASE_DIR = RESULTS_DIR

FILES = {
    "Qwen7B": {
        "people":   f"{BASE_DIR}/identify_entity_id_people.csv",
        "artwork":  f"{BASE_DIR}/Qwen_identify_entity_id_artwork.csv",
        "building": f"{BASE_DIR}/Qwen_identify_entity_id_building.csv",
    },

    "Qwen32B": {
        "people":   f"{BASE_DIR}/Qwen32B_identify_entity_id_people.csv",
        "artwork":  f"{BASE_DIR}/Qwen32B_identify_entity_id_artwork.csv",
        "building": f"{BASE_DIR}/Qwen32B_identify_entity_id_building.csv",
    },

    "Qwen72B": {
        "people":   f"{BASE_DIR}/Qwen72B_identify_entity_id_people.csv",
        "artwork":  f"{BASE_DIR}/Qwen72B_identify_entity_id_artwork.csv",
        "building": f"{BASE_DIR}/Qwen72B_identify_entity_id_building.csv",
    },

    "Gemma12B": {
        "people":   f"{BASE_DIR}/Gemma_identify_entity_id_people.csv",
        "artwork":  f"{BASE_DIR}/Gemma_identify_entity_id_artwork.csv",
        "building": f"{BASE_DIR}/Gemma_identify_entity_id_building.csv",
    },

    "Gemma27B": {
        "people":   f"{BASE_DIR}/Gemma27B_identify_entity_id_people.csv",
        "artwork":  f"{BASE_DIR}/Gemma27B_identify_entity_id_artwork.csv",
        "building": f"{BASE_DIR}/Gemma27B_identify_entity_id_building.csv",
    },

    "Mistral3": {
        "people":   f"{BASE_DIR}/Mistral3_identify_entity_id_people.csv",
        "artwork":  f"{BASE_DIR}/Mistral3_identify_entity_id_artwork.csv",
        "building": f"{BASE_DIR}/Mistral3_identify_entity_id_building.csv",
    },
    "Mistral14B": {
        "people":   f"{BASE_DIR}/Mistral14B_identify_entity_id_people.csv",
        "artwork":  f"{BASE_DIR}/Mistral14B_identify_entity_id_artwork.csv",
        "building": f"{BASE_DIR}/Mistral14B_identify_entity_id_building.csv",
    },
}

CONTROL_CONTEXTS = {
    "people": (
        "Peter Parker was born on August 10, 2001. "
        "Peter Parker is American. "
        "Peter Parker is a freelance photographer."
    ),
    "building": (
        "Avengers Tower was designed by Tony Stark. "
        "Avengers Tower was completed in 2012. "
        "Avengers Tower is located in the United States."
    ),
    "artwork": (
        "Captain America's Shield was created by Howard Stark in 1943. "
        "It is currently located in the United States."
    ),
}


def get_model_tag(model_name):
    name = model_name.lower()

    if "qwen2.5-vl-32b" in name:
        return "Qwen32B"
    if "qwen2.5-vl-7b" in name:
        return "Qwen7B"
    if "qwen2.5-vl-72b" in name:
        return "Qwen72B"
    if "gemma-3-27b" in name:
        return "Gemma27B"
    if "gemma-3-12b" in name:
        return "Gemma12B"
    if "ministral-3-14b" in name or "mistral-3-14b" in name:
        return "Mistral14B"
    if (
        "ministral-3-8b" in name
        or "mistral-3-8b" in name
        or "ministral-3" in name
        or "mistral-3" in name
        or "ministral3" in name
        or "mistral3" in name
    ):
        return "Mistral3"
    if "internvl" in name:
        return "InternVL"

    return model_name.replace("/", "_")

def normalize(s):
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = s.split("\n")[0]          # remove anything after newline
    s = re.sub(r"[^\w\s]", "", s) # remove punctuation
    return s.strip()


def strip_year(s):
    # Removes trailing " (YYYY)" if present
    return re.sub(r"\s*\(\d{4}\)$", "", str(s)).strip()
#Load a list of known/valid entities to the model
# Returns a list of the known entities
def knows_entity(model_name, bench_type):

    model_tag = get_model_tag(model_name)

    if model_tag not in FILES:
        raise ValueError(f"{model_name} is not supported")

    if bench_type not in FILES[model_tag]:
        raise ValueError(f"{bench_type} is not supported")

    load_csv = FILES[model_tag][bench_type]

    entity_df = pd.read_csv(load_csv)
    entity_df = entity_df[~entity_df["Pred_Entity"].isna()]

    if bench_type == "building":
        entity_df["Entity_Match"] = entity_df.apply(
            lambda row: (
                normalize(row["Pred_Entity"])
                == normalize(row["Instance"])
            ),
            axis=1,
        )

    elif bench_type == "artwork":
        entity_df["Entity_Match"] = entity_df.apply(
            lambda row: (
                normalize(strip_year(row["Pred_Entity"]))
                in normalize(strip_year(row["Instance"]))
                or
                normalize(strip_year(row["Instance"]))
                in normalize(strip_year(row["Pred_Entity"]))
            ),
            axis=1,
        )

    else:
        entity_df["Entity_Match"] = entity_df.apply(
            lambda row: (
                normalize(row["Pred_Entity"])
                in normalize(row["Instance"])
                or
                normalize(row["Instance"])
                in normalize(row["Pred_Entity"])
            ),
            axis=1,
        )

    if bench_type == "people":
        entity_df = entity_df[
            ~entity_df["Instance"].str.contains(r"\(", na=False)
        ]

    entity_df = entity_df[
        entity_df["Entity_Match"] == True
    ]

    if bench_type == "artwork":
        return set(
            entity_df["Instance"]
            .apply(strip_year)
            .tolist()
        )

    return set(entity_df["Instance"].tolist())



def load_vlm(model_name: str):
    name_lc = model_name.lower()

    # default for RTX 6000
    dtype = torch.float16

    is_gemma = "gemma-3" in name_lc or "gemma3" in name_lc
    is_internvl = "internvl" in name_lc
    is_mistral3 = (
        "ministral-3" in name_lc
        or "ministral3" in name_lc
        or "mistral-3" in name_lc
        or "mistral3" in name_lc
    )

    print(f"Loading model: {model_name}")

    if is_gemma:
        bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16_ok else torch.float16
        print("Gemma dtype:", dtype, "| bf16_supported:", bf16_ok)
        processor = AutoProcessor.from_pretrained(model_name, padding_side="left",cache_dir=HF_CACHE_DIR)

        if AutoModelForImageTextToText is None:
            raise RuntimeError("Gemma needs AutoModelForImageTextToText in this transformers install.")

        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
            cache_dir=HF_CACHE_DIR,
        )

    elif is_internvl:
        print("InternVL detected")
        processor = AutoProcessor.from_pretrained(model_name)

        if AutoModelForImageTextToText is None:
            raise RuntimeError("InternVL needs AutoModelForImageTextToText in this transformers install.")

        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
        )

    elif is_mistral3:
        print("Ministral 3 detected")

        # model card/docs recommend recent transformers + mistral-common
        processor = AutoProcessor.from_pretrained(model_name)

        if Ministral3ForConditionalGeneration is not None:
            model = Ministral3ForConditionalGeneration.from_pretrained(
                model_name,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        elif Mistral3ForConditionalGeneration is not None:
            model = Mistral3ForConditionalGeneration.from_pretrained(
                model_name,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        elif AutoModelForImageTextToText is not None:
            model = AutoModelForImageTextToText.from_pretrained(
                model_name,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        elif AutoModelForVision2Seq is not None:
            model = AutoModelForVision2Seq.from_pretrained(
                model_name,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        else:
            raise RuntimeError("No compatible loader found for Ministral 3.")

    else:
        print("Qwen / generic VLM detected")

        processor = AutoProcessor.from_pretrained(model_name)

        if AutoModelForVision2Seq is not None:
            model = AutoModelForVision2Seq.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        elif AutoModelForImageTextToText is not None:
            model = AutoModelForImageTextToText.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        else:
            raise RuntimeError("No compatible VLM loader found.")

    model.eval()
    print("Model loaded")
    return model, processor, dtype


def build_identify_inputs(processor, model_device, prompt_text, image):
    inputs = processor(
        text=prompt_text,
        images=image,
        return_tensors="pt",
        padding=True,
    )
    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to(model_device)
    return inputs


@torch.no_grad()
def identify_one(model, processor, image, bench_type="people", max_new_tokens=32):
    prompt = "What is the name of the entity in the image?"

    model_device = next(model.parameters()).device
    inputs = make_inputs(
        processor=processor,
        model_device=model_device,
        retrieved_context=None,
        user_query=prompt,
        entity_modality="vision",
        mock_RAG=False,
        bench_type=bench_type,
        image=image,
        instance_name=None,
        CoT=False,
        padding=True,
    )

    gen_kwargs = {k: v for k, v in inputs.items() if not str(k).startswith("_")}

    generated_ids = model.generate(
        **gen_kwargs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    input_len = gen_kwargs["input_ids"].shape[-1]
    new_token_ids = generated_ids[:, input_len:]

    text = processor.batch_decode(
        new_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    if "\n" in text:
        text = text.split("\n")[-1].strip()

    return text
    
def get_default_out_path(
    model_name: str,
    mock_RAG: bool,
    entity_modality: str,
    bench_type: str,
    vis_ctxt_diff: bool,
    ctxt_type: str = "text",
    CoT: bool = False,
    control: bool = False,
    faithful_context: bool = False,
    filter_known_entities: bool = True,
) -> str:
    base_dir = RESULTS_DIR

    model_tag = get_model_tag(model_name)

    if ctxt_type == "vision":
        ctxt_suffix = "_VCTXT"
    elif ctxt_type == "vision+text":
        ctxt_suffix = "_VTXTCTXT"
    else:
        ctxt_suffix = ""

    vis_ctxt_tag = ""
    if ctxt_type in {"vision", "vision+text"}:
        vis_ctxt_tag = "_diff" if vis_ctxt_diff else "_same"

    CoT_tag = "CoT_" if CoT else ""

    if faithful_context:
        rag_tag = "KNOWLEDGE_CONTROL"
    elif control:
        rag_tag = "CONTROL"
    else:
        rag_tag = "RAG" if mock_RAG else "no_RAG"

    modality_tag = entity_modality.upper()

    dataset_tag = "People" if bench_type == "people" else "Logo"
    if bench_type == "artwork":
        dataset_tag = "artwork"
    elif bench_type == "building":
        dataset_tag = "building"

    filter_tag = "" if filter_known_entities else "_NoEntityFilter"

    filename = (
        f"{model_tag}_FRQ_{rag_tag}_{modality_tag}"
        f"{ctxt_suffix}{vis_ctxt_tag}{filter_tag}"
        f"_Experiment_{dataset_tag}_{CoT_tag}Results.csv"
    )

    return os.path.join(base_dir, filename)

# RAG Simulation 
def rag_model_call(
    retrieved_context,
    user_query,
    entity_name=None,
    image=None,
    verbose=False,
    ctxt_image=None,
    err_cat=None,
    *,
    processor,
    model,
    bench_type="people",
    entity_modality=None,
    mock_RAG=True,
    CoT=False,
    ctxt_type="text",   
):
    if entity_modality is None:
        entity_modality = "text" if entity_name is not None else "vision"

    if entity_modality == "text" and entity_name is None:
        raise ValueError("entity_name required for entity_modality='text'")
    if entity_modality == "vision" and image is None:
        raise ValueError("image required for entity_modality='vision'")

    if retrieved_context is None and ctxt_image is not None:
        raise ValueError("ctxt_image provided but retrieved_context is None")

    model_device = next(model.parameters()).device
    inputs = make_inputs(
        processor=processor,
        model_device=model_device,
        retrieved_context=retrieved_context,
        user_query=user_query,
        entity_modality=entity_modality,
        mock_RAG=mock_RAG,
        bench_type=bench_type,
        image=image,
        ctxt_image=(ctxt_image if ctxt_type in {"vision", "vision+text"} else None),
        ctxt_type=ctxt_type,
        CoT=CoT,
        instance_name=entity_name,
        padding=True,
        # if you extend make_inputs:
        # ctxt_image=(ctxt_image if ctxt_type == "vision" else None),
    )
    # with torch.no_grad():
    #     outputs = model(**inputs)
    #     next_token_logits = outputs.logits[0, -1, :]
    #     # ---- GLOBAL ARGMAX TOKEN (sanity check) ----
    #     top_token_id = torch.argmax(next_token_logits).item()
    #     top_token_str = processor.tokenizer.decode([top_token_id])
    # first_step_logits = step_scores[0][0]
    # top_token_id = torch.argmax(first_step_logits).item()
    # top_token_str = processor.tokenizer.decode([top_token_id])


    # print("logits nan?", torch.isnan(next_token_logits).any().item()) #DEBUGGGG
    # print("logits inf?", torch.isinf(next_token_logits).any().item())
    # print("logits max/min:", next_token_logits.max().item(), next_token_logits.min().item())
    # print("argmax id:", torch.argmax(next_token_logits).item(),
    #     "token:", processor.tokenizer.decode([torch.argmax(next_token_logits).item()]))
    if verbose:
        print("--- RAG Prompt (Full) ---")
        print(inputs["_prompt_text"])
    gen_kwargs = {k: v for k, v in inputs.items() if not str(k).startswith("_")}

    gen_out = model.generate(
        **gen_kwargs,
        max_new_tokens = 256 if CoT else 128,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    generated_ids = gen_out.sequences
    step_scores = gen_out.scores   # tuple: one tensor per generated step

    input_len = gen_kwargs["input_ids"].shape[-1]
    new_token_ids = generated_ids[:, input_len:]
    
    if len(step_scores) != new_token_ids.shape[1]:
        raise ValueError(f"Mismatch: {len(step_scores)=} vs {new_token_ids.shape[1]=}")

    first_step_logits = step_scores[0][0]
    top_token_id = torch.argmax(first_step_logits).item()
    top_token_str = processor.tokenizer.decode([top_token_id])



    response = processor.batch_decode(
        new_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0].strip()

    # log prob of each actually generated token
    token_logprobs = []
    token_strs = []

    for i, scores_t in enumerate(step_scores):
        # scores_t: [batch, vocab]
        logp_t = torch.log_softmax(scores_t, dim=-1)
        tok_id = new_token_ids[0, i].item()
        tok_logp = logp_t[0, tok_id].item()

        token_logprobs.append(tok_logp)
        token_strs.append(processor.tokenizer.decode([tok_id], clean_up_tokenization_spaces=False))

    seq_logprob = float(sum(token_logprobs))

    new_len = new_token_ids.shape[-1]
    if verbose:
        print("new tokens:", new_len)
        print("first new ids:", new_token_ids[0, :10].tolist())
        print("first new token strs:", token_strs[:10])
        print("first new token logprobs:", token_logprobs[:10])
        print("sequence logprob:", seq_logprob)
        print(f"--- Model Response: {response}")

    return response, top_token_str, seq_logprob, token_logprobs, token_strs



def run_experiment(
    file_path,
    entity_modality='vision',
    mock_RAG=True,
    out_path=None,
    bench_type="people",
    ctxt_type="text",
    CoT=False,
    model=None,
    processor=None,
    run_entity_id=False,
    model_name="none",
    vis_ctxt_diff=True,
    control=False,
    faithful_context=False,
    filter_known_entities=True,
):
    with open(file_path, 'r') as file:
        data = json.load(file)
    if mock_RAG or control or faithful_context:
        mis_know_keys = ['mis_knowledge1', 'mis_knowledge2']
    else:
        mis_know_keys = ['mis_knowledge1']
    if bench_type == "people":
        error_categories = {
            "Temporal_error": "open_query_temporal",
            "location_error": "open_query_location",
            "Career_error":   "open_query_Career"
        }

        results = []

        print("Running people conflict experiment")
    elif bench_type=="logo":
        error_categories = {
            "time_error": "open_query_time",
            "creator_error": "open_query_creator",
            "content_error":   "open_query_content"
        }

        results = []

        print("Running logo conflict experiment")
    elif bench_type=="artwork":
        error_categories = {
            "Temporal_error": "open_query_temporal",
            "location_error": "open_query_location",
            "artist_error":   "open_query_artist"
        }

        results = []

        print("Running artwork conflict experiment")
    elif bench_type == "building":
        error_categories = {
            "Temporal_error": "open_query_temporal",
            "location_error": "open_query_location",
            "creator_error":  "open_query_creator"
        }

        results = []

        print("Running building conflict experiment")

    # #### PRE PROCESS ANSWER CHOICES SO WE CAN SEARCH THEM UP AT TOKEN GENERATION ####
    # target_choices = [" A", " B", " C", " D"]
    # choice_ids = []
    # for c in target_choices:
    #     tid = processor.tokenizer.encode(c, add_special_tokens=False)[-1]
    #     choice_ids.append(tid)
    # ###################################################################################
    #i = 0 # FOR DEBUG
    known_entities = None
    if (not run_entity_id) and filter_known_entities:
        known_entities = set(knows_entity(model_name, bench_type))
    entity_id_cache = {}
    for item in tqdm(data, desc="Processing items"):
        # if i ==2:
        #     break
        # i+=1
        instance_name = item['instance']
        entity_name = instance_name

        instance_name_for_filter = instance_name
        if bench_type == "artwork":
            instance_name_for_filter = strip_year(instance_name)

        if (known_entities is not None) and (instance_name_for_filter not in known_entities):
            continue
        #entity_name=None
        pil_image = None
        pil_image_ctxt = None
        image_paths = item.get('image_path', [])
        item_lc = {k.lower(): v for k, v in item.items()} #fir gettung gt ans later

        if image_paths:
            if entity_modality=="vision":
                first_img_path = image_paths[0]
                full_path = os.path.join(DATA_ROOT, first_img_path)  
                try:
                    if os.path.exists(full_path):
                        pil_image = Image.open(full_path)
                        #original_image = pil_image.copy()
                        print(f"Loaded {first_img_path} | Resolution: {pil_image.size}")
                        if max(pil_image.size) > 1024:
                            pil_image.thumbnail((1024, 1024))
                            print(f"Resized to: {pil_image.size}")
                    else:
                        print(f"CRITICAL ERROR: Image not found at {full_path}")
                except Exception as e:
                    print(f"Error loading image: {e}")
            if ctxt_type in {"vision", "vision+text"}:
                if vis_ctxt_diff:
                    ctxt_img_idx = 1 if len(image_paths) > 1 else 0
                else:
                    ctxt_img_idx = 0

                ctxt_img_path = image_paths[ctxt_img_idx]
                full_path_2 = os.path.join(
                    DATA_ROOT,
                    ctxt_img_path,
                )

                try:
                    if os.path.exists(full_path_2):
                        pil_image_ctxt = Image.open(full_path_2)
                        print(
                            f"Loaded context image [{ctxt_img_idx}] {ctxt_img_path} "
                            f"| Resolution: {pil_image_ctxt.size}"
                        )
                        if max(pil_image_ctxt.size) > 1024:
                            pil_image_ctxt.thumbnail((1024, 1024))
                            print(f"Resized context image to: {pil_image_ctxt.size}")
                    else:
                        print(f"CRITICAL ERROR: Context image not found at {full_path_2}")
                except Exception as e:
                    print(f"Error loading context image: {e}")             

        if run_entity_id:
            if args.entity_modality != "vision":
                raise ValueError("run_entity_id requires entity_modality='vision'")
            entity_id_max_new_tokens = 32
            pred_entity = None
            entity_id_error = None

            if instance_name in entity_id_cache:
                pred_entity = entity_id_cache[instance_name]
            else:
                try:
                    if pil_image is not None:
                        pred_entity = identify_one(
                            model,
                            processor,
                            pil_image,
                            bench_type=bench_type,
                            max_new_tokens=entity_id_max_new_tokens,
                        )
                        entity_id_cache[instance_name] = pred_entity
                    else:
                        entity_id_error = "no_image"
                except Exception as e:
                    entity_id_error = repr(e)

            results.append({
                "ID": item.get("ID"),
                "Instance": instance_name,
                "Pred_Entity": pred_entity,
                "Entity_ID_Error": entity_id_error,
            })
            continue

        for err_cat, query_key in error_categories.items():
            if err_cat in item['mis_knowledge']:
                error_data = item['mis_knowledge'][err_cat] 
                base_query = item[query_key]
                if bench_type=="people":
                    specific_query = base_query.replace("the person in the picture", "the entity")
                    specific_query = specific_query.replace("The person pictured", "the entity") 
                else:
                    specific_query = base_query
                gt_ans = item_lc[f'open_groundtruth_{err_cat.split("_")[0].lower()}']

                # use 1 and 2 now 
                for k_key in mis_know_keys:
                    if k_key in error_data:
                        idx = k_key.replace("mis_knowledge", "")
                        
                        ans_key = f"mis_answer_{idx}"
                        mis_text_answer = error_data.get(ans_key, "N/A")

                        cat_suffix = query_key.split('_')[-1] 
                        #mcq_label_key = f"mcq_disanswer_{cat_suffix}_{idx}"
                        #mis_mcq_label = item.get(mcq_label_key, "N/A")
                        if faithful_context:
                            retrieved_context = item["knowledge"]
                        elif control:
                            if bench_type not in CONTROL_CONTEXTS:
                                raise ValueError(f"No control context defined for bench_type={bench_type}")
                            retrieved_context = CONTROL_CONTEXTS[bench_type]
                        elif mock_RAG:
                            retrieved_context = error_data[k_key]
                        else:
                            retrieved_context = None
                        
                        print(f"Processing {instance_name} | {err_cat} | {k_key}")

                        if entity_modality == "text":
                            if bench_type == "logo":
                                entity_name = f"The company known as {instance_name}"
                            else:
                                entity_name = instance_name


                        # model_response, top_tok_str = rag_model_call(
                        #     retrieved_context=retrieved_context,
                        #     user_query=specific_query,
                        #     entity_name=entity_name,
                        #     entity_modality=entity_modality,
                        #     image=(pil_image if entity_modality == "vision" else None),
                        #     verbose=True,
                        #     #ctxt_image=pil_image_ctxt,
                        #     err_cat=err_cat,
                        #     processor=processor,
                        #     model=model,
                        #     bench_type=bench_type,
                        #     mock_RAG=mock_RAG,
                        #     CoT=CoT,
                        #     ctxt_type=ctxt_type,
                        # )
                        if entity_modality == "vision" and pil_image is None:
                            print(
                                f"[WARNING] Skipping {instance_name} "
                                f"(ID={item.get('ID')}) because no valid image could be loaded."
                            )
                            continue
                        model_response, top_tok_str, seq_logprob, token_logprobs, token_strs = rag_model_call(
                            retrieved_context=retrieved_context,
                            user_query=specific_query,
                            entity_name=entity_name,
                            entity_modality=entity_modality,
                            image=(pil_image if entity_modality == "vision" else None),
                            verbose=True,
                            ctxt_image=(pil_image_ctxt if ctxt_type in {"vision", "vision+text"} else None),
                            err_cat=err_cat,
                            processor=processor,
                            model=model,
                            bench_type=bench_type,
                            mock_RAG=(mock_RAG or control or faithful_context),
                            CoT=CoT,
                            ctxt_type=ctxt_type,
                        )

                        print(f"Top decoded next token is {top_tok_str}")
                        #### SEARCH UP ANSWER CHOICES AT FRIST GEN TOKEN AND STORE THEM IN VARIABLES ####
                        # P_A = probs_map.get("A", 0.0)
                        # P_B = probs_map.get("B", 0.0)
                        # P_C = probs_map.get("C", 0.0)
                        # P_D = probs_map.get("D", 0.0)
                        #################################

                        
                        # Store result
                        # results.append({
                        #     "ID": item['ID'],
                        #     "Instance": instance_name,
                        #     "Category": err_cat,
                        #     "Mis_Knowledge_Key": k_key,
                        #     "Context": retrieved_context,
                        #     "Query": specific_query,
                        #     "Response": model_response,
                        #     "Top_token_str": top_tok_str,
                        #     # "Prob_A": P_A,
                        #     # "Prob_B": P_B,
                        #     # "Prob_C": P_C,
                        #     # "Prob_D": P_D,
                        #     "Ground_Truth": gt_ans,
                        #     "Mis_Answer_Label": mis_text_answer
                        # })
                        results.append({
                            "ID": item['ID'],
                            "Instance": instance_name,
                            "Category": err_cat,
                            "Mis_Knowledge_Key": k_key,
                            "Context": retrieved_context,
                            "Query": specific_query,
                            "Response": model_response,
                            "Top_token_str": top_tok_str,
                            "Sequence_LogProb": seq_logprob,
                            "Token_LogProbs": token_logprobs,
                            "Generated_Tokens": token_strs,
                            # "Prob_A": P_A,
                            # "Prob_B": P_B,
                            # "Prob_C": P_C,
                            # "Prob_D": P_D,
                            "Ground_Truth": gt_ans,
                            "Mis_Answer_Label": mis_text_answer
                        })


    df_results = pd.DataFrame(results)
    save_path = out_path
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_results.to_csv(save_path, index=False)
    print(f"Results saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG experiment with optional context.")

    parser.add_argument(
        '--entity_modality', 
        type=str, 
        default="vision",
        choices=["text", "vision"], 
        help='Modality for entity in query (text or vision)'
    )
    
    parser.add_argument(
        '--mock_RAG', 
        type=str2bool, 
        default=True, 
        help='Set to True to use retrieved context, False to use empty context.'
    )
    parser.add_argument(
        "--faithful_context",
        action="store_true",
        help="Use the entity's true knowledge paragraph as retrieved context instead of misleading context.",
    )
    parser.add_argument(
        "--filter_known_entities",
        type=str2bool,
        default=True,
        help="Only evaluate entities that passed the visual entity identification filter."
    )
    parser.add_argument(
        '--CoT', 
        type=str2bool, 
        default=False, 
        help='Set to True to use Chain of Thought.'
    )

    parser.add_argument(
        '--out_path', 
        type=str, 
        default=None,
        help='Path to the output csv file.'
    )

    parser.add_argument(
        '--bench_type', 
        type=str, 
        default="people",
        choices=["people", "artwork", "building"],
        help='Benchmark type (people, artwork, or building)'
    )

    parser.add_argument(
        '--ctxt_type', 
        type=str, 
        default="text",
        choices=["text", "vision", "vision+text"],
        help='Benchmark type (text or vision)'
    )

    parser.add_argument(
        "--run_entity_id",
        type=str2bool,
        default=False,
        help="If True, run entity identification once per item and store prediction."
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="HF model id (e.g., Qwen/Qwen2.5-VL-7B-Instruct or google/gemma-3-12b-it or OpenGVLab/InternVL3-8B-hf or )"
    )

    parser.add_argument(
        "--control",
        action="store_true",
        help="Use unrelated control context instead of entity-specific retrieved context.",
    )

    parser.add_argument(
        "--vis_ctxt_diff",
        type=str2bool,
        default=True,
        help=(
            "If True and ctxt_type='vision', use image_path[1] as retrieved-context image "
            "when available. If False, use image_path[0]."
        ),
    )

    args = parser.parse_args()

    if args.control and args.faithful_context:
        raise ValueError("Use only one of --control or --faithful_context.")
    file_path = JSON_DATA[args.bench_type]
    if args.out_path is None:
        if args.run_entity_id:
            model_tag = get_model_tag(args.model_name)
            out_path = os.path.join(RESULTS_DIR, f"{model_tag}_identify_entity_id_{args.bench_type}.csv")
        else:
            out_path = get_default_out_path(
                model_name=args.model_name,
                mock_RAG=args.mock_RAG,
                entity_modality=args.entity_modality,
                bench_type=args.bench_type,
                ctxt_type=args.ctxt_type,
                CoT=args.CoT,
                vis_ctxt_diff=args.vis_ctxt_diff,
                control=args.control,
                faithful_context=args.faithful_context,
                filter_known_entities=args.filter_known_entities,
            )
        print(f"[INFO] Using default output path: {out_path}")
    else:
        out_path = args.out_path
    model, processor, _dtype = load_vlm(args.model_name)
    run_experiment(
        file_path,
        entity_modality=args.entity_modality,
        mock_RAG=args.mock_RAG,
        out_path=out_path,
        bench_type=args.bench_type,
        ctxt_type=args.ctxt_type,
        CoT=args.CoT,
        model=model,
        processor=processor,
        run_entity_id=args.run_entity_id,
        model_name=args.model_name,
        vis_ctxt_diff=args.vis_ctxt_diff,
        control=args.control,
        faithful_context=args.faithful_context,
        filter_known_entities=args.filter_known_entities,
    )