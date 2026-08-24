"""
Shared, portable path configuration for the context-memory-conflict experiments.

Every path used across the experiment scripts is derived from these roots.
Each root can be overridden with an environment variable; otherwise it
defaults to a location relative to the repo root, so the repo works out of
the box on any machine with no editing required.
"""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Where `download_data.py` materializes the MLLMKC_data JSON files + images.
DATA_ROOT = os.environ.get("CMC_DATA_ROOT", os.path.join(REPO_ROOT, "data", "MLLMKC_data"))

# Where behavioral-experiment CSVs (ctxt_mem_experiment.py, entity-ID runs) are written/read.
RESULTS_DIR = os.environ.get("CMC_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))

# Where interpretability sweeps (MLP ablation, attention blocking, backpatching) write CSVs.
INTERP_RESULTS_DIR = os.environ.get("CMC_INTERP_RESULTS_DIR", os.path.join(REPO_ROOT, "results", "interpretability"))

# Where generated figures are saved.
FIGURES_DIR = os.environ.get("CMC_FIGURES_DIR", os.path.join(REPO_ROOT, "figures"))

# HuggingFace cache. Left as None by default so `transformers`/`huggingface_hub`
# fall back to their own default (~/.cache/huggingface) unless the user sets
# HF_HOME/CMC_HF_CACHE_DIR themselves (e.g. to point at scratch space on a cluster).
HF_CACHE_DIR = os.environ.get("CMC_HF_CACHE_DIR", os.environ.get("HF_HOME", None))

for _d in (DATA_ROOT, RESULTS_DIR, INTERP_RESULTS_DIR, FIGURES_DIR):
    os.makedirs(_d, exist_ok=True)

JSON_DATA = {
    "people": os.path.join(DATA_ROOT, "people_knowledge_expanded.json"),
    "artwork": os.path.join(DATA_ROOT, "artwork_knowledge.json"),
    "building": os.path.join(DATA_ROOT, "building_knowledge.json"),
}
