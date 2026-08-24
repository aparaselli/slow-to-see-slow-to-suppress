"""
Download the context-memory-conflict dataset (people / artwork / building)
from Hugging Face and materialize it into the on-disk layout the experiment
scripts expect: one JSON file per domain plus an images/ folder, all under
paths.DATA_ROOT (./data/MLLMKC_data by default).

The Hugging Face dataset embeds every image directly (no separate download
step, no broken links) -- this script just writes those images back out to
files so ctxt_mem_experiment.py / mlp_ablation.py / attention_block.py /
backpatch.py, which all expect JSON + a local image folder, work completely
unmodified.

Usage:
    python download_data.py                      # all three domains
    python download_data.py --domains people      # just one
"""
import argparse
import json
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from paths import DATA_ROOT

from datasets import load_dataset
from tqdm import tqdm

REPO_ID = "aparaselli/slow-to-see-slow-to-suppress"

JSON_FILENAMES = {
    "people": "people_knowledge_expanded.json",
    "artwork": "artwork_knowledge.json",
    "building": "building_knowledge.json",
}


def materialize_domain(domain, data_root, overwrite=False):
    print(f"[{domain}] loading {REPO_ID} ({domain}) from the Hugging Face Hub ...")
    ds = load_dataset(REPO_ID, domain, split="train")

    records = []
    for row in tqdm(ds, desc=f"[{domain}] writing images"):
        row = dict(row)
        images = row.pop("images")
        image_paths = row.get("image_path", [])

        for img, rel_path in zip(images, image_paths):
            out_path = os.path.join(data_root, rel_path)
            if overwrite or not os.path.exists(out_path):
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                img.save(out_path)

        records.append(row)

    json_path = os.path.join(data_root, JSON_FILENAMES[domain])
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"[{domain}] wrote {len(records)} entries to {json_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domains", nargs="+", choices=list(JSON_FILENAMES.keys()),
                         default=list(JSON_FILENAMES.keys()))
    parser.add_argument("--data_root", type=str, default=DATA_ROOT,
                         help="Where to write the JSON files and images/ folders.")
    parser.add_argument("--overwrite", action="store_true",
                         help="Re-write image files that already exist on disk.")
    args = parser.parse_args()

    os.makedirs(args.data_root, exist_ok=True)
    for domain in args.domains:
        materialize_domain(domain, args.data_root, overwrite=args.overwrite)

    print("\nDone. Data root:", args.data_root)


if __name__ == "__main__":
    main()
