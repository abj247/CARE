"""Download the model weights into the Hugging Face cache (HF_HOME, default ~/.cache/huggingface).

  Qwen/Qwen2.5-VL-3B-Instruct          policy, 3B            about 8 GB
  Qwen/Qwen2.5-VL-7B-Instruct          policy, 7B            about 17 GB
  Qwen/Qwen2.5-VL-32B-Instruct-AWQ     judge (strong checker of the judge runs)   about 22 GB
  google/owlv2-base-patch16-ensemble   cheap checker (open-vocabulary detector)   about 1 GB

Usage: python scripts/download_models.py              everything
       python scripts/download_models.py --no-7b      without the 7B policy
       python scripts/download_models.py --no-judge   without the judge (enough for the runs with human labels)
       python scripts/download_models.py --list       print what would be fetched, download nothing
The trainers and the judge server also download a missing model on first use. This script lets you do it
ahead of time, for example on a login node. Downloads resume when the script is run again.
"""
import argparse
import sys

MODELS = [
    ("Qwen/Qwen2.5-VL-3B-Instruct", "policy, 3B", None),
    ("Qwen/Qwen2.5-VL-7B-Instruct", "policy, 7B", "no_7b"),
    ("Qwen/Qwen2.5-VL-32B-Instruct-AWQ", "judge, 32B", "no_judge"),
    ("google/owlv2-base-patch16-ensemble", "cheap checker, OWLv2", None),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-7b", action="store_true", help="skip the 7B policy")
    ap.add_argument("--no-judge", action="store_true", help="skip the 32B judge")
    ap.add_argument("--list", action="store_true", help="print the list, download nothing")
    a = ap.parse_args()
    todo = [(repo, what) for repo, what, skip in MODELS if not (skip and getattr(a, skip))]
    if a.list:
        for repo, what in todo:
            print(f"{repo}  ({what})")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("missing: the package huggingface_hub | to create: uv sync --extra train, or pip install -r requirements.txt")
    for repo, what in todo:
        print(f"fetching {repo} ({what})", flush=True)
        snapshot_download(repo)
    print("MODELS COMPLETE")


if __name__ == "__main__":
    main()
