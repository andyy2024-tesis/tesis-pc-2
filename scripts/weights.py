"""Trained weights and feature caches on the Hugging Face Hub, so the project runs on any machine.

    uv run python scripts/weights.py fetch               # weights -> their folders here (and in ../guitar-vst)
    uv run python scripts/weights.py fetch --caches      # also the feature caches (private: needs `uv run hf auth login`)
    uv run python scripts/weights.py upload [--caches]   # publish (owner only); rewrites scripts/weights_manifest.json

Weights (public model repo andyy2024/sintesis-guitarra, MIT like GAPS and BigVGAN):
- every DDSP checkpoint of experiments 2, 4 and 6 (analysis/results/e{2,4,6}/<run>/*.pt);
- experiment 12 vocoders: v2_recddsp100 (final system, generator + resume file), v2_inject20 (guitar-vst's vocoder)
  and p2_real/last.pt (BigVGAN fine-tuned on real GAPS audio, the starting point of every V2 fine-tune);
- guitar-vst's control networks (runs/net, runs/net_attn, runs/net_mlp_long).
NVIDIA's pretrained BigVGAN is not here: scripts/setup_external.sh downloads it.

Caches (private dataset repo andyy2024/sintesis-guitarra-cache): data/processed/sr24000 without audio/ (which
scripts/prepare_gaps.py rebuilds from GAPS): notes, manifest, string assignments, and the per-voice loudness/pitch
tracks and room floor that e4_train.py computes on first use (slow).

Paths in the Hub repos mirror the local ones under tesis/ and guitar-vst/. fetch skips files that are already in place
with the right checksum, so it is safe to run again.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "scripts" / "weights_manifest.json"
CARD = REPO / "scripts" / "hf_model_card.md"
HUB = {"weights": dict(repo="andyy2024/sintesis-guitarra", type="model", private=False),
       "caches": dict(repo="andyy2024/sintesis-guitarra-cache", type="dataset", private=True)}
E12 = ["p2_real/last.pt", "v2_recddsp100/generator.pt", "v2_recddsp100/last.pt", "v2_inject20/generator.pt"]
VST_RUNS = ["net", "net_attn", "net_mlp_long"]


def local_files(kind, vst):
    """[(path in the Hub repo, local path)] of what `upload` publishes."""
    res = REPO / "analysis" / "results"
    out = []
    if kind == "weights":
        for e in ("e2", "e4", "e6"):
            out += sorted((res / e).rglob("*.pt"))
        out += [res / "e12" / f for f in E12]
        pairs = [(f"tesis/{p.relative_to(REPO)}", p) for p in out]
        if vst is not None:
            pairs += [(f"guitar-vst/{p.relative_to(vst)}", p) for r in VST_RUNS for p in sorted((vst / "runs" / r).glob("*.pt"))]
        return pairs
    d = REPO / "data" / "processed" / "sr24000"
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.relative_to(d).parts[0] != "audio")
    return [(f"tesis/{p.relative_to(REPO)}", p) for p in files]


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def destination(hub_path, vst):
    root, rel = hub_path.split("/", 1)
    return (REPO if root == "tesis" else vst) / rel


def upload(kind, vst, stage_root):
    from huggingface_hub import HfApi
    hub = HUB[kind]
    pairs = local_files(kind, vst)
    stage = stage_root / kind
    shutil.rmtree(stage, ignore_errors=True)
    entries = {}
    for hub_path, p in pairs:  # hard links (same disk, no copy) so the folder upload sees the Hub layout
        q = stage / hub_path
        q.parent.mkdir(parents=True, exist_ok=True)
        os.link(p, q)
        entries[hub_path] = dict(size=p.stat().st_size, sha256=sha256(p))
    if kind == "weights":
        shutil.copy(CARD, stage / "README.md")
    total = sum(e["size"] for e in entries.values())
    print(f"{kind}: {len(entries)} files, {total / 1e9:.2f} GB -> {hub['repo']}", flush=True)
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    man[kind] = dict(repo=hub["repo"], repo_type=hub["type"], files=entries)
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    api = HfApi()
    api.create_repo(hub["repo"], repo_type=hub["type"], private=hub["private"], exist_ok=True)
    api.upload_folder(repo_id=hub["repo"], repo_type=hub["type"], folder_path=stage,
                      commit_message=f"{kind}: {len(entries)} files")
    shutil.rmtree(stage)
    print("uploaded", kind, flush=True)


def fetch(kind, vst):
    from huggingface_hub import snapshot_download
    man = json.loads(MANIFEST.read_text())[kind]
    todo = {}
    for hub_path, e in man["files"].items():
        if hub_path.startswith("guitar-vst/") and vst is None:
            continue
        dst = destination(hub_path, vst)
        if dst.exists() and dst.stat().st_size == e["size"] and sha256(dst) == e["sha256"]:
            continue
        todo[hub_path] = dst
    print(f"{kind}: {len(man['files'])} files in {man['repo']}, {len(todo)} to download", flush=True)
    if not todo:
        return
    stage = REPO / ".hf_download"
    snapshot_download(man["repo"], repo_type=man["repo_type"], local_dir=stage, allow_patterns=sorted(todo))
    bad = []
    for hub_path, dst in todo.items():
        src = stage / hub_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        if sha256(dst) != man["files"][hub_path]["sha256"]:
            bad.append(hub_path)
    shutil.rmtree(stage)
    if bad:
        raise SystemExit(f"checksum mismatch: {bad}")
    print("ok", kind, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["fetch", "upload"])
    ap.add_argument("--caches", action="store_true", help="also the feature caches (private dataset repo)")
    ap.add_argument("--no-weights", action="store_true", help="skip the weights (e.g. caches only)")
    ap.add_argument("--guitar-vst", type=Path, default=REPO.parent / "guitar-vst",
                    help="guitar-vst checkout for its runs/ (default: next to this repo; skipped if missing)")
    ap.add_argument("--stage", type=Path, default=Path.home() / ".cache" / "sintesis-guitarra-upload",
                    help="upload only: folder of hard links (must be on the same disk as the repo)")
    a = ap.parse_args()
    vst = a.guitar_vst.resolve() if a.guitar_vst.exists() else None
    kinds = ([] if a.no_weights else ["weights"]) + (["caches"] if a.caches else [])
    for kind in kinds:
        upload(kind, vst, a.stage) if a.action == "upload" else fetch(kind, vst)


if __name__ == "__main__":
    main()
