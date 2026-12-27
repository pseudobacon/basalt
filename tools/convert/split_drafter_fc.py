"""Split a DFlash2 drafter release's `fc.weight` [H][n H] into per-tap `fc.{j}.weight` [H][H] tensors.

The Basalt pack stores the feature projection as one [H][H] FITQ2 matrix per target tap (the engine projects
a tap's block as that target layer ends), and a FITQ2 blob is per-matrix, so the projection must be split
before `fitq drafter` quantises it. Every other tensor is copied through unchanged.

Usage:
    python3 tools/convert/split_drafter_fc.py SRC_DIR OUT_DIR

SRC_DIR: the BF16 drafter release (e.g. meta-models/Muse-Glimmer-1.5-30B-assistant).
OUT_DIR: a new directory with the split tensors plus the source's config.json and index.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.glob("*.safetensors") if not p.name.endswith(".index.json"))
    if len(files) != 1:
        raise SystemExit(f"{src}: expected one model.safetensors, found {files}")
    sd = load_file(str(files[0]))
    fc = sd.pop("fc.weight")
    if fc.ndim != 2 or fc.shape[1] % fc.shape[0]:
        raise SystemExit(f"fc.weight: shape {tuple(fc.shape)} is not [H][n H]")
    for j in range(fc.shape[1] // fc.shape[0]):
        sd[f"fc.{j}.weight"] = fc[:, j * fc.shape[0]:(j + 1) * fc.shape[0]].contiguous()
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        p = src / name
        if p.is_file():
            shutil.copyfile(p, out / name)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    index["weight_map"] = {k: "model.safetensors" for k in sd}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print(f"split fc.weight into {fc.shape[1] // fc.shape[0]} [H][H] tensors -> {out}")


if __name__ == "__main__":
    main()
