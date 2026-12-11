"""Package cached 88x88 mouth tensors + manifests into a compact zip for Kaggle Datasets."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_zip = root / "kaggle" / "lip_reading_kaggle_dataset.zip"

    train_manifest = root / "train_clips_combined" / "manifest.json"
    train_cache = root / "train_clips_combined" / "cache"
    eval_script = root / "eval_script.txt"
    eval_cache = root / "eval_clips" / "cache"

    if not train_manifest.exists():
        raise FileNotFoundError(f"Missing {train_manifest}")

    manifest_data = json.loads(train_manifest.read_text(encoding="utf-8"))
    kaggle_train = []
    files_to_add: list[tuple[Path, str]] = []

    for entry in manifest_data:
        stem = Path(entry["clip"]).stem
        pt_file = train_cache / f"{stem}.pt"
        if pt_file.exists():
            resolved = pt_file.resolve()
            arc_name = f"train_cache/{stem}.pt"
            files_to_add.append((resolved, arc_name))
            kaggle_train.append(
                {
                    "tensor": arc_name,
                    "text": entry["text"],
                    "source": entry.get("source", "unknown"),
                }
            )

    kaggle_eval = []
    if eval_script.exists() and eval_cache.exists():
        lines = [
            l.strip()
            for l in eval_script.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.strip().startswith("#")
        ]
        for idx, line in enumerate(lines, start=1):
            text = line.split(". ", 1)[1] if ". " in line[:4] else line
            pt_file = eval_cache / f"eval_{idx:02d}.pt"
            if pt_file.exists():
                arc_name = f"eval_cache/eval_{idx:02d}.pt"
                files_to_add.append((pt_file.resolve(), arc_name))
                kaggle_eval.append({"id": idx, "tensor": arc_name, "text": text})

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("train_manifest.json", json.dumps(kaggle_train, indent=2))
        zf.writestr("eval_manifest.json", json.dumps(kaggle_eval, indent=2))
        for src, arc in files_to_add:
            zf.write(src, arcname=arc)

    size_mb = out_zip.stat().st_size / 1e6
    print(f"Packaged {len(kaggle_train)} train tensors + {len(kaggle_eval)} eval tensors -> {out_zip} ({size_mb:.1f} MB)")
    print("Upload this zip as a PRIVATE Kaggle Dataset (e.g. 'lip-reading-personal-tensors') to use in the notebook.")


if __name__ == "__main__":
    main()
