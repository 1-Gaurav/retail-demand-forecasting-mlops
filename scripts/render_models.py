"""Export and retrieve a checksum-pinned bundle of native XGBoost models."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

BUNDLE = Path(os.environ.get("FORECAST_BUNDLE_PATH", "results/render-models.zip"))
HISTORY = Path("results/render-history.json.gz")
MEMBERS = frozenset(f"SKU_{sku:03}.ubj" for sku in range(1, 101))
FEATURES = ["dow", "month", "price", "promotion", "lag1", "lag7", "lag14", "mean7", "mean14"]
MAX_ARCHIVE = 32 * 1024 * 1024


def check_bundle(path):
    with ZipFile(path) as archive:
        entries = archive.infolist()
        if (len(entries) != len(MEMBERS) or set(archive.namelist()) != MEMBERS
                or any(item.file_size > 1024 * 1024 for item in entries)
                or archive.testzip() is not None):
            raise ValueError("Invalid 100-SKU model bundle")


def export(run, target):
    from xgboost import Booster

    with (run / "ray_training_results.csv").open(newline="", encoding="utf-8") as source:
        training = list(csv.DictReader(source))
    expected = {(family, name[:-4]) for name in MEMBERS for family in ("xgboost", "prophet", "lstm")}
    completed = {(row["model"], row["sku_id"]) for row in training if row["status"] == "success"}
    if len(training) != len(expected) or completed != expected:
        raise ValueError("Export requires a run with 300 successful model fits")
    if not (run / "model_comparison.csv").is_file():
        raise ValueError("Export requires a completed evaluation")

    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for name in sorted(MEMBERS):
            source = run / "xgboost" / "models" / (name[:-4] + ".json")
            model = Booster(params={"nthread": 1}, model_file=bytearray(source.read_bytes()))
            if model.feature_names != FEATURES:
                raise ValueError(f"Unexpected feature order in {source.name}")
            archive.writestr(name, model.save_raw(raw_format="ubj"))


def fetch(target, prefix, limit):
    url = os.environ[f"{prefix}_URL"]
    expected = os.environ[f"{prefix}_SHA256"].lower()
    if not url.startswith("https://") or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Configure an HTTPS release URL and SHA-256 checksum")
    digest = hashlib.sha256()
    total = 0
    with urlopen(url, timeout=30) as response, target.open("wb") as output:
        if not response.geturl().startswith("https://"):
            raise ValueError("Model download redirected away from HTTPS")
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > limit:
                raise ValueError("Release asset exceeds the size limit")
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Release asset checksum mismatch")


def read_history(path):
    with gzip.open(path, "rb") as stream:
        payload = stream.read(4 * 1024 * 1024 + 1)
    if len(payload) > 4 * 1024 * 1024:
        raise ValueError("Historical snapshot exceeds the size limit")
    history = json.loads(payload)
    if set(history["samplesBySku"]) != {name[:-4] for name in MEMBERS}:
        raise ValueError("Historical snapshot must contain all 100 SKUs")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("fetch")
    commands.add_parser("fetch-history")
    commands.add_parser("export").add_argument("run", type=Path)
    args = parser.parse_args()
    target = HISTORY if args.action == "fetch-history" else BUNDLE
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if args.action == "export":
            export(args.run, temporary)
        elif args.action == "fetch":
            fetch(temporary, "FORECAST_BUNDLE", MAX_ARCHIVE)
        else:
            fetch(temporary, "FORECAST_HISTORY", 1024 * 1024)
        if args.action == "fetch-history":
            read_history(temporary)
        else:
            check_bundle(temporary)
        temporary.replace(target)
        print(f"{target} ({target.stat().st_size} bytes), SHA-256 {hashlib.sha256(target.read_bytes()).hexdigest()}")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
