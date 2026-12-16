"""Frozen Train / Val / Test contract."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(os.environ.get("REQ2INST_RUN", "outputs/experiments")).resolve()
DATA = ROOT / "Data"
EXPERTS = ("text", "image", "uml", "general")
PARTS = ("train", "val", "test")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        temp = Path(file.name)
        json.dump(value, file, ensure_ascii=True, allow_nan=False)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def signature(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def partition(part):
    return read(DATA / part / "Inputs.json")


def references(part):
    return read(DATA / part / "References.json")
