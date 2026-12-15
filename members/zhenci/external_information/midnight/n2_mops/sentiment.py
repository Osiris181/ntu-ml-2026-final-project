"""Pinned local, title-only sentiment inference for the retrospective MOPS arm."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent / "n1_mops" / "local"
MODEL_PATH = LOCAL / "checkpoint"
DEPENDENCIES = LOCAL / "nlp_dependencies"
CHECKPOINT = "bardsai/finance-sentiment-zh-base"
REVISION = "33595d152578da080c6e5c94b60eba15a769107f"
FILES = ("config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
         "tokenizer_config.json", "vocab.txt", "README.md")
LABELS = {0: "positive", 1: "neutral", 2: "negative"}
BATCH, LENGTH = 8, 128
SETTINGS = {"checkpoint": CHECKPOINT, "revision": REVISION, "batch": BATCH, "max_length": LENGTH,
            "dtype": "float32", "normalization": "NFC+strip", "text": "title only"}

SANITY = [
    ("positive", "本公司第一季獲利創新高，每股盈餘較去年同期成長三成。"),
    ("negative", "本公司主要客戶取消大額訂單，預估全年營收將明顯下滑。"),
    ("neutral", "公告本公司董事會通過召開股東常會之日期及地點。"),
    ("neutral/negation", "本公司澄清媒體報導，並未收到主管機關的重大裁罰。"),
    ("negative/negation", "本公司未能按期支付到期公司債本息。"),
    ("neutral/routine", "公告本公司一一五年十月合併營業收入。"),
]


def canonical(text):
    return unicodedata.normalize("NFC", text).strip()


def content_hash(text):
    return hashlib.sha256(canonical(text).encode()).hexdigest()


def inference_key(text, signature):
    return hashlib.sha256(f"{signature}:{content_hash(text)}".encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(folder=MODEL_PATH):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "artifact_hashes.json"
    if manifest.exists():
        return verify(folder)
    hashes = {}
    for name in FILES:
        target = folder / name
        if not target.is_file():
            url = f"https://huggingface.co/{CHECKPOINT}/resolve/{REVISION}/{name}"
            limit = 450_000_000 if name == "model.safetensors" else 3_000_000
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
                    temp = Path(handle.name)
                    request = Request(url, headers={"User-Agent": "University research checkpoint download/1.0"})
                    with urlopen(request, timeout=30) as response:
                        total = 0
                        while block := response.read(1024 * 1024):
                            total += len(block)
                            if total > limit:
                                raise ValueError(f"Checkpoint file exceeded size limit: {name}")
                            handle.write(block)
                        if response.headers.get("Content-Length") and total != int(response.headers["Content-Length"]):
                            raise OSError(f"Incomplete checkpoint transfer: {name}")
                os.replace(temp, target)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        hashes[name] = file_hash(target)
        print(f"Checkpoint {name}: {target.stat().st_size} bytes", flush=True)
    manifest.write_text(json.dumps({"revision": REVISION, "sha256": hashes}, indent=2), encoding="utf-8")
    return verify(folder)


def verify(folder):
    manifest = json.loads((folder / "artifact_hashes.json").read_text(encoding="utf-8"))
    if (manifest["revision"] != REVISION or set(manifest["sha256"]) != set(FILES)
            or any(file_hash(folder / name) != expected for name, expected in manifest["sha256"].items())):
        raise ValueError("Checkpoint material differs from the pinned local manifest")
    return manifest["sha256"]


def map_probabilities(values, labels):
    import math

    if labels != LABELS or len(values) != len(LABELS) or not all(
        math.isfinite(float(v)) and 0 <= float(v) <= 1 for v in values
    ) or not math.isclose(sum(values), 1, abs_tol=1e-6):
        raise ValueError("Invalid probabilities or checkpoint label order")
    return {label: float(values[index]) for index, label in labels.items()}


class Classifier:
    def __init__(self, folder=MODEL_PATH):
        from importlib.metadata import version

        sys.path.append(str(DEPENDENCIES))
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.hashes = verify(folder)
        self.versions = {key: version(key) for key in ("transformers", "tokenizers", "safetensors", "torch")}
        self.signature = hashlib.sha256(json.dumps({**SETTINGS, "hashes": self.hashes,
                                                    "dependencies": self.versions}, sort_keys=True).encode()).hexdigest()
        torch.set_num_threads(2)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder, use_safetensors=True, local_files_only=True, trust_remote_code=False, dtype=torch.float32)
        self.model.to("cpu").eval()
        self.labels = self.model.config.id2label
        if self.labels != LABELS:
            raise ValueError("Pinned checkpoint label map differs from its documented configuration")

    def batch(self, texts):
        if not texts or len(texts) > BATCH or any(not canonical(text) for text in texts):
            raise ValueError("Batch must contain 1–8 nonempty titles")
        texts = [canonical(text) for text in texts]
        lengths = self.tokenizer(texts, truncation=False, return_length=True)["length"]
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=LENGTH, return_tensors="pt")
        with self.torch.inference_mode():
            probs = self.model(**tokens).logits.softmax(-1).tolist()
        return [{"probabilities": map_probabilities(row, self.labels), "truncated": n > LENGTH}
                for row, n in zip(probs, lengths)]

    def infer(self, texts, cache):
        """Infer each canonical title once. Successful and failed titles remain distinguishable."""
        pending = {inference_key(text, self.signature): canonical(text) for text in texts if canonical(text)}
        cache.mkdir(parents=True, exist_ok=True)
        saved = {}
        todo = []
        for key, text in pending.items():
            path = cache / f"{key}.json"
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                map_probabilities([record["probabilities"][LABELS[i]] for i in LABELS], LABELS)
                saved[content_hash(text)] = record
            else:
                todo.append((key, text))
        for pos in range(0, len(todo), BATCH):
            batch = todo[pos:pos + BATCH]
            try:
                results = self.batch([text for _, text in batch])
            except RuntimeError:
                continue
            for (key, text), result in zip(batch, results):
                path = cache / f"{key}.json"
                path.write_text(json.dumps(result), encoding="utf-8")
                saved[content_hash(text)] = result
        return saved


def sanity(output):
    started = time.perf_counter()
    classifier = Classifier()
    init = time.perf_counter() - started
    started = time.perf_counter()
    titles = [text for _, text in SANITY]
    forward = classifier.batch(titles)
    repeated = classifier.batch(titles)
    if forward != repeated:
        raise ValueError("Repeated local inference produced different results")
    report = {"point_in_time": False, "device": "cpu", "model": SETTINGS, "hashes": classifier.hashes,
              "versions": classifier.versions, "label_map": classifier.labels, "signature": classifier.signature,
              "init_seconds": init, "two_batches_seconds": time.perf_counter() - started,
              "samples": [{"expectation": label, "title": title, **row} for (label, title), row in zip(SANITY, forward)]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Verified {len(forward)} synthetic titles with repeatable local inference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "sanity"))
    parser.add_argument("--output", type=Path, default=HERE / "outputs/nlp_sanity.json")
    args = parser.parse_args()
    if args.command == "download":
        download()
    else:
        sanity(args.output)
