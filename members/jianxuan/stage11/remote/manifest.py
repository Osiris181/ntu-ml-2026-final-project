"""Expand explicit relative globs into rsync file lists and content manifests."""
import argparse
import hashlib
import json
from pathlib import Path

EXCLUDED = {".git", ".venv", "__pycache__", ".aws", ".codex", ".agents", "node_modules", "submissions"}


def expand(root, specification):
    files = set()
    for raw in specification.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        optional = line.startswith("?")
        pattern = line[1:] if optional else line
        if pattern.startswith("/") or ".." in Path(pattern).parts:
            raise ValueError(f"Manifest must stay within repository: {pattern}")
        matches = [p for p in root.glob(pattern) if p.is_file() and not p.is_symlink()
                   and not EXCLUDED.intersection(p.relative_to(root).parts)]
        if not matches and not optional:
            raise FileNotFoundError(f"Required input pattern has no files: {pattern}")
        files.update(matches)
    if not files:
        raise ValueError("Manifest contains no files")
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["upload", "return"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--files", type=Path)
    parser.add_argument("--hashes", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    paths = expand(root, Path(__file__).with_name(args.kind + ".txt"))
    listing = "".join("./" + str(p.relative_to(root)) + "\n" for p in paths)
    if args.files:
        args.files.write_text(listing)
    else:
        print(listing, end="")
    if args.hashes:
        state = {str(p.relative_to(root)): {"bytes": p.stat().st_size,
                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths}
        args.hashes.write_text(json.dumps(state, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
