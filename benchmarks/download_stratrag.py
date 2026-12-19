"""Download the official StratRAG validation split into benchmarks/data."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "validation": "https://huggingface.co/datasets/Aryanp088/StratRAG/resolve/main/val.jsonl?download=true",
    "train": "https://huggingface.co/datasets/Aryanp088/StratRAG/resolve/main/train.jsonl?download=true",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=FILES, default="validation")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    output = Path(args.output) if args.output else ROOT / "benchmarks" / "data" / f"stratrag_{args.split}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    byte_count = 0
    with urlopen(FILES[args.split], timeout=60) as response, output.open("wb") as target:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            target.write(block)
            digest.update(block)
            byte_count += len(block)
    print(f"Saved {byte_count:,} bytes to {output}")
    print(f"SHA-256: {digest.hexdigest()}")


if __name__ == "__main__":
    main()
