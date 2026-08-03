"""Generate evaluation_examples.json from data/document_store.json.

Usage:
    python scripts/generate_evaluation_examples.py [--count N]

This creates or replaces `data/evaluation_examples.json` with N examples.
"""
import json
import sys
from pathlib import Path


def main(count: int = 50) -> None:
    doc_path = Path("data/document_store.json")
    out_path = Path("data/evaluation_examples.json")

    if not doc_path.exists():
        print(f"Document store not found at {doc_path}")
        raise SystemExit(1)

    with doc_path.open("r", encoding="utf-8") as handle:
        chunks = json.load(handle)

    examples = []
    for i in range(count):
        chunk = chunks[i % len(chunks)]
        text = chunk.get("text", "").strip()
        examples.append(
            {
                "context": text,
                "question": f"Summarize the main point of chunk {i}.",
                "answer": text[:200].strip(),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(examples, handle, indent=2, ensure_ascii=False)

    print(f"Wrote {len(examples)} examples to {out_path}")


if __name__ == "__main__":
    n = 50
    if len(sys.argv) > 1:
        try:
            n = int(sys.argv[1])
        except Exception:
            pass
    main(n)
