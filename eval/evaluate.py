import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import requests


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(json.loads(line))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG groundedness and retrieval.")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("eval/sample_eval.jsonl"),
        help="Path to JSONL file with questions.",
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000/chat",
        help="Chat endpoint URL.",
    )
    args = parser.parse_args()

    items = load_jsonl(args.eval_file)
    latencies: List[float] = []
    grounded = 0
    total = 0

    for item in items:
        question = item["question"]
        expected_type = item.get("expected_source_type")

        start = time.time()
        resp = requests.post(
            args.api_url,
            json={"message": question, "top_k": 5},
            timeout=60,
        )
        elapsed = (time.time() - start) * 1000
        latencies.append(elapsed)
        resp.raise_for_status()
        data = resp.json()

        citations = data.get("citations", [])
        retrieved_ids = data.get("retrieved_context_ids", [])

        has_citation = len(citations) > 0
        hit_expected = any(c.get("type") == expected_type for c in citations)

        total += 1
        if has_citation and hit_expected:
            grounded += 1

        print(f"Q: {question}")
        print(f"  latency_ms={elapsed:.1f}, citations={len(citations)}, retrieved={len(retrieved_ids)}, hit_expected={hit_expected}")

    if total:
        avg_latency = sum(latencies) / len(latencies)
        print("\n=== Summary ===")
        print(f"Questions: {total}")
        print(f"Groundedness proxy (hit expected source type): {grounded}/{total}")
        print(f"Average latency_ms: {avg_latency:.1f}")


if __name__ == "__main__":
    main()

