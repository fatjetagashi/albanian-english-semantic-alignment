"""Describe paired test rankings and exact-form overlap in an exported query CSV."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def summarize(rows: list[dict[str, str]]) -> dict:
    values = []
    seen = set()
    for row in rows:
        word = row["source"]
        gold = set(row["gold"].split(" | "))
        if not word or word in seen or not all(gold):
            raise ValueError("expected one nonempty gold set for each distinct query")
        seen.add(word)
        ranks = []
        for method in ("procrustes", "rcsls"):
            rank = int(row[f"{method}_rank"])
            predictions = row[f"{method}_top5"].split(" | ")
            visible = next((i for i, t in enumerate(predictions, 1) if t in gold), None)
            if rank < 1 or visible != (rank if rank <= len(predictions) else None):
                raise ValueError(f"inconsistent displayed rank for {word} with {method}")
            ranks.append(rank)
        values.append((word in gold, len(gold), *ranks))
    if not values:
        raise ValueError("expected at least one query")

    def metrics(group):
        n = len(group)
        result = {"queries": n}
        for position, name in [(2, "procrustes"), (3, "rcsls")]:
            ranks = [r[position] for r in group]
            result[name] = {
                "hits_1": ranks.count(1), "hits_5": sum(k <= 5 for k in ranks),
                "mrr": sum(1 / k for k in ranks) / n if n else None,
            }
        return result

    return {
        "all": metrics(values),
        "identical_source_is_gold": metrics([v for v in values if v[0]]),
        "no_identical_gold": metrics([v for v in values if not v[0]]),
        "one_gold": metrics([v for v in values if v[1] == 1]),
        "multiple_gold": metrics([v for v in values if v[1] > 1]),
        "new_top_one_hits": sum(a != 1 and b == 1 for _, _, a, b in values),
        "lost_top_one_hits": sum(a == 1 and b != 1 for _, _, a, b in values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/rcsls_comparison_queries.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/generated/query_analysis.json")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as stream:
        result = summarize(list(csv.DictReader(stream)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
