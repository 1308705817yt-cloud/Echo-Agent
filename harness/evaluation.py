"""离线逐单核验当前零售快照。"""
import argparse
import json
from pathlib import Path

from .retail_validation import audit


def evaluate():
    result = audit()
    return {"passed": not (result["failures"] or result["unexpected_refunds"]), "metrics": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".harness/retail-evaluation.json"))
    args = parser.parse_args()
    result = evaluate()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    raise SystemExit(int(not result["passed"]))


if __name__ == "__main__":
    main()
