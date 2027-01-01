"""离线逐单核验，不计量并发或吞吐量。"""
import json

from .retail_validation import audit as evaluate


if __name__ == "__main__":
    report = evaluate()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(int(bool(report["failures"] or report["unexpected_refunds"])))
