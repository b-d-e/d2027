"""Download harder public benchmarks (MATH-500, MMLU-Pro) via HF datasets-server."""

import json
import urllib.request
from pathlib import Path

OUT_DIR = Path("/homes/48/be/inkling_d2027_interp/eval_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    # 1. MATH-500 (first 200 rows; covers levels 1-5 across algebra/number theory/geometry/etc.)
    print("Downloading MATH-500 (200 rows)...")
    math_rows = []
    for offset in (0, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceH4/MATH-500&config=default&split=test&offset={offset}&length=100"
        )
        data = fetch_json(url)
        for r in data["rows"]:
            math_rows.append(r["row"])
    (OUT_DIR / "math500_200.json").write_text(json.dumps(math_rows, indent=2))
    print(f"  Saved {len(math_rows)} MATH-500 problems.")

    # 2. MMLU-Pro (10-option hard reasoning, 300 rows across diverse subjects)
    print("Downloading MMLU-Pro (300 rows)...")
    pro_rows = []
    for offset in (0, 100, 200):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=TIGER-Lab/MMLU-Pro&config=default&split=test&offset={offset}&length=100"
        )
        data = fetch_json(url)
        for r in data["rows"]:
            pro_rows.append(r["row"])
    (OUT_DIR / "mmlu_pro_300.json").write_text(json.dumps(pro_rows, indent=2))
    print(f"  Saved {len(pro_rows)} MMLU-Pro questions.")


if __name__ == "__main__":
    main()
