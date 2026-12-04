"""Download standard public benchmarks (GSM8K, ARC-Challenge, MMLU-STEM/Logic) as local JSON."""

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
    # 1. GSM8K test set (1,319 problems)
    gsm_url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    print("Downloading GSM8K test.jsonl...")
    req = urllib.request.Request(gsm_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_lines = resp.read().decode("utf-8").strip().splitlines()
    gsm = [json.loads(line) for line in raw_lines]
    (OUT_DIR / "gsm8k_test.json").write_text(json.dumps(gsm, indent=2))
    print(f"  Saved {len(gsm)} GSM8K problems.")

    # 2. ARC-Challenge test set (200 rows via HF datasets-server)
    print("Downloading ARC-Challenge test (200 rows)...")
    arc_rows = []
    for offset in (0, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=allenai/ai2_arc&config=ARC-Challenge&split=test&offset={offset}&length=100"
        )
        data = fetch_json(url)
        for r in data["rows"]:
            arc_rows.append(r["row"])
    (OUT_DIR / "arc_challenge_200.json").write_text(json.dumps(arc_rows, indent=2))
    print(f"  Saved {len(arc_rows)} ARC-Challenge questions.")

    # 3. MMLU STEM & Logic (4 subjects x 50 = 200 rows)
    subjects = [
        "high_school_mathematics",
        "formal_logic",
        "college_computer_science",
        "conceptual_physics",
    ]
    mmlu_rows = []
    for subj in subjects:
        print(f"Downloading MMLU {subj} (50 rows)...")
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=cais/mmlu&config={subj}&split=test&offset=0&length=50"
        )
        data = fetch_json(url)
        for r in data["rows"]:
            row = r["row"]
            row["subject"] = subj
            mmlu_rows.append(row)
    (OUT_DIR / "mmlu_reasoning_200.json").write_text(json.dumps(mmlu_rows, indent=2))
    print(f"  Saved {len(mmlu_rows)} MMLU questions.")


if __name__ == "__main__":
    main()
