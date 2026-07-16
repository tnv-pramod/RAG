"""
Phase 3: offline evaluation script.

Runs every question in eval_dataset.json through the real pipeline, scores
faithfulness for each answer, and fails (non-zero exit code) if the average
drops below config.FAITHFULNESS_THRESHOLD. This is the script CI/CD calls
on every pull request - see .github/workflows/eval.yml.

Usage:
    python -m eval.run_eval
"""
import json
import sys

import config
from src.pipeline import ask
from eval.faithfulness_judge import score_faithfulness


def main():
    with open("eval/eval_dataset.json", "r", encoding="utf-8") as f:
        eval_set = json.load(f)

    scores = []
    print(f"Running faithfulness eval on {len(eval_set)} questions...\n")

    for item in eval_set:
        result = ask(item["question"])
        context = "\n\n".join(c["text"] for c in result["chunks"])
        judged = score_faithfulness(context, result["answer"])
        score = judged["faithfulness_score"]
        scores.append(score)

        status = "PASS" if score >= config.FAITHFULNESS_THRESHOLD else "FAIL"
        print(f"[{status}] ({score:.2f}) {item['question']}")
        if judged.get("unsupported_claims"):
            print(f"         unsupported: {judged['unsupported_claims']}")

    avg = sum(scores) / len(scores) if scores else 0.0
    print(f"\nAverage faithfulness: {avg:.3f} (threshold: {config.FAITHFULNESS_THRESHOLD})")

    if avg < config.FAITHFULNESS_THRESHOLD:
        print("Build FAILED: quality dropped below threshold.")
        sys.exit(1)

    print("Build PASSED.")


if __name__ == "__main__":
    main()
