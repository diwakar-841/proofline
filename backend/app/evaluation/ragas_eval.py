"""
Runs the RAG pipeline against a fixed evaluation set and scores it with
ragas metrics: faithfulness (groundedness), answer_relevancy,
context_precision, and context_recall. Run as a script:

    python -m app.evaluation.ragas_eval

Results print to stdout and are useful as a regression check after
changing prompts, the chunking strategy, or the reranker.
"""
import json
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

from app.graph.pipeline import run_pipeline

EVAL_SET_PATH = Path(__file__).parent / "eval_dataset.json"


def build_eval_records() -> list[dict]:
    with open(EVAL_SET_PATH) as f:
        cases = json.load(f)

    records = []
    for case in cases:
        final_state = run_pipeline(case["question"])
        contexts = [d.get("text") or "[image]" for d in final_state["docs"]]
        records.append({
            "question": case["question"],
            "answer": final_state["answer"],
            "contexts": contexts,
            "ground_truth": case["ground_truth"],
        })
    return records


def main():
    records = build_eval_records()
    dataset = Dataset.from_list(records)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    print(result)


if __name__ == "__main__":
    main()
