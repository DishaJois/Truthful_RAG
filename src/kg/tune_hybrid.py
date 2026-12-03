import argparse
import os


def tune_hybrid(weights=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), question_path="data/eval/questions.jsonl"):
    if not os.path.exists(question_path):
        raise FileNotFoundError("Question set is missing")
    from src.evaluation.tune_weights import tune_w_dense
    for result in tune_w_dense(question_path, weights=weights):
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question-path", default="data/eval/questions.jsonl")
    args = parser.parse_args()
    tune_hybrid(question_path=args.question_path)
