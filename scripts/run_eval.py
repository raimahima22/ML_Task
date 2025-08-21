# scripts/run_eval.py
import asyncio
from app.eval.evaluator import run_experiment
import csv
import json

async def main():
    # load dataset from local files
    with open("data/corpus.json") as f:
        corpus = json.load(f)
    with open("data/qas.json") as f:
        qas = json.load(f)

    results = []
    for chunk in ["fixed", "sentences"]:
        for sim in ["cosine", "dot"]:
            r = await run_experiment(corpus, qas, chunk, sim)
            print(r)
            results.append(r)

    # save CSV
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv("eval_results.csv", index=False)
    df.to_markdown("eval_report.md", index=False)
    print("Saved eval_report.md and eval_results.csv")

if __name__ == "__main__":
    asyncio.run(main())
