#!/usr/bin/env python3
"""Draw the task sample from MMLU-Pro (test split): a fixed-seed stratified sample from the subjects that match the
personas shipped with the system. Writes one JSON line per question, with the prompt text that every agent receives.

usage: python3 -I prepare_data.py <test.parquet> <out.jsonl> <per_domain> [seed]
"""
import json
import sys

import numpy as np
import pandas as pd

DOMAINS = {"legal": ["law"], "healthcare": ["health"], "finance": ["business", "economics"], "ai-research": ["computer science"]}
LETTERS = "ABCDEFGHIJ"


def prompt(question, options):
    lines = ["Answer the following multiple-choice question.", "", f"Question: {question.strip()}", "Options:"]
    lines += [f"{LETTERS[i]}. {str(o).strip()}" for i, o in enumerate(options)]
    lines += ["", f"Work it out, then finish with one last line in exactly this form: ANSWER: <letter from A to {LETTERS[len(options) - 1]}>"]
    return "\n".join(lines)


def main():
    src, out, per_domain = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 20261116
    df = pd.read_parquet(src)
    rng = np.random.default_rng(seed)
    rows = []
    for domain, cats in DOMAINS.items():
        sub = df[df["category"].isin(cats)]
        # the same number from each subject of a domain (the first subjects get the remainder)
        quota = {c: per_domain // len(cats) + (1 if i < per_domain % len(cats) else 0) for i, c in enumerate(cats)}
        for c in cats:
            pool = sub[sub["category"] == c]
            idx = rng.choice(len(pool), size=quota[c], replace=False)
            for _, r in pool.iloc[np.sort(idx)].iterrows():
                opts = [str(o) for o in r["options"]]
                rows.append({"qid": int(r["question_id"]), "domain": domain, "category": r["category"], "src": r["src"], "n_options": len(opts),
                             "answer": r["answer"], "prompt": prompt(r["question"], opts)})
    order = rng.permutation(len(rows))
    with open(out, "w", encoding="utf-8") as f:
        for i in order:
            f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} questions to {out}:", {d: sum(r['domain'] == d for r in rows) for d in DOMAINS})


if __name__ == "__main__":
    main()
