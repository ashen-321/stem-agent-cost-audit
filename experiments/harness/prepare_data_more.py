#!/usr/bin/env python3
"""Draw further batches of questions from MMLU-Pro (test split), disjoint from the samples drawn before.

Same subjects, same number per subject area and same prompt as prepare_data.py. Questions that an earlier sample file
contains are excluded; the rest of each subject is sampled with a fixed seed and divided into the batches.

usage: python3 -I prepare_data_more.py <test.parquet> <per_domain_per_batch> <seed> <out_batch_1.jsonl> [<out_batch_2.jsonl> ...] --exclude <sample.jsonl> [...]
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
    args = sys.argv[1:]
    cut = args.index("--exclude")
    src, per_domain, seed, outs, excl = args[0], int(args[1]), int(args[2]), args[3:cut], args[cut + 1:]
    used = set()
    for fn in excl:
        with open(fn, encoding="utf-8") as f:
            used |= {json.loads(line)["qid"] for line in f if line.strip()}
    df = pd.read_parquet(src)
    rng = np.random.default_rng(seed)
    batches = [[] for _ in outs]
    for domain, cats in DOMAINS.items():
        quota = {c: per_domain // len(cats) + (1 if i < per_domain % len(cats) else 0) for i, c in enumerate(cats)}
        for c in cats:
            pool = df[(df["category"] == c) & (~df["question_id"].isin(used))]
            idx = rng.choice(len(pool), size=quota[c] * len(outs), replace=False)      # one draw, then cut into the batches
            for b in range(len(outs)):
                part = np.sort(idx[b * quota[c]:(b + 1) * quota[c]])
                for _, r in pool.iloc[part].iterrows():
                    opts = [str(o) for o in r["options"]]
                    batches[b].append({"qid": int(r["question_id"]), "domain": domain, "category": r["category"], "src": r["src"], "n_options": len(opts),
                                       "answer": r["answer"], "prompt": prompt(r["question"], opts)})
    seen = set(used)
    for out, rows in zip(outs, batches):
        order = rng.permutation(len(rows))
        assert not ({r["qid"] for r in rows} & seen), "a question was drawn twice"
        seen |= {r["qid"] for r in rows}
        with open(out, "x", encoding="utf-8") as f:                                     # never overwrites a sample that runs depend on
            for i in order:
                f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} questions to {out}:", {d: sum(r['domain'] == d for r in rows) for d in DOMAINS})


if __name__ == "__main__":
    main()
