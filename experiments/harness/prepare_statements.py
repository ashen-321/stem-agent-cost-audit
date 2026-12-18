#!/usr/bin/env python3
"""The two-statement questions of MMLU-Pro (test split) as a task with split information.

Every question of the form "Statement 1 | ... Statement 2 | ..." is cut into its two statements. One member of a
group receives the first statement, the other the second statement and the answer options, each of which gives the
truth of the first and of the second statement. Writes one JSON line per question with the three prompts:
  prompt        the whole question, as in prepare_data.py (for a call or an agent that holds all the information)
  prompt_first  what the member with the first statement receives
  s2, options   the parts from which the harness builds the prompt of the member with the second statement

usage: python3 -I prepare_statements.py <test.parquet> <out.jsonl>
"""
import json
import re
import sys

import pandas as pd

LETTERS = "ABCDEFGHIJ"
SPLIT = re.compile(r"^\s*Statement\s*1\s*\|\s*(.*?)\s*Statement\s*2\s*\|\s*(.*?)\s*$", re.S)


def whole(question, options):
    lines = ["Answer the following multiple-choice question.", "", f"Question: {question.strip()}", "Options:"]
    lines += [f"{LETTERS[i]}. {str(o).strip()}" for i, o in enumerate(options)]
    lines += ["", f"Work it out, then finish with one last line in exactly this form: ANSWER: <letter from A to {LETTERS[len(options) - 1]}>"]
    return "\n".join(lines)


def first(statement):
    return "\n".join([
        "You and a colleague share a question that consists of two statements. You hold the first statement; the colleague holds the second statement and the answer options.",
        "", f"Statement 1: {statement}", "",
        "Decide whether Statement 1 is true or false. Explain briefly, then finish with one last line in exactly this form: VERDICT: <True or False>"])


def truth(text):
    """Truth of the first statement that an option names, if the option has the plain form 'True, False'."""
    mo = re.match(r"^\s*(True|False)\s*,\s*(True|False)\s*$", str(text), re.I)
    return (mo.group(1).capitalize(), mo.group(2).capitalize()) if mo else None


def main():
    src, out = sys.argv[1:3]
    df = pd.read_parquet(src)
    rows = []
    for _, r in df.iterrows():
        mo = SPLIT.match(str(r["question"]))
        if not mo:
            continue
        opts = [str(o).strip() for o in r["options"]]
        gold = truth(opts[int(r["answer_index"])])
        rows.append({"qid": int(r["question_id"]), "category": r["category"], "src": r["src"], "n_options": len(opts), "answer": r["answer"],
                     "s1": mo.group(1), "s2": mo.group(2), "options": opts, "gold_first": gold[0] if gold else None, "gold_second": gold[1] if gold else None,
                     "prompt": whole(r["question"], opts), "prompt_first": first(mo.group(1))})
    with open(out, "x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    cats = {}
    for row in rows:
        cats[row["category"]] = cats.get(row["category"], 0) + 1
    print(f"wrote {len(rows)} two-statement questions to {out}: {cats}; gold option of the plain form 'True, False' in {sum(r['gold_first'] is not None for r in rows)}")


if __name__ == "__main__":
    main()
