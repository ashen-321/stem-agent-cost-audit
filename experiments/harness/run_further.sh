#!/bin/sh
# The two further experiments of 18 November 2026, run after the group runs of the three batches:
#   the review without the reply on the questions of each batch (six workers per batch, exp_review_withheld.mjs), and
#   the split task on the two-statement questions (three workers per run, exp_split.mjs), at the same time;
#   then the direct calls with the whole question for the split task (exp_direct.mjs).
# Every output file is appended to, so a second invocation only repeats what is missing.
#
# usage, from experiments/:
#   caffeinate -is env -u AWS_BEARER_TOKEN_BEDROCK AWS_REGION=us-east-1 LOG_LEVEL=silent sh harness/run_further.sh
set -u
mkdir -p results/review_withheld results/review_withheld_b2 results/review_withheld_b3 results/split results/logs
node harness/exp_review_withheld.mjs stem-agent-llm data/mmlu_pro/sample.jsonl results/review_withheld --conc 6 --port 19300 > results/logs/review_withheld.log 2>&1 &
node harness/exp_review_withheld.mjs stem-agent-llm data/mmlu_pro/sample_b2.jsonl results/review_withheld_b2 --conc 6 --port 19320 > results/logs/review_withheld_b2.log 2>&1 &
node harness/exp_review_withheld.mjs stem-agent-llm data/mmlu_pro/sample_b3.jsonl results/review_withheld_b3 --conc 6 --port 19340 > results/logs/review_withheld_b3.log 2>&1 &
node harness/exp_split.mjs stem-agent-llm data/mmlu_pro/statements.jsonl results/split --conc 3 --port 19400 > results/logs/split.log 2>&1 &
wait
node harness/exp_direct.mjs stem-agent-llm data/mmlu_pro/statements.jsonl results/split/direct.jsonl --vendors claude > results/logs/split_direct.log 2>&1
for f in review_withheld review_withheld_b2 review_withheld_b3 split split_direct; do printf '%s: ' "$f"; tail -1 "results/logs/$f.log"; done
