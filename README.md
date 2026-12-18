# STEM-Agent measurement study

A measurement and cost audit of the open-source multi-agent system stem-agent, run on questions from MMLU-Pro. The
study asks what the system's machinery costs and what it adds to the answer:

- **Communication cost (B1):** what the gateway adds to a request when no model is called (REST, A2A, AG-UI, A2UI),
  and whether that cost grows with the number of requests an agent has served.
- **Collaboration (B2):** consensus of three agents, review of one agent by another, and agents with a subject
  persona, against single agents and against one direct model call with the same answer prompt.
- **Skills (B3):** what the starter skills of the personas do to a request when no tool server is connected, and what
  a matching skill saves when it skips the reasoning and planning phases.
- **Failures (B4):** what one failing or silent member does to the consensus, pipeline and delegation patterns, and
  what a 16-line timeout repair changes.
- **Probes:** whether the system can use what its models return in the reasoning and perception phases, cross-talk
  between concurrent requests, and the consensus pattern's behavior on split votes.

The labels B1 to B4 are the block names used in the harness and analysis comments. Raw records, logs and the derived
statistics of every run are included. The paper sources are not included.

## Layout

```
experiments/
  setup_copies.sh       recreates the three copies of stem-agent that the harness runs against
  copies.sha256         checksums of the source files of the three copies
  patches/              01-provider-neutral-llm.patch, 02-repairs.patch
  harness/              experiment and probe scripts (Node), data preparation (Python), prices.json, run_further.sh
  analyze.py            statistics (bootstrap intervals) -> results/stem_results.json
  data/mmlu_pro/        test.parquet (MMLU-Pro test split), the question samples, PROVENANCE.txt
  results/              raw records (*.jsonl) per experiment, logs/, stem_results.json
```

`data/mmlu_pro/`:

| File | Content |
|---|---|
| `test.parquet` | MMLU-Pro test split, 12,032 rows; date and SHA-256 in `PROVENANCE.txt` |
| `sample.jsonl` | batch 1: 320 questions, 80 per persona domain (legal, healthcare, finance, ai-research), seed 20261116 |
| `sample_b2.jsonl`, `sample_b3.jsonl` | batches 2 and 3: 320 questions each, seed 20261118, disjoint from batch 1 and from each other |
| `statements.jsonl` | the 95 two-statement questions, for the split-information task |
| `pilot.jsonl` | 8 questions for `harness/pilot_llm.mjs` |

MMLU-Pro (Hugging Face dataset `TIGER-Lab/MMLU-Pro`) is distributed under the MIT license.

## Setup

Requirements: git, Node 22 or later with npm (the engine requirement of stem-agent), python3 with numpy for
`analyze.py` and the data scripts (the data scripts also read the parquet file).

The three copies of stem-agent are not included. Recreate them from experiments/:

```sh
cd experiments
sh setup_copies.sh <stem-agent repo path or URL> [commit] [--build]
```

The script clones the repository, extracts the commit (default `b097eae`, the commit the runs used) into three folders,
applies the patches and checks the source files against `copies.sha256`; it exits non-zero on a mismatch. With
`--build` it also runs `npm ci --no-audit --no-fund && npm run build` in each copy, which the harness needs (it loads
the built `dist/` packages). The script stops if one of the folders already exists.

| Folder | What it is | Name in the records |
|---|---|---|
| `experiments/stem-agent/` | the code under test, unmodified; used for source reading and for probes without a model | `as_released` |
| `experiments/stem-agent-llm/` | + a provider-neutral LLM client and the corrected strategy name of the legal persona (`patches/01`); used for all paid runs unless stated. The additions do not change what the system does with a model's output, so these runs also count as the released code | `as_released`, `llm` (tests) |
| `experiments/stem-agent-repaired/` | the copy above + the timeout repair and the skill-matching change (`patches/02`) | `repaired`, `repaired_default`, `repaired_limit2` |

Run labels in the harness and the records:

| Label | Run |
|---|---|
| `R1` | consensus of three generalist agents on models of three vendors (Claude, GPT, Kimi) |
| `R2` | consensus of three Claude agents |
| `R3` | review of a Claude agent by a Claude agent (pipeline pattern) |
| `R3x` | review of a Kimi agent by a Claude agent |
| `R4` | one Claude agent with the persona that matches the question's subject |
| `as_released` / `repaired` | skill runs on the released code / with the matching change |
| `as_released` / `repaired_default` / `repaired_limit2` | failure experiment: released code / timeout repair at its default 30 s limit / at 2 s (recorded as `repaired` in `fault.jsonl`) |

Main models: Claude Sonnet 5.5, GPT-6.1 Sol and Kimi K2.5 (perception phase: Claude Haiku 5.5, GPT-6.1 Terra, Kimi
K2.5), all through Amazon Bedrock. List prices are in `harness/prices.json`.

## Re-running the experiments

All commands run from `experiments/` after `setup_copies.sh --build`. The records of every run are already in
`results/`; re-running is only needed to reproduce them.

- **Paid runs** call models through Amazon Bedrock in us-east-1 and cost money (list costs below). They were run as
  `caffeinate -is env -u AWS_BEARER_TOKEN_BEDROCK AWS_REGION=us-east-1 LOG_LEVEL=silent node ...`.
- **Run every long command under `caffeinate -is`** (macOS). Idle sleep suspends the processes and kills their
  connections (see "Notes on the records").
- **Probes without a model** must run without `AWS_REGION`, `AWS_PROFILE`, `AWS_ACCESS_KEY_ID`, `AWS_DEFAULT_REGION`
  and `ANTHROPIC_API_KEY`, because the released orchestrator builds a model client when one of them is set. The
  no-model scripts clear them at start (this was added after the runs; the runs were made in a shell without them).
- **Resumable:** every script appends to its output file and skips what is already there, so an interrupted run can be
  started again. To start over, write to a new file name.
- The data scripts overwrite their output files; the included samples are the ones the runs used.

| Step | Command | Model calls | List cost |
|---|---|---|---|
| Task sample (batch 1) | `python3 -I harness/prepare_data.py data/mmlu_pro/test.parquet data/mmlu_pro/sample.jsonl 80 20261116` | none | |
| Consensus, review and persona runs | `node harness/exp_collab.mjs stem-agent-llm data/mmlu_pro/sample.jsonl results/collab --conc 6 --runs R1,R2,R3,R3x,R4` | 11,845 | 29.99 USD |
| Direct calls | `node harness/exp_direct.mjs stem-agent-llm data/mmlu_pro/sample.jsonl results/direct/direct.jsonl` | 960 | 2.95 USD |
| Batches 2 and 3 | `python3 -I harness/prepare_data_more.py data/mmlu_pro/test.parquet 80 20261118 data/mmlu_pro/sample_b2.jsonl data/mmlu_pro/sample_b3.jsonl --exclude data/mmlu_pro/sample.jsonl` | none | |
| Group runs, batches 2 and 3 | `node harness/exp_collab.mjs stem-agent-llm data/mmlu_pro/sample_b2.jsonl results/collab_b2 --conc 6 --runs R1,R2,R3,R3x,R4` (and `sample_b3.jsonl`, `results/collab_b3`) | 11,804 and 11,791 | 29.12 and 28.21 USD |
| Direct calls, batches 2 and 3 | `node harness/exp_direct.mjs stem-agent-llm data/mmlu_pro/sample_b2.jsonl results/direct_b2/direct.jsonl` (and `sample_b3.jsonl`, `results/direct_b3/direct.jsonl`) | 960 each | 2.86 and 2.77 USD |
| Two-statement questions | `python3 -I harness/prepare_statements.py data/mmlu_pro/test.parquet data/mmlu_pro/statements.jsonl` | none | |
| Review without the reply; split task | `sh harness/run_further.sh` (`exp_review_withheld.mjs` on each batch and `exp_split.mjs` in parallel, then `exp_direct.mjs` on `statements.jsonl` with `--vendors claude`) | 3,212 and 1,033 | 10.28 and 2.19 USD |
| Starter skills, released | `node harness/exp_skill.mjs starter stem-agent-llm data/mmlu_pro/sample.jsonl results/skill/starter.jsonl --label as_released --per 80 --conc 4` | 2,432 for both labels | 7.22 USD for both |
| Starter skills, matching change | the same with `stem-agent-repaired`, `--label repaired --proxy-timeout-ms 600000` | | |
| Matching skill (skill path) | `node harness/exp_skill.mjs shortcut stem-agent-repaired data/mmlu_pro/sample.jsonl results/skill/shortcut.jsonl --conc 4 --proxy-timeout-ms 600000` | 1,975 | 4.19 USD |
| Skill lifecycle | `node harness/exp_skill.mjs lifecycle stem-agent results/skill/lifecycle.jsonl --label as_released` (and `stem-agent-repaired`, `--label repaired`) | none | |
| Cross-talk probe | `node harness/exp_race.mjs stem-agent-llm results/race/race.jsonl` | 1,455 | 0.22 USD |
| Member failure, released and 2 s limit | `node harness/exp_fault.mjs stem-agent results/fault/fault.jsonl --label as_released`; `node harness/exp_fault.mjs stem-agent-repaired results/fault/fault.jsonl --label repaired --proxy-timeout-ms 2000` (`analyze.py` reports this label as `repaired_limit2`) | none | |
| Member failure, default limit and 40 s silence | `node harness/exp_fault.mjs stem-agent-repaired results/fault/fault_limit30.jsonl --label repaired_default`; the same with `--faults stall --stall-ms 40000 --reps 1`; `node harness/exp_fault.mjs stem-agent results/fault/fault_limit30.jsonl --label as_released --faults stall --stall-ms 40000 --reps 1` | none | |
| Consensus with split votes | `node harness/probe_consensus_split.mjs stem-agent results/probe/consensus_split.jsonl` | none | |
| Load test | `node harness/exp_overhead.mjs stem-agent results/overhead/overhead_runs.jsonl --requests 500 --warmup 100 --runs 5 --modes base,stem,stem_hardened --conc 1,8,32` | none | |
| Growth with history | `node harness/probe_drift.mjs stem-agent results/overhead/drift.jsonl` | none | |
| In-process time of requests 101 to 600 | `node harness/probe_drift.mjs stem-agent results/overhead/drift_first600.jsonl --requests 600 --window 100 --reps 5` | none | |
| Strategies without a model | `node harness/probe_fallback_strategy.mjs stem-agent data/mmlu_pro/sample.jsonl results/probe/fallback_strategy.jsonl` (and `sample_b2.jsonl`, `sample_b3.jsonl` into `fallback_strategy_b2.jsonl`, `fallback_strategy_b3.jsonl`) | none | |
| Reasoning-prompt probe | `node harness/probe_reasoning_reply.mjs stem-agent-llm results/probe/reasoning_prompt.jsonl --n 10` | 120 | 1.18 USD for all probes of model outputs |
| Perception-prompt probe | `node harness/probe_perception_reply.mjs stem-agent-llm data/mmlu_pro/sample.jsonl results/probe/perception_prompt.jsonl` | 960 | |
| Default model identifiers | `node harness/probe_reasoning_reply.mjs stem-agent-llm results/probe/reasoning_prompt_default_models.jsonl --n 1 --models <the identifiers in shared/src/types/config.ts>` | 8 answered | not priced |
| Access to Kimi K3.1 and K3 | the same script with `--models global.moonshotai.kimi-k3.1,global.moonshotai.kimi-k3` and `results/probe/kimi_k3_access.jsonl` | none answered | |
| Test suites | `npm test` in each copy; logs in `results/logs/npm_test*.log` | none | |

Total list cost of everything that was run: 125.04 USD (the runs in the table 120.00; pilots in `results/pilot/`
2.83; the interrupted persona run about 1.02; probes of model outputs 1.18), from the `costUsd` / `usd` fields of the
raw records. The `spend` block of `results/stem_results.json` covers the batch-1 runs (44.57 USD in 18,667 calls;
48.91 USD with pilots, the interrupted run and the probes).

## Analysis

```sh
cd experiments
python3 -I analyze.py results [<experiments_dir>]
```

`analyze.py` reads the raw records in `results/`, `harness/prices.json`, `data/mmlu_pro/sample.jsonl`, the patches and
the `domains/*/persona.json` files of `stem-agent/` and `stem-agent-llm/`, and writes `results/stem_results.json`
(overwriting it). It needs the copies, so run `setup_copies.sh` first (the build is not needed for the analysis).
It makes no network calls. Intervals are 95% percentile bootstrap intervals over questions (2,000 resamples, seed
20261116); differences are paired on the same questions. A reply without a parsable answer line counts as wrong.
Costs are list prices of the tokens that the calls report.

The analysis covers batch 1 (`results/collab`, `direct`, `skill`, `fault`, `race`, `overhead`, `probe`, `logs`).
The records of batches 2 and 3 (`collab_b2`, `collab_b3`, `direct_b2`, `direct_b3`), the review without the reply
(`review_withheld*`) and the split task (`split`) are included as raw records.

## Main results (batch 1, 320 questions; from `results/stem_results.json`)

"The average Claude agent" is the mean of the five Claude agents that answer every question independently (three
members of the Claude consensus, the Claude member of the three-vendor consensus, the first agent of the Claude
review). For GPT there is one such agent, for Kimi two. Differences are in percentage points with 95% intervals.

| Question | Result |
|---|---|
| What does the gateway add to a request? | Median latency at concurrency 1, no model: 3.9 ms over REST and A2A, 1.6 ms over AG-UI and A2UI (bare application 0.2 ms). Called in process, requests 101 to 600 take 3.5 ms (reply path) and 1.1 ms (streaming path). The time outside the model grows by 9.6 ms per 1,000 requests served (3.3 ms on the streaming path) |
| What do the calls before the answer call contribute? | Agent against one direct call: -1.1 (Claude), +0.9 (GPT), +1.6 (Kimi) points, all intervals include zero, at 1.3 to 3.0 times the cost and 2.0 to 3.2 times the time |
| Can the system use the outputs of those calls? | Chain-of-thought prompt: Claude Sonnet 5.5 is stopped by the service (`content_filtered`, no text, 20 of 20 in the probe; 1,600 of 1,854 reasoning calls of the Claude agents in the group runs returned no output), Kimi K2.5 fences its JSON (20 of 20), GPT-6.1 Sol passes (20 of 20). Perception prompt: Claude and GPT 320 of 320 parse, Kimi 1 of 320; the Kimi agents' strategies equal the no-model strategies on 317 and 319 of 320 questions |
| Does a consensus of three beat one agent or one call? | Not detectably. Against one direct Claude call (88.1% at 0.50 cents): three Claude agents 87.8%, -0.3 [-1.9, +1.3], at 3.9 times its cost; three vendors 86.9%, -1.3 [-4.1, +1.6], at 3.4 times. Against the average Claude agent (87.1%): three vendors -0.2 [-2.6, +2.3]; the Claude consensus against the two Claude agents outside it +0.8 [-0.8, +2.3]. In the three-vendor group the two stronger members agree on 290 of 320 questions; asking the third only on the other 30 reproduces all 320 decisions at 31% lower list cost (replay, not run). A question without a consensus counts as wrong |
| Does a review help? | Same models: 86.3% to 85.6% (-0.6 [-2.5, +1.3]); against a direct Claude call -2.5 [-4.7, -0.6]. Claude reviewing Kimi: 76.3% to 85.9% (+9.7 [+5.6, +14.1] over the draft; 40 corrected, 9 spoiled); against a direct Claude call 5 wins and 12 losses, -2.2 [-4.7, +0.3], at 4.4 times its cost. Not a causal test of the draft: the direct call uses another prompt |
| Personas | 86.3% against 87.1% for the average Claude agent (-0.8 [-2.8, +1.1]) at 2.1 times the cost; against a direct Claude call -1.9 [-3.8, -0.3]. The difference is five replies without an answer: 5 of the 24 persona agent instances return no answer on their first request; on the other 315 questions both reach 87.6%. As released, the legal persona names its strategy `cot`; `patches/01` changes it to `chain_of_thought` |
| Starter skills without tools | Released: applied to 64 of 240 requests to the three personas with applicable starter skills (finance, healthcare, SRE), none answered: all 42 finance requests that contain a number (one skill lists numbers as an entity type) and 22 requests among the first twelve of a run. With the matching change: 101 of 240, every request with a trigger keyword (39 + 24 + 9) and the 29 other finance requests with a number |
| A matching skill as a shortcut | First pass with the 30 s limit (28 requests cut off: GPT 2, Kimi 26): cost -20% (Claude), -34% (GPT), -32% (Kimi), time -36/-34/-42%, accuracy +0.4, -2.5, -2.2 points. With the cut-off requests repeated and counted: cost -20/-32/-20%, time -36/-32/-31%, accuracy +0.4, -1.9, +2.5 points. All intervals include zero (the GPT first pass ends at zero). The full pipeline ran without the limit; 19% of its Kimi requests took longer than 30 s |
| One member fails | Consensus continues with two, and reports success even if those two disagree; the pipeline and delegation patterns fail; a silent member holds every pattern for about four times its silence plus 3.5 s (27.5 s for 6 s, 163.6 s for 40 s) |
| Timeout repair (16 added lines in `a2a-client.ts` and `agent-proxy.ts`) | 40 s silence: 30.0 s at the default limit; a 6 s silence still costs 27.5 s; the default limit cut off 28 + 3 ordinary slow requests (all replied when repeated with a limit of ten minutes, 29 with an answer) |
| Tests | Released: 526 of 535 pass (9 fail, one test file does not load); 575 of 575 with two missing configuration files restored (`npm_test_bundle.log`); the copies with the client and with both changes 532 of 541 |

## Notes on the records

- **Idle sleep.** `results/logs/power_log_2026-11-16.txt` lists the sleep and wake events of 16 November. An idle sleep
  at 17:11:42 interrupted the first starter-skill run with the healthcare persona on the released code: three requests
  in flight failed with a transport error after about 1,251 s. `results/skill/hang_probe.jsonl` is a full repetition
  of that run (80 of 80 requests returned); the analysis uses the repetition for this persona. Its calls were not
  logged, so its cost is taken from the interrupted run.
- Sleeps between 19:16 and 20:56 corrupted `results/fault/fault_default_limit.jsonl` (waits of up to 1,633 s). It is
  not used; `fault_limit30.jsonl` replaces it (run under `caffeinate`).
- The same sleep interrupted the perception-prompt probe: `results/probe/perception_prompt.jsonl` has 445 records up to
  19:16:36 and 515 from 21:07:05, when the probe was completed under `caffeinate`. Each of its 960 calls has one record
  without error and the probe reports no times, so its results are unaffected. Every other result file was checked
  against the sleep intervals and does not overlap them.
- **Skill-run passes.** `results/skill/shortcut.jsonl` and `starter.jsonl` contain a first pass in which the enforced
  30 s limit of the timeout repair cut off 28 and 3 requests, and a second pass that repeated those requests with a
  limit of ten minutes (`--proxy-timeout-ms 600000`). For the skill path two complete policies are reported: the first
  pass alone (a cut-off request has no answer; cost and time of the first pass) and the pass with repeats (answer of
  the last attempt; cost and time summed over the attempts, without the time between the passes). The full pipeline
  that serves as the baseline ran on the copy without the timeout repair, so none of its requests was cut off.
- **Superseded files.** `results/overhead/overhead.jsonl` is an earlier run of the load test whose rows do not record
  the number of discarded requests; `overhead_runs.jsonl` repeats it with that field and is the one used.
  `results/probe/reasoning_reply.jsonl` is the first, smaller version of the reasoning-prompt probe (stop reasons
  only).
- The records of the paid runs hold token counts, durations and costs of every model call, but not its text or stop
  reason; the two prompt probes are the evidence of why an output could not be used.
- **Consensus runs.** `collab_runs.jsonl` holds the value that the pattern reported (`consensus`, null without a
  consensus) and the members' answers. A question without a consensus counts as wrong. With three members such a
  question is always a three-way split, so a fallback can only be "the answer of one member"; `analyze.py` computes it
  for each member (`tie_break_by_member`).
- `b097eae` plus the two patches reproduces every source file of the copies the runs used (originally taken from
  stem-agent commit `63095517`) byte for byte; `b097eae` differs from it only by the removal of paper and planning
  files.
