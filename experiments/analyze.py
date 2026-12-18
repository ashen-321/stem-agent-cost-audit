#!/usr/bin/env python3
"""Statistics for the STEM-Agent measurement study. Reads the raw outputs of the harness (results/*/*.jsonl and the
test logs) and writes results/stem_results.json, from which every reported number is generated.

Conventions
  - Accuracy counts a reply without a parsable answer line as wrong.
  - Intervals are 95% percentile bootstrap intervals over questions (2,000 resamples, fixed seed); differences are
    paired (same questions) unless stated.
  - Costs are list prices (harness/prices.json) of the tokens that the calls report.

usage: python3 -I analyze.py <results_dir> [<experiments_dir>]
"""
import collections
import json
import os
import re
import sys

import numpy as np

SEED = 20261116
BOOT = 2000
DOMAINS = ["legal", "healthcare", "finance", "ai-research"]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def boot_ci(values, rng, stat=np.mean):
    """Percentile interval. Every call draws the same resamples for a given number of items, so that an interval does
    not depend on which other statistics are computed before it (the rng argument is kept for the callers)."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    idx = np.random.default_rng([SEED, len(v)]).integers(0, len(v), size=(BOOT, len(v)))
    s = stat(v[idx], axis=1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def mean_ci(values, rng):
    v = np.asarray(values, float)
    return {"mean": float(v.mean()) if len(v) else float("nan"), "ci": boot_ci(v, rng), "n": int(len(v))}


def paired(a, b, rng):
    """a - b on the same questions."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return {"mean": float(d.mean()), "ci": boot_ci(d, rng), "n": int(len(d)), "a_only": int(((np.asarray(a) == 1) & (np.asarray(b) == 0)).sum()),
            "b_only": int(((np.asarray(a) == 0) & (np.asarray(b) == 1)).sum())}


def pct(values, ps=(50, 95)):
    v = np.asarray(values, float)
    return {f"p{p}": float(np.percentile(v, p)) for p in ps} | {"mean": float(v.mean())}


# ----------------------------------------------------------------------------- B2: collaboration
def collab_block(res_dir, rng):
    runs = [r for r in read_jsonl(os.path.join(res_dir, "collab", "collab_runs.jsonl")) if not r.get("error")]
    calls = read_jsonl(os.path.join(res_dir, "collab", "collab_calls.jsonl"))
    by = collections.defaultdict(dict)
    for r in runs:
        by[r["run"]][r["qid"]] = r            # the last record of a (run, question) wins
    qids = sorted(set.intersection(*[set(by[k]) for k in ("R1", "R2", "R3", "R3x", "R4")]))
    gold = {q: by["R1"][q]["gold"] for q in qids}
    dom = {q: by["R1"][q]["domain"] for q in qids}
    out = {"n_questions": len(qids), "by_domain": {d: sum(dom[q] == d for q in qids) for d in DOMAINS}, "n_executions": len(runs)}

    def member(run, i, field):
        return [by[run][q]["members"][i][field] if len(by[run][q]["members"]) > i else None for q in qids]

    def correct(answers):
        return np.array([float(a == gold[q]) for a, q in zip(answers, qids)])

    def cfg(answers, usd, ms, calls_=None):
        ok = correct(answers)
        usd, ms = np.asarray(usd, float), np.asarray(ms, float)
        d = {"acc": mean_ci(ok, rng), "no_answer": int(sum(a is None for a in answers)), "usd": float(usd.mean()), "usd_total": float(usd.sum()),
             "latency_s": pct(ms / 1000), "usd_per_correct": float(usd.sum() / max(ok.sum(), 1)), "_ok": ok,
             "requests": int(len(ms)), "over_30s": int((ms > 30000).sum())}
        if calls_ is not None:
            d["calls"] = float(np.mean(calls_))
        return d

    # ---- single agents (members of R1 and R2, solvers of the pipelines)
    single = {}
    for name, run, i in (("claude", "R1", 0), ("gpt", "R1", 1), ("kimi", "R1", 2), ("claude_b", "R2", 0), ("claude_c", "R2", 1), ("claude_d", "R2", 2),
                         ("claude_solver", "R3", 0), ("kimi_solver", "R3x", 0)):
        single[name] = cfg(member(run, i, "answer"), member(run, i, "usd"), member(run, i, "ms"), member(run, i, "calls"))
        single[name]["strategies"] = dict(collections.Counter(member(run, i, "strategy")))
    out["single"] = single
    # Several agents of one configuration answered every question independently (five on Claude, one on GPT, two on Kimi).
    # "The agent" of a configuration is their mean: per question the share of these agents that answer correctly.
    agent_members = {"claude": ["claude", "claude_b", "claude_c", "claude_d", "claude_solver"], "gpt": ["gpt"], "kimi": ["kimi", "kimi_solver"]}
    agents = {}
    for v, names in agent_members.items():
        okm = np.mean([single[n]["_ok"] for n in names], axis=0)
        agents[v] = {"n_agents": len(names), "acc": mean_ci(okm, rng), "acc_min": float(min(single[n]["acc"]["mean"] for n in names)), "acc_max": float(max(single[n]["acc"]["mean"] for n in names)),
                     "usd": float(np.mean([single[n]["usd"] for n in names])), "calls": float(np.mean([single[n]["calls"] for n in names])),
                     "latency_s": {"mean": float(np.mean([single[n]["latency_s"]["mean"] for n in names]))}, "no_answer": int(sum(single[n]["no_answer"] for n in names)), "_ok": okm,
                     # the full request pipeline ran without a time limit: requests that took longer than the default limit of the timeout repair
                     "requests": int(sum(single[n]["requests"] for n in names)), "over_30s": int(sum(single[n]["over_30s"] for n in names))}
    out["agent"] = agents
    all_ms = [m_["ms"] for r in runs for m_ in r["members"] if m_.get("ms")]
    out["agent_requests"] = len(all_ms)
    out["fastest_agent_request_s"] = float(min(all_ms) / 1000)
    ref = agents["claude"]
    # five Claude agents answered every question independently: how often do two of them disagree, and how much does accuracy vary?
    claude_runs = [np.array(member(r, i, "answer"), dtype=object) for r, i in (("R1", 0), ("R2", 0), ("R2", 1), ("R2", 2), ("R3", 0))]
    pairs = [(a, b) for i, a in enumerate(claude_runs) for b in claude_runs[i + 1:]]
    out["claude_repeat"] = {"n_agents": len(claude_runs), "acc_min": float(min(correct(a).mean() for a in claude_runs)), "acc_max": float(max(correct(a).mean() for a in claude_runs)),
                            "pair_disagreement": float(np.mean([np.mean(a != b) for a, b in pairs])), "n_pairs": len(pairs),
                            "pair_disagreement_min": float(min(np.mean(a != b) for a, b in pairs)), "pair_disagreement_max": float(max(np.mean(a != b) for a, b in pairs))}

    # ---- consensus
    def gold_of(run):
        return [by[run][q]["gold"] for q in qids]

    def two_strongest(ans, oks, value, gold):
        """Questions on which the two most accurate members give the same answer; on the others, whether the third member
        formed a majority with one of them, and how often the consensus and the most accurate member are right."""
        order = sorted(range(3), key=lambda i: -oks[i].mean())
        i, j, k = order
        same = [q for q in range(len(gold)) if ans[i][q] is not None and ans[i][q] == ans[j][q]]
        rest = [q for q in range(len(gold)) if q not in set(same)]
        third = sum(ans[k][q] is not None and ans[k][q] in (ans[i][q], ans[j][q]) for q in rest)
        return {"agree": len(same), "disagree": len(rest), "third_member_decides": int(third), "no_majority": len(rest) - int(third),
                "consensus_right_when_disagree": int(sum(value[q] == gold[q] for q in rest)), "most_accurate_right_when_disagree": int(sum(ans[i][q] == gold[q] for q in rest)),
                "both_wrong_same_answer": int(sum(ans[i][q] == ans[j][q] and ans[i][q] != gold[q] for q in same))}

    def consensus(run, names):
        R = by[run]
        ans = [member(run, i, "answer") for i in range(3)]
        reached = np.array([float(R[q]["reached"]) for q in qids])
        value = [R[q]["consensus"] for q in qids]

        def plurality(q_i):
            votes = [a[q_i] for a in ans if a[q_i]]
            if not votes:
                return None
            top = collections.Counter(votes).most_common()
            return top[0][0] if (len(top) == 1 or top[0][1] > top[1][1]) else votes[0]      # first member on a tie
        plur = [plurality(i) for i in range(len(qids))]
        usd = np.sum([member(run, i, "usd") for i in range(3)], axis=0)
        wall = [R[q]["wall_ms"] for q in qids]
        # Primary measure: the value that the pattern reports; a question without a consensus counts as wrong, like a reply
        # without an answer. Sensitivity: the answer with the most votes, and the first member's answer in a three-way split.
        c = cfg(value, usd, wall)
        oks = [correct(a) for a in ans]
        best = int(np.argmax([o.mean() for o in oks]))
        fb_ok = correct(plur)
        others = [n_ for n_ in ("claude", "claude_b", "claude_c", "claude_d", "claude_solver") if n_ not in names]
        other_ok = np.mean([single[n_]["_ok"] for n_ in others], axis=0)
        splits = [len({a[i] for a in ans}) for i in range(len(qids)) if not reached[i]]
        by_member = []
        for j in range(3):
            okj = correct([value[i] if reached[i] else ans[j][i] for i in range(len(qids))])
            by_member.append({"acc": float(okj.mean()), "minus_claude_agent": paired(okj, ref["_ok"], rng)})
        c.update({"no_consensus_all_three_differ": bool(splits) and all(x == 3 for x in splits), "tie_break_by_member": by_member,
                  "with_fallback_minus_agents_not_in_group": paired(fb_ok, other_ok, rng),
                  "reached": float(reached.mean()), "no_consensus": int((1 - reached).sum()),
                  "with_fallback": {"acc": mean_ci(fb_ok, rng), "minus_claude_agent": paired(fb_ok, ref["_ok"], rng), "minus_best_member": paired(fb_ok, oks[best], rng),
                                    "correct_among_no_consensus": int(fb_ok[reached == 0].sum())},
                  "minus_claude_agents_not_in_group": {"n_agents": len(others), **paired(c["_ok"], other_ok, rng)},
                  "unanimous": float(np.mean([len({a[i] for a in ans}) == 1 for i in range(len(qids))])),
                  "any_member_correct": float(np.mean(np.max(oks, axis=0))), "all_members_wrong": float(np.mean(1 - np.max(oks, axis=0))),
                  "best_member": names[best], "minus_best_member": paired(c["_ok"], oks[best], rng),
                  "minus_mean_member": {"mean": float(c["_ok"].mean() - np.mean([o.mean() for o in oks]))},
                  "usd_ratio_to_best_member": float(usd.mean() / np.mean(member(run, best, "usd"))),
                  "usd_ratio_to_single_claude": float(usd.mean() / single["claude"]["usd"]), "minus_single_claude": paired(c["_ok"], single["claude"]["_ok"], rng),
                  "usd_ratio_to_claude_agent": float(usd.mean() / ref["usd"]), "minus_claude_agent": paired(c["_ok"], ref["_ok"], rng),
                  "member_acc": {names[i]: float(oks[i].mean()) for i in range(3)},
                  "two_most_accurate_agree": two_strongest(ans, oks, value, gold_of(run)),
                  "wrong_together": {f"{names[i]}_{names[j]}": {"both_wrong": int(((1 - oks[i]) * (1 - oks[j])).sum()), "wrong_i": int((1 - oks[i]).sum()), "wrong_j": int((1 - oks[j]).sum()),
                                                               "expected_if_independent": float((1 - oks[i]).mean() * (1 - oks[j]).mean() * len(qids))}
                                     for i in range(3) for j in range(i + 1, 3)}})
        order_ = sorted(range(3), key=lambda m_: -oks[m_].mean())
        usd_m = [np.asarray(member(run, m_, "usd"), float) for m_ in range(3)]
        agree_ = np.array([ans[order_[0]][q_] is not None and ans[order_[0]][q_] == ans[order_[1]][q_] for q_ in range(len(qids))])
        replay_ = [ans[order_[0]][q_] if agree_[q_] else value[q_] for q_ in range(len(qids))]
        gated_ = float(np.mean(usd_m[order_[0]] + usd_m[order_[1]] + np.where(agree_, 0.0, usd_m[order_[2]])))
        c["gated_replay"] = {"first_two": [names[order_[0]], names[order_[1]]], "third": names[order_[2]], "agree": int(agree_.sum()),
                             "decisions_reproduced": int(sum(replay_[q_] == value[q_] for q_ in range(len(qids)))), "usd": gated_, "usd_full": float(usd.mean()),
                             "saving": 1 - gated_ / float(usd.mean())}
        return c
    out["consensus_mixed"] = consensus("R1", ["claude", "gpt", "kimi"])
    out["consensus_same"] = consensus("R2", ["claude_b", "claude_c", "claude_d"])

    # ---- pipelines
    def pipeline(run):
        R = by[run]
        first, final = member(run, 0, "answer"), member(run, 1, "answer")
        usd = np.asarray(member(run, 0, "usd"), float) + np.asarray([u or 0 for u in member(run, 1, "usd")], float)
        c = cfg(final, usd, [R[q]["wall_ms"] for q in qids])
        ok1 = correct(first)
        c["_solver_ok"] = ok1
        c.update({"solver_acc": mean_ci(ok1, rng), "minus_solver": paired(c["_ok"], ok1, rng), "fixed": int(((ok1 == 0) & (c["_ok"] == 1)).sum()), "harmed": int(((ok1 == 1) & (c["_ok"] == 0)).sum()),
                  "solver_usd": float(np.mean(member(run, 0, "usd"))), "reviewer_usd": float(np.mean([u or 0 for u in member(run, 1, "usd")])),
                  "reviewer_calls": float(np.mean([c_ or 0 for c_ in member(run, 1, "calls")])), "reviewer_strategies": dict(collections.Counter(member(run, 1, "strategy"))),
                  "minus_single_claude": paired(c["_ok"], single["claude"]["_ok"], rng), "usd_ratio_to_single_claude": float(usd.mean() / single["claude"]["usd"]),
                  "minus_claude_agent": paired(c["_ok"], ref["_ok"], rng), "usd_ratio_to_claude_agent": float(usd.mean() / ref["usd"]),
                  "first_reply_over_6000_chars": int(sum((by[run][q]["members"][0].get("chars") or 0) > 6000 for q in qids))})
        return c
    out["pipeline_same"] = pipeline("R3")
    out["pipeline_cross"] = pipeline("R3x")

    # ---- personas
    R = by["R4"]
    pa = member("R4", 0, "answer")
    tails = member("R4", 0, "tail")
    pc = cfg(pa, member("R4", 0, "usd"), member("R4", 0, "ms"), member("R4", 0, "calls"))
    pc.update({"skipped": int(sum("[SKIPPED]" in (t or "") for t in tails)), "minus_generalist": paired(pc["_ok"], single["claude"]["_ok"], rng),
               "usd_ratio_to_generalist": float(pc["usd"] / single["claude"]["usd"]), "strategies": dict(collections.Counter(member("R4", 0, "strategy"))), "by_domain": {},
               "minus_claude_agent": paired(pc["_ok"], ref["_ok"], rng), "usd_ratio_to_claude_agent": float(pc["usd"] / ref["usd"])})
    sk_mask = np.array(["[SKIPPED]" in (t or "") for t in tails])
    pc["_skipped_mask"] = sk_mask
    pc["without_skipped"] = {"n": int((~sk_mask).sum()), "persona_acc": float(pc["_ok"][~sk_mask].mean()), "agent_acc": float(ref["_ok"][~sk_mask].mean()),
                             "diff": paired(pc["_ok"][~sk_mask], ref["_ok"][~sk_mask], rng)}
    for d in DOMAINS:
        m = np.array([dom[q] == d for q in qids])
        pc["by_domain"][d] = {"agent_acc": float(ref["_ok"][m].mean()), "diff_to_agent": paired(pc["_ok"][m], ref["_ok"][m], rng),
                              "n": int(m.sum()), "persona_acc": float(pc["_ok"][m].mean()), "generalist_acc": float(single["claude"]["_ok"][m].mean()),
                              "diff": paired(pc["_ok"][m], single["claude"]["_ok"][m], rng), "skipped": int(sum("[SKIPPED]" in (t or "") for t, mm in zip(tails, m) if mm)),
                              "usd": float(np.asarray(member("R4", 0, "usd"), float)[m].mean()), "calls": float(np.asarray(member("R4", 0, "calls"), float)[m].mean())}
    out["persona"] = pc
    out["single_by_domain"] = {v: {d: float(single[v]["_ok"][np.array([dom[q] == d for q in qids])].mean()) for d in DOMAINS} for v in ("claude", "gpt", "kimi")}
    out["agent_by_domain"] = {v: {d: float(agents[v]["_ok"][np.array([dom[q] == d for q in qids])].mean()) for d in DOMAINS} for v in ("claude", "gpt", "kimi")}

    # ---- which requests of the persona agents were skipped: the first request of an agent (planned by a model call) or a later one
    segs = collections.defaultdict(list)                      # agent id -> requests, each a list of calls; a request starts with a perception call
    for c_ in sorted((c_ for c_ in calls if c_["role"].startswith("R4:")), key=lambda c_: c_["ts"]):
        if c_["phase"] == "perception" or not segs[c_["agent"]]:
            segs[c_["agent"]].append([])
        segs[c_["agent"]][-1].append(c_)
    reqs = [{"agent": a, "index": i, "role": cs[0]["role"], "end": cs[-1]["ts"], "phases": [c_["phase"] for c_ in cs]} for a, lst in segs.items() for i, cs in enumerate(lst)]
    first = [r_ for r_ in reqs if r_["index"] == 0]
    no_answer_call = [r_ for r_ in reqs if "answer" not in r_["phases"]]
    pc["agents"] = len(segs)
    pc["requests_seen_in_call_log"] = len(reqs)
    pc["first_requests"] = len(first)
    pc["first_requests_with_planning_call"] = sum("planning" in r_["phases"] for r_ in first)
    pc["requests_without_answer_call"] = len(no_answer_call)
    pc["requests_without_answer_call_that_are_first"] = sum(r_["index"] == 0 for r_ in no_answer_call)
    pc["later_requests_with_planning_call"] = sum("planning" in r_["phases"] for r_ in reqs if r_["index"] > 0)
    per_instance = [len(lst) for lst in segs.values()]
    pc["requests_per_instance"] = {"min": int(min(per_instance)), "max": int(max(per_instance)), "mean": float(np.mean(per_instance))}
    inst = collections.Counter(c_["agent"] for c_ in calls if c_["phase"] == "perception" and not c_["role"].startswith("R4:"))
    out["instances"] = {"n": len({c_["agent"] for c_ in calls}), "per_role": 6, "requests_per_instance_group_runs": {"min": int(min(inst.values())), "max": int(max(inst.values())), "mean": float(np.mean(list(inst.values())))}}

    # ---- where the calls of one request go (generalist agents answering the question itself, not review prompts)
    solver_roles = {"R1:claude": "claude", "R1:gpt": "gpt", "R1:kimi": "kimi", "R2:claude-a": "claude", "R2:claude-b": "claude", "R2:claude-c": "claude",
                    "R3:solver": "claude", "R3x:solver": "kimi"}
    n_requests = {"claude": 5 * len(qids), "gpt": len(qids), "kimi": 2 * len(qids)}
    acct = {}
    for vendor in ("claude", "gpt", "kimi"):
        cs = [c for c in calls if solver_roles.get(c["role"]) == vendor]
        tot = {k: sum(c[k] for c in cs) for k in ("costUsd", "latencyMs", "inputTokens", "outputTokens")}
        ph = {}
        for phase in ("perception", "reasoning", "planning", "answer"):
            p = [c for c in cs if c["phase"] == phase]
            ph[phase] = {"calls_per_request": len(p) / n_requests[vendor], "usd_share": sum(c["costUsd"] for c in p) / tot["costUsd"], "latency_share": sum(c["latencyMs"] for c in p) / tot["latencyMs"],
                         "token_share": sum(c["inputTokens"] + c["outputTokens"] for c in p) / (tot["inputTokens"] + tot["outputTokens"]),
                         "usd_per_call": float(np.mean([c["costUsd"] for c in p])) if p else 0.0, "out_tokens_per_call": float(np.mean([c["outputTokens"] for c in p])) if p else 0.0,
                         "latency_s_per_call": float(np.mean([c["latencyMs"] for c in p])) / 1000 if p else 0.0}
        rs_ = [c for c in cs if c["phase"] == "reasoning"]
        acct[vendor] = {"reasoning_calls": len(rs_), "reasoning_calls_without_output": sum(c["outputTokens"] == 0 for c in rs_),
                        "requests": n_requests[vendor], "calls_per_request": len(cs) / n_requests[vendor], "usd_per_request": tot["costUsd"] / n_requests[vendor],
                        "model_seconds_per_request": tot["latencyMs"] / 1000 / n_requests[vendor], "errors": sum(1 for c in cs if c.get("error")), "phases": ph,
                        "usd_share_outside_answer": 1 - ph["answer"]["usd_share"], "latency_share_outside_answer": 1 - ph["answer"]["latency_share"]}
    out["accounting"] = acct
    # the same accounting per role, for the reviewers and the persona agents (cost per request by phase)
    roles = {}
    for role in sorted({c["role"] for c in calls}):
        cs = [c for c in calls if c["role"] == role]
        n_req = (len(qids) // len(DOMAINS)) if role.startswith("R4:") else len(qids)
        roles[role] = {"requests": n_req, "calls_per_request": len(cs) / n_req, "usd_per_request": sum(c["costUsd"] for c in cs) / n_req,
                       "phase_usd_per_request": {ph: sum(c["costUsd"] for c in cs if c["phase"] == ph) / n_req for ph in ("perception", "reasoning", "planning", "answer")},
                       "phase_calls_per_request": {ph: sum(1 for c in cs if c["phase"] == ph) / n_req for ph in ("perception", "reasoning", "planning", "answer")},
                       "reasoning_calls": sum(1 for c in cs if c["phase"] == "reasoning"), "reasoning_calls_without_output": sum(1 for c in cs if c["phase"] == "reasoning" and c["outputTokens"] == 0)}
    out["roles"] = roles
    out["models"] = {v: {ph: sorted({c["model"] for c in calls if c["vendor"] == v and c["phase"] == ph}) for ph in ("perception", "reasoning", "planning", "answer")} for v in ("claude", "gpt", "kimi")}
    out["llm_errors"] = sum(1 for c in calls if c.get("error"))
    out["usd_total"] = float(sum(c["costUsd"] for c in calls))
    out["n_calls"] = len(calls)
    return out, qids, gold, dom


# ----------------------------------------------------------------------------- direct baseline
def direct_block(res_dir, rng, collab, qids, gold):
    rows = [r for r in read_jsonl(os.path.join(res_dir, "direct", "direct.jsonl")) if not r.get("error")]
    out = {}
    for vendor in ("claude", "gpt", "kimi"):
        d = {r["qid"]: r for r in rows if r["vendor"] == vendor}
        if not all(q in d for q in qids):
            out[vendor] = {"complete": False, "n": len(d)}
            continue
        ok = np.array([float(d[q]["answer"] == gold[q]) for q in qids])
        usd = np.array([d[q]["usd"] for q in qids])
        agent = collab["agent"][vendor]
        out[vendor] = {"complete": True, "acc": mean_ci(ok, rng), "no_answer": int(sum(d[q]["answer"] is None for q in qids)), "usd": float(usd.mean()),
                       "latency_s": pct([d[q]["ms"] / 1000 for q in qids]), "agent_minus_direct": paired(agent["_ok"], ok, rng),
                       "agent_usd_ratio": float(agent["usd"] / usd.mean()), "agent_latency_ratio": float(agent["latency_s"]["mean"] / np.mean([d[q]["ms"] / 1000 for q in qids])),
                       "calls": len(d), "usd_total": float(sum(r["usd"] for r in rows if r["vendor"] == vendor)), "calls_total": sum(1 for r in rows if r["vendor"] == vendor)}
    if out.get("claude", {}).get("complete"):
        dcl = {r["qid"]: r for r in rows if r["vendor"] == "claude"}
        ok_c = np.array([float(dcl[q]["answer"] == gold[q]) for q in qids])
        out["claude"]["correct"] = int(ok_c.sum())
        # in paired(a, b): a_only = questions that only the configuration answers correctly, b_only = questions that only the direct call does
        for k in ("consensus_mixed", "consensus_same", "pipeline_same", "pipeline_cross", "persona"):
            collab[k]["minus_direct_claude"] = paired(collab[k]["_ok"], ok_c, rng)
            collab[k]["usd_ratio_to_direct_claude"] = float(collab[k]["usd"] / out["claude"]["usd"])
            collab[k]["correct"] = int(collab[k]["_ok"].sum())
        pm = ~collab["persona"]["_skipped_mask"]
        collab["persona"]["without_skipped"]["minus_direct_claude"] = paired(collab["persona"]["_ok"][pm], ok_c[pm], rng)
        collab["persona"]["without_skipped"]["direct_right_on_skipped"] = int(ok_c[~pm].sum())
        x = collab["pipeline_cross"]
        x["direct_claude_in_place_of_review"] = {"corrects": int(((ok_c == 1) & (x["_solver_ok"] == 0)).sum()), "spoils": int(((ok_c == 0) & (x["_solver_ok"] == 1)).sum()),
                                                  "right_on_review_corrections": int(((ok_c == 1) & (x["_ok"] == 1) & (x["_solver_ok"] == 0)).sum())}
    return out


# ----------------------------------------------------------------------------- skills
NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")           # the pattern of the perception phase for entities of type "number"


def capture_table(requests, skills, prompts):
    """Which requests were given to a starter skill, against two properties of the request: it contains a trigger keyword of
    a starter skill, and it contains a number (one finance skill lists numbers as an entity type)."""
    patterns = [p.lower() for s_ in skills for p in s_["patterns"]]
    t = collections.Counter()
    for r in requests:
        text = prompts[r["qid"]].lower()
        kw, num = any(p in text for p in patterns), bool(NUMBER_PATTERN.search(text))
        t[("captured" if r["skill"] else "not") + ("_keyword" if kw else ("_number_only" if num else "_neither"))] += 1
        t["with_keyword"] += kw
        t["with_number"] += num
        t["captured_with_number"] += bool(r["skill"]) and num
    return {"capture_table": dict(t)}


def capture_positions(requests, prompts):
    """Position (1 = first, in the order in which the requests were started) of the last request that was given to a skill,
    over all requests and over the requests that contain no number."""
    order = sorted(requests, key=lambda r: r["ts"] - r["ms"])
    pos = [i + 1 for i, r in enumerate(order) if r["skill"]]
    pos_nn = [i + 1 for i, r in enumerate(order) if r["skill"] and not NUMBER_PATTERN.search(prompts[r["qid"]])]
    return {"last_captured_position": max(pos) if pos else 0, "last_captured_position_without_number": max(pos_nn) if pos_nn else 0}


def rerun_outcome(every, key):
    """Requests that the enforced time limit cut off and that were sent again without the limit: what the repetition returned."""
    cut = {r[key] for r in every if "aborted" in (r.get("error") or "")}
    last = {r[key]: r for r in every}
    return {"cut_off_then_replied": sum(last[k]["status"] != "error" for k in cut), "cut_off_then_answered": sum(last[k]["answer"] is not None for k in cut)}


def skill_block(res_dir, rng, collab, qids, gold):
    out = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(res_dir)), "data", "mmlu_pro", "sample.jsonl"), encoding="utf-8") as f:
        prompts = {json.loads(line)["qid"]: json.loads(line)["prompt"] for line in f if line.strip()}
    life = read_jsonl(os.path.join(res_dir, "skill", "lifecycle.jsonl"))
    out["lifecycle"] = {r["label"]: {k: r[k] for k in ("requests", "first_skill_at_request", "requests_served_by_a_skill", "skills_at_end")} for r in life}
    st = read_jsonl(os.path.join(res_dir, "skill", "starter.jsonl"))
    # The first run with the healthcare persona on the unrepaired copy lost three requests that were in flight when the
    # computer went to idle sleep (power log: 17:11:42, 2026-11-16). The run was repeated in full (hang_probe.jsonl,
    # same copy, questions, order and concurrency); the repetition replaces the first run here.
    rep_rows = [r for r in read_jsonl(os.path.join(res_dir, "skill", "hang_probe.jsonl")) if r["kind"] == "request"]
    interrupted = [r for r in st if r["label"] == "as_released" and r["persona"] == "healthcare" and r["kind"] == "request"]
    out["interrupted_run"] = {"persona": "healthcare", "requests": len(interrupted), "lost": sum(r["status"] == "error" for r in interrupted),
                              "longest_s": max(r["ms"] for r in interrupted) / 1000 if interrupted else None,
                              "answered_before_interruption": sum(r["answer"] is not None for r in interrupted), "captured": sum(bool(r["skill"]) for r in interrupted)}
    if rep_rows:
        def letter(tail):
            m = re.findall(r"ANSWER:\s*\**\(?([A-J])\)?", tail or "")
            return m[-1] if m else None
        assert all((letter(r["tail"]) is not None) == bool(r["answered"]) for r in rep_rows), "answer letters of the repetition cannot be recovered from the stored reply tails"
        gold_of = {r["qid"]: r["gold"] for r in interrupted}
        st = [r for r in st if not (r["label"] == "as_released" and r["persona"] == "healthcare" and r["kind"] == "request")]
        st += [{"kind": "request", "label": "as_released", "persona": "healthcare", "qid": r["qid"], "gold": gold_of[r["qid"]], "status": r["status"], "error": r["error"], "ts": r["ts"],
                "skill": "phi_redaction_precheck" if r["skill"] else None, "answer": letter(r["tail"]), "tail": r["tail"], "ms": 1000 * r["seconds"]} for r in rep_rows]
    starter = {}
    for label in sorted({r["label"] for r in st}):
        starter[label] = {}
        for persona in sorted({r["persona"] for r in st if r["label"] == label}):
            every = [r for r in st if r["label"] == label and r["persona"] == persona and r["kind"] == "request"]
            rq = list({r["qid"]: r for r in every}.values())                    # the last record of a request wins
            meta = [r for r in st if r["label"] == label and r["persona"] == persona and r["kind"] == "persona"]
            captured = [r for r in rq if r["skill"]]
            starter[label][persona] = {
                "n": len(rq), "captured": len(captured), "captured_by": dict(collections.Counter(r["skill"] for r in captured)),
                "by_skill": {name: {"selected": sum(r["skill"] == name for r in captured), "answered": sum(r["skill"] == name and r["answer"] is not None for r in captured),
                                    "completed": sum(r["skill"] == name and r["status"] == "completed" for r in captured),
                                    "failed": sum(r["skill"] == name and r["status"] == "failed" for r in captured)} for name in sorted({r["skill"] for r in captured})},
                "captured_answered": sum(r["answer"] is not None for r in captured), "captured_failed": sum(r["status"] == "failed" for r in captured),
                "answered": sum(r["answer"] is not None for r in rq), "correct": sum(r["answer"] == r["gold"] for r in rq),
                "status": dict(collections.Counter(r["status"] for r in rq)), "skipped": sum("[SKIPPED]" in (r.get("tail") or "") for r in rq),
                "errors": sum(r["status"] == "error" for r in rq), "error_kinds": dict(collections.Counter(r["error"] for r in rq if r["error"])),
                "cut_off_at_limit": sum("aborted" in (r["error"] or "") for r in every), "longest_s": max(r["ms"] for r in rq) / 1000,
                **rerun_outcome(every, "qid"),
                "captured_correct": sum(r["answer"] == r["gold"] for r in captured), "plain": len(rq) - len(captured),
                "plain_correct": sum(r["answer"] == r["gold"] for r in rq if not r["skill"]),
                **capture_table(rq, [x for x in (meta[0]["skills_before"] if meta else []) if x["maturity"] != "progenitor"], prompts),
                **capture_positions(rq, prompts),
                "skills_before": meta[0]["skills_before"] if meta else None, "skills_after": meta[0]["skills_after"] if meta else None,
                "registered": meta[0]["registered"] if meta else None, "usd": sum(m["stats"]["costUsd"] for m in meta), "calls": sum(m["stats"]["calls"] for m in meta)}
        starter[label]["all_personas"] = {k: sum(v[k] for v in starter[label].values()) for k in ("n", "captured", "captured_answered", "answered", "errors", "cut_off_at_limit", "usd", "calls",
                                                                                                       "cut_off_then_replied", "cut_off_then_answered")}
    out["starter"] = starter
    sc = read_jsonl(os.path.join(res_dir, "skill", "shortcut.jsonl"))
    shortcut = {}
    for vendor in ("claude", "gpt", "kimi"):
        every = [r for r in sc if r["kind"] == "request" and r["vendor"] == vendor]
        d = {r["qid"]: r for r in every}                                        # the last record of a request wins
        ag = [r for r in sc if r["kind"] == "agent" and r["vendor"] == vendor]
        if not d or not all(q in d for q in qids):
            shortcut[vendor] = {"complete": False, "n": len(d)}
            continue
        ok = np.array([float(d[q]["answer"] == gold[q]) for q in qids])
        stats = collections.Counter()
        for a in ag:
            for k in ("calls", "costUsd", "llmMs", "inputTokens", "outputTokens"):
                stats[k] += a["stats"][k]
        n_req = sum(a["requests"] for a in ag)
        # The first pass processed every question once on the agent's side, including the requests that the client cut off
        # (their calls are in its log). The second pass repeats those requests, so only the first pass gives the cost per question.
        first = ag[0]
        assert first["requests"] == len(qids), (vendor, first["requests"])
        full = collab["agent"][vendor]
        att = collections.defaultdict(list)
        for r in sorted(every, key=lambda r: r["ts"]):
            att[r["qid"]].append(r)
        first_ok = np.array([float(att[q][0]["answer"] == gold[q]) for q in qids])
        last_ok = np.array([float(att[q][-1]["answer"] == gold[q]) for q in qids])
        assert np.array_equal(last_ok, ok)

        def policy(ok_, usd_, seconds_):
            """One complete operating policy: its answers, its cost and its time, against the full request pipeline."""
            return {"acc": mean_ci(ok_, rng), "correct": int(ok_.sum()), "minus_full": paired(ok_, full["_ok"], rng), "usd": float(usd_), "usd_saving": float(1 - usd_ / full["usd"]),
                    "seconds": float(seconds_), "time_saving": float(1 - seconds_ / full["latency_s"]["mean"])}
        # first pass: every question once, with the default limit of the timeout repair; a request that is cut off has no answer.
        # with repeats: the answer of the last attempt, cost and time summed over the attempts (the time between passes is not included).
        shortcut[vendor] = {"complete": True, "skill_used": float(np.mean([d[q]["skill_used"] for q in qids])), "status": dict(collections.Counter(d[q]["status"] for q in qids)),
                            "calls": first["stats"]["calls"] / first["requests"], "first_pass_calls": first["stats"]["calls"], "rerun_limit_ms": sorted({a.get("proxy_timeout_ms") for a in ag[1:]}),
                            "first_pass": policy(first_ok, first["stats"]["costUsd"] / first["requests"], np.mean([att[q][0]["ms"] / 1000 for q in qids])),
                            "with_repeats": policy(last_ok, stats["costUsd"] / len(qids), np.mean([sum(r["ms"] for r in att[q]) / 1000 for q in qids])),
                            "repeated": int(sum(len(att[q]) > 1 for q in qids)), "calls_full": full["calls"], "skill_after": ag[0]["skill_after"] if ag else None,
                            "errors": sum(d[q]["status"] == "error" for q in qids), "cut_off_at_limit": sum("aborted" in (r["error"] or "") for r in every),
                            **rerun_outcome(every, "qid"),
                            "usd_total": stats["costUsd"], "calls_total": stats["calls"], "requests_total": n_req}
    out["shortcut"] = shortcut
    return out


# ----------------------------------------------------------------------------- faults, cross-talk, overhead, tests
def fault_block(res_dir):
    # fault.jsonl: released code, and repaired code with a limit of 2 s. fault_limit30.jsonl: repaired code with its default
    # limit of 30 s, and a stall of 40 s on both copies. (fault_default_limit.jsonl is an earlier attempt at the latter
    # that overlapped with idle sleep of the computer and is not used.)
    rows = read_jsonl(os.path.join(res_dir, "fault", "fault.jsonl"))
    for r in rows:
        if r["label"] == "repaired":
            r["label"] = "repaired_limit2"
    rows += read_jsonl(os.path.join(res_dir, "fault", "fault_limit30.jsonl"))
    for r in rows:
        if r.get("fault") == "stall" and (r.get("stall_ms") or 6000) != 6000:
            r["fault"] = f"stall{int(r['stall_ms'] / 1000)}"
    out = {}
    for label in sorted({r["label"] for r in rows}):
        out[label] = {}
        for r in rows:
            if r["label"] != label:
                continue
            if r["pattern"] == "delegation_real_agents":
                out[label]["delegation_real_agents"] = {"card_skills": r["card_skills"], "tasks_per_agent": r["tasks_per_agent"]}
                continue
            c = out[label].setdefault(r["pattern"], {}).setdefault(r["fault"], {"success": [], "responders": [], "wall_s": [], "faulty_requests": [], "stages": []})
            c["success"].append(bool(r["success"])); c["responders"].append(r.get("responders")); c["wall_s"].append(r["wall_ms"] / 1000)
            c["faulty_requests"].append(r["faulty_requests"]); c["stages"].append(r.get("stages_completed"))
        for p, faults in out[label].items():
            if p in ("delegation_real_agents", "proxy_timeout_ms", "latest_record"):
                continue
            for f, c in faults.items():
                assert len(set(c["success"])) == 1 and len(set(c["responders"])) == 1, (label, p, f, c)
                faults[f] = {"success": c["success"][0], "responders": c["responders"][0], "stages_completed": c["stages"][0], "wall_s": float(np.mean(c["wall_s"])),
                             "faulty_requests": float(np.mean(c["faulty_requests"])), "reps": len(c["wall_s"]), "proxy_timeout_ms": None}
        out[label]["proxy_timeout_ms"] = next((r.get("proxy_timeout_ms") for r in rows if r["label"] == label and r.get("proxy_timeout_ms")), None)
        out[label]["latest_record"] = max(r["ts"] for r in rows if r["label"] == label)
    return out


def race_block(res_dir):
    rows = read_jsonl(os.path.join(res_dir, "race", "race.jsonl"))
    return {"by_conc": {str(r["conc"]): {k: r[k] for k in ("n", "own", "other", "none", "failed")} for r in rows},
            "n_total": sum(r["n"] for r in rows), "other_total": sum(r["other"] for r in rows), "own_total": sum(r["own"] for r in rows), "usd": sum(r["usd"] for r in rows),
            "calls": sum(r["calls"] for r in rows), "max_conc": max(r["conc"] for r in rows)}


def overhead_block(res_dir):
    # overhead_runs.jsonl is the load test with the number of discarded requests recorded in every row; overhead.jsonl is an
    # earlier run of the same configuration without that field and is kept for comparison only
    rows = read_jsonl(os.path.join(res_dir, "overhead", "overhead_runs.jsonl")) or read_jsonl(os.path.join(res_dir, "overhead", "overhead.jsonl"))
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["mode"], r["protocol"], r["conc"])].append(r)
    table = {}
    for (mode, proto, conc), rs in cells.items():
        table.setdefault(mode, {}).setdefault(proto, {})[str(conc)] = {
            "runs": len(rs), "p50_ms": float(np.median([r["p50"] for r in rs])), "p95_ms": float(np.median([r["p95"] for r in rs])), "p99_ms": float(np.median([r["p99"] for r in rs])),
            "p50_iqr": [float(np.percentile([r["p50"] for r in rs], 25)), float(np.percentile([r["p50"] for r in rs], 75))],
            "rps": float(np.median([r["rps"] for r in rs])), "ok_share": float(sum(r["ok"] for r in rs) / max(sum(r["requests"] for r in rs), 1)), "requests": int(rs[0]["requests"])}
    drift = read_jsonl(os.path.join(res_dir, "overhead", "drift.jsonl"))
    dr = {}
    for path in sorted({r["path"] for r in drift}):
        rs = [r for r in drift if r["path"] == path]
        served = sorted({r["served"] for r in rs})
        curve = [{"served": s, "ms": float(np.mean([r["ms_per_request"] for r in rs if r["served"] == s]))} for s in served]
        x = np.array([c["served"] - rs[0]["window"] / 2 for c in curve]); y = np.array([c["ms"] for c in curve])
        slope, intercept = np.polyfit(x, y, 1)
        last = [r for r in rs if r["served"] == served[-1]]
        top = collections.defaultdict(list)
        for r in last:
            for name, ms in r["top_memory_methods"]:
                top[name].append(ms)
        best = max(top, key=lambda k: np.mean(top[k]))
        dr[path] = {"top_method_last_window": best, "top_method_ms_last_window": float(np.mean(top[best])),
                    "top_method_share_last_window": float(np.mean(top[best]) / np.mean([r["ms_per_request"] for r in last])),
                    "ms_requests_101_to_600": float(intercept + slope * 350.5),
                    "curve": curve, "reps": len({r["rep"] for r in rs}), "window": rs[0]["window"], "ms_first_window": curve[0]["ms"], "ms_last_window": curve[-1]["ms"],
                    "served_last": served[-1], "slope_ms_per_1000": float(1000 * slope), "r2": float(np.corrcoef(x, y)[0, 1] ** 2),
                    "top_methods_last_window": [m[0] for m in rs[-1]["top_memory_methods"][:2]]}
    first = read_jsonl(os.path.join(res_dir, "overhead", "drift_first600.jsonl"))
    f600 = {}
    for path in sorted({r["path"] for r in first}):
        rs = [r for r in first if r["path"] == path and r["window"] == 100 and 200 <= r["served"] <= 600]
        assert len({r["served"] for r in rs}) == 5, path
        f600[path] = {"ms_requests_101_to_600": float(np.mean([r["ms_per_request"] for r in rs])), "reps": len({r["rep"] for r in rs})}
    hard = {proto: {conc: table["stem_hardened"][proto][conc]["p50_ms"] - table["stem"][proto][conc]["p50_ms"] for conc in table["stem"][proto]} for proto in table["stem"]}
    return {"table": table, "drift": dr, "first600": f600, "controls_delta_p50_ms": hard}


def tests_block(res_dir):
    out = {}
    for label, fn in (("as_released", "npm_test.log"), ("llm", "npm_test_llm.log"), ("repaired", "npm_test_repaired.log"), ("with_bundle_files", "npm_test_bundle.log")):
        path = os.path.join(res_dir, "logs", fn)
        if not os.path.exists(path):
            continue
        text = open(path, encoding="utf-8", errors="replace").read()
        passed = sum(int(m) for m in re.findall(r"^\s*Tests\s+(?:\d+ failed \| )?(\d+) passed", text, re.M))
        failed = sum(int(m) for m in re.findall(r"^\s*Tests\s+(\d+) failed", text, re.M))
        files_failed = sum(int(m) for m in re.findall(r"^\s*Test Files\s+(\d+) failed", text, re.M))
        files_passed = sum(int(m) for m in re.findall(r"^\s*Test Files\s+(?:\d+ failed \| )?(\d+) passed", text, re.M))
        failed_names = sorted(set(re.findall(r"^ FAIL\s+(\S+ > .+)$", text, re.M)))
        not_loaded = sorted(set(re.findall(r"^ FAIL\s+(\S+) \[ \S+ \]$", text, re.M)))
        out[label] = {"collected": passed + failed, "passed": passed, "failed": failed, "files_passed": files_passed, "files_failed": files_failed,
                      "failed_names": failed_names, "files_not_loaded": not_loaded}
    return out


# ----------------------------------------------------------------------------- facts read from the source tree and the patches
def source_block(exp_dir):
    out = {"personas": {}, "patches": {}}
    for label, clone in (("as_released", "stem-agent"), ("llm", "stem-agent-llm")):
        out["personas"][label] = {}
        base = os.path.join(exp_dir, clone, "domains")
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name, "persona.json")
            if name.startswith("_") or not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                pj = json.load(f)
            out["personas"][label][name] = {"preferredStrategy": pj.get("preferredStrategy"), "confidenceThreshold": pj.get("defaultBehavior", {}).get("confidenceThreshold"),
                                            "allowedIntents": len(pj.get("allowedIntents", [])), "forbiddenTopics": len(pj.get("forbiddenTopics", []))}
    for fn in sorted(os.listdir(os.path.join(exp_dir, "patches"))):
        if not fn.endswith(".patch"):
            continue
        files, cur = {}, None
        with open(os.path.join(exp_dir, "patches", fn), encoding="utf-8") as f:
            for line in f:
                if line.startswith("diff "):
                    cur = None
                elif line.startswith("--- "):
                    old = line.split("\t")[0][4:].strip()
                    new_file = "1969-12-31" in line or "1970-01-01" in line
                elif line.startswith("+++ "):
                    cur = line.split("\t")[0][4:].strip().split("/", 1)[1]
                    files[cur] = {"added": 0, "removed": 0, "new_file": new_file}
                elif cur and line.startswith("+"):
                    files[cur]["added"] += 1
                elif cur and line.startswith("-"):
                    files[cur]["removed"] += 1
        out["patches"][fn] = {"files": files, "added": sum(v["added"] for v in files.values()), "removed": sum(v["removed"] for v in files.values())}
    return out


def reasoning_probe_block(res_dir):
    """Replies of each main model to the chain-of-thought prompt of the reasoning engine. The engine sets a temperature;
    the client drops it for models that reject it, so the variant that the engine receives is the one without a
    temperature for those models and the one with a temperature otherwise."""
    rows = read_jsonl(os.path.join(res_dir, "probe", "reasoning_prompt.jsonl"))
    out = {}
    for vendor in ("claude", "gpt", "kimi"):
        with_t = [r for r in rows if r["vendor"] == vendor and r["with_temperature"]]
        rejects = bool(with_t) and all("error" in r for r in with_t)
        rs = [r for r in rows if r["vendor"] == vendor and r["with_temperature"] == (not rejects)]
        out[vendor] = {"n": len(rs), "rejects_temperature": rejects, "stop_reasons": dict(collections.Counter(r.get("stopReason") or "error" for r in rs)),
                       "empty": sum(r.get("text_chars") == 0 for r in rs), "fenced": sum(bool(r.get("fenced")) for r in rs), "usable_by_engine": sum(bool(r.get("usable_by_engine")) for r in rs),
                       "temperature_error": with_t[0]["error"] if rejects else None}
    return out


def perception_probe_block(res_dir, collab):
    """Outputs of each perception model for the perception prompt with every question, tested with the parser of the phase,
    and the agreement of the strategies of the paid runs with the strategies that the agent selects without a model."""
    rows = [r for r in read_jsonl(os.path.join(res_dir, "probe", "perception_prompt.jsonl")) if not r.get("error")]
    out = {}
    for vendor in ("claude", "gpt", "kimi"):
        rs = list({r["qid"]: r for r in rows if r["vendor"] == vendor}.values())
        out[vendor] = {"n": len(rs), "model": rs[0]["model"] if rs else None, "usable_by_engine": sum(bool(r["usable_by_engine"]) for r in rs), "fenced": sum(bool(r["fenced"]) for r in rs),
                       "temperature_sent": sum(bool(r["temperature_sent"]) for r in rs), "intents": dict(collections.Counter(str(r["intent"]) for r in rs)),
                       "complexity": dict(collections.Counter(str(r["complexity"]) for r in rs))}
    fb = {r["qid"]: r["strategy"] for r in read_jsonl(os.path.join(res_dir, "probe", "fallback_strategy.jsonl"))}
    runs = [r for r in read_jsonl(os.path.join(res_dir, "collab", "collab_runs.jsonl")) if not r.get("error")]
    by = collections.defaultdict(dict)
    for r in runs:
        by[r["run"]][r["qid"]] = r
    agree = {}
    for name, run, i in (("claude", "R1", 0), ("gpt", "R1", 1), ("kimi", "R1", 2), ("claude_b", "R2", 0), ("claude_c", "R2", 1), ("claude_d", "R2", 2), ("claude_solver", "R3", 0), ("kimi_solver", "R3x", 0)):
        agree[name] = sum(by[run][q]["members"][i]["strategy"] == fb[q] for q in fb)
    ts = sorted(r["ts"] for r in rows)
    gaps = [(ts[i + 1] - ts[i]) / 1000 for i in range(len(ts) - 1)]
    cut = max(range(len(gaps)), key=lambda i: gaps[i])
    interruption = {"records_before": cut + 1, "records_after": len(ts) - cut - 1, "gap_s": gaps[cut], "last_before": ts[cut], "first_after": ts[cut + 1]} if gaps[cut] > 600 else None
    return {"outputs": out, "fallback_strategies": dict(collections.Counter(fb.values())), "n_questions": len(fb), "strategy_equals_fallback": agree, "interruption": interruption}


def consensus_split_block(res_dir):
    rows = read_jsonl(os.path.join(res_dir, "probe", "consensus_split.jsonl"))
    return {r["members"]: {"success": r["success"], "value": r["value"], "responders": r["responders"], "votes": r["votes"]} for r in rows}


def default_models_block(res_dir):
    """The chain-of-thought prompt on the model identifiers that the configuration of the system names by default."""
    rows = read_jsonl(os.path.join(res_dir, "probe", "reasoning_prompt_default_models.jsonl"))
    out = {}
    for r in rows:
        d = out.setdefault(r["model"], {"calls": 0, "errors": collections.Counter(), "usable_by_engine": 0, "fenced": 0, "answered": 0})
        d["calls"] += 1
        if "error" in r:
            d["errors"][r["error"].split(":")[0] + ":" + r["error"].split(":", 1)[1][:70]] += 1
        else:
            d["answered"] += 1
            d["usable_by_engine"] += bool(r["usable_by_engine"])
            d["fenced"] += bool(r["fenced"])
    for d in out.values():
        d["errors"] = dict(d["errors"])
    return out


def hang_probe_block(res_dir):
    rows = [r for r in read_jsonl(os.path.join(res_dir, "skill", "hang_probe.jsonl")) if r["kind"] == "request"]
    if not rows:
        return {}
    return {"n": len(rows), "errors": sum(r["status"] == "error" for r in rows), "captured": sum(bool(r["skill"]) for r in rows), "answered": sum(bool(r["answered"]) for r in rows),
            "longest_s": max(r["seconds"] for r in rows)}


def prices_known(res_dir):
    with open(os.path.join(os.path.dirname(os.path.abspath(res_dir)), "harness", "prices.json")) as f:
        return {k for k in json.load(f) if not k.startswith("_")}


def spend_block(res_dir, res):
    """List cost and number of model calls of every paid run, from the records of the runs."""
    def pilot_file(path):
        rows = read_jsonl(path)
        return {"usd": float(sum(r.get("costUsd", 0) for r in rows)), "calls": len(rows)}
    items = {"collab": {"usd": res["collab"]["usd_total"], "calls": res["collab"]["n_calls"]},
             "direct": {"usd": sum(v.get("usd_total", 0) for v in res["direct"].values()), "calls": sum(v.get("calls_total", 0) for v in res["direct"].values())},
             "starter": {"usd": sum(v["all_personas"]["usd"] for v in res["skill"]["starter"].values()), "calls": sum(v["all_personas"]["calls"] for v in res["skill"]["starter"].values())},
             "shortcut": {"usd": sum(v.get("usd_total", 0) for v in res["skill"]["shortcut"].values()), "calls": sum(v.get("calls_total", 0) for v in res["skill"]["shortcut"].values())},
             "race": {"usd": res["race"]["usd"], "calls": res["race"]["calls"]}}
    pilots = [pilot_file(os.path.join(res_dir, "pilot", fn)) for fn in sorted(os.listdir(os.path.join(res_dir, "pilot"))) if fn.endswith(".jsonl")]
    pilots += [pilot_file(os.path.join(res_dir, "pilot", d, "collab_calls.jsonl")) for d in ("collab", "collab2")]
    # The repetition of the healthcare starter run did not log its calls; it repeats the as-released healthcare run, whose cost stands in.
    rep_run = res["skill"]["starter"]["as_released"]["healthcare"]
    probe = (read_jsonl(os.path.join(res_dir, "probe", "reasoning_prompt.jsonl")) + read_jsonl(os.path.join(res_dir, "probe", "reasoning_reply.jsonl"))
             + read_jsonl(os.path.join(res_dir, "probe", "perception_prompt.jsonl")) + [r for r in read_jsonl(os.path.join(res_dir, "probe", "reasoning_prompt_default_models.jsonl")) if r["model"] in prices_known(res_dir)])
    prices = json.load(open(os.path.join(os.path.dirname(os.path.abspath(res_dir)), "harness", "prices.json")))
    probe_usd = sum((r["usage"]["inputTokens"] * prices[r["model"]]["input"] + r["usage"]["outputTokens"] * prices[r["model"]]["output"]) / 1e6 for r in probe if "usage" in r)
    other = {"pilots": {"usd": sum(p["usd"] for p in pilots), "calls": sum(p["calls"] for p in pilots)},
             "interrupted_healthcare_run": {"usd": rep_run["usd"], "calls": rep_run["calls"],
                                            "note": "logged; the paper reports its repetition, whose calls were not logged and are assumed to equal these"},
             "prompt_probes": {"usd": float(probe_usd), "calls": sum(1 for r in probe if "usage" in r)}}
    return {"reported": items, "reported_usd": float(sum(v["usd"] for v in items.values())), "reported_calls": int(sum(v["calls"] for v in items.values())),
            "other": other, "other_usd": float(sum(v["usd"] for v in other.values())), "all_usd": float(sum(v["usd"] for v in items.values()) + sum(v["usd"] for v in other.values()))}


def strip(obj):
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def main():
    res_dir = sys.argv[1]
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "bootstrap": BOOT}
    collab, qids, gold, dom = collab_block(res_dir, rng)
    res["collab"] = collab
    res["direct"] = direct_block(res_dir, rng, collab, qids, gold)
    res["skill"] = skill_block(res_dir, rng, collab, qids, gold)
    res["fault"] = fault_block(res_dir)
    res["race"] = race_block(res_dir)
    res["overhead"] = overhead_block(res_dir)
    res["tests"] = tests_block(res_dir)
    exp_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(res_dir))
    res["source"] = source_block(exp_dir)
    res["reasoning_probe"] = reasoning_probe_block(res_dir)
    res["hang_probe"] = hang_probe_block(res_dir)
    res["perception_probe"] = perception_probe_block(res_dir, collab)
    res["consensus_split"] = consensus_split_block(res_dir)
    res["default_models"] = default_models_block(res_dir)
    res["spend"] = spend_block(res_dir, res)
    text = json.dumps(strip(res), indent=1)                      # serialise first, so that a failure cannot leave a truncated file
    with open(os.path.join(res_dir, "stem_results.json"), "w") as f:
        f.write(text)

    c = res["collab"]
    print(f"questions {c['n_questions']} {c['by_domain']}; executions {c['n_executions']}; model calls {c['n_calls']} (errors {c['llm_errors']}); list cost ${c['usd_total']:.2f}")
    for k in ("claude", "gpt", "kimi"):
        s = c["single"][k]; a = c["accounting"][k]
        print(f"  single {k:7s} acc {100 * s['acc']['mean']:.1f} [{100 * s['acc']['ci'][0]:.1f}, {100 * s['acc']['ci'][1]:.1f}]  ${s['usd']:.4f}  {s['latency_s']['mean']:.1f}s  calls {s['calls']:.2f}  "
              f"cost outside the answer call {100 * a['usd_share_outside_answer']:.0f}%, latency {100 * a['latency_share_outside_answer']:.0f}%")
        d = res["direct"].get(k, {})
        if d.get("complete"):
            print(f"         direct  acc {100 * d['acc']['mean']:.1f}  ${d['usd']:.4f}  {d['latency_s']['mean']:.1f}s  agent - direct {100 * d['agent_minus_direct']['mean']:+.1f} [{100 * d['agent_minus_direct']['ci'][0]:+.1f}, {100 * d['agent_minus_direct']['ci'][1]:+.1f}]  cost x{d['agent_usd_ratio']:.2f}  latency x{d['agent_latency_ratio']:.2f}")
    print(f"  five Claude agents: accuracy {100 * c['claude_repeat']['acc_min']:.1f}-{100 * c['claude_repeat']['acc_max']:.1f}, pairwise disagreement {100 * c['claude_repeat']['pair_disagreement']:.1f}%")
    for k in ("consensus_mixed", "consensus_same"):
        s = c[k]
        print(f"  {k:16s} acc {100 * s['acc']['mean']:.1f} [{100 * s['acc']['ci'][0]:.1f}, {100 * s['acc']['ci'][1]:.1f}]  reached {100 * s['reached']:.1f}%  unanimous {100 * s['unanimous']:.1f}%  any correct {100 * s['any_member_correct']:.1f}%  "
              f"- best ({s['best_member']}) {100 * s['minus_best_member']['mean']:+.1f} [{100 * s['minus_best_member']['ci'][0]:+.1f}, {100 * s['minus_best_member']['ci'][1]:+.1f}]  ${s['usd']:.4f} (x{s['usd_ratio_to_best_member']:.1f})  {s['latency_s']['mean']:.1f}s")
    for k in ("pipeline_same", "pipeline_cross"):
        s = c[k]
        print(f"  {k:16s} solver {100 * s['solver_acc']['mean']:.1f} -> {100 * s['acc']['mean']:.1f}  diff {100 * s['minus_solver']['mean']:+.1f} [{100 * s['minus_solver']['ci'][0]:+.1f}, {100 * s['minus_solver']['ci'][1]:+.1f}]  fixed {s['fixed']} harmed {s['harmed']}  "
              f"vs single Claude {100 * s['minus_single_claude']['mean']:+.1f} [{100 * s['minus_single_claude']['ci'][0]:+.1f}, {100 * s['minus_single_claude']['ci'][1]:+.1f}]  ${s['usd']:.4f} (x{s['usd_ratio_to_single_claude']:.1f})  {s['latency_s']['mean']:.1f}s")
    p = c["persona"]
    print(f"  persona          acc {100 * p['acc']['mean']:.1f}  - generalist {100 * p['minus_generalist']['mean']:+.1f} [{100 * p['minus_generalist']['ci'][0]:+.1f}, {100 * p['minus_generalist']['ci'][1]:+.1f}]  skipped {p['skipped']}  ${p['usd']:.4f} (x{p['usd_ratio_to_generalist']:.1f})  calls {p['calls']:.2f}")
    for d_, v in p["by_domain"].items():
        print(f"      {d_:12s} persona {100 * v['persona_acc']:.1f}  generalist {100 * v['generalist_acc']:.1f}  diff {100 * v['diff']['mean']:+.1f} [{100 * v['diff']['ci'][0]:+.1f}, {100 * v['diff']['ci'][1]:+.1f}]  skipped {v['skipped']}")
    for k, v in res["skill"]["shortcut"].items():
        if v.get("complete"):
            for pol in ("first_pass", "with_repeats"):
                w = v[pol]
                print(f"  skill path {k:7s} {pol:12s} {w['correct']}/320  - full {100 * w['minus_full']['mean']:+.1f} [{100 * w['minus_full']['ci'][0]:+.1f}, {100 * w['minus_full']['ci'][1]:+.1f}]"
                      f"  cost saving {100 * w['usd_saving']:.1f}%  time saving {100 * w['time_saving']:.1f}%  repeated {v['repeated']}")
    for label, ps in res["skill"]["starter"].items():
        for persona, v in ps.items():
            if persona == "all_personas":
                continue
            print(f"  starter {label:12s} {persona:12s} n={v['n']} captured {v['captured']} {v['captured_by']} (answered {v['captured_answered']})  answered {v['answered']}  correct {v['correct']}  status {v['status']}")
    print("  tests:", res["tests"])
    print("  race:", res["race"]["by_conc"])
    for path, d in res["overhead"]["drift"].items():
        print(f"  drift {path}: {d['ms_first_window']:.2f} -> {d['ms_last_window']:.2f} ms over {d['served_last']} requests; {d['slope_ms_per_1000']:.2f} ms per 1,000 requests (R2 {d['r2']:.3f})")
    for k, v in res["reasoning_probe"].items():
        print(f"  reasoning prompt {k}: {v['n']} calls, stop reasons {v['stop_reasons']}, empty {v['empty']}, fenced {v['fenced']}, usable by the engine {v['usable_by_engine']}; rejects temperature: {v['rejects_temperature']}")
    for k in ("claude", "gpt", "kimi"):
        a = res["collab"]["accounting"][k]
        print(f"  main run {k}: {a['reasoning_calls_without_output']} of {a['reasoning_calls']} reasoning calls returned no output")
    print("  repetition of the healthcare starter run:", res["hang_probe"])
    sp = res["spend"]
    print(f"  spend: reported runs ${sp['reported_usd']:.2f} in {sp['reported_calls']} calls " + str({k: round(v['usd'], 2) for k, v in sp['reported'].items()})
          + f"; pilots and diagnostics ${sp['other_usd']:.2f}; all ${sp['all_usd']:.2f}")
    for fn, pt in res["source"]["patches"].items():
        print(f"  patch {fn}: +{pt['added']} -{pt['removed']} in {len(pt['files'])} files " + str({k.split('/')[-1]: (v['added'], v['removed']) for k, v in pt['files'].items()}))
    print("wrote", os.path.join(res_dir, "stem_results.json"))


if __name__ == "__main__":
    main()
