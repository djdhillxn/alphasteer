"""Figure data for the report and poster: one tidy CSV per plotted table (FIGURES_PLAN.md).

`make_figures` reads the runs named in configs/figures.json and writes CSVs, plus the text of the
two worked examples, to runs/figures/. The pgfplots sources in the paper's figures/ folder plot
them once the files are copied to figures/data/. Every figure uses what exists: one whose runs are
missing is skipped and named in the result, and an unfinished run is used as it stands (AGENTS.md).

Conventions (FIGURES_PLAN §7). Rates are fractions. Accuracy intervals resample questions with
evaluation's bootstrap (configs/eval.json), proportions get 95% Wilson intervals, paired binary
outcomes an exact McNemar test, and RL curves use bins of `rl.bin_steps` steps. A missing number is
written as nan, which pgfplots skips.

Sources, by figure number in the plan:
  collection  #2, #6, #8, #13 and Figure 2: the steering run's candidates, their baseline episodes
              and grades, and the SFT buffers' manifests
  SFT         #12: each arm's checkpoint metrics.jsonl
  RL          #1, #5, #10, #11, #16: verl's TensorBoard scalars, its rollout dumps and the
              steered-group JSONs from rl_trainer
  evaluation  #3, #4, #7, #9, #14: eval runs (per-question verdicts) and eval-report's report.json
  #15         the ledger, from all of the above
"""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from agent import load_tokenizer, retry_files, utc_now
from data import load_config, load_json, read_jsonl, save_bytes, save_json
from evaluation import interval, pass_at, run_paths, run_table
from selection import CONTESTED, token_roles
from steering import baseline_directory
from tools import parse_call


ROOT = Path(__file__).resolve().parents[1]
Z = 1.959963984540054  # standard normal 97.5% quantile, for 95% Wilson intervals
KINDS = ("answer", "tool_after_reasoning", "tool_without_reasoning", "cut_off")  # a turn's kind (steering's `kinds`)
STUDENT_ACTIONS = ("answer", "search", "browse", "several", "tool_without_reasoning", "cut_off", "other")
TEACHER_ACTIONS = ("search", "browse", "several")
TURN_BUCKETS = ("1", "2", "3", "4+")
KL_LEVELS = (0.05, 0.2, 0.5, 1.0)  # Figure 2 shades a token by the KL bounds (nats) it reaches
SKIP_REASONS = ("no_candidate_turn", "teacher_dropped", "teacher_error", "invalid_rollouts", "model_contract")  # rl_trainer._skip
# Per-step RL quantities (verl's TensorBoard tags) under the names the figure tables use.
DYNAMICS = {"accuracy": "alphasteer/root_accuracy", "entropy": "actor/entropy", "tool_calls": "alphasteer/tool_calls",
            "search_queries": "alphasteer/search_queries", "browses": "alphasteer/browses",
            "generated_tokens": "alphasteer/generated_tokens", "response_cap": "alphasteer/response_cap",
            "early_answer": "alphasteer/early_answer", "early_wrong": "alphasteer/early_wrong",
            "grad_norm": "actor/grad_norm", "pg_clipfrac": "actor/pg_clipfrac", "ppo_kl": "actor/ppo_kl",
            "pg_loss": "actor/pg_loss", "imitation_loss": "actor/imitation_loss"}
ROLE_ENTROPY = {f"{name}{suffix}": f"{tag}{suffix}" for name, tag in
                (("onpolicy", "alphasteer/entropy"), ("steered", "steered/entropy"), ("teacher_nll", "steered/teacher_nll"))
                for suffix in ("", "_think", "_action")}
TEX = {"\ufffd": "", "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
       "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\n": r"\nl{}", "<": r"\textless{}", ">": r"\textgreater{}"}


def resolve(value):
    return ROOT / Path(value).expanduser()


# ---------------------------------------------------------------------------
# Statistics and output
# ---------------------------------------------------------------------------

def wilson(successes, trials):
    """{rate, lo, hi}: a proportion with its 95% Wilson score interval (nan without trials)."""
    if not trials:
        return {"rate": None, "lo": None, "hi": None}
    rate, z2 = successes / trials, Z * Z
    centre = (rate + z2 / (2 * trials)) / (1 + z2 / trials)
    half = Z * math.sqrt(rate * (1 - rate) / trials + z2 / (4 * trials * trials)) / (1 + z2 / trials)
    return {"rate": rate, "lo": max(0.0, centre - half), "hi": min(1.0, centre + half)}


def mcnemar(b, c):
    """Exact two-sided McNemar p-value: b of the b + c discordant pairs against a fair coin."""
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def average(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    return sum(values) / len(values) if values else None


def bootstrap_mean(values, bootstrap):
    """{value, lo, hi}: the mean of per-question values with evaluation's question bootstrap."""
    low, high = interval(values, bootstrap) or (None, None)
    return {"value": average(values), "lo": low, "hi": high}


def cell(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "nan"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value).replace(",", ";").replace("\n", " ")  # pgfplots reads plain comma-separated cells


def tex(text):
    """Text for a TeX fragment: special characters escaped, characters T1 fonts lack replaced by '?'."""
    return "".join(TEX.get(char, char if ord(char) < 0x250 or 0x2010 <= ord(char) <= 0x2027 else "?") for char in text)


class Output:
    """The output folder and the result `make_figures` returns: files written, figures skipped, checks."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.result = {"output": str(self.folder), "written": [], "skipped": {}, "checks": {}}

    def table(self, name, rows):
        """Write rows (dicts; the union of their keys, in order, is the header) as `name`.csv."""
        if not rows:
            self.result["skipped"][name] = "no rows"
            return
        columns = list(dict.fromkeys(key for row in rows for key in row))
        lines = [",".join(columns)] + [",".join(cell(row.get(key)) for key in columns) for row in rows]
        save_bytes(self.folder / f"{name}.csv", ("\n".join(lines) + "\n").encode())
        self.result["written"].append(f"{name}.csv")

    def file(self, name, content):
        save_bytes(self.folder / name, content.encode() if isinstance(content, str) else content)
        self.result["written"].append(name)

    def skip(self, figure, reason):
        self.result["skipped"][figure] = reason


# ---------------------------------------------------------------------------
# Turns, tool calls and entropy
# ---------------------------------------------------------------------------

def message_calls(message):
    """A chat message's tool calls as {name, arguments}; arguments None when they do not parse."""
    return [{"name": call["function"]["name"], "arguments": parse_call(call["function"])[0]}
            for call in message.get("tool_calls") or []]


def text_calls(text):
    """The <tool_call> blocks of a Qwen3 turn's text as {name, arguments} (RL records keep text)."""
    calls = []
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S):
        try:
            call = json.loads(block)
            calls.append({"name": call["name"], "arguments": call.get("arguments")})
        except (ValueError, KeyError, TypeError):
            calls.append({"name": "invalid", "arguments": None})
    return calls


def action(kind, calls):
    """What a turn did: its kind when it answered, was cut off or skipped its reasoning, otherwise
    its tool (search or browse), "several" for more than one call and "other" for an unknown tool."""
    if kind in ("answer", "cut_off", "tool_without_reasoning"):
        return kind
    if not calls:
        return "answer"
    if len(calls) > 1:
        return "several"
    return calls[0]["name"] if calls[0]["name"] in ("search", "browse") else "other"


def describe_calls(calls):
    """Tool calls in one line for a figure: "search: query | query; browse: url"."""
    parts = []
    for call in calls:
        arguments = call["arguments"] if isinstance(call["arguments"], dict) else {}
        values = list(arguments.get("queries") or []) + [arguments[key] for key in ("url", "query") if arguments.get(key)]
        parts.append(f"{call['name']}: " + " | ".join(str(value) for value in values))
    return "; ".join(parts)


def query_words(calls):
    """The lower-cased words of a turn's search queries."""
    queries = [query for call in calls if call["name"] == "search" and isinstance(call["arguments"], dict)
               for query in call["arguments"].get("queries") or [] if isinstance(query, str)]
    return set(re.findall(r"\w+", " ".join(queries).casefold()))


def jaccard(left, right):
    return len(left & right) / len(left | right) if left | right else None


def bucket(turn):
    """A 0-based turn index as the 1-based bucket of #2b and #11."""
    return str(turn + 1) if turn < 3 else "4+"


def entropy(logprobs):
    """Entropy (nats) at one position from the student's top-20 log-probabilities plus one tail bin:
    a lower bound on the full-vocabulary entropy (FIGURES_PLAN §4)."""
    probs = [math.exp(value) for value in logprobs]
    tail = max(0.0, 1.0 - math.fsum(probs))
    return -math.fsum(p * value for p, value in zip(probs, logprobs)) - (tail * math.log(tail) if tail > 0 else 0.0)


def turn_entropies(selection, episode):
    """Per scored turn: its divergence and the student's mean entropy over the selector's scored
    tokens, and over the contested ones (the selector's mask: either model below 0.99)."""
    rows = []
    for index, stats in enumerate(selection["turns"]["topk"]):
        if not stats["scored"]:
            continue
        choice = episode["turns"][index]["response"]["choices"][0]
        student, teacher = selection["support"][index]["student"], selection["teacher_logprobs"][index]
        values, contested = [], []
        for position, role in enumerate(token_roles(choice["token_ids"])):
            if role:
                value = entropy(student[position])
                values.append(value)
                if min(choice["logprobs"]["content"][position]["logprob"], teacher[position]) < CONTESTED:
                    contested.append(value)
        rows.append({"turn": index, "d": stats["d"], "d_think": stats["d_think"], "d_action": stats["d_action"],
                     "entropy": average(values), "entropy_contested": average(contested), "tokens": len(values),
                     "contested": len(contested), "selector_contested": stats["think_contested"] + stats["action_contested"]})
    return rows


def token_texts(tokenizer, ids):
    """Each token's text, decoded in context so multi-byte characters stay whole where they end."""
    texts, previous = [], ""
    for end in range(1, len(ids) + 1):
        current = tokenizer.decode(ids[:end], skip_special_tokens=False)
        shared = 0
        while shared < min(len(previous), len(current)) and previous[shared] == current[shared]:
            shared += 1
        texts.append(current[shared:])
        previous = current
    return texts


# ---------------------------------------------------------------------------
# Collection: #2, #6, #8, #13 and Figure 2
# ---------------------------------------------------------------------------

def candidate_facts(row, candidate, episode):
    """The small facts every collection figure needs from one candidate (candidates are large)."""
    facts = {"question_id": row["question_id"], "attempt": row["attempt"], "status": candidate.get("status", "pending"),
             "candidate_file": row.get("candidate_file"),
             "rejections": [rejection["reason"] for rejection in candidate.get("teacher_rejected", [])]}
    selection = candidate.get("selection")
    if not selection:
        return facts
    intervention, completed = candidate.get("teacher_intervention"), facts["status"] == "completed"
    turn = intervention["turn"] if intervention else None
    facts.update(selected=selection["selected_turn"], turns=len(selection["d"]), kinds=selection["kinds"], steered=turn,
                 rank=selection["ranked"].index(turn) + 1 if turn is not None else None,
                 accepted=candidate["validation"]["accepted"] if completed else None,
                 entropy=turn_entropies(selection, episode))
    if completed:
        student = message_calls(episode["turns"][turn]["response"]["choices"][0]["message"])
        teacher = message_calls(intervention["response"]["choices"][0]["message"])
        facts.update(student=action(selection["kinds"][turn], student), teacher=action(None, teacher))
        if (facts["student"], facts["teacher"]) == ("search", "search"):
            facts["overlap"] = jaccard(query_words(student), query_words(teacher))
        if candidate.get("control"):
            facts["pair"] = (candidate["continuations"][0]["grade"]["verdict"]["correct"],
                             candidate["control"]["grade"]["verdict"]["correct"])
    return facts


def paired_redraw(facts, summary, out):
    """#2a: the teacher's turn vs. the student's own redraw from the same state, on the paired states."""
    pairs = Counter(fact["pair"] for fact in facts if "pair" in fact)
    both, teacher, student, neither = (pairs[True, True], pairs[True, False], pairs[False, True], pairs[False, False])
    total = sum(pairs.values())
    out.table("steer_paired", [{"x": 0, "arm": "teacher", "correct": both + teacher, "pairs": total, **wilson(both + teacher, total)},
                               {"x": 1, "arm": "student", "correct": both + student, "pairs": total, **wilson(both + student, total)}])
    counts = {"both": both, "teacher_only": teacher, "student_only": student, "neither": neither}
    out.table("steer_paired_counts", [{**counts, "pairs": total, "p_mcnemar": mcnemar(teacher, student)}])
    out.result["checks"]["paired_counts_match_summary"] = (
        {key: value for key, value in counts.items() if value} == summary.get("paired_first_draw", {}))


def rescue_by_position(facts, out):
    """#2b: rescue rate by the steered turn (1-based) and by what the student did there.
    Candidates whose teacher was rejected are counted at s* in `rejected`."""
    for name, keys, key_of in (("steer_by_turn", TURN_BUCKETS, lambda fact, turn: bucket(turn)),
                               ("steer_by_kind", KINDS, lambda fact, turn: fact["kinds"][turn])):
        checked = defaultdict(list)
        rejected = Counter()
        for fact in facts:
            if fact["status"] == "completed":
                checked[key_of(fact, fact["steered"])].append(fact["accepted"])
            elif fact["status"] == "teacher_rejected":
                rejected[key_of(fact, fact["selected"])] += 1
        out.table(name, [{"x": x, "key": key, "completed": len(checked[key]), "accepted": sum(checked[key]),
                          **wilson(sum(checked[key]), len(checked[key])), "rejected": rejected[key]}
                         for x, key in enumerate(keys)])


def teacher_changes(facts, overlap, out):
    """#6: the student's action at the steered turn against the teacher's, with rescue rates, and
    search → search split by query overlap (word Jaccard ≥ `overlap`: the same move, a better query)."""
    checked = [fact for fact in facts if "teacher" in fact]
    present = [name for name in STUDENT_ACTIONS if any(fact["student"] == name for fact in checked)]
    grid = []
    for y, student in enumerate(present):
        for x, teacher in enumerate(TEACHER_ACTIONS):
            members = [fact["accepted"] for fact in checked if (fact["student"], fact["teacher"]) == (student, teacher)]
            grid.append({"x": x, "y": y, "student": student, "teacher": teacher, "candidates": len(members),
                         "accepted": sum(members), **wilson(sum(members), len(members)),
                         "share": len(members) / len(checked)})
    out.table("steer_actions", grid)
    searches = [fact for fact in checked if (fact["student"], fact["teacher"]) == ("search", "search")]
    same = [fact["accepted"] for fact in searches if fact["overlap"] is not None and fact["overlap"] >= overlap]
    different = [fact["accepted"] for fact in searches if fact["overlap"] is None or fact["overlap"] < overlap]
    out.table("steer_query_overlap", [{"x": x, "move": move, "candidates": len(members), "accepted": sum(members),
                                       **wilson(sum(members), len(members))}
                                      for x, (move, members) in enumerate((("same_move", same), ("different_move", different)))])
    out.table("steer_actions_detail", [{"question_id": fact["question_id"], "attempt": fact["attempt"],
                                        "turn": fact["steered"] + 1, "rank": fact["rank"], "student": fact["student"],
                                        "teacher": fact["teacher"], "overlap": fact.get("overlap"),
                                        "accepted": fact["accepted"]} for fact in checked])


def entropy_vs_divergence(facts, out):
    """#8a–b: per scored turn, the student's entropy against the turn divergence; how often the
    highest-entropy turn is s*, against chance (one over the scored turns), and the rescue rate
    when the two rules agree or not (candidates steered at s*: a fallback turn's outcome is not s*'s)."""
    rows, agreement, rescue = [], [], []
    for fact in facts:
        for turn in fact.get("entropy", []):
            steered = turn["turn"] == fact["steered"]
            rows.append({"question_id": fact["question_id"], "attempt": fact["attempt"], "turn": turn["turn"] + 1,
                         **{key: turn[key] for key in ("d", "d_think", "d_action", "entropy", "entropy_contested",
                                                       "tokens", "contested")},
                         "selected": turn["turn"] == fact["selected"], "steered": steered,
                         "accepted": fact["accepted"] if steered else None})
    out.table("entropy_turns", rows)
    out.result["checks"]["contested_tokens_match_selector"] = all(
        turn["contested"] == turn["selector_contested"] for fact in facts for turn in fact.get("entropy", []))
    # #8a's marginals: the share of s* turns and of the other scored turns in each of 16 equal bins.
    marginals = []
    for quantity in ("entropy", "d"):
        values = [(row[quantity], row["selected"]) for row in rows if row[quantity] is not None]
        top = max((value for value, _ in values), default=0.0) or 1.0
        groups = {flag: [value for value, selected in values if selected == flag] for flag in (True, False)}
        for index in range(16):
            low, high = top * index / 16, top * (index + 1) / 16
            shares = {flag: sum(low <= value < high or (index == 15 and value == top) for value in members) / len(members)
                      if members else None for flag, members in groups.items()}
            marginals.append({"quantity": quantity, "bin": index, "lo": low, "hi": high, "mid": (low + high) / 2,
                              "selected": shares[True], "other": shares[False]})
    out.table("entropy_marginals", marginals)
    for rule in ("entropy", "entropy_contested"):
        picks = []
        for fact in facts:
            scored = [turn for turn in fact.get("entropy", []) if turn[rule] is not None]
            if scored:
                pick = max(scored, key=lambda turn: turn[rule])["turn"]
                picks.append((pick == fact["selected"], 1 / len(fact["entropy"]),
                              fact["accepted"] if fact["rank"] == 1 else None))
        agree = sum(match for match, _, _ in picks)
        agreement.append({"rule": rule, "candidates": len(picks), "agree": agree, **wilson(agree, len(picks)),
                          "chance": average([chance for _, chance, _ in picks])})
        for x, flag in enumerate((True, False)):
            outcomes = [accepted for match, _, accepted in picks if match == flag and accepted is not None]
            rescue.append({"rule": rule, "x": x, "agree": flag, "completed": len(outcomes), "accepted": sum(outcomes),
                           **wilson(sum(outcomes), len(outcomes))})
    out.table("entropy_agreement", agreement)
    out.table("entropy_rescue", rescue)


def entropy_by_position(baseline, positions, out):
    """#8c: the student's mean entropy at each token position of a turn, for first turns and for
    turns after a tool result, over every baseline episode (correct and failed)."""
    sums = {group: [[0.0, 0] for _ in range(positions)] for group in ("first", "after_tool")}
    for path in retry_files(baseline / "episodes", "-r").values():
        for index, turn in enumerate(load_json(path)["turns"]):
            content = ((turn["response"]["choices"][0].get("logprobs") or {}).get("content")) or []
            slots = sums["first" if index == 0 else "after_tool"]
            for position, entry in enumerate(content[:positions]):
                if "student_top20" in entry:
                    slots[position][0] += entropy([value for _, value in entry["student_top20"]])
                    slots[position][1] += 1
    out.table("entropy_positions", [{"position": position + 1,
                                     **{group: sums[group][position][0] / sums[group][position][1] if sums[group][position][1] else None
                                        for group in sums},
                                     **{f"{group}_tokens": sums[group][position][1] for group in sums}}
                                    for position in range(positions)])


def collection_tree(facts, grading, plan, sft, out):
    """#13: collection as a counted tree (node, parent, count), the paired redraw beside the
    rescues, SFT records per arm, and teacher rejections by reason (every rejected sample)."""
    statuses = Counter(fact["status"] for fact in facts)
    checked = [fact for fact in facts if fact["status"] == "completed"]
    pairs = Counter(fact["pair"] for fact in checked if "pair" in fact)
    rescued = sum(fact["accepted"] for fact in checked)
    scored = sum("selected" in fact for fact in facts)
    nodes = [("questions", "root", len(plan["question_ids"])),
             ("attempts", "questions", grading["planned_attempts"]),
             ("correct", "attempts", grading["correct"]),
             ("failed", "attempts", len(facts)),
             ("ungraded", "attempts", grading["planned_attempts"] - grading["correct"] - len(facts)),
             ("no_eligible_turn", "failed", statuses["no_eligible_turn"]),
             ("scored", "failed", scored),
             # Stopped before or after scoring: pending, or a provider or judge failure (steer --resume
             # continues them). Both are 0 in a finished run.
             ("unscored", "failed", len(facts) - statuses["no_eligible_turn"] - scored),
             ("teacher_rejected", "scored", statuses["teacher_rejected"]),
             ("checked", "scored", len(checked)),
             ("unfinished", "scored", scored - statuses["teacher_rejected"] - len(checked)),
             ("checked_at_selected", "checked", sum(fact["rank"] == 1 for fact in checked)),
             ("checked_at_fallback", "checked", sum(fact["rank"] != 1 for fact in checked)),
             ("rescued", "checked", rescued),
             ("not_rescued", "checked", len(checked) - rescued),
             ("rescued_questions", "rescued", len({fact["question_id"] for fact in checked if fact["accepted"]})),
             ("paired", "checked", sum(pairs.values())),
             ("paired_both", "paired", pairs[True, True]), ("paired_teacher_only", "paired", pairs[True, False]),
             ("paired_student_only", "paired", pairs[False, True]), ("paired_neither", "paired", pairs[False, False])]
    for arm in sft["arms"]:
        manifest = resolve(sft["buffer"].format(arm=arm)) / "manifest.json"
        if manifest.is_file():
            manifest = load_json(manifest)
            nodes += [(f"sft_{arm}_records", "rescued", manifest["records"]), (f"sft_{arm}_groups", "rescued", manifest["groups"]),
                      (f"sft_{arm}_heldout", "not_rescued", (manifest["heldout"] or {}).get("turns", 0))]
    reasons = Counter(reason for fact in facts for reason in fact["rejections"])
    nodes.append(("rejected_samples", "scored", sum(reasons.values())))
    nodes += [(f"rejected_{reason}", "rejected_samples", count) for reason, count in sorted(reasons.items())]
    out.table("collection_tree", [{"node": node, "parent": parent, "count": count} for node, parent, count in nodes])


def kl_level(value, role):
    return "n" if role is None else str(sum(value >= bound for bound in KL_LEVELS))


def rescue_example(fact, steering, grades, baseline, out):
    """Figure 2: one real rescue, picked by the rule in `collection_figures`. Writes the turn's
    tokens with their KL (CSV), per-turn divergence (CSV), and a TeX fragment of macros: the
    question, both actions and the outcome, and the tokens shaded by KL level (KL_LEVELS). The
    reasoning shown is a window of ±24 reasoning tokens around its most divergent contested token;
    the action (tool call or answer) is shown whole."""
    candidate = load_json(steering / fact["candidate_file"])
    episode = load_json(grades / candidate["source"]["episode_file"])
    selection, intervention = candidate["selection"], candidate["teacher_intervention"]
    turn = intervention["turn"]
    choice = episode["turns"][turn]["response"]["choices"][0]
    ids, kl = choice["token_ids"], selection["token_scores"]["topk"][turn]
    roles = token_roles(ids)
    contested = [min(entry["logprob"], teacher) < CONTESTED
                 for entry, teacher in zip(choice["logprobs"]["content"], selection["teacher_logprobs"][turn])]
    texts = token_texts(load_tokenizer(baseline), ids)
    out.table("rescue_example_tokens", [{"index": index, "role": role or "none", "kl": kl[index],
                                         "contested": bool(role and contested[index]), "level": kl_level(kl[index], role)}
                                        for index, role in enumerate(roles)])
    out.table("rescue_example_turns", [{"turn": index + 1, "d": value, "selected": index == selection["selected_turn"],
                                        "steered": index == turn, "kind": selection["kinds"][index]}
                                       for index, value in enumerate(selection["d"])])
    think = [index for index, role in enumerate(roles) if role == "think"]
    hot = [index for index in think if contested[index]] or think
    window = []
    if hot:
        peak = think.index(max(hot, key=lambda index: kl[index]))
        window = think[max(0, peak - 24):peak + 25]
    act = [index for index, role in enumerate(roles) if role == "action"]

    def shaded(indices):
        """\\kltok{level}{text} per token. A token's leading and trailing whitespace goes between the
        boxes, where a line may break; a token of whitespace alone keeps a box (a newline mark or a
        thin space) so its shade still shows."""
        parts = []
        for index in indices:
            text = texts[index]
            core = text.strip()
            box = tex(core) if core else ("\\nl{}" if "\n" in text else "\\,")
            parts.append((" " if text[:1].isspace() else "") + f"\\kltok{{{kl_level(kl[index], roles[index])}}}{{{box}}}"
                         + (" " if core and text[-1:].isspace() else ""))
        return "".join(parts)

    student = message_calls(choice["message"])
    teacher_message = intervention["response"]["choices"][0]["message"]
    reasoning = (teacher_message.get("reasoning") or teacher_message.get("reasoning_content") or "").split()
    continuation = candidate["continuations"][0]

    example = {"rule": "first accepted candidate in question order, steered at s*, from the most common accepted "
                       "(student action, teacher action) cell of #6",
               "question_id": candidate["question_id"], "attempt": candidate["attempt"], "depth": candidate["task"].get("depth"),
               "question": candidate["task"]["question"], "gold": candidate["task"]["answer"],
               "turn": turn + 1, "turns": len(selection["d"]), "d": selection["d"], "kinds": selection["kinds"],
               "student_action": fact["student"], "student_calls": describe_calls(student),
               "original_answer": episode.get("final_answer"), "original_status": episode["status"],
               "teacher_action": fact["teacher"], "teacher_calls": describe_calls(message_calls(teacher_message)),
               "teacher_reasoning": " ".join(reasoning),
               "continuation_answer": continuation.get("final_answer"),
               "continuation_correct": continuation["grade"]["verdict"]["correct"],
               "window": [window[0], window[-1]] if window else None, "kl_levels": KL_LEVELS}
    save_json(out.folder / "rescue_example.json", example)
    out.result["written"].append("rescue_example.json")
    excerpt = " ".join(reasoning[:60]) + (" …" if len(reasoning) > 60 else "")
    macros = {"exQuestion": example["question"], "exGold": str(example["gold"]), "exDepth": str(example["depth"]),
              "exTurn": str(turn + 1), "exTurns": str(example["turns"]), "exStudentAction": example["student_calls"] or fact["student"],
              "exOriginalAnswer": str(example["original_answer"] or example["original_status"]),
              "exOriginalAnswered": str(int(example["original_status"] == "answered")),
              "exTeacherAction": example["teacher_calls"], "exTeacherReasoning": excerpt,
              "exContinuationAnswer": str(example["continuation_answer"] or continuation["status"]),
              "exCorrect": str(int(example["continuation_correct"]))}
    lines = ["% Generated by alphasteer src/figures.py (Figure 2). " + example["rule"] + "."]
    lines += [f"\\newcommand{{\\{name}}}{{{tex(value)}}}" for name, value in macros.items()]
    lines.append(f"\\newcommand{{\\exReasoningTokens}}{{{shaded(window)}}}")
    lines.append(f"\\newcommand{{\\exActionTokens}}{{{shaded(act)}}}")
    out.file("rescue_example.tex", "\n".join(lines) + "\n")


def collection_figures(config, out):
    steering = resolve(config["steering"])
    if not (steering / "candidates.jsonl").is_file():
        for figure in ("#2", "#6", "#8", "#13", "Figure 2"):
            out.skip(figure, f"no steering summary in {steering}")
        return
    grades = (steering / load_json(steering / "run.json")["grades_directory"]).resolve()
    baseline = baseline_directory(grades)
    facts = []
    for row in read_jsonl(steering / "candidates.jsonl"):
        candidate = load_json(steering / row["candidate_file"]) if row.get("candidate_file") else {}
        episode = load_json(grades / candidate["source"]["episode_file"]) if candidate.get("selection") else None
        facts.append(candidate_facts(row, candidate, episode))
    paired_redraw(facts, load_json(steering / "summary.json"), out)
    rescue_by_position(facts, out)
    # #11's reference: the same selector on the base model, with s* steered only at rank 1 (RL has no fallback).
    selected = [{"turn": fact["selected"] + 1, "position": (fact["selected"] + 1) / fact["turns"], "teacher": fact.get("teacher"),
                 "status": "steered" if fact["rank"] == 1 and "teacher" in fact else fact["status"]}
                for fact in facts if "selected" in fact]
    out.table("steering_reference", [steering_mix(selected)] if selected else [])
    teacher_changes(facts, config["query_overlap"], out)
    entropy_vs_divergence(facts, out)
    entropy_by_position(baseline, config["entropy_positions"], out)
    collection_tree(facts, load_json(grades / "summary.json"), load_json(baseline / "run.json"),
                    load_config(resolve(config["sft"])), out)
    # Figure 2's example: the most common accepted (student, teacher) cell of #6, ties to the cell
    # seen first; then that cell's first accepted candidate in question order steered at s*.
    accepted = [fact for fact in facts if fact.get("accepted") and fact["rank"] == 1]
    if accepted:
        cells = Counter((fact["student"], fact["teacher"]) for fact in accepted)
        best = max(cells, key=cells.get)
        rescue_example(next(fact for fact in accepted if (fact["student"], fact["teacher"]) == best),
                       steering, grades, baseline, out)
    else:
        out.skip("Figure 2", "no teacher turn accepted at s*")


# ---------------------------------------------------------------------------
# SFT: #12
# ---------------------------------------------------------------------------

def sft_figures(config, out):
    """#12: training loss per optimizer step and held-out teacher-turn NLL (before training and
    after each epoch), both arms, from each checkpoint's metrics.jsonl. `epochs` is the training
    done at the row (steps over the steps of one epoch), the x axis both arms share."""
    sft = load_config(resolve(config["sft"]))
    steps, heldout = [], []
    for arm in sft["arms"]:
        path = resolve(sft["checkpoint"].format(arm=arm)) / "metrics.jsonl"
        rows = list(read_jsonl(path)) if path.is_file() else []
        per_epoch = sum("heldout_nll" not in row and row["epoch"] == 0 for row in rows)
        for row in rows:
            if "heldout_nll" in row:
                heldout.append({"arm": arm, "epochs": row["epoch"],
                                **{key: row.get(key) for key in ("step", "epoch", "heldout_nll", "heldout_nll_think",
                                                                 "heldout_nll_action", "heldout_turns")}})
            else:
                steps.append({"arm": arm, "epochs": row["step"] / per_epoch,
                              **{key: row.get(key) for key in ("step", "epoch", "loss", "loss_think", "loss_action",
                                                               "grad_norm", "lr", "turns", "supervised_tokens")}})
    if not steps and not heldout:
        out.skip("#12", "no SFT metrics.jsonl")
        return
    out.table("sft_steps", steps)
    out.table("sft_heldout", heldout)


# ---------------------------------------------------------------------------
# RL: #1, #5, #10, #11, #16
# ---------------------------------------------------------------------------

def tensorboard_scalars(directory):
    """G6: {tag: {step: value}} from every event file under `directory`.

    A resumed run logs the steps after its last checkpoint again, into a new event file. Each
    (step, tag family) is read whole from the file that wrote it last, the family being the tag's
    prefix (alphasteer/, steered/, actor/, ...): a tag logged only at some steps, such as a skip
    reason, must not survive from the first attempt, and a validation logged at the resumed step
    must not hide that step's training metrics.
    """
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
    from tensorboard.util.tensor_util import make_ndarray

    latest = {}  # (step, family): (wall time, {tag: value}) of the file that wrote it last
    for path in sorted(Path(directory).rglob("events.out.tfevents.*")):
        written = defaultdict(lambda: [0.0, {}])
        for event in LegacyEventFileLoader(str(path)).Load():
            for value in event.summary.value:
                if value.HasField("simple_value"):
                    number = value.simple_value
                elif value.HasField("tensor"):
                    number = float(make_ndarray(value.tensor).item())
                else:
                    continue
                entry = written[event.step, value.tag.split("/", 1)[0]]
                entry[0] = max(entry[0], event.wall_time)
                entry[1][value.tag] = number
        for key, (wall_time, values) in written.items():
            if key not in latest or wall_time >= latest[key][0]:
                latest[key] = (wall_time, values)
    scalars = defaultdict(dict)
    for (step, _), (_, values) in latest.items():
        for tag, number in values.items():
            scalars[tag][step] = number
    return scalars


def dump_groups(path):
    """{question uid: {session: score}} from one step's rollout dump; on-policy sessions come first."""
    groups = defaultdict(dict)
    for row in read_jsonl(path):
        prompt, session, _ = row["uid"].rsplit("_", 2)
        if not prompt.startswith("pad"):  # verl's no-op padding rows
            groups[prompt][int(session)] = row["score"]
    return groups


def on_policy_scores(groups, records):
    """Each question's on-policy scores: sessions 0 … n−1 (a steered group adds its steered ones
    after them). n is the on-policy count of the step's all-fail records, or without any the
    group size (no group was steered)."""
    if not groups:
        return {}
    n = len(records[0]["on_policy"]) if records else min(len(sessions) for sessions in groups.values())
    return {prompt: [sessions[session] for session in sorted(sessions) if session < n] for prompt, sessions in groups.items()}


def steered_records(run, step, prompts):
    """The step's steered-group JSONs. A resumed run repeats steps under new question uids, and the
    first attempt's JSONs stay behind; the rollout dump (rewritten by the step that trained) names
    the groups to keep."""
    folder = run / "steered" / f"step-{step:05d}"
    records = [load_json(path) for path in sorted(folder.glob("*.json"))] if folder.is_dir() else []
    return [record for record in records if prompts is None or record["uid"] in prompts]


def steered_outcomes(record):
    """The rewards of a steered group's valid steered rollouts (no provider or judge failure)."""
    return [entry["reward"] for entry in record.get("steered", [])
            if entry["status"] != "infrastructure_error" and not entry.get("judge_error")]


def steering_point(record):
    """#11 and #16: where a steered group's teacher stepped in and what each side did there."""
    selection, source = record["selection"], record["on_policy"][record["source"]]
    turn = selection["selected_turn"]
    kind = source["turns"][turn] if source.get("turns") else None
    rewards = steered_outcomes(record)
    return {"step": record["step"], "question_id": record["question_id"], "source": record["source"], "turn": turn + 1,
            "turns": len(selection["d"]), "position": (turn + 1) / len(selection["d"]), "kind": kind,
            "student": action(kind, text_calls(record.get("student_turn", ""))) if kind else None,
            "teacher": action(None, text_calls(record["teacher"]["text"])) if record.get("teacher") else None,
            "status": "steered" if "steered" in record else record.get("skipped"),
            "q": average(rewards) if "steered" in record else None, "correct": sum(reward > 0 for reward in rewards),
            "rollouts": len(rewards)}


def bins(steps, size):
    """{bin index: steps} for bins of `size` steps: 1…size, size + 1…2·size, …"""
    grouped = defaultdict(list)
    for step in steps:
        grouped[(step - 1) // size].append(step)
    return dict(sorted(grouped.items()))


def bin_row(index, size):
    first, last = index * size + 1, index * size + size
    return {"bin": index, "first": first, "last": last, "step": (first + last) / 2}


def rl_figures(config, out, bootstrap, collection):
    settings = config["rl"]
    run, board, size = resolve(settings["run"]), resolve(settings["tensorboard"]), settings["bin_steps"]
    scalars = tensorboard_scalars(board) if board.is_dir() else {}
    dumps = {int(path.stem): path for path in (run / "rollouts").glob("*.jsonl")} if (run / "rollouts").is_dir() else {}
    folders = {int(path.name[5:]) for path in (run / "steered").glob("step-*")} if (run / "steered").is_dir() else set()
    logged = {step for tag, values in scalars.items() if tag.startswith(("alphasteer/", "steered/")) for step in values}
    steps = sorted(logged | set(dumps) | folders)
    result = {"scalars": scalars, "rollouts": {}}
    if not steps:
        for figure in ("#1", "#5", "#10", "#11", "#16"):
            out.skip(figure, f"no RL run in {run} or {board}")
        return result
    tags = sorted(scalars)
    names = {tag: re.sub(r"[^A-Za-z0-9.-]", "_", tag) for tag in tags}
    out.table("rl_scalars", [{"step": step, **{names[tag]: scalars[tag].get(step) for tag in tags}} for step in steps])

    def tb(tag, step):
        return scalars.get(tag, {}).get(step)

    signal, dynamics, roles, points, questions = [], [], [], [], {}
    for step in steps:
        groups = dump_groups(dumps[step]) if step in dumps else None
        records = steered_records(run, step, set(groups) if groups else None)
        if groups:
            questions[step] = on_policy_scores(groups, records)
            result["rollouts"][step] = sum(len(scores) for scores in questions[step].values())
        points += [steering_point(record) for record in records if "selection" in record]
        rewards = [reward for record in records for reward in steered_outcomes(record)]
        correct = sum(reward > 0 for reward in rewards)
        if step in logged:
            counts = {"all_correct": tb("steered/all_correct_questions", step), "mixed": tb("steered/signal_ordinary_questions", step),
                      "rescued": tb("steered/signal_steered_questions", step)}
            steered = tb("steered/steered_questions", step)
            counts["steered_wrong"] = steered - counts["rescued"] if None not in (steered, counts["rescued"]) else None
            # A skip reason is logged only at steps where it occurred.
            counts.update({("invalid" if reason == "invalid_rollouts" else reason): tb(f"steered/skipped_{reason}", step) or 0
                           for reason in SKIP_REASONS})
            total = len(groups) if groups else None
            known = None not in counts.values() and total is not None
            signal.append({"step": step, "questions": total, **counts,
                           "other": total - sum(counts.values()) if known else None,
                           "q_logged": tb("steered/q", step), "q_correct": correct, "q_rollouts": len(rewards),
                           **{f"q_{key}": value for key, value in wilson(correct, len(rewards)).items()},
                           **{f"collection_{key}": value for key, value in collection.items()}})
        dynamics.append({"step": step, **{name: tb(tag, step) for name, tag in DYNAMICS.items()}})
        roles.append({"step": step, **{name: tb(tag, step) for name, tag in ROLE_ENTROPY.items()}})
    if signal:
        out.table("rl_signal", signal)
        out.table("rl_signal_totals", [{"node": key, "count": sum(row[key] or 0 for row in signal)}
                                       for key in ("questions", "all_correct", "mixed", "rescued", "steered_wrong",
                                                   "no_candidate_turn", "teacher_dropped", "teacher_error", "invalid", "other")])
    else:
        out.skip("#1", "no TensorBoard scalars")
    out.table("rl_dynamics", dynamics)
    out.table("rl_entropy", roles)
    dynamics_bins, entropy_bins = [], []
    for index, members in bins(steps, size).items():
        values = [average(scores) for step in members for scores in questions.get(step, {}).values()]
        accuracy = bootstrap_mean(values, bootstrap)
        dynamics_bins.append({**bin_row(index, size), "steps": len(members), "questions": len(values),
                              "accuracy": accuracy["value"], "accuracy_lo": accuracy["lo"], "accuracy_hi": accuracy["hi"],
                              **{name: average(row[name] for row in dynamics if row["step"] in members)
                                 for name in DYNAMICS if name != "accuracy"},
                              "accuracy_logged": average(row["accuracy"] for row in dynamics if row["step"] in members)})
        entropy_bins.append({**bin_row(index, size), "steps": len(members),
                             **{name: average(row[name] for row in roles if row["step"] in members) for name in ROLE_ENTROPY}})
    out.table("rl_dynamics_bins", dynamics_bins)
    out.table("rl_entropy_bins", entropy_bins)
    steering_points(points, size, out)
    example_group(run, points, settings, out)
    return result


def steering_mix(points):
    """#11: where s* falls over the points (the share per turn bucket of #2b, and the mean of s* as a
    share of the rollout's turns) and the teacher's actions over the points steered at s*."""
    steered = [point["teacher"] for point in points if point["status"] == "steered"]
    return {"groups": len(points), "steered": len(steered),
            **{"turn_" + key.replace("+", "plus"): sum(bucket(point["turn"] - 1) == key for point in points) / len(points)
               for key in TURN_BUCKETS},
            "position": average(point["position"] for point in points),
            **{f"teacher_{name}": steered.count(name) / len(steered) if steered else None for name in TEACHER_ACTIONS}}


def steering_points(points, size, out):
    """#11: per group with a teacher turn, and per bin of steps: s* (1-based, and as a share of the
    rollout's turns), Q̂ of the steered rollouts, and the mix of the teacher's actions."""
    if not points:
        out.skip("#11", "no steered-group JSONs")
        return
    out.table("rl_steering_points", points)
    rows = []
    for index, members in bins([point["step"] for point in points], size).items():
        group = [point for point in points if (point["step"] - 1) // size == index]
        steered = [point for point in group if point["status"] == "steered"]
        correct, rollouts = sum(point["correct"] for point in steered), sum(point["rollouts"] for point in steered)
        turns = sorted(point["turn"] for point in group)
        rows.append({**bin_row(index, size), **steering_mix(group), "turn": average(turns), "turn_median": turns[len(turns) // 2],
                     **{f"q_{key}": value for key, value in wilson(correct, rollouts).items()},
                     **{f"student_{name}": sum(point["student"] == name for point in steered) / len(steered) if steered else None
                        for name in STUDENT_ACTIONS}})
    out.table("rl_steering_bins", rows)
    by_turn = []
    for x, key in enumerate(TURN_BUCKETS):
        group = [point for point in points if point["status"] == "steered" and bucket(point["turn"] - 1) == key]
        correct, rollouts = sum(point["correct"] for point in group), sum(point["rollouts"] for point in group)
        by_turn.append({"x": x, "turn": key, "groups": len(group), "correct": correct, "rollouts": rollouts,
                        **wilson(correct, rollouts)})
    out.table("rl_steering_by_turn", by_turn)


def example_group(run, points, settings, out):
    """#16: one real steered group as a rollout tree. Rule: among steps with a rescued group, the
    median step (the lower one of an even count); in it, the rescued group first in question order."""
    from rl_trainer import assign_credit

    rescued = sorted({point["step"] for point in points if point["status"] == "steered" and point["correct"]})
    if not rescued:
        out.skip("#16", "no rescued steered group")
        return
    step = rescued[(len(rescued) - 1) // 2]
    point = min((point for point in points if point["step"] == step and point["status"] == "steered" and point["correct"]),
                key=lambda point: point["question_id"])
    dump = run / "rollouts" / f"{step}.jsonl"
    prompts = set(dump_groups(dump)) if dump.is_file() else None
    record = next(record for record in steered_records(run, step, prompts) if record["question_id"] == point["question_id"]
                  and "steered" in record)
    members = [{"role": "on_policy", "status": entry["status"], "reward": 0.0, "valid": True,
                "tool_calls": entry["tool_calls"], "kinds": entry["turns"]} for entry in record["on_policy"]]
    prefix = record["on_policy"][record["source"]]["turns"][:record["selection"]["selected_turn"]]
    members += [{"role": "steered", "status": entry["status"], "reward": float(entry["reward"]),
                 "valid": entry["status"] != "infrastructure_error" and not entry.get("judge_error"),
                 "tool_calls": entry["tool_calls"], "kinds": entry["turns"]} for entry in record["steered"]]
    credit = assign_credit([{"uid": record["uid"], "role": member["role"], "reward": member["reward"], "valid": member["valid"]}
                            for member in members])
    rows, turns = [], []
    for index, (member, (advantage, weight)) in enumerate(zip(members, credit)):
        rows.append({"member": index, "role": member["role"], "status": member["status"], "reward": member["reward"],
                     "advantage": advantage, "imitation": weight, "tool_calls": member["tool_calls"],
                     "turns": len(member["kinds"]), "source": index == record["source"]})
        path = ([("prefix", kind) for kind in prefix] + [("teacher", "teacher_" + point["teacher"])]
                if member["role"] == "steered" else []) + [("own", kind) for kind in member["kinds"]]
        turns += [{"member": index, "x": x + 1, "part": part, "kind": kind,
                   "selected": member["role"] == "on_policy" and index == record["source"] and x == record["selection"]["selected_turn"]}
                  for x, (part, kind) in enumerate(path)]
    out.table("rl_example_members", rows)
    out.table("rl_example_turns", turns)
    save_json(out.folder / "rl_example.json", {
        "rule": "median step among steps with a rescued group; its rescued group first in question order",
        "step": step, "uid": record["uid"], "question_id": record["question_id"], "source": record["source"],
        "selected_turn": record["selection"]["selected_turn"] + 1, "student_action": point["student"],
        "teacher_action": point["teacher"], "student_turn": record.get("student_turn"), "teacher_text": record["teacher"]["text"],
        "q": point["q"], "final_answers": [entry["final_answer"] for entry in record["on_policy"] + record["steered"]],
        "advantage_check": [round(advantage, 6) for advantage, _ in credit]})
    out.result["written"].append("rl_example.json")
    macros = {"rlStep": str(step), "rlQuestion": record["question_id"], "rlTurn": str(record["selection"]["selected_turn"] + 1),
              "rlStudent": describe_calls(text_calls(record.get("student_turn") or "")) or point["student"] or "",
              "rlTeacher": describe_calls(text_calls(record["teacher"]["text"])), "rlQ": f"{point['q']:.2f}"}
    out.file("rl_example.tex", "% Generated by alphasteer src/figures.py (#16).\n"
             + "".join(f"\\newcommand{{\\{name}}}{{{tex(value)}}}\n" for name, value in macros.items()))


# ---------------------------------------------------------------------------
# Evaluation: #3, #4, #7, #9, #14
# ---------------------------------------------------------------------------

def verdicts(table):
    """{question ID: [correct per draw]} of a finished run table."""
    return {question_id: [row["correct"] is True for row in rows] for question_id, _, rows in table}


def solved(draws, window):
    return any(draws[index] for index in window)


def churn(left, right, left_window, right_window):
    """Questions solved (≥ 1 correct draw) by `left` over its window vs. `right` over its window."""
    counts = Counter((solved(left[question], left_window), solved(right[question], right_window)) for question in left)
    return {"gained": counts[False, True], "lost": counts[True, False], "both": counts[True, True],
            "neither": counts[False, False], "questions": len(left)}


def eval_tables(evaluation, out):
    """{(row, set): run table} for every finished (row, set) evaluation run."""
    tables = {}
    for name in evaluation["sets"]:
        for row in evaluation["models"]:
            baseline, grades = run_paths(evaluation, row, name)
            if not (baseline / "run.json").is_file():
                continue
            try:
                table = run_table(baseline, grades)
            except (ValueError, OSError, KeyError) as error:
                out.skip(f"eval {row}/{name}", f"unreadable run: {error}")
                continue
            if any(attempt["correct"] is None for _, _, rows in table for attempt in rows):
                out.skip(f"eval {row}/{name}", "unfinished")
                continue
            tables[row, name] = table
    return tables


def coverage(tables, evaluation, stages, out):
    """#3a: pass@k for k = 1…draws (unbiased estimator) with question-bootstrap intervals.
    #3b: questions gained and lost per stage pair at k = 4 (all draws) and k = 2 (the parent's draws
    0–1 against the child's draws 2–3), beside each model's split-half churn (draws 0–1 against 2–3)."""
    bootstrap, rows = evaluation["bootstrap"], []
    for (row, name), table in tables.items():
        draws = verdicts(table)
        n = len(table[0][2])
        for k in range(1, n + 1):
            values = [pass_at(n, sum(correct), k) for correct in draws.values()]
            estimate = bootstrap_mean(values, bootstrap)
            rows.append({"set": name, "row": row, "k": k, "pass": estimate["value"], "lo": estimate["lo"],
                         "hi": estimate["hi"], "questions": len(values)})
    out.table("coverage_passk", rows)
    rows = []
    for name in evaluation["sets"]:
        for x, (parent, child) in enumerate(stages):
            if (parent, name) not in tables or (child, name) not in tables:
                continue
            left, right = verdicts(tables[parent, name]), verdicts(tables[child, name])
            if left.keys() != right.keys() or min(len(draws) for draws in (*left.values(), *right.values())) < 4:
                out.skip(f"#3b {parent}>{child}/{name}", "different questions or fewer than 4 draws")
                continue
            for kind, (a, b, a_window, b_window) in {"cross4": (left, right, range(4), range(4)),
                                                     "cross2": (left, right, (0, 1), (2, 3)),
                                                     "parent_split2": (left, left, (0, 1), (2, 3)),
                                                     "child_split2": (right, right, (0, 1), (2, 3))}.items():
                rows.append({"set": name, "x": x, "parent": parent, "child": child, "kind": kind,
                             **churn(a, b, a_window, b_window)})
    out.table("coverage_churn", rows)


def tool_use(tables, evaluation, stages, bin_edges, report, out):
    """#7: tool calls per attempt (a), accuracy by tool-call bin with Wilson intervals (b), the
    early-wrong rate and outcome statuses from eval-report (c), and per question the change in
    mean tool calls against the change in accuracy for each stage pair (the paired companion)."""
    hist, accuracy, paired = [], [], []
    labels = [f"{low}-{high - 1}" if high - 1 > low else str(low) for low, high in zip(bin_edges, bin_edges[1:])]
    labels.append(f"{bin_edges[-1]}+")
    for (row, name), table in tables.items():
        attempts = [attempt for _, _, rows in table for attempt in rows]
        counts = Counter(attempt["tool_calls"] for attempt in attempts if attempt.get("tool_calls") is not None)
        hist += [{"set": name, "row": row, "tool_calls": calls, "attempts": counts[calls], "share": counts[calls] / len(attempts)}
                 for calls in range(max(counts, default=0) + 1)]
        for x, label in enumerate(labels):
            low, high = bin_edges[x], bin_edges[x + 1] if x + 1 < len(bin_edges) else math.inf
            members = [attempt["correct"] is True for attempt in attempts if low <= (attempt.get("tool_calls") or 0) < high]
            accuracy.append({"set": name, "row": row, "x": x, "bin": label, "attempts": len(members),
                             "correct": sum(members), **wilson(sum(members), len(members))})
    for name in evaluation["sets"]:
        for x, (parent, child) in enumerate(stages):
            if (parent, name) in tables and (child, name) in tables:
                left = {q: rows for q, _, rows in tables[parent, name]}
                right = {q: rows for q, _, rows in tables[child, name]}
                for question in left.keys() & right.keys():
                    paired.append({"set": name, "x": x, "parent": parent, "child": child, "question_id": question,
                                   "delta_tool_calls": average([a.get("tool_calls") for a in right[question]])
                                   - average([a.get("tool_calls") for a in left[question]]),
                                   "delta_accuracy": average([a["correct"] is True for a in right[question]])
                                   - average([a["correct"] is True for a in left[question]])})
    out.table("tools_hist", hist)
    out.table("tools_accuracy", accuracy)
    out.table("tools_paired", paired)
    groups = {"answered": ("answered",), "cut_off": ("response_length_limit",),
              "budget": ("assistant_turn_budget_exhausted", "generated_token_budget_exhausted", "context_budget_exhausted",
                         "tool_call_after_budget")}
    outcomes = []
    for entry in (entry for entry in (report or {}).get("results", []) if entry.get("complete")):
        statuses = entry["behaviour"]["statuses"]
        total = sum(statuses.values())
        shares = {group: sum(statuses.get(status, 0) for status in members) / total for group, members in groups.items()}
        outcomes.append({"set": entry["set"], "row": entry["row"], "attempts": total,
                         "early_wrong": entry["behaviour"]["early_wrong"], **shares, "other": 1 - sum(shares.values())})
    out.table("tools_outcomes", outcomes)


def difficulty(tables, evaluation, stages, out):
    """#9: questions binned by the parent's draws 0–1 (0, 1 or 2 correct); both models' accuracy on
    draws 2–3 in each bin and the paired difference, with question-bootstrap intervals."""
    bootstrap, rows = evaluation["bootstrap"], []
    for name in evaluation["sets"]:
        for x, (parent, child) in enumerate(stages):
            if (parent, name) not in tables or (child, name) not in tables:
                continue
            left, right = verdicts(tables[parent, name]), verdicts(tables[child, name])
            if min(len(draws) for draws in (*left.values(), *right.values())) < 4:
                out.skip(f"#9 {parent}>{child}/{name}", "fewer than 4 draws")
                continue
            for level in range(3):
                questions = [q for q in left if q in right and left[q][0] + left[q][1] == level]
                values = {"parent_acc": [(left[q][2] + left[q][3]) / 2 for q in questions],
                          "child_acc": [(right[q][2] + right[q][3]) / 2 for q in questions]}
                values["delta"] = [c - p for p, c in zip(values["parent_acc"], values["child_acc"])]
                estimates = {key: bootstrap_mean(series, bootstrap) for key, series in values.items()}
                rows.append({"set": name, "x": x, "parent": parent, "child": child, "bin": level, "questions": len(questions),
                             **{f"{key}{suffix}": estimates[key][field] for key in estimates
                                for suffix, field in (("", "value"), ("_lo", "lo"), ("_hi", "hi"))}})
    out.table("difficulty", rows)


def report_figures(report, evaluation, out):
    """#4: paired Avg@k differences with intervals, one row per (set, row, versus) in the order of
    configs/eval.json's `versus` lists. #14: Avg@k per benchmark category."""
    cells = {(entry["row"], entry["set"]): entry for entry in report["results"]}
    comparisons = [(row, other) for row, model in evaluation["models"].items()
                   for other in ([model["versus"]] if isinstance(model.get("versus"), str) else model.get("versus", []))]
    forest, categories = [], []
    for name in evaluation["sets"]:
        for y, (row, other) in enumerate(comparisons):
            paired = cells.get((row, name), {}).get("paired", {}).get(other)
            forest.append({"set": name, "k": cells.get((row, name), {}).get("k"), "y": y, "row": row, "versus": other, "delta": paired and paired["delta"],
                           "lo": paired and paired["ci"][0], "hi": paired and paired["ci"][1]})
        for row in evaluation["models"]:
            entry = cells.get((row, name), {})
            for x, (group, values) in enumerate((entry.get("breakdown") or {}).items()):
                categories.append({"set": name, "k": entry["k"], "row": row, "x": x, "group": tex(group),
                                   "questions": values["questions"], "avg": values["avg"]})
    out.table("forest", forest)
    out.table("categories", categories)


def eval_figures(config, out, evaluation):
    tables = eval_tables(evaluation, out)
    report_path = resolve(evaluation["output"]) / "report.json"
    report = load_json(report_path) if report_path.is_file() else None
    stages = config["stages"]
    if tables:
        coverage(tables, evaluation, stages, out)
        tool_use(tables, evaluation, stages, config["tool_call_bins"], report, out)
        difficulty(tables, evaluation, stages, out)
    else:
        for figure in ("#3", "#7", "#9"):
            out.skip(figure, "no finished evaluation run")
    if report:
        report_figures(report, evaluation, out)
    else:
        out.skip("#4 and #14", f"no {report_path} (run eval-report)")
    return report


# ---------------------------------------------------------------------------
# #15: the ledger
# ---------------------------------------------------------------------------

def ledger(config, out, evaluation, report, rl):
    """#15: what each stage spent, long (stage, quantity, value) and per stage for the plot.

    Collection is the steering summary's usage (the baseline run, teacher scoring and turns, the
    continuations and the paired redraws); SFT adds the cost per exported question; RL sums the
    per-dispatch work records, including retries and tool traffic from all rollout roles; evaluation is mean usage × attempts of each finished cell.
    """
    rows, stages = [], []
    steering = resolve(config["steering"])
    if (steering / "summary.json").is_file():
        usage = load_json(steering / "summary.json")["usage"]
        rows += [{"stage": "collection", "quantity": key, "value": value} for key, value in sorted(usage.items())]
        stages.append({"stage": "baseline", "search_queries": usage.get("baseline_search_queries"),
                       "reader_chunks": usage.get("baseline_reader_chunks"),
                       "student_tokens": usage.get("baseline_generated_tokens"), "student_scoring_tokens": 0,
                       "teacher_prefill_tokens": 0, "teacher_generated_tokens": 0})
        stages.append({"stage": "steering",
                       **{key: sum(usage.get(f"{prefix}{key}", 0) for prefix in ("teacher_", "rollout_", "control_rollout_"))
                          for key in ("search_queries", "reader_chunks")},
                       "student_tokens": usage.get("student_rollout_tokens", 0) + usage.get("control_student_rollout_tokens", 0),
                       "student_scoring_tokens": usage.get("student_scoring_tokens", 0),
                       "teacher_prefill_tokens": usage.get("teacher_scoring_tokens", 0) + usage.get("teacher_prompt_tokens", 0),
                       "teacher_generated_tokens": usage.get("teacher_completion_tokens", 0)})
    sft = load_config(resolve(config["sft"]))
    for arm in sft["arms"]:
        manifest = resolve(sft["buffer"].format(arm=arm)) / "manifest.json"
        if manifest.is_file():
            manifest = load_json(manifest)
            rows += [{"stage": f"sft:{arm}", "quantity": f"per_exported_question:{key}", "value": value}
                     for key, value in sorted(manifest["usage_per_exported_question"].items())]
            rows += [{"stage": f"sft:{arm}", "quantity": key, "value": manifest[key]}
                     for key in ("records", "groups", "supervised_tokens", "exported_questions")]
    # Every completed dispatch has its own uid, including retries after a checkpoint.
    # Step scalars describe only the batches that made it as far as training.
    usage = Counter()
    for path in (resolve(config["rl"]["run"]) / "usage").glob("step-*/*.json"):
        dispatch = load_json(path)
        usage.update(dispatch["work"])
        usage[f"dispatch_{dispatch['status']}"] += 1
    if usage:
        totals = dict(usage, student_scoring_tokens=usage["student_scoring_prompt_tokens"],
                      teacher_prefill_tokens=usage["teacher_scoring_prompt_tokens"] + usage["teacher_generation_prompt_tokens"],
                      teacher_generated_tokens=usage["teacher_generation_completion_tokens"])
        rows += [{"stage": "rl", "quantity": key, "value": value} for key, value in sorted(totals.items())]
        stages.append({"stage": "rl", "search_queries": totals.get("search_queries"), "reader_chunks": totals.get("reader_chunks"),
                       "student_tokens": totals.get("student_tokens"), "student_scoring_tokens": totals.get("student_scoring_tokens"),
                       "teacher_prefill_tokens": totals.get("teacher_prefill_tokens"),
                       "teacher_generated_tokens": totals.get("teacher_generated_tokens")})
    for row in evaluation["models"]:
        cells = [entry for entry in (report or {}).get("results", []) if entry["row"] == row and entry.get("complete")]
        if cells:
            spent = {key: sum((entry["behaviour"].get(key) or 0) * entry["questions"] * entry["k"] for entry in cells)
                     for key in ("search_queries", "reader_chunks", "generated_tokens", "tool_calls")}
            rows += [{"stage": f"eval:{row}", "quantity": key, "value": value} for key, value in spent.items()]
            stages.append({"stage": f"eval:{row}", "search_queries": spent["search_queries"],
                           "reader_chunks": spent["reader_chunks"], "student_tokens": spent["generated_tokens"],
                           "student_scoring_tokens": 0, "teacher_prefill_tokens": 0, "teacher_generated_tokens": 0})
    if not rows:
        out.skip("#15", "no run to account for")
        return
    out.table("ledger", rows)
    out.table("ledger_stages", [{"x": x, **stage} for x, stage in enumerate(stages)])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def make_figures(config):
    """Write every figure table the existing runs allow; returns what was written and skipped."""
    out = Output(resolve(config["output"]))
    evaluation = load_config(resolve(config["eval"]))
    collection_figures(config, out)
    sft_figures(config, out)
    steering = resolve(config["steering"]) / "summary.json"
    summary = load_json(steering) if steering.is_file() else {}
    collection = wilson(summary.get("accepted", 0), summary.get("completed", 0))
    rl = rl_figures(config, out, evaluation["bootstrap"], collection)
    report = eval_figures(config, out, evaluation)
    ledger(config, out, evaluation, report, rl)
    save_json(out.folder / "manifest.json", {**out.result, "config": config, "generated_at_utc": utc_now()})
    return out.result
