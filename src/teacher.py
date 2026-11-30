"""The frozen teacher: serving, and scoring a student trajectory against it.

The teacher sees exactly what the student saw: the student's own system prompt and history. Its
turn is therefore written in the context the student is later trained on (SFT) and continued in
(steering, guided RL), with no teacher-only instructions.
"""

from agent import Endpoint, launch, model_api_key, validate_config, vllm_command
from selection import TOP_K, k1_scores, topk_score


def teacher_command(config):
    validate_config(config)
    teacher = config["teacher"]
    return vllm_command(teacher["model"], teacher["revision"], teacher)


def serve_teacher(config, dry_run=False):
    """One Qwen3-32B server (GPU 1) handles both teacher and judge requests."""
    launch(teacher_command(config), config["teacher"], model_api_key(config, "teacher"), dry_run)


class Teacher(Endpoint):
    def __init__(self, config, tokenizer):
        teacher = config["teacher"]
        super().__init__(teacher, teacher["model"], model_api_key(config, "teacher"), tokenizer)


def score_turns(episode, teacher, student, estimator, tables=False):
    """Per-token divergence of every turn of a saved episode, on exactly the student's context.

    Each turn is its saved prompt token IDs followed by the tokens the student generated, scored in
    one prefill request per model. k1 is always computed: it needs the student's saved log-probability
    of each generated token and the teacher's. "topk" also asks the student server for its own top-k
    at the same positions (re-scoring the saved tokens, so generation never stores top-k). `tables`
    keeps both models' top-k tables as [token, log-probability] pairs, for estimators computed offline
    (the rescue map's forward KL).
    """
    turns = []
    for turn in episode["turns"]:
        choice = turn["response"]["choices"][0]
        prompt, ids = turn["response"]["prompt_token_ids"], choice["token_ids"]
        student_logprobs = [entry["logprob"] for entry in choice["logprobs"]["content"]]
        k = TOP_K if estimator == "topk" else 1
        teacher_tables = teacher.prompt_logprobs(prompt, ids, k)
        teacher_logprobs = [table[token] for token, table in zip(ids, teacher_tables)]
        scored = {"teacher_logprobs": teacher_logprobs, "k1": k1_scores(student_logprobs, teacher_logprobs),
                  "prefill_tokens": len(prompt) + len(ids)}
        if estimator == "topk":
            student_tables = student.prompt_logprobs(prompt, ids, k)
            scored["topk"] = [topk_score(own, other) for own, other in zip(student_tables, teacher_tables)]
            # Same model, same context: the re-scored log-probability of the generated token should
            # equal the one saved at generation (a check on the alignment of the two requests).
            scored["rescore_gap"] = max(abs(table[token] - lp) for token, table, lp in zip(ids, student_tables, student_logprobs))
            if tables:
                pairs = lambda rows: [[[token, round(value, 6)] for token, value in row.items()] for row in rows]
                scored["tables"] = {"student": pairs(student_tables), "teacher": pairs(teacher_tables)}
        turns.append(scored)
    return turns
