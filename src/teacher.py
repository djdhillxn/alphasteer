"""The frozen teacher: serving, and scoring a student trajectory against it.

The teacher sees exactly what the student saw: the student's own system prompt and history. Its
turn is therefore written in the context the student is later trained on (SFT) and continued in
(steering, mixed-policy RLOO), with no teacher-only instructions.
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


def score_turns(episode, teacher, student):
    """Per-token divergence of every turn of a saved episode, on exactly the student's context.

    Each turn is its saved prompt token IDs followed by the tokens the student generated, scored in
    one prefill request per model for its top-20 log-probabilities at every generated position
    (re-scoring the saved tokens, so generation never stores top-k). The top-k reverse KL selects
    the turn. k1, from the student's saved log-probability of each generated token and the
    teacher's, is kept beside it.
    """
    turns = []
    for turn in episode["turns"]:
        choice = turn["response"]["choices"][0]
        prompt, ids = turn["response"]["prompt_token_ids"], choice["token_ids"]
        student_logprobs = [entry["logprob"] for entry in choice["logprobs"]["content"]]
        teacher_tables = teacher.prompt_logprobs(prompt, ids, TOP_K)
        student_tables = student.prompt_logprobs(prompt, ids, TOP_K)
        teacher_logprobs = [table[token] for token, table in zip(ids, teacher_tables)]
        turns.append({"teacher_logprobs": teacher_logprobs, "k1": k1_scores(student_logprobs, teacher_logprobs),
                      "topk": [topk_score(own, other) for own, other in zip(student_tables, teacher_tables)],
                      "prefill_tokens": len(prompt) + len(ids),
                      # Same model, same context: the re-scored log-probability of the generated token
                      # should equal the one saved at generation (a check on the alignment of the requests).
                      "rescore_gap": max(abs(table[token] - lp) for token, table, lp in zip(ids, student_tables, student_logprobs))})
    return turns
