"""The frozen teacher: serving, scoring a student trajectory, and writing one replacement turn."""

from agent import Endpoint, launch, model_api_key, validate_config, vllm_command
from selection import sampled_scores, topk_score
from tools import InfrastructureError, request_with_retries


def teacher_command(config):
    validate_config(config)
    teacher = config["teacher"]
    return vllm_command(teacher["model"], teacher["revision"], teacher)


def logprob_tables(entries):
    """vLLM `prompt_logprobs` entries -> one {token id: log-probability} table per position."""
    return [{int(token): value["logprob"] if isinstance(value, dict) else value for token, value in (entry or {}).items()}
            for entry in entries]


def serve_teacher(config, dry_run=False):
    """One Qwen3-32B server handles both teacher and judge requests (their configs must match)."""
    launch(teacher_command(config), config["teacher"], model_api_key(config, "teacher"), dry_run)


class Teacher(Endpoint):
    def __init__(self, config, tokenizer):
        teacher = config["teacher"]
        super().__init__(teacher, teacher["model"], model_api_key(config, "teacher"), tokenizer)

    def score(self, episode, estimator):
        """Per-token divergence between student and teacher for every turn of a saved episode.

        Each turn is scored on exactly the context the student saw: its saved prompt token IDs
        followed by the tokens it generated. vLLM returns the teacher's log-probabilities for every
        prompt position (`prompt_logprobs`); we keep only the generated span, so the question and
        tool observations are context, never scored. With "topk" the request asks for the
        teacher's top-k at each position, where k matches the student's saved top-k.
        """
        token_scores, teacher_logprobs, prompt_tokens = [], [], 0
        for index, turn in enumerate(episode["turns"]):
            choice = turn["response"]["choices"][0]
            prompt, ids = turn["response"]["prompt_token_ids"], choice["token_ids"]
            student = [entry["logprob"] for entry in choice["logprobs"]["content"]]
            top = turn.get("top_logprobs")
            if estimator == "topk" and not top:
                raise ValueError("The topk estimator needs baselines collected with inference.top_logprobs > 0")
            k = len(top["ids"][0]) if estimator == "topk" else 1
            body = {"model": self.settings["served_model"], "prompt": prompt + ids, "max_tokens": 1,
                    "temperature": 0.0, "prompt_logprobs": k}
            response, _ = request_with_retries("teacher_score", lambda: self.http.post(
                self.settings["base_url"].rstrip("/") + "/completions", json=body), self.retries)
            payload = response.json()
            tables = logprob_tables(payload["choices"][0]["prompt_logprobs"][len(prompt):len(prompt) + len(ids)])
            if len(tables) != len(ids) or any(token not in table for token, table in zip(ids, tables)):
                raise InfrastructureError("teacher_score", f"Teacher log-probabilities are missing for turn {index}")
            teacher_logprobs.append([table[token] for token, table in zip(ids, tables)])
            if estimator == "topk":
                token_scores.append([topk_score(student_ids, student_lps, table, k) for student_ids, student_lps, table
                                     in zip(top["ids"], top["logprobs"], tables)])
            else:
                token_scores.append(sampled_scores(student, teacher_logprobs[-1]))
            prompt_tokens += (payload.get("usage") or {}).get("prompt_tokens", 0)
        return {"token_scores": token_scores, "teacher_logprobs": teacher_logprobs, "prompt_tokens": prompt_tokens}
