"""Teacher-forced log-probs of agent responses through a vLLM OpenAI server (prompt_logprobs), used by ZO-PG and the
sigma / log-prob analyses. The prompt is the agent's exact messages; the response is appended as an assistant
message that the chat template continues (continue_final_message), so the log-prob covers exactly its tokens."""
from __future__ import annotations

import requests

from mwt.paths import SERVED_NAME


def _post(url, payload):
    r = requests.post(f"{url}/v1/chat/completions", json=payload, timeout=300)
    r.raise_for_status()
    return r.json()


def prompt_len(url, messages) -> int:
    """Number of prompt tokens before the response starts."""
    out = _post(url, {"model": SERVED_NAME, "messages": messages + [{"role": "assistant", "content": ""}],
                      "continue_final_message": True, "add_generation_prompt": False, "max_tokens": 1,
                      "prompt_logprobs": 0, "temperature": 0})
    return len(out["prompt_logprobs"])


def resp_logp(url, messages, resp, start) -> float:
    """log pi(resp | messages): the sum of the token log-probs from position ``start`` (= prompt_len) on."""
    out = _post(url, {"model": SERVED_NAME, "messages": messages + [{"role": "assistant", "content": resp}],
                      "continue_final_message": True, "add_generation_prompt": False, "max_tokens": 1,
                      "prompt_logprobs": 0, "temperature": 0, "return_token_ids": True})
    lps = out["prompt_logprobs"]
    ids = out.get("prompt_token_ids")
    tot = 0.0
    for t in range(start, len(lps)):
        d = lps[t]
        # prompt_logprobs=0 returns only the actual token's entry
        tot += d[str(ids[t])]["logprob"] if ids is not None and str(ids[t]) in d else next(iter(d.values()))["logprob"]
    return tot
