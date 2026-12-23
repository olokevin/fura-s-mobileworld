"""Shared code of the MobileWorld GUI-agent experiments (MAI-UI-2B on MobileWorld containers).

  episode    one MobileWorld episode against a container and an OpenAI-compatible model server (MobileWorld venv)
  pool       a pool of containers that runs batches of episodes, with rollout accounting (MobileWorld venv)
  rewards    checker partial credit, malformed-response test, screenshot dHash anchors, step advantages
  es_client  HTTP client of the ES vLLM worker extension (/collective_rpc), history replay
  logprob    teacher-forced log-probs through the vLLM server (prompt_logprobs)
  fura       FuRA-S block layout shared by the vLLM worker, the BP trainer and the merges (torch)
  merge_tensor  data-free merges of FuRA-S task vectors (torch, in the merge worker)
  merge      torch-free merges: unit-retention coefficients, shared-seed ES coefficient vectors

Scripts reach this package by putting the repository root on ``sys.path`` (see ``mwt.paths``).
"""
