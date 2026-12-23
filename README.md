# FuRA-S MobileWorld

Standalone codebase for the **MobileWorld** experiments in the FuRA-S / Agentic-ES paper (MAI-UI-2B on live Android containers).

This repository packages **only** the paper's MobileWorld training, baseline, merge, and evaluation code (`FuRA-S ES`, `BP / GRPO`, `ZO-PG`, `GEPA`, and `Specialist Merging`), completely decoupled from any parent repository or machine-specific paths.

---

## Repository Layout

```text
fura-s-mobileworld/
├── config.env.example              # Copy to config.env and set local paths
├── mwt/                            # Shared library
│   ├── paths.py                    # Env-driven paths & container port helpers
│   ├── fura.py                     # FuRA-S block-SVD layout (516,096 params on MAI-UI-2B)
│   ├── es_client.py                # HTTP client for vLLM /collective_rpc ES ops
│   ├── episode.py                  # Single MobileWorld episode runner (history + screenshots)
│   ├── pool.py                     # Thread pool scheduling episodes across containers & servers
│   ├── rewards.py                  # Partial credit, dHash anchor groups, action buckets
│   ├── logprob.py                  # Teacher-forced log-prob helper (used by ZO-PG)
│   ├── merge.py                    # Task-vector merging algorithms (TA, TIES, ISO, seed-space)
│   └── merge_tensor.py             # Tensor-level FuRA-S merge ops
├── workers/                        # vLLM worker extensions (loaded via --worker-extension-cls)
│   ├── param_es_worker.py          # Antithetic perturbation & ES step worker base
│   ├── fura_worker.py              # FuRA-S block-SVD perturbation + BP /dev/shm weight reload
│   └── merge_worker.py             # Multi-specialist FuRA-S replay & in-place merge worker
├── methods/                        # Runnable experiment entry points
│   ├── es_step.py                  # Single-task FuRA-S ES (--fitness outcome | anchor | dense)
│   ├── es_family.py                # Multi-task / task-family FuRA-S ES
│   ├── bp.py                       # Backprop GRPO baseline (--param fura | full)
│   ├── rollout_batch.py            # MobileWorld rollout subprocess called by bp.py
│   ├── zopg.py                     # ZO-PG teacher-forced policy-gradient ES baseline
│   ├── gepa.py                     # GEPA prompt-evolution baseline
│   ├── merge.py                    # CLI for specialist merging (init / analyze / apply)
│   └── eval.py                     # Policy evaluation & ES history replay (--history / --ckpt)
├── launch/                         # Parameterized bash launchers
│   ├── lib.sh                      # Loads config.env; server & container helpers
│   ├── containers.sh               # Wrapper to start/check/list/remove MobileWorld containers
│   ├── start_es_server.sh          # Launch a vLLM ES / merge server on 127.0.0.1
│   ├── es_task.sh                  # Paper single-task FuRA-S ES (15 gens x 64 = 960 rollouts)
│   ├── bp_task.sh                  # Paper single-task BP FuRA-S (30 steps x 32 = 960 rollouts)
│   ├── bp_queue.sh                 # Multi-GPU queue runner for BP FuRA-S across many tasks
│   ├── merge_eval.sh               # Merge multiple specialists and run greedy evaluation
│   ├── gepa_tasks.sh               # GEPA baseline launcher (external / self / remote reflector)
│   └── serve_eval_model.sh         # Plain vLLM server for baseline model evaluation
├── patches/
│   └── mobileworld_aa2ea47.patch   # Required patch on Tongyi-MAI/MobileWorld@aa2ea47
├── env/
│   ├── requirements-mw.freeze.txt  # Exact package snapshot of the MobileWorld venv
│   └── requirements-vllm.freeze.txt# Exact package snapshot of the vLLM/FuRA venv
└── tests/                          # CPU unit tests (no GPU or Docker required)
```

---

## 1. Environment Setup

Two separate Python virtual environments are required because `mobile_world`'s dependencies conflict with `vllm==0.19.1` + `torch==2.10`:

1. **`mw` venv (`MW_PY`)**: runs MobileWorld episode drivers (`es_step.py`, `es_family.py`, `zopg.py`, `gepa.py`, `merge.py`, `eval.py`, `rollout_batch.py`).
2. **`fura` venv (`FURA_PY`, `VLLM_BIN`)**: runs the vLLM ES/merge servers (`workers/*.py`) and the PyTorch backprop trainer (`methods/bp.py`).

### Step 1.1 — Clone & Patch MobileWorld (`MW_PY`)

```bash
git clone https://github.com/Tongyi-MAI/MobileWorld.git
cd MobileWorld
git checkout aa2ea47052dd15729bfca1f27fa6aca4630607a9
git apply /path/to/fura-s-mobileworld/patches/mobileworld_aa2ea47.patch
```

What `patches/mobileworld_aa2ea47.patch` changes:
- `mai_ui_agent.py`: reads `MW_AGENT_TEMPERATURE` so greedy (`0.0`) and stochastic (`0.7`) rollouts work cleanly.
- `docker.py` & `env.py`: publishes only the backend port on `127.0.0.1:(16800 + i)` (controlled by `MW_BIND_HOST`) so unauthenticated Android containers are not exposed on public interfaces.
- `mastodon_reply.py` & `set_alarm.py`: records baseline state and adds partial-credit reward signals used by ES/BP.

Install MobileWorld into its own venv (Python 3.12 recommended; see `env/requirements-mw.freeze.txt` for exact pinned versions):

```bash
uv venv /path/to/envs/mobileworld --python 3.12
uv pip install --python /path/to/envs/mobileworld/bin/python -e /path/to/MobileWorld
# Also ensure Pillow, numpy, requests, openai are installed (included in mobile_world deps).
```

### Step 1.2 — Create the vLLM / FuRA-S venv (`FURA_PY`)

Create a separate Python 3.12 venv with `vllm==0.19.1`, PyTorch (CUDA 12.x), `transformers`, `safetensors`, `Pillow`, `numpy`, `requests` (see `env/requirements-vllm.freeze.txt` for the exact snapshot):

```bash
uv venv /path/to/envs/fura/venv --python 3.12
uv pip install --python /path/to/envs/fura/venv/bin/python \
  vllm==0.19.1 transformers safetensors pillow numpy requests
```

### Step 1.3 — Download the Model & Configure `config.env`

Download `Tongyi-MAI/MAI-UI-2B` (or let HuggingFace cache it automatically), then create `config.env`:

```bash
cp config.env.example config.env
```

Edit `config.env` with your local paths:

```bash
: "${MW_PY:=/path/to/envs/mobileworld/bin/python}"
: "${FURA_PY:=/path/to/envs/fura/venv/bin/python}"
: "${VLLM_BIN:=/path/to/envs/fura/venv/bin/vllm}"
: "${MODEL:=/path/to/models/MAI-UI-2B}"   # or Tongyi-MAI/MAI-UI-2B
: "${SERVED_NAME:=MAI-UI-2B}"
: "${REFLECT_MODEL:=Qwen/Qwen3.5-27B-GPTQ-Int4}"
: "${BACKEND_BASE:=16800}"
: "${MW_BIND_HOST:=127.0.0.1}"
```

All `launch/*.sh` scripts automatically source `config.env`, while still allowing per-command environment variable overrides (e.g., `FITNESS=anchor SEED=1 bash launch/es_task.sh ...`).

### Step 1.4 — Start MobileWorld Android Containers

Pull the MobileWorld Docker image per upstream instructions, then launch containers (e.g., 12 containers for a single ES/BP run, or 24–32 for parallel runs):

```bash
bash launch/containers.sh up 12 20
# Wait ~60–90s for Android emulators to boot, then verify:
bash launch/containers.sh check 0 12
```

Containers listen on `http://127.0.0.1:16800`, `16801`, ..., `16811`.

---

## 2. Verification Checklist

### Level 1 — CPU Unit Tests (No GPU / No Docker)

```bash
source config.env

# Core FuRA-S, merge, ES client, and rewards tests (fura venv)
"$FURA_PY" -m unittest discover -s tests -p "test_fura.py" -v
"$FURA_PY" -m unittest discover -s tests -p "test_merge.py" -v
"$FURA_PY" -m unittest discover -s tests -p "test_es_client.py" -v
"$FURA_PY" -m unittest discover -s tests -p "test_rewards.py" -v

# Episode pool and GEPA tests (MobileWorld venv)
"$MW_PY" -m unittest discover -s tests -p "test_pool.py" -v
"$MW_PY" -m unittest discover -s tests -p "test_gepa.py" -v
```

### Level 2 — 1-GPU + 1-Container Smoke Test

```bash
# 1. Start one ES vLLM server on GPU 0, port 8370
bash launch/start_es_server.sh 0 8370 /tmp/smoke_server.log 0.3
# Wait until healthy:
curl -s http://127.0.0.1:8370/health

# 2. Run 2 base greedy episodes on MastodonReplyTask (container 0 = port 16800)
source config.env
"$MW_PY" -u methods/eval.py \
  --servers http://127.0.0.1:8370 \
  --envs http://localhost:16800 \
  --temperature 0 --max-step 30 \
  --job "reply=MastodonReplyTask:-:2" \
  --out runs/smoke_eval

# 3. Stop the test server
source launch/lib.sh && stop_port 8370
```

---

## 3. Paper Experiments (5 MobileWorld Tasks)

The paper evaluates MAI-UI-2B with **FuRA-S** (`scope=fura_s_paper`, **516,096** block singular values across `q/k/v/o/gate/up/down_proj`) on 5 MobileWorld tasks:
- `MastodonReplyTask`
- `CheckEventTimeTask`
- `RequestCarpoolingTask`
- `MastodonFollowTask`
- `MastodonPostPollTask`

Default budget per single-task run: **960 rollouts** (`15 generations × 8 antithetic pairs × 2 × 4 episodes` for ES; `30 steps × 32 rollouts` for BP/GRPO).

### 3.1 Single-Task FuRA-S ES (`outcome` vs `anchor` / `dense`)

```bash
# Episode-outcome fitness (sigma=0.03, kappa=1.0, greedy members, 15 gens, 960 rollouts)
# Arguments: <out_dir> <task> <gpu> <first_container> <server_port>...
FITNESS=outcome SEED=0 bash launch/es_task.sh \
  runs/es_outcome/MastodonReplyTask MastodonReplyTask 0 0 8370 8371

# Step-wise anchor-advantage fitness (population-pooled dHash anchors)
FITNESS=anchor SEED=0 bash launch/es_task.sh \
  runs/es_anchor/MastodonReplyTask MastodonReplyTask 0 0 8370 8371

# Step-wise dense-progress fitness
FITNESS=dense SEED=0 bash launch/es_task.sh \
  runs/es_dense/MastodonReplyTask MastodonReplyTask 0 0 8370 8371
```

> **Note:** Two vLLM server processes (`8370 8371`) with `MEM=0.3` each comfortably share one 80 GB GPU and split the 12 containers (`0..11`). On smaller GPUs (e.g., 24–40 GB), pass a single port (`8370`) with `MEM=0.5`.

### 3.2 Replaying & Evaluating an ES Run (64 Greedy Episodes)

ES runs store exact seeds and step weights in `<out>/history.jsonl` (zero checkpoint storage overhead). Replay any generation onto a fresh server and evaluate:

```bash
source launch/lib.sh
start_server 0 8370 runs/eval_reply_server.log 0.35
evaluate http://127.0.0.1:8370 "$(envs_from 0 12)" runs/eval_reply 0 \
  "reply=MastodonReplyTask:-:64" -- \
  --history runs/es_outcome/MastodonReplyTask/history.jsonl
stop_port 8370
```

### 3.3 Backprop GRPO Baseline (`BP-FuRA-S`)

```bash
# Arguments: <out_dir> <task> <gpu> <port> <first_container> [n_containers=12]
LR=2e-3 STEPS=30 bash launch/bp_task.sh \
  runs/bp_fura/MastodonReplyTask MastodonReplyTask 0 8370 0 12
```

For multi-task queues across multiple GPUs, put one task name per line in `tasks.txt` and run one `launch/bp_queue.sh` worker per GPU with disjoint ports and container ranges.

### 3.4 ZO-PG Baseline

```bash
source launch/lib.sh
start_server 0 8370 runs/zopg_server.log 0.35
"$MW_PY" -u methods/zopg.py \
  --task MastodonReplyTask --scope fura_s_paper \
  --sigma 0.03 --kappa 1.0 --pairs 8 --episodes 16 --generations 15 \
  --servers http://127.0.0.1:8370 --envs "$(envs_from 0 12)" \
  --seed 0 --out runs/zopg/MastodonReplyTask
stop_port 8370
```

### 3.5 GEPA Prompt-Evolution Baseline

```bash
# Uses GPU 0 for policy (MAI-UI-2B) and GPU 1 for reflection LM (REFLECT_MODEL)
# Pass `self` instead of `1` for self-reflection on a single GPU.
BUDGET=480 SEED=0 bash launch/gepa_tasks.sh \
  runs/gepa 0 1 MastodonReplyTask:0:12
```

### 3.6 Multi-Specialist FuRA-S Merging (`ta` / `ties` / `iso_dense` / `iso_c` / `seed_ties`)

Merge several single-task ES (`history.jsonl`) or BP (`c_s<step>.pt`) specialists in singular-value space and evaluate the single merged model on all tasks:

```bash
# Arguments: <out_dir> <gpu> <port> <first_container> <n_containers> <method> '<opts_json>' <name>=<task>=<path>...
REPS=64 bash launch/merge_eval.sh \
  runs/merge/ties20 0 8370 0 12 ties '{"density":0.2}' \
  reply=MastodonReplyTask=runs/es_outcome/MastodonReplyTask/history.jsonl \
  event=CheckEventTimeTask=runs/es_outcome/CheckEventTimeTask/history.jsonl \
  carpool=RequestCarpoolingTask=runs/es_outcome/RequestCarpoolingTask/history.jsonl \
  follow=MastodonFollowTask=runs/es_outcome/MastodonFollowTask/history.jsonl \
  poll=MastodonPostPollTask=runs/es_outcome/MastodonPostPollTask/history.jsonl
```

---

## Notes

- **Prefix caching must remain disabled** (`--no-enable-prefix-caching` in `start_es_server.sh`): KV cache entries are keyed only by token IDs and would become stale across weight perturbations.
- **No parent repo dependencies**: `closest_factor_pair` and `param_es_worker.py` are bundled directly inside `mwt/fura.py` and `workers/param_es_worker.py`.
