# FuRA-S MobileWorld

Standalone codebase for the **MobileWorld** GUI-agent experiments in the FuRA-S papers (MAI-UI-2B on live Android Docker containers).

It covers:
1. **Single-task ES & Spectral Inheritance** (Table 3, Sec. 3.4, Table A2): FuRA-S (`fura_s_paper`, 516,096 params, 2.0 MB), rank-4 LoRA-ES (`lora`), Full ES (`full`), step-wise fitness (`outcome` / `anchor` / `dense`), and per-projection SVD spectral inheritance (`full` / `frames_only` / `spectrum_only`).
2. **Multi-task Specialists vs. Merging & GRPO** (Table 4 & Fig. 3): 4-task joint FuRA-S / LoRA-ES (`mean` vs. `ztask_min`), specialist merging (`ta`, `ties`, `iso_dense`, `iso_c`), unregularized GRPO, and KL-regularized GRPO ($\beta=0.04$).
3. **Rollout-Efficient Likelihood Screening** (App. D.2 & Table A5): plain ES → Entropic Tilt → Success-Trajectory Likelihood (`discovery_es.py`) → Shortest-Path Elite Pre-Screening (`d6.py`).
4. **Weight Specialists vs. Prompt / Memory / Skill Harnesses, Perturbations & Generalization** (Table 5, Table A6, App. D.3): In-context demo (`P1b`), rule-distilled element-anchored skill (`SK`, hybrid & replay), self-generated consistency guidelines, external-LLM `GEPA`, `AWM`, and `Training-Free GRPO`, evaluated under clean execution, runtime perturbations ($p=0.15$: `popup`/`shade`/`drop`/`delay`), Android UI shifts (`font`/`density`/`dark`), compound deployment shifts, and unseen instances (`F01`–`F16`).

---

## 1. Environment Setup

Two separate Python virtual environments are required because `mobile_world`'s dependencies conflict with `vllm==0.19.1` + `torch==2.10`:

1. **`mw` venv (`MW_PY`)**: runs MobileWorld episode drivers (`es_step.py`, `es_multitask.py`, `discovery_es.py`, `d6.py`, `d6_deploy.py`, `d6_multi_instance.py`, `eval_artifact.py`, `zopg.py`, `gepa.py`, `merge.py`, `eval.py`, `rollout_batch.py`, `traj_demo.py`, `skill_method.py`, `memory_methods.py`, `consistency.py`, `spectral_inheritance.py`).
2. **`fura` venv (`FURA_PY`, `VLLM_BIN`)**: runs vLLM ES/merge/spectral servers (`workers/*.py`) and PyTorch trainers (`methods/bp.py`, `methods/grpo/grpo.py`, `methods/grpo/eval_grpo_ckpt.py`).

### Step 1.1 — Clone & Patch MobileWorld (`MW_PY`)

```bash
git clone https://github.com/Tongyi-MAI/MobileWorld.git
cd MobileWorld
git checkout aa2ea47052dd15729bfca1f27fa6aca4630607a9
git apply /path/to/fura-s-mobileworld/patches/mobileworld_aa2ea47.patch

# Install extra MastodonReply task families (required for Table A6 F01..F16 & multi-instance D6):
cp /path/to/fura-s-mobileworld/patches/mobileworld_extra_tasks/*.py \
  src/mobile_world/tasks/definitions/mastodon/
```

What `patches/mobileworld_aa2ea47.patch` changes:
- `mai_ui_agent.py`: reads `MW_AGENT_TEMPERATURE` so greedy (`0.0`) and stochastic (`0.7`) rollouts work cleanly.
- `docker.py` & `env.py`: publishes only the backend port on `127.0.0.1:(16800 + i)` (controlled by `MW_BIND_HOST`) so unauthenticated Android containers are not exposed on public interfaces.
- `mastodon_reply.py` & `set_alarm.py`: records baseline state and adds partial-credit reward signals used by ES/BP.

Install MobileWorld into its own venv (Python 3.12 recommended; exact package snapshot in `env/requirements-mw.freeze.txt`):

```bash
uv venv /path/to/envs/mobileworld --python 3.12
uv pip install --python /path/to/envs/mobileworld/bin/python -e /path/to/MobileWorld
```

### Step 1.2 — Create the vLLM / FuRA-S venv (`FURA_PY`)

Create a separate Python 3.12 venv (exact package snapshot in `env/requirements-vllm.freeze.txt`):

```bash
uv venv /path/to/envs/fura/venv --python 3.12
uv pip install --python /path/to/envs/fura/venv/bin/python \
  vllm==0.19.1 transformers safetensors pillow numpy requests
```

### Step 1.3 — Configure `config.env`

```bash
cp config.env.example config.env
```

Edit `config.env` with your local paths:

```bash
: "${MW_PY:=/path/to/envs/mobileworld/bin/python}"
: "${FURA_PY:=/path/to/envs/fura/venv/bin/python}"
: "${VLLM_BIN:=/path/to/envs/fura/venv/bin/vllm}"
: "${MODEL:=/path/to/models/MAI-UI-2B}"         # or Tongyi-MAI/MAI-UI-2B
: "${SERVED_NAME:=MAI-UI-2B}"
: "${REFLECT_MODEL:=Qwen/Qwen3.5-27B-GPTQ-Int4}"
: "${BACKEND_BASE:=16800}"
: "${MW_BIND_HOST:=127.0.0.1}"
: "${MW_CONTAINER_PREFIX:=mobile_world_env}"    # must match Docker container name prefix for adb/UI shifts
```

All `launch/*.sh` scripts automatically load `config.env` while preserving command-line environment overrides (e.g., `SCOPE=lora SIGMA=0.018 bash launch/es_task.sh ...`).

### Step 1.4 — Start MobileWorld Android Containers

```bash
bash launch/containers.sh up 12 20
# Wait ~60–90s for Android emulators to boot, then verify:
bash launch/containers.sh check 0 12
```

Containers listen on `http://127.0.0.1:16800`..`16811` and are named `${MW_CONTAINER_PREFIX}_0`..`${MW_CONTAINER_PREFIX}_11`.

### Step 1.5 — Verify Installation

```bash
# Level 1: CPU unit tests (no GPU / no Docker required)
source config.env
for t in test_fura.py test_merge.py test_es_client.py test_rewards.py test_fitness.py; do
  "$FURA_PY" -m unittest discover -s tests -p "$t" -v
done
for t in test_pool.py test_gepa.py test_discovery.py; do
  "$MW_PY" -m unittest discover -s tests -p "$t" -v
done

# Level 2: 1-GPU + 1-container smoke test
source launch/lib.sh
start_server 0 8370 /tmp/smoke_server.log 0.3
"$MW_PY" -u methods/eval.py \
  --servers http://127.0.0.1:8370 --envs http://localhost:16800 \
  --temperature 0 --max-step 30 --job "reply=MastodonReplyTask:-:2" \
  --out runs/smoke_eval
stop_port 8370
```

---

## 2. Active Research Directions (Collaborator Guide)

Below are the **6 main experiment tracks** covered by the paper and ready to extend. Every command uses the aligned settings (`MAI-UI-2B`, 30-step cap, greedy $T=0$ 64-episode final evaluation, KL-matched perturbation scales).

| Direction | Paper Reference | Main Entry Points | Current Status / Next Experiments |
| :--- | :--- | :--- | :--- |
| **D1. Single-Task ES Comparisons** | Table 3 | `launch/es_task.sh`, `methods/eval.py` | FuRA-S done on 5 tasks (`100/100/96.9/100/64.1`); **pending**: aligned greedy `LoRA-ES` & greedy `Full ES` on all 5 tasks + multi-seed (`SEED=0,1,2`). |
| **D2. Multi-Task ES vs. GRPO & Merging** | Table 4, Fig. 3 | `launch/multitask_es.sh`, `launch/grpo_multitask.sh`, `launch/merge_eval.sh` | 4-task FuRA-S (`95.3%`) & KL-GRPO (`47.7%`) done; **pending**: finish 4-task `LoRA-ES`, optional KL-GRPO LR bracket (`LR=1e-3`), and scaling to 8–12 tasks. |
| **D3. Rollout-Efficient Screening (`D6`)** | Table A5, Sec. 5.2 | `launch/discovery_es.sh`, `launch/e3_train.sh` (`d6`) | `D6` Reply reaches 16/16 in 60 rollouts (64/64 eval); **pending**: `D6` clean on `RequestCarpoolingTask` & `MastodonFollowTask` + 3-seed replications. |
| **D4. Perturbation & Compound Deployment Shift** | Table 5, App. D.3 | `launch/e3_train.sh` (`d6`, `d6_deploy`, `p1b`, `skill`), `launch/e3_eval.sh` | Reply $p=0.15$ done (FuRA-S `92.2%` vs. Demo `82.8%`, Skill `64.1%`); **pending**: 2nd perturbed task (`RequestCarpoolingTask`) + compound UI+perturb shift (`font+density+dark` + $p=0.15$) offline transfer vs. online `d6_deploy` (from base & warm-start). |
| **D5. Multi-Instance Generalization (`F01–F16`)** | Table A6, Sec. 5.2 | `launch/e3_train.sh` (`d6_multi`), `launch/e3_eval.sh` | Single-instance artifacts tested on `F01–F16` & UI shifts; **pending**: multi-instance `d6_multi` trained on `F01–F08` and evaluated on held-out `F09–F16` + UI shifts + $p=0.15$. |
| **D6. Spectral Inheritance & Harness Baselines** | Sec. 3.4, Table A2, App. D.3 | `launch/spectral_inheritance.sh`, `launch/gepa_tasks.sh`, `launch/memory_baselines.sh` | Reply / Carpool / 4-task spectral inheritance done; extend to new specialists / `LoRA-ES` or additional prompt/memory baselines (`GEPA`, `AWM`, `TF-GRPO`, `Consistency`). |

---

### Direction 1 — Aligned Single-Task ES (Table 3: 5 MobileWorld Tasks)

**Tasks (5):** `MastodonReplyTask`, `CheckEventTimeTask`, `RequestCarpoolingTask`, `MastodonFollowTask`, `MastodonPostPollTask`.  
**Aligned protocol:** 15 gens × 8 antithetic pairs × 4 greedy episodes = **960 rollouts** (`FITNESS=outcome`, `MEMT=0`, `KAPPA=1`), evaluated on **64 greedy episodes**.

**KL-matched perturbation scales (`SIGMA`) on MAI-UI-2B:**
- `SCOPE=fura_s_paper`: `SIGMA=0.03` (516,096 params, 2.0 MB)
- `SCOPE=lora` (rank 4): `SIGMA=0.018`
- `SCOPE=full`: `SIGMA=7e-4`

```bash
# 1) FuRA-S (default)
SCOPE=fura_s_paper SIGMA=0.03 FITNESS=outcome SEED=0 bash launch/es_task.sh \
  runs/d1_single/furas_MastodonReply MastodonReplyTask 0 0 8370 8371

# 2) Aligned LoRA-ES (rank-4, KL-matched sigma=0.018)
SCOPE=lora SIGMA=0.018 FITNESS=outcome SEED=0 bash launch/es_task.sh \
  runs/d1_single/lora_MastodonReply MastodonReplyTask 0 0 8370 8371

# 3) Aligned Greedy Full ES (sigma=7e-4)
SCOPE=full SIGMA=7e-4 FITNESS=outcome SEED=0 bash launch/es_task.sh \
  runs/d1_single/full_MastodonReply MastodonReplyTask 0 0 8370 8371

# 4) Step-wise fitness ablations (anchor / dense)
FITNESS=anchor SEED=0 bash launch/es_task.sh \
  runs/d1_single/anchor_MastodonReply MastodonReplyTask 0 0 8370 8371
```

**64-episode greedy final evaluation (replays `history.jsonl` onto a fresh server):**

```bash
source launch/lib.sh
start_server 0 8370 runs/d1_single/eval_s0.log 0.35
start_server 0 8371 runs/d1_single/eval_s1.log 0.35
evaluate "$(servers_of 8370 8371)" "$(envs_from 0 12)" runs/d1_single/eval64_lora_reply 0 \
  "reply=MastodonReplyTask:-:64" -- \
  --history runs/d1_single/lora_MastodonReply/history.jsonl --scope lora
stop_port 8370 8371
```

> **Tip:** To run all 5 tasks sequentially in a loop, iterate `for task in MastodonReplyTask CheckEventTimeTask RequestCarpoolingTask MastodonFollowTask MastodonPostPollTask; do ...; done`. On 80 GB GPUs, 2 servers (`8370 8371`, `MEM=0.3`) share 1 GPU and split 12 containers; on 24–40 GB GPUs, pass 1 port (`8370`) with `MEM=0.5`.

---

### Direction 2 — Multi-Task Specialists vs. LoRA-ES, GRPO & Merging (Table 4 & Fig. 3)

**4-task suite (`tasks/tasks_e1.txt`):** `MastodonReplyTask,CheckEventTimeTask,RequestCarpoolingTask,MastodonFollowTask`.  
**Aligned budget:** 30 gens/steps × 64 rollouts = **1,920 rollouts**; 16 greedy ep/task every 5 steps; **64 greedy ep/task** final evaluation.

```bash
# 1) Multi-task FuRA-S (1 x 2 MB specialist, mean reward -> 95.3% mean / 81.2% min)
SCOPE=fura_s_paper SIGMA=0.03 GENS=30 SEED=0 bash launch/multitask_es.sh \
  runs/d2_multitask/furas_mean mean 0 0 8370 8371

# 2) Multi-task LoRA-ES (rank-4, KL-matched sigma=0.018)
SCOPE=lora SIGMA=0.018 GENS=30 SEED=0 bash launch/multitask_es.sh \
  runs/d2_multitask/lora_mean mean 0 0 8370 8371

# 3) Worst-task z-scored aggregator ablation (ztask_min)
SCOPE=fura_s_paper SIGMA=0.03 GENS=30 SEED=0 bash launch/multitask_es.sh \
  runs/d2_multitask/furas_zmin ztask_min 0 0 8370 8371

# 4) Multi-task KL-GRPO over the exact same 516k FuRA-S coordinates
BETA=0.04 LR=5e-4 STEPS=30 bash launch/grpo_multitask.sh runs/d2_multitask/kl_grpo_lr5e4 0 8370 0 12
# Optional LR bracket (check if higher LR improves or collapses):
BETA=0.04 LR=1e-3 STEPS=30 bash launch/grpo_multitask.sh runs/d2_multitask/kl_grpo_lr1e3 0 8370 0 12
# Unregularized GRPO (no KL):
BETA=0    LR=2e-3 STEPS=30 bash launch/grpo_multitask.sh runs/d2_multitask/grpo_nokl     0 8370 0 12
```

**64-episode greedy evaluation of a multi-task ES run or GRPO checkpoint (`c_s30.pt`):**

```bash
source launch/lib.sh
# Evaluate multi-task ES history.jsonl:
start_server 0 8370 runs/d2_multitask/ev_s0.log 0.35
start_server 0 8371 runs/d2_multitask/ev_s1.log 0.35
evaluate "$(servers_of 8370 8371)" "$(envs_from 0 12)" runs/d2_multitask/eval64_lora 0 \
  "reply=MastodonReplyTask:-:64" "event=CheckEventTimeTask:-:64" \
  "carpool=RequestCarpoolingTask:-:64" "follow=MastodonFollowTask:-:64" -- \
  --history runs/d2_multitask/lora_mean/history.jsonl --scope lora
stop_port 8370 8371

# Evaluate saved GRPO checkpoint c_s30.pt:
start_server 0 8370 runs/d2_multitask/kl_grpo_lr5e4/eval64_s0.log 0.35
CUDA_VISIBLE_DEVICES=0 "$FPY" -u methods/grpo/eval_grpo_ckpt.py \
  --model "$MODEL" --ckpt runs/d2_multitask/kl_grpo_lr5e4/c_s30.pt \
  --tasks "$TASKS_E1" --reps 64 --servers http://127.0.0.1:8370 \
  --envs "$(envs_from 0 12)" --out runs/d2_multitask/kl_grpo_lr5e4/eval64
stop_port 8370
```

**Specialist Merging baselines (Task Arithmetic / TIES / ISO-Merger):**

```bash
# method: ta | ties | iso_dense | iso_c | seed_ties | seed_drop
REPS=64 bash launch/merge_eval.sh runs/d2_merge/iso_dense 0 8370 0 12 iso_dense '{}' \
  reply=MastodonReplyTask=runs/d1_single/furas_MastodonReply/history.jsonl \
  event=CheckEventTimeTask=runs/d1_single/furas_CheckEventTime/history.jsonl \
  carpool=RequestCarpoolingTask=runs/d1_single/furas_RequestCarpooling/history.jsonl \
  follow=MastodonFollowTask=runs/d1_single/furas_MastodonFollow/history.jsonl
```

> **Scaling beyond 4 tasks:** Pass `TASKS="Task1,Task2,...,Task8"` to `launch/multitask_es.sh` (adjust `GENS` or `PAIRS` as desired).

---

### Direction 3 — Rollout-Efficient Screening (`D6`) & Multi-Seed Rigor (Table A5 & Sec. 5.2)

Progression of rollout-efficiency ablations (all FuRA-S, zero external LLM):

```bash
# Stage 1: + Entropic tilt (KL = ln 2)
FITNESS=outcome SELECT=chain BUDGET=960 SEED=0 bash launch/discovery_es.sh \
  runs/d3_eff/d1_carpool RequestCarpoolingTask 0 0 8370 8371

# Stage 2: + Success-trajectory likelihood
FITNESS=succlik SELECT=chain BUDGET=480 SEED=0 bash launch/discovery_es.sh \
  runs/d3_eff/d4_carpool RequestCarpoolingTask 0 0 8370 8371

# Stage 3: + Shortest-path elite pre-screening (D6, 240 rollouts; run on Carpool & Follow, or SEED=0,1,2)
PERTURB=0.0 BUDGET=240 CONC=2 MEM=0.55 SEED=0 bash launch/e3_train.sh \
  d6 runs/d3_eff/d6_carpool_s0 RequestCarpoolingTask 0 0 8370
```

**Select best `D6` iteration and run 64-ep greedy final check:**

```bash
BEST_GEN=$(python3 -c '
import json, sys
bg, bs = 0, -1.0
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") == "eval":
        s = r.get("summary", {}).get("success", 0.0)
        if s >= bs: bs, bg = s, r["gen"]
print(bg)
' runs/d3_eff/d6_carpool_s0/history.jsonl)

ART="--weights runs/d3_eff/d6_carpool_s0/history.jsonl:${BEST_GEN}" PERTURB=0.0 REPS=64 \
  bash launch/e3_eval.sh runs/d3_eff/d6_carpool_s0/eval64 RequestCarpoolingTask 0 0 8370 8371
```

---

### Direction 4 — Perturbation Robustness ($p=0.15$) & Compound Deployment Shift (Table 5 & `EXP-TD`)

**A. Second perturbed task ($p=0.15$: `popup` / `shade` / `drop` / `delay`, 240 rollouts, 64-ep eval):**

```bash
TASK=RequestCarpoolingTask   # or MastodonReplyTask

# Train all three no-external-LLM arms under p=0.15:
PERTURB=0.15 BUDGET=240 CONC=2 MEM=0.55 bash launch/e3_train.sh d6    runs/d4_s3/${TASK}_d6    "$TASK" 0 0 8370
PERTURB=0.15 BUDGET=240                 bash launch/e3_train.sh p1b   runs/d4_s3/${TASK}_p1b   "$TASK" 0 0 8370 8371
PERTURB=0.15 BUDGET=240                 bash launch/e3_train.sh skill runs/d4_s3/${TASK}_skill "$TASK" 0 0 8370 8371

# 64-ep greedy evaluation under identical perturbation seeds (10000..10063):
ART="--base" PERTURB=0.15 REPS=64 \
  bash launch/e3_eval.sh runs/d4_s3/${TASK}_base_eval64 "$TASK" 0 0 8370 8371
ART="--weights runs/d4_s3/${TASK}_d6/history.jsonl:<BEST_GEN>" PERTURB=0.15 REPS=64 \
  bash launch/e3_eval.sh runs/d4_s3/${TASK}_d6_eval64 "$TASK" 0 0 8370 8371
ART="--demo runs/d4_s3/${TASK}_p1b/demos/demo1_${TASK}.txt" PERTURB=0.15 REPS=64 \
  bash launch/e3_eval.sh runs/d4_s3/${TASK}_p1b_eval64 "$TASK" 0 0 8370 8371
ART="--skill runs/d4_s3/${TASK}_skill/skill.json" PERTURB=0.15 REPS=64 REPLAY_REPS=16 \
  bash launch/e3_eval.sh runs/d4_s3/${TASK}_skill_eval64 "$TASK" 0 0 8370 8371
```

**B. Compound Android train–deployment discrepancy (`UI="font+density+dark"` + `PERTURB=0.15`):**  
Compare zero-shot offline transfer of clean-trained artifacts vs. direct online adaptation (`d6_deploy`, from base or warm-started from a clean ES specialist):

```bash
UI_SHIFT="font+density+dark"

# Zero-shot evaluation of a clean-trained FuRA-S specialist under compound shift:
ART="--es-history runs/d1_single/furas_MastodonReply/history.jsonl" UI="$UI_SHIFT" PERTURB=0.15 REPS=64 \
  bash launch/e3_eval.sh runs/d4_td/zeroshot_furas MastodonReplyTask 0 0 8370 8371

# Online FuRA-S adaptation directly on the shifted environment (from base):
UI="$UI_SHIFT" PERTURB=0.15 BUDGET=240 CONC=2 MEM=0.55 bash launch/e3_train.sh \
  d6_deploy runs/d4_td/online_from_base MastodonReplyTask 0 0 8370

# Online FuRA-S adaptation warm-started from an offline clean-trained specialist:
INIT_HIST="runs/d1_single/furas_MastodonReply/history.jsonl" \
  UI="$UI_SHIFT" PERTURB=0.15 BUDGET=240 CONC=2 MEM=0.55 bash launch/e3_train.sh \
  d6_deploy runs/d4_td/online_warmstart MastodonReplyTask 0 0 8370

# Online P1b baseline on the shifted environment:
UI="$UI_SHIFT" PERTURB=0.15 BUDGET=240 bash launch/e3_train.sh \
  p1b runs/d4_td/online_p1b MastodonReplyTask 0 0 8370 8371
```

---

### Direction 5 — Multi-Instance Generalization (`F01–F08` → `F09–F16`, Table A6)

Requires copying `patches/mobileworld_extra_tasks/*.py` into `MobileWorld` (see Step 1.1).

```bash
F_TR=$(sed -n '2p' tasks/tasks_reply_family.txt)   # MastodonReplyF01Task..F08Task
F_TE=$(sed -n '4p' tasks/tasks_reply_family.txt)   # MastodonReplyF09Task..F16Task
F_ALL="${F_TR},${F_TE}"

# 1) Multi-instance FuRA-S D6 trained jointly across F01..F08 (320 rollouts, per-task elite buffer):
EVAL_TASKS="$F_TE" BUDGET=320 ROLLOUTS=8 EVAL_EVERY=8 EVAL_REPS=4 CONC=2 MEM=0.55 \
  bash launch/e3_train.sh d6_multi runs/d5_multi_inst/d6_f01_08 "$F_TR" 0 0 8370

# 2) Evaluate on held-out F09..F16 (8 greedy ep/instance = 64 test episodes):
ART="--weights runs/d5_multi_inst/d6_f01_08/history.jsonl:<BEST_GEN>" UI="none" REPS=8 \
  bash launch/e3_eval.sh runs/d5_multi_inst/eval_f09_16 "$F_TE" 0 0 8370 8371

# 3) Evaluate held-out F09..F16 under UI shifts & p=0.15 perturbations:
ART="--weights runs/d5_multi_inst/d6_f01_08/history.jsonl:<BEST_GEN>" UI="font,density,dark" REPS=8 \
  bash launch/e3_eval.sh runs/d5_multi_inst/eval_ui "$F_TE" 0 0 8370 8371
ART="--weights runs/d5_multi_inst/d6_f01_08/history.jsonl:<BEST_GEN>" UI="none" PERTURB=0.15 REPS=8 \
  bash launch/e3_eval.sh runs/d5_multi_inst/eval_p15 "$F_TE" 0 0 8370 8371

# 4) Compare against Base / single-instance D6 / P1b / SK on F01..F16:
ART="--base" UI="none" REPS=8 \
  bash launch/e3_eval.sh runs/d5_multi_inst/base_all "$F_ALL" 0 0 8370 8371
```

---

### Direction 6 — Spectral Inheritance & Additional Baselines (Table A2 & App. D.3)

```bash
# Agentic Spectral Inheritance (full vs. frames_only U'SV'^T vs. spectrum_only US'V^T, Table A2):
REPS=64 bash launch/spectral_inheritance.sh \
  runs/d6_spectral/reply reply runs/d1_single/furas_MastodonReply/history.jsonl \
  MastodonReplyTask 0 0 8370 8371

REPS=64 bash launch/spectral_inheritance.sh \
  runs/d6_spectral/mt4 mt4 runs/d2_multitask/furas_mean/history.jsonl \
  "$(cat tasks/tasks_e1.txt)" 0 0 8370 8371

# External-LLM & self-reflection prompt/memory baselines (App. D.3):
BUDGET=480 SEED=0 bash launch/gepa_tasks.sh runs/d6_baselines/gepa 0 1 MastodonReplyTask:0:12
REFLECT_URL=http://127.0.0.1:8390/v1 bash launch/memory_baselines.sh awm    runs/d6_baselines/awm    MastodonReplyTask 0 0 8370
REFLECT_URL=http://127.0.0.1:8390/v1 bash launch/memory_baselines.sh tfgrpo runs/d6_baselines/tfgrpo MastodonReplyTask 0 0 8370
bash launch/memory_baselines.sh consistency runs/d6_baselines/consistency MastodonChangeHeaderTask 0 0 8370

# Single-task BP-FuRA-S & ZO-PG baselines:
LR=2e-3 STEPS=30 bash launch/bp_task.sh runs/d6_baselines/bp_reply MastodonReplyTask 0 8370 0 12
```

---

## 3. Repository Layout

```text
fura-s-mobileworld/
├── config.env.example                  # Copy to config.env and set local paths
├── tasks/
│   ├── tasks_e1.txt                    # 4-task multi-task suite (Reply, Event, Carpool, Follow)
│   └── tasks_reply_family.txt          # F01..F08 train / F09..F16 test split
├── mwt/                                # Shared library
│   ├── paths.py                        # Env-driven paths, BACKEND_BASE, CONTAINER_PREFIX
│   ├── fura.py                         # FuRA-S block-SVD layout (516,096 params on MAI-UI-2B)
│   ├── es_client.py                    # HTTP client for vLLM /collective_rpc ES ops
│   ├── entropic.py                     # Entropic tilt weighting (KL(q || U) = ln 2)
│   ├── archive.py                      # PUCT parameter-space state archive
│   ├── episode.py                      # Single MobileWorld episode runner
│   ├── pool.py                         # Thread pool across containers & servers
│   ├── rewards.py                      # Partial credit, dHash anchor groups, action buckets
│   ├── logprob.py                      # Teacher-forced log-prob helper (ZO-PG, D4, D6)
│   ├── merge.py & merge_tensor.py      # Task-vector merging (TA, TIES, ISO, seed-space)
├── workers/                            # vLLM worker extensions (--worker-extension-cls)
│   ├── param_es_worker.py              # Antithetic perturbation & ES step worker (full/lora/...)
│   ├── fura_worker.py                  # FuRA-S block-SVD perturbation + BP /dev/shm weight reload
│   ├── merge_worker.py                 # Multi-specialist FuRA-S replay & in-place merge worker
│   └── spectral_worker.py              # Per-projection SVD spectral inheritance worker (Table A2)
├── methods/                            # Runnable experiment entry points
│   ├── es_step.py, es_family.py        # Single-task & family ES (--scope fura_s_paper|lora|full)
│   ├── bp.py, rollout_batch.py         # Unregularized BP / GRPO (--param fura|full)
│   ├── zopg.py, gepa.py                # ZO-PG & GEPA baselines
│   ├── merge.py, eval.py               # Specialist merging & ES history replay evaluation
│   ├── spectral_inheritance.py         # Per-projection SVD decomposition & eval (Table A2)
│   ├── es_multitask/                   # Multi-task ES (es_multitask.py, fitness.py)
│   ├── grpo/                           # KL-GRPO (grpo.py) & ckpt evaluator (eval_grpo_ckpt.py)
│   ├── discovery/                      # Entropic tilt & success-likelihood ES (discovery_es.py)
│   ├── e3/                             # Perturbation/UI harness, D6, d6_deploy, d6_multi_instance, SK, eval_artifact
│   └── prompt_icl/                     # P1b (traj_demo.py), AWM/TF-GRPO (memory_methods.py), consistency.py
├── launch/                             # Parameterized bash launchers (auto-load config.env)
├── patches/
│   ├── mobileworld_aa2ea47.patch       # Required patch on Tongyi-MAI/MobileWorld@aa2ea47
│   └── mobileworld_extra_tasks/        # F01..F16, G01..G16, pair MastodonReply task definitions
├── env/                                # Frozen pip/uv package snapshots for both venvs
└── tests/                              # CPU unit tests (no GPU or Docker required)
```

---

## 4. Important Experimental Conventions

- **Never overlap containers across concurrent runs**: each container is a stateful Android emulator. If you run two experiments in parallel on GPU 0 and GPU 1, give them disjoint container slices (e.g., `c0=0` with 12 containers on GPU 0, `c0=12` with 12 containers on GPU 1) and disjoint server ports (e.g., `8370 8371` vs. `8380 8381`).
- **Keep prefix caching disabled** (`--no-enable-prefix-caching` in `launch/start_es_server.sh`): KV blocks are keyed by token IDs only and would stay stale after weight perturbations.
- **Container name prefix for `adb` operations**: `PerturbedEnv` ($p=0.15$), `UI_VARIANTS`, and `Anchored Skill` run `docker exec <MW_CONTAINER_PREFIX>_<i> adb ...`. Ensure `MW_CONTAINER_PREFIX` in `config.env` matches the prefix used when launching containers (`launch/containers.sh` passes `--name-prefix "$MW_CONTAINER_PREFIX"` automatically).
- **Zero-storage ES checkpoints**: every ES / D6 run writes exact `(seeds, coeffs)` per step to `history.jsonl`, so no multi-GB model checkpoints are saved; any generation can be replayed bit-identically on a fresh vLLM server via `eval.py --history` or `eval_artifact.py --weights HIST:ITER`.
