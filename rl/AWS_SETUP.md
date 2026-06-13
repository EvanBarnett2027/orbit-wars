# Running RL Training on AWS GPUs (overnight guide)

Everything here assumes the code in `rl/` as-is. Total cost for one
overnight run: **about $10–22** depending on the GPU you pick.

---

## 1. Which GPU / instance to use

This workload is a single-GPU, pure-JAX pipeline (the game simulator *and*
the network both run on the GPU; the CPU does almost nothing). You do not
need a multi-GPU or A100/H100 machine — those are for large models.

| Instance | GPU | VRAM | ~$/hr on-demand | Overnight (12 h) | Verdict |
|---|---|---|---|---|---|
| **g6.xlarge** | NVIDIA L4 | 24 GB | ~$0.80 | ~$10 | **Best value — use this** |
| g5.xlarge | NVIDIA A10G | 24 GB | ~$1.01 | ~$12 | Fine alternative (more regions have it) |
| g6e.xlarge | NVIDIA L40S | 48 GB | ~$1.86 | ~$22 | Headroom if you want to double `num_envs` |
| p4d / p5 (A100/H100) | — | — | $20–100 | — | Overkill, don't |

(Prices ≈ us-east-1; check the console for current numbers. **Spot**
instances are ~50–70 % cheaper but can be interrupted — fine here because
checkpoints are written every 25 updates and `--init-from` resumes from one.
For your first night, use on-demand for simplicity.)

The default config (`num_envs=4096`) fits comfortably in 24 GB. If you ever
see an out-of-memory error, rerun with `--num-envs 2048`.

## 2. One-time account prep (do this 1–2 days ahead!)

New AWS accounts have a **quota of 0 vCPUs for G instances** and the
increase is human-reviewed, so request it before the night you want to train:

1. Console → **Service Quotas** → **Amazon EC2** →
   search **"Running On-Demand G and VT instances"**.
2. Request the quota be raised to **4** (g6.xlarge/g5.xlarge = 4 vCPUs).
3. Approval usually takes a few hours to ~1 day.

Also create a key pair if you don't have one: EC2 → Key Pairs → Create
(`orbit.pem`), then `chmod 400 ~/Downloads/orbit.pem`.

## 3. Launch the instance

EC2 → **Launch instance**:

- **Name:** `orbit-rl`
- **AMI:** search "deep learning" → **Deep Learning Base OSS Nvidia Driver
  GPU AMI (Ubuntu 22.04)** — comes with the NVIDIA driver/CUDA preinstalled;
  we bring our own JAX.
- **Instance type:** `g6.xlarge` (or `g5.xlarge` if g6 has no capacity).
- **Key pair:** `orbit.pem`.
- **Network:** allow SSH (port 22) from "My IP" only.
- **Storage:** 100 GB gp3.
- Launch. If you get an *InsufficientInstanceCapacity* error, try another
  availability zone (subnet dropdown) or region (us-east-1 / us-west-2 /
  us-east-2 usually have G capacity).

Note the public IP. You connect as user `ubuntu`:

```bash
ssh -i ~/Downloads/orbit.pem ubuntu@<PUBLIC_IP>
```

## 4. Upload the code and install

From your laptop (repo root). This ships `rl/` including `maps.npz`, so the
instance needs nothing but JAX:

```bash
rsync -avz -e "ssh -i ~/.ssh/orbit.pem " --exclude runs --exclude __pycache__ \
    rl ubuntu@ec2-3-85-147-248.compute-1.amazonaws.com:~/orbitwars/
```

On the instance:

```bash
nvidia-smi                                  # GPU is visible? good.
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install -U pip
pip install -U "jax[cuda12]" optax numpy    # CUDA-enabled JAX wheel
python -c "import jax; print(jax.devices())"   # must say CudaDevice, not Cpu

cd ~/orbitwars
python -m rl.train --smoke --run-dir runs/smoke   # ~2 min, must end SMOKE PASS
```

If `jax.devices()` says `CpuDevice`, the CUDA wheel didn't install — rerun
the `pip install -U "jax[cuda12]"` line and check its output for errors.

## 5. Start the overnight run

Run inside `tmux` so the job survives your laptop going to sleep:

```bash
tmux new -s train
source ~/venv/bin/activate && cd ~/orbitwars
python -m rl.train --run-dir runs/night1 --updates 20000 2>&1 | tee runs/night1/train.log
```

Detach with `Ctrl-b` then `d` (reattach later with `tmux attach -t train`).

Notes:

- The first update takes a few minutes (JAX is compiling the whole
  pipeline); after that you'll see one log line per update. The `sps`
  column is env-steps/sec — expect a few hundred thousand on these GPUs.
- `--updates 20000` deliberately over-provisions the night. Checkpoints are
  saved every 25 updates (`runs/night1/ckpt_*.npz`), so in the morning you
  just take the newest one — no need for the run to "finish".
- Each update = `4096 envs × 128 steps` ≈ 0.52 M env steps. From the `sps`
  you see, steps-overnight ≈ `sps × 3600 × hours`.
- **Auto-stop option** (instance shuts down when training ends, billing
  stops): run instead
  `python -m rl.train --run-dir runs/night1 --updates 8000; sudo shutdown -h now`
- Spot interrupted? Relaunch, re-upload, and continue from the last
  checkpoint you copied down:
  `python -m rl.train --run-dir runs/night2 --init-from ckpt_07000.npz`

### What healthy training looks like

In the log / `runs/night1/metrics.jsonl`:

- `ent` (entropy) starts ~4 and falls **smoothly**. A crash to near 0 in the
  first hour means the policy collapsed (lower `ent_coef`? rare with these
  defaults).
- `wr_snap` — win rate against the frozen snapshot opponents — should sit
  **above 0.5** most of the time. That means the current network beats its
  past selves, i.e. it is genuinely improving. (It dips right after each
  snapshot refresh, which is normal.)
- `vloss` spikes early, then settles. `kl` should stay small (≲0.02).

## 6. The morning after

```bash
# on the instance: is it still learning? what's the latest checkpoint?
tail -3 ~/orbitwars/runs/night1/metrics.jsonl
ls ~/orbitwars/runs/night1/

# from your laptop: pull the results down
rsync -avz -e "ssh -i ~/Downloads/orbit.pem" \
    ubuntu@<PUBLIC_IP>:~/orbitwars/runs/night1 runs/
```

**Then STOP the instance** (EC2 console → Instance state → **Stop**).
Stopped instances cost ~$8/month for the 100 GB disk and can be restarted
for another run; **Terminate** deletes everything and costs nothing. The #1
way people burn money on AWS is leaving a GPU box running — set a billing
alarm (Billing → Budgets → $30 monthly budget) the first time you do this.

Back on your laptop, score it in the **real** Kaggle engine:

```bash
.venv/bin/python -m rl.evaluate runs/night1/ckpt_final.npz --games 20
# (or the newest ckpt_NNNNN.npz if the run didn't finish)
```

You want a clear win rate over `starter` and over your current heuristic
`agent/main.py`. If yes, bundle and submit:

```bash
cd rl
cp ../runs/night1/ckpt_final.npz weights.npz
tar -czf ../submission_rl.tar.gz main.py kaggle_agent.py features.py \
    network.py config.py weights.npz
cd ..
kaggle competitions submit orbit-wars -f submission_rl.tar.gz -m "PPO self-play v1"
```

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| Launch fails: quota / vCPU limit | Section 2 — request the G-instance quota, wait for approval. |
| `InsufficientInstanceCapacity` | Different AZ, different region, or `g5.xlarge` instead of `g6.xlarge`. |
| `jax.devices()` shows CPU | `pip install -U "jax[cuda12]"` again; confirm `nvidia-smi` works; don't use the system python — use the venv. |
| OOM during training | `--num-envs 2048` (halves memory and roughly halves sps). |
| `sps` stuck near zero | Still compiling (first update only). If >10 min, check `nvidia-smi` shows the python process. |
| Training ran but `wr_snap` ~0.5 flat and entropy never moved | Something is off — grab the log and metrics.jsonl and debug locally with `--smoke` settings before buying more GPU hours. |
| Spot instance died | Relaunch + `--init-from <last checkpoint you have>`. |
