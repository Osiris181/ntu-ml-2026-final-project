# Run Stage 11 on Andrea

Run these commands from the repository root. The helper transfers only files expanded from `upload.txt`. It preserves their repository-relative paths. It never uses `--delete`.

The local checks use Python's standard library. They do not fit models or contact the server.

```bash
export REMOTE_HOST=user@your-gpu-host   # your own SSH target
export REMOTE_DIR=/path/on/remote/ntu-ml-2026-final-project
export LOCAL_PYTHON="$PWD/.venv/bin/python"
export N_JOBS=8
REMOTE=members/jianxuan/stage11/remote/remote.sh
bash -n "$REMOTE"
"$REMOTE" manifest
```

Inspect `/tmp/stage11-upload.files` and `/tmp/stage11-upload.sha256.json`. Missing required inputs stop manifest expansion. The upload includes historical and update inputs, the four referenced FinMind CSVs, the official template, Jianxuan and shared source, cached controls, saved Stage 9 predictions, referenced audit tables and ranking, TAIEX OHLC and monthly receipts, lagged index features, and supplemented futures inputs. One exact transitive source dependency is included from `members/zhenci/e1/train_e1.py`, because `stage7.live_period` imports its XGBoost constants. Other members, submissions, `.bak` files, raw SBL JSONs, partial A0 fits, literature fit caches, and local v1 outputs are omitted. Stage 11 tests under `members/jianxuan/stage11/tests/` are included with source; the old root test path is optional.

Upload and prepare the remote environment.

```bash
"$REMOTE" upload
export TORCH_CUDA_INDEX=https://download.pytorch.org/whl/cu128
"$REMOTE" setup
```

The helper runs `uv sync --frozen --extra e12` on Andrea. If the locked build cannot run a CUDA tensor operation, it installs the exact `torch` version recorded in `uv.lock` from `TORCH_CUDA_INDEX`. Set that index to a CUDA wheel channel compatible with Andrea's driver and the locked version. Setup stops if that wheel is unavailable or `torch.cuda.is_available()` is false. It does not change `uv.lock` or fall back to CPU. Runtime package versions, GPU information, and CUDA details are saved under `results/jianxuan_stage11_v1/remote_runtime/`. Later runs use `.venv/bin/python` directly so `uv run` cannot replace the CUDA installation.

Start Phase A and inspect its log.

```bash
PHASE=A TMUX_SESSION=stage11-A "$REMOTE" start
PHASE=A "$REMOTE" status
ssh "$REMOTE_HOST" "tail -f '$REMOTE_DIR/results/jianxuan_stage11_v1/remote_logs/phase_A.log'"
```

Detach from a log with Ctrl-C. To attach to the training session, run `ssh -t "$REMOTE_HOST" 'tmux attach -t stage11-A'`. Detach from tmux with Ctrl-B, then D.

After Phase A succeeds, run `--phase B` in the same remote directory. Keep the existing Phase A outputs. Phase B merges prior Phase A results when they exist and reports the combined A+B comparison. Phase B alone reports B when there is no prior A.

```bash
ssh "$REMOTE_HOST" "test -f '$REMOTE_DIR/results/jianxuan_stage11_v1/remote_logs/phase_A.success'"
PHASE=B TMUX_SESSION=stage11-B "$REMOTE" start
PHASE=B "$REMOTE" status
ssh "$REMOTE_HOST" "tail -f '$REMOTE_DIR/results/jianxuan_stage11_v1/remote_logs/phase_B.log'"
```

For a sequential combined run, use this command instead of the separate A and B starts.

```bash
PHASE=all TMUX_SESSION=stage11-all "$REMOTE" start
PHASE=all "$REMOTE" status
```

All launches execute the following remote CLI inside tmux. The phase determines the matching log filename. BLAS thread counts are one, and the CLI receives the configured worker count.

```bash
.venv/bin/python -u -m members.jianxuan.stage11.evaluate_all --phase A --n-jobs 8
.venv/bin/python -u -m members.jianxuan.stage11.evaluate_all --phase B --n-jobs 8
.venv/bin/python -u -m members.jianxuan.stage11.evaluate_all --phase all --n-jobs 8
```

Do not launch these three alternatives together. Every start removes its old success marker and creates a new run token. The matching token is copied to the success marker only after the pipeline exits successfully. If tmux exits without a matching marker, inspect the log before restarting.

Download and validate the returned artifacts.

```bash
PHASE=B "$REMOTE" pull
"$REMOTE" accept
```

Set `PHASE=A`, `PHASE=B`, or `PHASE=all` to the latest run you want to retrieve. `pull` requires that run's matching success token and diagnostics written after it started. It rejects a partial run, stale diagnostics, or an attempt to retrieve an older phase after a newer phase starts. It then expands `return.txt` on Andrea and returns only `results/jianxuan_stage11_v1/`, including logs and runtime records. Existing local files at those paths can be updated; unrelated files are retained. `accept` executes `python -m members.jianxuan.stage11.compare_results` locally, without training or submission. Inspect its result before treating remote outputs as accepted.

To inspect the transfer before uploading, run `"$REMOTE" dry-run`. This contacts Andrea but sends no file payload. The `manifest` command is the offline alternative.

## Frozen B and acceptance rules

Ten StockMixer seeds form five fixed pairs (42/43, 64/65, 128/129, 256/257, 512/513). The diagnostic Keep table pairs each NN pair with the corresponding RF seed in each year. Predictions average the ten seeds. The RF/recurrent-free Mixer blend uses the daily target-stock RMS of each expert before equal-weight averaging. Compare RF, RF with a three-long floor, and floor plus a 0.0005 threshold on bearish alerts. All gates use strictly prior index data. OOF binary and continuous scores are exported in oof_predictions.csv.gz; all-zero is a diagnostic comparator.

Promotion requires both CV protocols to pass Stage 1 Keep, a positive paired 95% lower bound, historical-proxy DSR above .95, and a higher long fraction in the lowest than highest ATR quartile. Phase 1 or recent significantly negative paired performance (upper endpoint below zero) vetoes promotion. Ten recent sessions have limited power; absence of a veto does not establish noninferiority. The historical DSR trial count is approximate. Source and transfer inventories are in FILES.md and upload.txt.
