#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
HOST=${REMOTE_HOST:?export REMOTE_HOST=user@your-gpu-host first}
DIR=${REMOTE_DIR:?export REMOTE_DIR=/path/on/remote/ntu-ml-2026-final-project first}
SESSION=${TMUX_SESSION:-stage11}
JOBS=${N_JOBS:-8}
PHASE=${PHASE:-all}
CUDA_INDEX=${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu128}
PYTHON=${LOCAL_PYTHON:-python3}
ACTION=${1:-help}
BASE=members/jianxuan/stage11/remote
case "$DIR" in /*) ;; *) echo 'REMOTE_DIR must be absolute' >&2; exit 2;; esac
if [[ ! "$DIR" =~ ^/[A-Za-z0-9_./-]+$ || ! "$SESSION" =~ ^[A-Za-z0-9_-]+$ || ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo 'Use a simple absolute remote path, tmux session name, and positive N_JOBS' >&2; exit 2
fi
if [[ ! "$CUDA_INDEX" =~ ^https://[A-Za-z0-9./_-]+$ ]]; then
    echo 'TORCH_CUDA_INDEX must be an HTTPS index URL without query parameters' >&2; exit 2
fi
case "$PHASE" in A|B|all) ;; *) echo 'PHASE must be A, B, or all' >&2; exit 2;; esac
case "$ACTION" in
manifest)
    cd "$ROOT"
    "$PYTHON" "$BASE/manifest.py" upload --root "$ROOT" --files /tmp/stage11-upload.files --hashes /tmp/stage11-upload.sha256.json
    echo '/tmp/stage11-upload.files and /tmp/stage11-upload.sha256.json'
    ;;
upload|dry-run)
    "$0" manifest
    args=()
    [[ "$ACTION" != dry-run ]] || args+=(--dry-run)
    if [[ "$ACTION" == upload ]]; then ssh "$HOST" "mkdir -p '$DIR'"; fi
    rsync -arR --itemize-changes ${args[@]+"${args[@]}"} --files-from=/tmp/stage11-upload.files \
        --exclude=.git --exclude=.venv --exclude=__pycache__ --exclude=.aws --exclude=submissions \
        "$ROOT/./" "$HOST:$DIR/"
    if [[ "$ACTION" == upload ]]; then
        rsync -a /tmp/stage11-upload.sha256.json "$HOST:$DIR/upload.sha256.json"
    fi
    ;;
setup)
    ssh "$HOST" bash -s -- "$DIR" "$CUDA_INDEX" <<'REMOTE'
set -euo pipefail
cd "$1"
command -v uv
command -v tmux
nvidia-smi
python3 - <<'VERIFY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('upload.sha256.json').read_text())
for name, expected in manifest.items():
    actual = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    if actual != expected['sha256']:
        raise SystemExit('Uploaded content differs: ' + name)
print('Verified uploaded files', len(manifest))
VERIFY
uv sync --frozen --extra e12
locked=$(.venv/bin/python -c 'import tomllib; d=tomllib.load(open("uv.lock","rb")); print(next(p["version"] for p in d["package"] if p["name"]=="torch"))')
if ! .venv/bin/python -c 'import torch; assert torch.cuda.is_available(); assert torch.ones(1, device="cuda").sum().item()==1'; then
    uv pip install --python .venv/bin/python --reinstall-package torch "torch==$locked" --index-url "$2"
fi
mkdir -p results/jianxuan_stage11_v1/remote_runtime
cp upload.sha256.json results/jianxuan_stage11_v1/remote_runtime/upload.sha256.json
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA torch unavailable"; assert torch.ones(1, device="cuda").sum().item()==1; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))' | tee results/jianxuan_stage11_v1/remote_runtime/cuda.txt
uv pip freeze --python .venv/bin/python > results/jianxuan_stage11_v1/remote_runtime/packages.txt
nvidia-smi > results/jianxuan_stage11_v1/remote_runtime/nvidia-smi.txt
REMOTE
    ;;
start)
    ssh "$HOST" bash -s -- "$DIR" "$SESSION" "$PHASE" "$JOBS" <<'REMOTE'
set -euo pipefail
cd "$1"
mkdir -p results/jianxuan_stage11_v1/remote_logs
if tmux has-session -t "$2" 2>/dev/null; then echo "Session $2 already exists" >&2; exit 2; fi
log="results/jianxuan_stage11_v1/remote_logs/phase_$3.log"
job="results/jianxuan_stage11_v1/remote_logs/job_$3.sh"
rm -f "results/jianxuan_stage11_v1/remote_logs/phase_$3.success"
.venv/bin/python -c 'from uuid import uuid4; print(uuid4())' > "results/jianxuan_stage11_v1/remote_logs/phase_$3.started"
cat > "$job" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd '$1'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -u -m members.jianxuan.stage11.evaluate_all --phase '$3' --n-jobs '$4' 2>&1 | tee '$log'
cp 'results/jianxuan_stage11_v1/remote_logs/phase_$3.started' 'results/jianxuan_stage11_v1/remote_logs/phase_$3.success'
EOF
tmux new-session -d -s "$2" "bash '$job'"
echo "Started $2; log $log"
REMOTE
    ;;
status)
    ssh "$HOST" "tmux list-sessions; tail -n 30 '$DIR/results/jianxuan_stage11_v1/remote_logs/phase_$PHASE.log'"
    ;;
pull)
    list=$(mktemp /tmp/stage11-return.XXXXXX)
    trap 'rm -f "$list"' EXIT
    ssh "$HOST" bash -s -- "$DIR" "$PHASE" > "$list" <<'REMOTE'
set -euo pipefail
cd "$1"
.venv/bin/python members/jianxuan/stage11/remote/check_complete.py "$2"
.venv/bin/python members/jianxuan/stage11/remote/manifest.py return
REMOTE
    rsync -arR --itemize-changes --files-from="$list" "$HOST:$DIR/./" "$ROOT/"
    ;;
accept)
    cd "$ROOT"
    "$PYTHON" -m members.jianxuan.stage11.compare_results
    ;;
help|*)
    echo 'Usage: remote.sh manifest|dry-run|upload|setup|start|status|pull|accept'
    echo 'Configure REMOTE_HOST, REMOTE_DIR, TMUX_SESSION, PHASE=A|B|all, N_JOBS, TORCH_CUDA_INDEX, LOCAL_PYTHON.'
    ;;
esac
