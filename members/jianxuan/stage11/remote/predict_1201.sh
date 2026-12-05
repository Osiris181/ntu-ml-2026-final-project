#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
host=${REMOTE_HOST:?export REMOTE_HOST=user@your-gpu-host first}
dir=stage11-dec01-forecast
socket="/tmp/jianxuan-remote-1201-$UID.sock"
out=results/jianxuan_stage11_1201
if ! ssh -S "$socket" -O check "$host" 2>/dev/null; then
    ssh -M -S "$socket" -o ControlPersist=900 -fN "$host"
fi
ssh -S "$socket" "$host" "mkdir -p $dir"
files=$(mktemp)
trap 'rm -f "$files"' EXIT
python3 - "$files" <<'PY'
from pathlib import Path
import sys
patterns=["uv.lock","pyproject.toml","sample_submission.csv","shared/**/*.py","members/jianxuan/**/*.py","members/zhenci/e1/train_e1.py","data/info.json","data/market/*.csv","data/global/global_data.csv","data_new/market/*.csv","data_new/global/global_data.csv"]
patterns += [f"results/jianxuan_stage11_1201/inputs/{x}.csv" for x in ("sbl","margin","daytrade","per","dividend")]
paths=[]
for pattern in patterns:
    found=list(Path(".").glob(pattern))
    if not found: raise FileNotFoundError(pattern)
    paths.extend(map(str, found))
Path(sys.argv[1]).write_text("\n".join(sorted(set(paths)))+"\n")
PY
rsync -aR -e "ssh -S $socket" --files-from="$files" ./ "$host:$dir/"
ssh -S "$socket" "$host" "cd $dir && uv sync --frozen && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m members.jianxuan.stage11.daily_sbl_wyckoff_1201 fit --jobs 8"
rsync -a -e "ssh -S $socket" "$host:$dir/$out/Phase2_2026-12-01_RF_SBL_Wyckoff.csv" "$host:$dir/$out/scores.csv" "$out/"
echo "$PWD/$out/Phase2_2026-12-01_RF_SBL_Wyckoff.csv"
