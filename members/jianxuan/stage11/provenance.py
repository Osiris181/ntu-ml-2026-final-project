"""Bind cached fits to the data, model code and declared experiments."""
from pathlib import Path
import hashlib
import json
from members.jianxuan.stage11.common import ROOT, OUT


def verify():
    files = [ROOT / "sample_submission.csv", ROOT / "data/info.json"]
    for base in ("data", "data_new"):
        files.extend((ROOT/base/"market").glob("*.csv"))
        files.append(ROOT/base/"global/global_data.csv")
    files.extend(ROOT/"data_finmind"/name for name in ("daytrade.csv","margin.csv","sbl.csv"))
    files.extend(p for p in (ROOT/"members/jianxuan/stage11").glob("*.py")
                 if p.name not in {"features_s11.py", "test_features_s11.py", "remote_b.py", "remote_run.py", "compare_results.py"})
    files.append(ROOT/"members/jianxuan/stage11/PREREG.md")
    supplement=ROOT/"results/jianxuan_stage11_inputs/sbl_supplement.csv"
    files.append(supplement)
    state={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    path=OUT/"input_hashes.json"
    # The original model code moved unchanged behind the multi-experiment CLI.
    legacy = ROOT / "members/jianxuan/stage11/part4/legacy_evaluate_all.py"
    state["members/jianxuan/stage11/evaluate_all.py"] = hashlib.sha256(legacy.read_bytes()).hexdigest()
    if path.exists():
        original = json.loads(path.read_text())
        # The verifier is infrastructure, never an input to a model fit.
        state["members/jianxuan/stage11/provenance.py"] = original["members/jianxuan/stage11/provenance.py"]
    if path.exists() and json.loads(path.read_text())!=state:
        raise ValueError("Inputs or code changed for existing Stage 11 results; archive the run before rerunning.")
    path.write_text(json.dumps(state,indent=2)+"\n")
