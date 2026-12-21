"""Mac RF screen. Run the module to start the production-aware supervisor."""
from __future__ import annotations

import argparse
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import cache, lru_cache
import fcntl
import hashlib
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.final.model import RF_PARAMS, training_target
from members.jianxuan.stage1.common import decide
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage9.common9 import GROUP_FIELDS, build_features
from members.jianxuan.stage10.guard_cv import production_busy
from members.jianxuan.stage11.common import BASE, ROOT, matrices
from members.jianxuan.stage11.common import windows as stage11_windows
from members.jianxuan.stage11.compare_results import REFERENCE
from members.jianxuan.stage11.features_s11 import STRUCTURE, TUG, make_features
from members.jianxuan.stage11.part4.stats import residual_stats
from shared.data_loader import load_metadata
from shared.evaluation import CLOSE, OPEN, evaluate_predictions
from shared.splits import E1_SEEDS, FOLDS

RESULTS = ROOT / "results"
R = RESULTS / "jianxuan_stage11_mac_screen"
LIT = RESULTS / "jianxuan_stage11_literature"
FIN = ROOT / "data_finmind"
KEY = ["date", "stock_id"]
SEEDED = [*KEY, "seed"]
YEARS = tuple(f.name for f in FOLDS)
RF = RF_PARAMS | {"n_jobs": 3}
EMA = RESULTS / "jianxuan_stage11_ema/index_features.csv"
TAIEX = RESULTS / "jianxuan_stage11_ema_inputs/taiex.csv"
EXTRAS = {"base": (), "tug": TUG, "structure": STRUCTURE,
          **{v: GROUP_FIELDS[v] for v in ("sbl", "wyckoff", "futures")}}
STAGE8_LIVE = {"base": "8 + 融資融券/當沖 [α 法人 t-1]",
               "wyckoff": "8 + 融資融券/當沖 + 威科夫 [α 法人 t-1]",
               "sbl": "8 + 融資融券/當沖 + 借券 [α 法人 t-1]"}


@dataclass(frozen=True)
class Window:
    name: str
    protocol: str
    fold: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    dates: pd.DatetimeIndex
    expected: pd.DataFrame
    embargo: int = 0


@dataclass(frozen=True)
class Candidate:
    id: str
    views: tuple[str, ...]
    rule: str = "base_natural"
    role: str = "候選"


CONTROL = Candidate("base_natural", ("base",), role="基準")
ZERO = Candidate("all_zero", (), "all_zero", "診斷")
RULES = (CONTROL, *(Candidate(r, ("base",), r) for r in
                    ("base_thr0005", "base_floor3", "base_alert_floor3")), ZERO)


@dataclass
class Context:
    market: pd.DataFrame
    glob: pd.DataFrame
    windows: dict[str, Window]
    sources: list[dict] = field(default_factory=list)
    timings: list[dict] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    reports: list[tuple] = field(default_factory=list)
    originals: list[pd.DataFrame] = field(default_factory=list)
    trials: list[str] = field(default_factory=list)
    score_memory: dict = field(default_factory=dict)
    winner: Candidate | None = None
    verdict: str = "維持現用 base RF｜original CV 無 Keep"

    def original(self):
        return [self.windows[f"original_{y}"] for y in YEARS]


class MissingInput(FileNotFoundError):
    """An input snapshot is absent or lacks a whole required session."""


@cache
def inputs():
    market, glob, _ = load_inputs(ROOT / "data", ROOT / "data_new")
    end = pd.Timestamp("2026-11-27")
    market = market.loc[market.date.le(end)].sort_values(KEY)
    glob = glob.loc[glob.date.le(end)].sort_values("date")
    if market.duplicated(KEY).any() or not np.isfinite(market[[OPEN, CLOSE]]).all().all():
        raise ValueError("Invalid market keys or realized prices")
    if not market[[OPEN, CLOSE]].gt(0).all().all():
        raise ValueError("Adjusted prices must be positive")
    return market, glob


def make_windows() -> dict[str, Window]:
    market, _ = inputs()
    targets, _ = load_metadata(ROOT / "data")
    sessions = pd.DatetimeIndex(market.date.unique()).sort_values()
    specs = []
    manifests = {}

    def add(name, protocol, fold, end, dates, embargo=0):
        dates = pd.DatetimeIndex(dates).sort_values()
        keys = market.loc[market.date.isin(dates) & market.stock_id.isin(targets), KEY]
        if dates.empty or end >= dates.min() or keys.date.nunique() != len(dates):
            raise ValueError(f"Invalid date manifest for {name}")
        window = Window(name, protocol, fold, pd.Timestamp("2020-01-01"),
                        pd.Timestamp(end), dates, keys.reset_index(drop=True), embargo)
        specs.append(window)
        return keys

    for fold in FOLDS:
        dates = sessions[(sessions >= fold.eval_start) & (sessions <= fold.eval_end)]
        prior = sessions[sessions < dates.min()]
        manifests[fold.name] = add(f"original_{fold.name}", "original", fold.name,
                                   pd.Timestamp(fold.train_end), dates)
        add(f"purged_{fold.name}", "purged", fold.name, prior[-6], dates, 5)
    live = add("live52", "live52", "", pd.Timestamp("2026-08-31"),
               sessions[(sessions > "2026-08-31") & (sessions <= "2026-11-18")])
    if len(live) != 2600 or not live.groupby("date").size().eq(50).all():
        raise ValueError("Expected 52 complete common Live sessions")
    recent = []
    for name, end, dates in stage11_windows(sessions):
        if name == "phase1":
            manifests[name] = add(name, name, "", end, dates)
        elif name not in YEARS:
            recent.append(add(f"recent_{name}", "recent", "", end, dates))
    manifests["recent"] = pd.concat(recent)
    for name, keys in manifests.items():
        counts = keys.groupby("date").size()
        lines = "".join(f"{day:%Y-%m-%d},{n}\n" for day, n in counts.items())
        observed = len(counts), len(keys), hashlib.sha256(lines.encode()).hexdigest()
        if observed != REFERENCE[name]:
            raise ValueError(f"Calendar differs from pinned manifest: {name}")
    return {w.name: w for w in specs}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@cache
def source_sha(path):
    return sha(path)


def digest_frame(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()


@cache
def packages():
    return {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")}


def commit(path, data, signature):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = path.with_name(path.name + ".meta.json")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        scratch = Path(temp.name)
    try:
        if isinstance(data, pd.DataFrame):
            data.to_csv(scratch, index=False)
        else:
            scratch.write_text(data, encoding="utf-8")
        checksum = sha(scratch)
        scratch.replace(path)
        manifest = {"signature": signature, "rows": len(data) if isinstance(data, pd.DataFrame) else None,
                    "sha256": checksum}
        sidecar = scratch.with_suffix(".json.tmp")
        sidecar.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, default=str))
        sidecar.replace(meta)
    finally:
        scratch.unlink(missing_ok=True)


def json_text(payload):
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n"


def csv_scores(path):
    return pd.read_csv(path, dtype={"stock_id": str, "fold": str}, parse_dates=["date"],
                       float_precision="round_trip")


@cache
def legacy_csv(path):
    return csv_scores(path)


def normalized(frame, w, seeds):
    frame = frame[[*SEEDED, "score"]].copy()
    if not pd.api.types.is_integer_dtype(frame.seed):
        raise ValueError(f"{w.name}: seed values must be integers")
    frame["stock_id"] = frame.stock_id.astype(str)
    frame["date"] = pd.to_datetime(frame.date)
    expected = w.expected.merge(pd.DataFrame({"seed": list(seeds)}), how="cross")
    actual = pd.MultiIndex.from_frame(frame[SEEDED])
    keys = pd.MultiIndex.from_frame(expected[SEEDED])
    if frame[SEEDED].isna().any().any() or not actual.is_unique or len(actual) != len(keys) or not actual.sort_values().equals(keys.sort_values()):
        raise ValueError(f"{w.name}: mismatched stock/date/seed keys")
    if not np.isfinite(frame.score).all():
        raise ValueError(f"{w.name}: nonfinite scores")
    return frame.assign(window=w.name, fold=w.fold)[["window", "fold", *SEEDED, "score"]].sort_values(SEEDED)


def legacy(view, w, seed):
    if w.protocol == "original" and view in ("base", "wyckoff", "futures", "sbl"):
        if view == "sbl":
            path = RESULTS / "jianxuan_stage8_b_v1/validation_predictions.csv.gz"
            label = "sbl__top_half"
        else:
            path = RESULTS / f"jianxuan_stage9_cv_v1/preds/{view}.csv.gz"
            label = ""
        if not path.exists():
            raise MissingInput(path)
        frame = legacy_csv(path)
        if label:
            frame = frame.loc[frame.config_id.eq(label)]
        actual = frame.date.dt.year.astype(str)
        if not actual.eq(frame.fold).all() or set(frame.fold) != set(YEARS):
            raise ValueError(f"Incorrect original fold assignment in {path}")
        frame = frame.loc[frame.fold.eq(w.fold)]
        return normalized(frame, w, E1_SEEDS).query("seed == @seed"), path, label or w.fold
    if w.protocol == "live52" and view in ("base", "wyckoff", "futures", "sbl"):
        path = RESULTS / f"jianxuan_stage9_live_v1/scores/{view}.csv.gz"
        label = ""
        if path.exists() and view != "sbl":
            frame = legacy_csv(path)
            if view == "wyckoff":
                frame = frame.loc[frame.date.ne(pd.Timestamp("2026-11-19"))]
        elif view == "futures":
            path = LIT / f"a0_parts/futures_{seed}.csv.gz"
            if not path.exists():
                raise MissingInput(path)
            receipt = json.loads((LIT / "a0_summary.json").read_text())
            if (receipt["train_end"], receipt["prediction_start"], receipt["prediction_end"],
                receipt["sessions"]) != ("2026-08-31", "2026-09-01", "2026-11-18", 52):
                raise ValueError("Incompatible A0 futures receipt")
            return normalized(legacy_csv(path), w, (seed,)), path, "A0 fixed Aug31"
        else:
            path = RESULTS / "jianxuan_stage8_live_v1/scores.csv.gz"
            if not path.exists():
                raise MissingInput(path)
            label = STAGE8_LIVE[view]
            frame = legacy_csv(path).loc[lambda f: f.name.eq(label)]
        return normalized(frame, w, E1_SEEDS).query("seed == @seed"), path, label
    return compatible_pickle(view, w, seed)


def compatible_pickle(view, w, seed):
    label = w.name.removeprefix("recent_")
    if view == "base" and w.protocol in ("purged", "phase1", "recent"):
        path = RESULTS / f"jianxuan_stage11/parts/{label.removeprefix('purged_')}/controls_{seed}.pkl"
        manifest = RESULTS / "jianxuan_stage11/input_hashes.json"
        hashes = json.loads(manifest.read_text()) if manifest.exists() else {}
        score_col = "rf"
    else:
        path = LIT / f"parts/{label}/{view}_{seed}.pkl"
        manifest = LIT / "fit_inputs.json"
        receipt = json.loads(manifest.read_text()) if manifest.exists() else {}
        if receipt.get("packages") != packages():
            raise MissingInput(f"Unverified package versions: {manifest}")
        hashes = receipt.get("sha256", {})
        score_col = view
    if not path.exists() or not hashes:
        raise MissingInput(path)
    # The old runs hashed full snapshots. A later update cannot certify the old fit.
    for dependency in fit_inputs(view, w):
        rel = str(dependency.relative_to(ROOT))
        if hashes.get(rel) != source_sha(dependency):
            raise MissingInput(f"Unverified historical fit snapshot: {path} / {rel}")
    frame = pd.read_pickle(path)
    if score_col == "rf":
        market, _ = inputs()
        all_keys = market.loc[market.date.isin(w.dates), KEY]
        if not pd.MultiIndex.from_frame(frame[KEY]).sort_values().equals(
                pd.MultiIndex.from_frame(all_keys).sort_values()):
            raise ValueError(f"Bad all-stock controls manifest: {path}")
        frame = frame.merge(w.expected, on=KEY, validate="one_to_one").assign(seed=seed)
    return normalized(frame.rename(columns={score_col: "score"}), w, (seed,)), path, str(manifest)


def input_folder(view, w):
    if view == "futures" and w.protocol == "recent":
        return LIT / "inputs"
    return FIN


def fit_inputs(view, w):
    dirs = ("data",) if w.protocol in ("original", "purged") else ("data", "data_new")
    paths = [ROOT / "data/info.json"]
    for name in dirs:
        paths.extend(sorted((ROOT / name / "market").glob("*.csv")))
        paths.append(ROOT / name / "global/global_data.csv")
    paths.extend(FIN / f"{name}.csv" for name in ("margin", "daytrade"))
    if view == "futures":
        paths.append(input_folder(view, w) / "futures.csv")
    if view == "sbl":
        paths.extend(FIN / f"{name}.csv" for name in ("sbl", "per", "dividend"))
    for path in paths:
        if not path.is_file():
            raise MissingInput(f"{view} {w.name}: {path}")
    return paths


def dependency_hashes(view):
    member = ROOT / "members/jianxuan"
    paths = [Path(__file__), member/"stage11/common.py", member/"stage9/common9.py",
             member/"daily/daily_retrain.py", member/"stage8/s8_a_retail_flows.py",
             member/"stage7/live_period.py", *sorted((member/"final").glob("*.py")),
             *sorted((ROOT/"shared").glob("*.py"))]
    relevant = {"tug": ("stage11/features_s11.py", "stage11/ema/features.py"),
                "structure": ("stage11/features_s11.py", "stage11/ema/features.py"),
                "wyckoff": ("stage8/s8_c_wyckoff.py",), "sbl": ("stage8/s8_b_twse_groups.py",)}
    paths.extend(member / rel for rel in relevant.get(view, ()))
    return {str(p.relative_to(ROOT)): source_sha(p) for p in paths}


def fit_dependency_hashes(view):
    # Keep raw-score cache identity independent of reporting and decision thresholds.
    code = dependency_hashes(view)
    code.pop(str(Path(__file__).relative_to(ROOT)))
    for function in (design, feature_panel, coverage, fit_or_load):
        import inspect
        code[function.__name__] = hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
    return code


def cache_path(view, w, seed):
    return R / f"scores/{w.name}/{view}/seed_{seed}.csv.gz"


def raw_signature(view, w, seed, source=None):
    files = [source] if source else fit_inputs(view,w)
    if source and source.suffix == ".pkl":
        manifest = (RESULTS/"jianxuan_stage11/input_hashes.json" if source.name.startswith("controls_")
                    else LIT/"fit_inputs.json")
        files += [manifest, *fit_inputs(view,w)]
    if source and source.parent.name == "a0_parts":
        files += [LIT/"a0_summary.json", ROOT/"members/jianxuan/stage11/literature/a0.py"]
    inputs_used = {str(path.relative_to(ROOT)):source_sha(path) for path in files}
    return {"schema_version": 1, "source_type": "legacy" if source else "fit",
            "source_path":str(source.relative_to(ROOT)) if source else None,
            "inputs": inputs_used, "code": fit_dependency_hashes(view), "packages": packages(),
            "view": view, "features_extra": list(BASE.extra + EXTRAS[view]), "drop": list(BASE.drop),
            "rf": RF, "seed": seed, "window": w.name, "train_start": str(w.train_start),
            "train_end": str(w.train_end), "embargo": w.embargo, "units": "alpha",
            "keys": digest_frame(w.expected)}


def cached_score(view, w, seed):
    path = cache_path(view, w, seed)
    meta_path = path.with_name(path.name + ".meta.json")
    if not path.exists() or not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text())
        source = meta["signature"]["source_path"]
        if source and not (ROOT/source).exists():
            return None
        signature = raw_signature(view, w, seed, ROOT/source if source else None)
        if meta["signature"] == signature and sha(path) == meta["sha256"] and meta["rows"] == len(w.expected):
            return normalized(csv_scores(path), w, (seed,)), path
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def get_score(view, w, seed, allow_fit, ctx):
    key = (view,w.name,seed)
    if key in ctx.score_memory:
        return ctx.score_memory[key]
    started = time.monotonic()
    hit = cached_score(view, w, seed)
    slept = 0
    if hit is not None:
        frame, source = hit
        event, label = "reuse", "validated checkpoint"
    else:
        try:
            frame, source, label = legacy(view, w, seed)
        except MissingInput:
            if not allow_fit:
                raise
            frame = fit_or_load(view, w, seed, reuse=False)
            source = cache_path(view, w, seed)
            event, label, slept = "fit", "local", 5
        else:
            commit(cache_path(view, w, seed), frame, raw_signature(view, w, seed, source))
            event = "reuse"
    ctx.sources.append(dict(view=view, window=w.name, seed=seed, path=str(source.relative_to(ROOT)),
                            filter=label, hash=sha(source), reuse_status=event))
    ctx.timings.append(dict(view=view, window=w.name, seed=seed, kind=event,
                            fit_seconds=time.monotonic()-started-slept if event=="fit" else 0,
                            sleep_seconds=slept))
    if w.protocol in ("original","live52"):
        ctx.score_memory[key] = frame
    return frame


def read_scores(view: str, w: Window, seeds: tuple[int, ...]) -> pd.DataFrame:
    pieces = []
    for seed in seeds:
        hit = cached_score(view, w, seed)
        pieces.append(hit[0] if hit is not None else legacy(view, w, seed)[0])
    return normalized(pd.concat(pieces), w, seeds)


@lru_cache(maxsize=3)
def feature_panel(view, protocol):
    market, glob = inputs()
    if protocol in ("original", "purged"):
        market = market.loc[market.date.lt("2026-01-01")]
        glob = glob.loc[glob.date.lt("2026-01-01")]
    else:
        end = {"live52": "2026-11-18", "phase1": "2026-09-30", "recent": "2026-11-27"}[protocol]
        market = market.loc[market.date.le(end)]
        glob = glob.loc[glob.date.le(end)]
    group = {view} if view not in ("base", "tug", "structure") else set()
    folder = LIT/"inputs" if view == "futures" and protocol == "recent" else FIN
    if folder != FIN:
        from members.jianxuan.stage9.common9 import futures_features
        features = build_features(market, glob, set(), FIN).merge(
            futures_features(market, None, folder), on=KEY, validate="one_to_one")
    else:
        features = build_features(market, glob, group, FIN)
    if view in ("tug", "structure"):
        features = features.merge(price_features(protocol), on=KEY, validate="one_to_one")
    return features


@cache
def price_features(protocol):
    market, _ = inputs()
    if protocol in ("original", "purged"):
        market = market.loc[market.date.lt("2026-01-01")]
    elif protocol != "recent":
        end = "2026-11-18" if protocol=="live52" else "2026-09-30"
        market = market.loc[market.date.le(end)]
    return make_features(market)


def coverage(features, view, w):
    columns = list(EXTRAS[view]) if view in ("sbl", "futures") else []
    columns += ["margin_utilization", "daytrade_ratio"]
    expected_dates = pd.DatetimeIndex(w.dates)
    required = features.loc[features.date.isin(expected_dates)]
    counts = required.groupby("date")[columns].count().reindex(expected_dates, fill_value=0)
    for date, row in counts.iterrows():
        if row.eq(0).any():
            missing = ", ".join(row.index[row.eq(0)])
            raise MissingInput(f"{w.name} {view} {date.date()}: {missing} missing in {input_folder(view,w)}")
    return counts


def design(view, w):
    market, _ = inputs()
    fit_inputs(view, w)
    features = feature_panel(view, w.protocol)
    coverage(features, view, w)
    train = market.loc[market.date.between(w.train_start, w.train_end), KEY+[OPEN,CLOSE]]
    sessions = pd.DatetimeIndex(market.date.unique()).sort_values()
    prior = sessions[sessions < w.dates.min()]
    if train.empty or not train.date.max() <= w.train_end < w.dates.min():
        raise ValueError(f"{w.name}: temporal inversion")
    if w.protocol in ("original", "purged") and (prior > w.train_end).sum() != w.embargo:
        raise ValueError(f"{w.name}: wrong embargo")
    if w.protocol == "recent" and w.train_end != prior[-1]:
        raise ValueError(f"{w.name}: invalid rolling origin")
    if w.protocol == "phase1" and w.train_end != pd.Timestamp("2026-05-31"):
        raise ValueError("Wrong Phase 1 cutoff")
    train = train.merge(features, on=KEY, validate="one_to_one", how="left", indicator=True)
    valid = w.expected.merge(features, on=KEY, validate="one_to_one", how="left", indicator=True)
    if not train._merge.eq("both").all() or not valid._merge.eq("both").all() or {OPEN,CLOSE,"y","r"}.intersection(valid):
        raise ValueError(f"{w.name}: missing or forbidden feature rows")
    train = train.sort_values(KEY)
    valid = valid.sort_values(KEY)
    x, xt = matrices(train, valid, EXTRAS[view])
    target, _ = training_target(train, BASE)
    return x, xt, target, valid[KEY]


def fit_or_load(view: str, w: Window, seed: int, *, reuse=True) -> pd.DataFrame:
    if reuse:
        hit = cached_score(view, w, seed)
        if hit is not None:
            return hit[0]
        try:
            frame, source, _ = legacy(view, w, seed)
        except MissingInput:
            pass
        else:
            commit(cache_path(view, w, seed), frame, raw_signature(view, w, seed, source))
            return frame
    x, xt, target, valid = design(view, w)
    forest = RandomForestRegressor(**RF, random_state=seed)
    predicted = forest.fit(x, target).predict(xt)
    del forest
    frame = normalized(valid.assign(seed=seed, score=predicted), w, (seed,))
    commit(cache_path(view, w, seed), frame, raw_signature(view, w, seed))
    print(f"{w.name} {view} seed {seed} saved", flush=True)
    time.sleep(5)
    return frame


def gate_frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    for path in (EMA, TAIEX):
        if not path.exists():
            raise MissingInput(path)
    index = pd.read_csv(EMA, parse_dates=["date", "source_date"]).set_index("date")
    bars = pd.read_csv(TAIEX, parse_dates=["date"]).set_index("date").sort_index()
    if not index.index.is_unique or not bars.index.is_unique:
        raise ValueError("Duplicate index date")
    absent = pd.DatetimeIndex(dates).unique().difference(index.index)
    if len(absent):
        raise MissingInput(f"{EMA}: {absent.strftime('%Y-%m-%d').tolist()}")
    view = index.loc[pd.DatetimeIndex(dates).unique()].copy()
    if not view.source_date.lt(view.index.to_series()).all():
        raise ValueError("TWII source date must be strictly prior")
    intraday = bars.close.div(bars.open).sub(1).where(bars.open.gt(0) & bars.close.gt(0))
    view["drift"] = view.source_date.map(intraday.rolling(5).mean())
    below, slope, rejection = "taiex_below_ema21", "taiex_ema21_slope", "taiex_ema21_rejection"
    fields = [below, slope, rejection, "drift"]
    if not np.isfinite(view[fields]).all().all():
        raise MissingInput(f"Incomplete TWII features in {EMA} or {TAIEX} on "
                           f"{view.index[~np.isfinite(view[fields]).all(axis=1)].tolist()}")
    if not view[[below, rejection]].isin([0, 1]).all().all():
        raise ValueError("Invalid EMA flags")
    view["alert"] = view[below].eq(1) & ((view[slope].lt(0) & view[rejection].eq(1)) | view.drift.lt(0))
    return view.rename(columns={below: "below"})[["source_date", "below", "alert"]].rename_axis("date").reset_index()


def combine(parts: dict[str, pd.DataFrame], c: Candidate) -> pd.DataFrame:
    columns = ["window", "fold", *SEEDED]
    aligned = [parts[v].set_index(columns).score.sort_index() for v in c.views]
    reference = aligned[0].index
    if not reference.is_unique or any(not reference.equals(s.index) for s in aligned[1:]):
        raise ValueError(f"{c.id}: nonidentical ensemble keys")
    return aligned[0].rename("raw_score").to_frame().assign(
        raw_score=np.mean([s.to_numpy() for s in aligned], axis=0)
    ).reset_index()


def decide_bits(frame: pd.DataFrame, rule: str, gate: pd.DataFrame) -> pd.DataFrame:
    if rule not in {c.rule for c in RULES}:
        raise ValueError(f"Unknown rule {rule}")
    result = frame.reset_index(drop=True).copy()
    threshold = 0.0005 if rule == "base_thr0005" else 0.0
    if rule == "base_alert_floor3":
        alert = result.date.map(gate.set_index("date").alert)
        if alert.isna().any():
            raise ValueError("Missing alert")
        threshold = alert.astype(float) * 0.0005
    result["decision_threshold"] = threshold
    bits = result.raw_score.gt(threshold) if rule != "all_zero" else pd.Series(False, index=result.index)
    if rule in ("base_floor3", "base_alert_floor3"):
        keys = ["date", "seed"] if "seed" in result else ["date"]
        order = result.sort_values([*keys, "raw_score", "stock_id"],
                                   ascending=[True]*len(keys)+[False, True])
        groups = order.groupby(keys)
        if groups.size().lt(3).any():
            raise ValueError("Fewer than three eligible stocks")
        bits |= groups.cumcount().reindex(result.index).lt(3)
    return result.assign(predicted_y=bits.astype(int))


def score_days(pred: pd.DataFrame, truth: pd.DataFrame, w: Window) -> pd.DataFrame:
    prices = {day: g for day, g in truth.groupby("date")}
    group_keys = ["date", "seed"] if "seed" in pred else ["date"]
    rows = []
    for group, frame in pred.groupby(group_keys):
        date = group[0]
        metrics = evaluate_predictions(prices[date], frame)
        rows.append(dict(window=w.name, fold=w.fold, date=date, train_end=w.train_end,
                         seed=group[1] if len(group)>1 else None, n_eval=metrics["n_eval"],
                         n_long=frame.predicted_y.sum(), score=metrics["official_score"]))
    return pd.DataFrame(rows)


def keep_cells(cells: pd.DataFrame, base: pd.DataFrame) -> tuple[str, dict]:
    keys = ["fold", "seed"]
    expected = pd.MultiIndex.from_product([YEARS, E1_SEEDS], names=keys).sort_values()
    for table in (cells, base):
        if not pd.MultiIndex.from_frame(table[keys]).sort_values().equals(expected):
            raise ValueError("Expected exactly 15 matched seed/year cells")
        if not np.isfinite(table.official_score).all():
            raise ValueError("Nonfinite Keep input")
    return decide(cells, base)


@cache
def bootstrap_indices(size, rng_state):
    rng = np.random.default_rng()
    rng.bit_generator.state = json.loads(rng_state)
    starts = rng.integers(size, size=(10000, (size+4)//5, 1))
    idx = ((starts + np.arange(5)) % size).reshape(10000, -1)[:, :size]
    return idx, json.dumps(rng.bit_generator.state)


def paired_blocks(days: pd.DataFrame, ref: pd.DataFrame, w: Window | None) -> dict:
    keys = ["window", "fold", "date"]
    day = days.set_index(keys).sort_index()
    base = ref.set_index(keys).sort_index()
    if not day.index.is_unique or not day.index.equals(base.index) or not day.n_eval.equals(base.n_eval):
        raise ValueError("Paired score manifests differ")
    pool = day.assign(diff=day.score-base.score).reset_index()
    state = json.dumps(np.random.default_rng(42).bit_generator.state)
    draws = []
    means = []
    for _, block in pool.groupby("fold"):
        diff = block["diff"].to_numpy()
        n_eval = block.n_eval.to_numpy()
        idx, state = bootstrap_indices(len(block), state)
        weights = n_eval[idx]
        draws.append(np.sum(diff[idx]*weights, axis=1)/weights.sum(axis=1))
        means.append(np.average(diff, weights=n_eval))
    boot = np.mean(draws, axis=0)
    lo, hi = np.quantile(boot, [.025, .975])
    se = boot.std(ddof=1)
    count = len(pool)
    return dict(paired_mean_delta=np.mean(means), lo95=lo, hi95=hi, block_mean_SE=se,
                paired_total_delta=pool["diff"].sum(), block_total_SE=count*se,
                iid_total_SE=np.sqrt(count)*pool["diff"].std(ddof=1),
                total=day.score.sum(), base_total=base.score.sum(),
                daily_sd=day.score.std(ddof=1), days=count)


def ema_slices(daily, regime):
    deploy = daily.loc[daily.estimand.eq("deploy_first")]
    frame = deploy.merge(regime[["date","below"]], on="date", how="left", validate="many_to_one")
    if frame.below.isna().any():
        raise ValueError("Missing EMA regime")
    return frame.groupby(["candidate_id","below"], as_index=False).agg(
        days=("date","size"), stock_days=("n_eval","sum"),
        mean_score=("score","mean"), mean_delta=("paired_diff","mean"))


def diagnose(scores: pd.DataFrame, truth100: pd.DataFrame, regime: pd.DataFrame):
    """Return grouped lag correlations and EMA scores for the supplied OOF panel."""
    reference = truth100[KEY].copy()
    returns = truth100[CLOSE].div(truth100[OPEN]).sub(1)
    reference["alpha"] = returns-returns.groupby(truth100.date).transform("mean")
    panel = scores.merge(reference, on=KEY, validate="many_to_one").merge(
        regime[["date","below"]], on="date", validate="many_to_one")
    lag_rows, daily = [], []
    for model, rows in panel.groupby("candidate_id"):
        oof = rows.rename(columns={"raw_score":"rf", "below":"bear"}).copy()
        oof["date"] = oof.date.dt.strftime("%Y-%m-%d")
        oof["subject"] = oof.rf
        details, pooled, _ = residual_stats(oof, "subject")
        pooled = pooled.loc[pooled.model.eq("rf")].assign(fold="all")
        by_fold = details.loc[details.model.eq("rf")].groupby(["fold","lag"],as_index=False)[["n","sxx","syy","sxy"]].sum()
        by_fold["corr"] = by_fold.sxy/np.sqrt(by_fold.sxx*by_fold.syy).replace(0,np.nan)
        lag_rows.append(pd.concat([pooled,by_fold]).assign(candidate_id=model))
        realized = truth100.merge(rows[KEY+["predicted_y"]],on=KEY,validate="one_to_one")
        pnl = (2*realized.predicted_y-1)*(realized[CLOSE]-realized[OPEN])/realized[OPEN]
        daily.append(realized.assign(score=pnl).groupby("date",as_index=False).agg(
            score=("score","mean"), n_eval=("stock_id","size")).assign(candidate_id=model))
    days = pd.concat(daily,ignore_index=True)
    ref = days.loc[days.candidate_id.eq(CONTROL.id)].set_index("date").score
    days["paired_diff"] = days.score-days.date.map(ref)
    return pd.concat(lag_rows,ignore_index=True), ema_slices(days.assign(estimand="deploy_first"),regime)


@cache
def window_truth(name):
    w = make_windows_cached()[name]
    market, _ = inputs()
    return w.expected.merge(market[KEY+[OPEN,CLOSE]], on=KEY, validate="one_to_one")


make_windows_cached = cache(make_windows)


def make_panel(ctx, candidate, w, seeds=E1_SEEDS, allow_fit=False):
    if candidate.views:
        parts = {view: normalized(pd.concat([get_score(view,w,s,allow_fit,ctx) for s in seeds]),w,seeds)
                 for view in candidate.views}
        return combine(parts,candidate)
    return w.expected.merge(pd.DataFrame({"seed":seeds}),how="cross").assign(
        window=w.name,fold=w.fold,raw_score=0.0)


def artifact(ctx, relative, data, parents=()):
    signature = {"schema_version":1,"code":dependency_hashes("base"),"packages":packages(),
                 "parents":{p:sha(R/p) for p in parents},
                 "content":digest_frame(data) if isinstance(data,pd.DataFrame) else
                 hashlib.sha256(data.encode()).hexdigest(), "seeds":list(E1_SEEDS), "units":"official score"}
    path = R/relative
    meta_path = path.with_name(path.name+".meta.json")
    if path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if meta["signature"] == signature and meta["sha256"] == sha(path):
                return
        except (ValueError, OSError, KeyError):
            pass
    commit(path,data,signature)


@dataclass
class Evaluation:
    cells: pd.DataFrame
    daily: pd.DataFrame
    predictions: pd.DataFrame
    summary: pd.DataFrame


CELL_COLUMNS = ["candidate_id","fold","seed","official_score","base_official_score","delta","n_eval"]
DAILY_COLUMNS = ["window","fold","date","train_end","candidate_id","estimand","n_eval",
                 "n_long","score","base_score","paired_diff"]
SUMMARY_COLUMNS = ["candidate_id","views","role","protocol",*YEARS,"selection_mean","deploy_mean",
                   "wins","decision","worst_year_diff","paired_mean_delta","lo95","hi95",
                   "win_rate","ir","top3_net_share"]


def evaluate(ctx, candidates, windows, folder, *, seeds=E1_SEEDS, fit_views=(), names=None):
    days, cells, oof = [], [], []
    for w in windows:
        gate = gate_frame(w.dates) if any(c.rule=="base_alert_floor3" for c in candidates) else pd.DataFrame()
        cohort = []
        for candidate in candidates:
            parts = {}
            for view in candidate.views:
                parts[view] = normalized(pd.concat([
                    get_score(view,w,s,view in fit_views,ctx) for s in seeds
                ]),w,seeds)
            panel = (combine(parts,candidate) if parts else
                     make_panel(ctx,candidate,w,seeds))
            replicates = decide_bits(panel,candidate.rule,gate)
            snapshot = panel.groupby(["window","fold",*KEY],as_index=False).raw_score.mean()
            deploy = decide_bits(snapshot,candidate.rule,gate)
            prediction = deploy.assign(candidate_id=candidate.id)
            cohort.append((candidate, replicates, prediction))
        sealed = pd.concat([p.assign(estimand="deploy_first") for _,_,p in cohort] + [
            p.assign(candidate_id=c.id, estimand="seed_first") for c,p,_ in cohort], ignore_index=True)
        parents = [str(cache_path(v,w,s).relative_to(R))
                   for v in sorted({v for c in candidates for v in c.views}) for s in seeds]
        artifact(ctx, f"{folder}/oof/{w.name}.csv.gz", sealed, parents)
        truth = window_truth(w.name)
        for candidate, replicates, prediction in cohort:
            seed_days = score_days(replicates,truth,w)
            deployment = score_days(prediction,truth,w).drop(columns="seed")
            grouped = seed_days.groupby(["window","fold","date","train_end","n_eval"],as_index=False)[["score","n_long"]].mean()
            days.extend([grouped.assign(candidate_id=candidate.id,estimand="seed_first"),
                         deployment.assign(candidate_id=candidate.id,estimand="deploy_first")])
            if w.fold:
                for seed, rows in seed_days.groupby("seed"):
                    cells.append(dict(candidate_id=candidate.id,fold=w.fold,seed=seed,
                                      official_score=np.average(rows.score,weights=rows.n_eval),
                                      n_eval=rows.n_eval.sum()))
            oof.append(prediction)
    daily = pd.concat(days,ignore_index=True) if days else pd.DataFrame(columns=DAILY_COLUMNS)
    match = ["window","fold","date","estimand"]
    if len(daily):
        refs = daily.loc[daily.candidate_id.eq(CONTROL.id),match+["score"]].rename(columns={"score":"base_score"})
        daily = daily.merge(refs,on=match,validate="many_to_one",how="left")
        if daily.base_score.isna().any():
            raise ValueError("Missing baseline daily scores")
        daily["paired_diff"] = daily.score-daily.base_score
    cell_frame = pd.DataFrame(cells)
    summary = []
    if cells:
        refs = cell_frame.loc[cell_frame.candidate_id.eq(CONTROL.id),["fold","seed","official_score"]]
        cell_frame = cell_frame.merge(refs.rename(columns={"official_score":"base_official_score"}),
                                      on=["fold","seed"],validate="many_to_one")
        cell_frame["delta"] = cell_frame.official_score-cell_frame.base_official_score
        for candidate in candidates:
            current = cell_frame.loc[cell_frame.candidate_id.eq(candidate.id)]
            deployments = daily.loc[daily.candidate_id.eq(candidate.id)&daily.estimand.eq("deploy_first")]
            base_days = daily.loc[daily.candidate_id.eq(CONTROL.id)&daily.estimand.eq("deploy_first")]
            boot = paired_blocks(deployments,base_days,None)
            year_scores = current.groupby("fold").official_score.mean().to_dict()
            deploy_mean = np.mean([np.average(g.score,weights=g.n_eval) for _,g in deployments.groupby("fold")])
            status, info = keep_cells(current,refs) if tuple(seeds)==E1_SEEDS else ("初篩",{})
            if candidate.role != "候選":
                status = candidate.role
            points = deployments.score
            total = points.sum()
            top3 = points.nlargest(3).sum()
            sd = points.std(ddof=1)
            summary.append(dict(candidate_id=candidate.id, views=" + ".join(candidate.views),
                                n_views=len(candidate.views), role=candidate.role, protocol=windows[0].protocol,
                                selection_mean=current.official_score.mean(),deploy_mean=deploy_mean,
                                decision=status, wins=info.get("wins"), worst_year_diff=info.get("worst_year_diff"),
                                win_rate=points.gt(0).mean(), ir=np.sqrt(252)*points.mean()/sd if sd>0 else np.nan,
                                top3_net_share=top3/total if abs(total)>=1e-12 else np.nan,
                                top3_numerator=top3, top3_denominator=total, negative_denominator=total<0,
                                **year_scores,**boot))
    else:
        cell_frame = pd.DataFrame(columns=CELL_COLUMNS)
    table = pd.DataFrame(summary) if summary else pd.DataFrame(columns=SUMMARY_COLUMNS)
    names = names or ("cells.csv","daily.csv","cv_summary.csv")
    score_parents = [f"{folder}/oof/{w.name}.csv.gz" for w in windows]
    for filename, data in zip(names,(cell_frame,daily,table)):
        if filename:
            artifact(ctx,f"{folder}/{filename}",data,score_parents)
    return Evaluation(cell_frame,daily,pd.concat(oof,ignore_index=True) if oof else pd.DataFrame(),table)


def live_compare(ctx, candidates, folder, fit_views=()):
    methods = [CONTROL,*candidates]
    w = ctx.windows["live52"]
    output = "live52_daily.csv" if folder=="step2" else None
    live = evaluate(ctx,methods,[w],f"{folder}/live",fit_views=fit_views,names=(None,None,None)).daily
    if output:
        artifact(ctx,f"{folder}/{output}",live,[f"{folder}/live/oof/live52.csv.gz"])
    rows = []
    for (method, estimand), current in live.groupby(["candidate_id","estimand"]):
        reference = live.loc[live.candidate_id.eq(CONTROL.id)&live.estimand.eq(estimand)]
        rows.append(dict(candidate_id=method,estimand=estimand,**paired_blocks(current,reference,w)))
    table = pd.DataFrame(rows)
    path = f"{folder}/live52_paired.csv"
    artifact(ctx,path,table,[f"{folder}/live/oof/live52.csv.gz"])
    ctx.reports.append(("52 日 Live 配對差與標準誤",path,table,[
        "candidate_id","estimand","total","base_total","paired_total_delta","paired_mean_delta",
        "iid_total_SE","block_total_SE","block_mean_SE","daily_sd","days"]))
    return table


def register_cv(ctx, result, folder):
    ctx.originals.append(result.daily)
    ctx.reports.append(("原版 CV 比較",f"{folder}/cv_summary.csv",result.summary,CV_REPORT))


CV_REPORT = ["candidate_id","role",*YEARS,"selection_mean","deploy_mean","paired_mean_delta",
             "lo95","hi95","wins","worst_year_diff","decision"]


def step1(ctx):
    result = evaluate(ctx,RULES,ctx.original(),"step1")
    points = result.summary.set_index("candidate_id").deploy_mean
    np.testing.assert_allclose(points.loc[["base_natural","base_thr0005"]],
                               [0.0009695489349568247,0.0010253207010213706],rtol=0,atol=1e-12)
    regime = gate_frame(pd.DatetimeIndex(result.predictions.date.unique()))
    acf, _ = diagnose(result.predictions.query("candidate_id == 'base_natural'"),ctx.market,regime)
    slices = ema_slices(result.daily,regime)
    for name, table in (("residual_acf",acf),("ema_slices",slices)):
        artifact(ctx,f"step1/{name}.csv",table,["step1/daily.csv"])
        ctx.reports.append((name,f"step1/{name}.csv",table,None))
    register_cv(ctx,result,"step1")
    ctx.trials.extend(c.id for c in RULES if c.role=="候選")
    return result


def step2(ctx):
    future = Candidate("futures",("futures",))
    result = evaluate(ctx,[CONTROL,future],ctx.original(),"step2")
    register_cv(ctx,result,"step2")
    ctx.trials.append(future.id)
    live_compare(ctx,[future],"step2",fit_views=("futures",))
    return result


def step3(ctx):
    passing, screened = [], []
    for view in ("tug","structure"):
        candidate = Candidate(view,(view,))
        screen = evaluate(ctx,[CONTROL,candidate],ctx.original(),f"step3/seed42/{view}",
                          seeds=(42,),fit_views=(view,))
        table = screen.summary.set_index("candidate_id")
        current = table.loc[view]
        delta = current.selection_mean-table.loc[CONTROL.id,"selection_mean"]
        ctx.trials.append(view)
        if delta>0:
            passing.append(candidate)
        screened.append(dict(candidate_id=view, **{y:current[y] for y in YEARS},
                             selection_mean=current.selection_mean,
                             base_mean=table.loc[CONTROL.id,"selection_mean"], delta=delta,
                             status="Passed seed42" if delta>0 else "Dropped at 1-seed screen",
                             cells=3, decision="未執行", live="未執行"))
    views = tuple(c.id for c in passing)
    result = evaluate(ctx,[CONTROL,*passing],ctx.original(),"step3",fit_views=views)
    register_cv(ctx,result,"step3")
    live = live_compare(ctx,passing,"step3",fit_views=views) if passing else pd.DataFrame(
        columns=["candidate_id","estimand","total","base_total","paired_total_delta","paired_mean_delta",
                 "iid_total_SE","block_total_SE","block_mean_SE","daily_sd","days"])
    if not passing:
        artifact(ctx,"step3/live52_paired.csv",live)
    for row in screened:
        if row["candidate_id"] in views:
            row["cells"] = 15
            row["decision"] = result.summary.set_index("candidate_id").loc[row["candidate_id"],"decision"]
            row["live"] = "52 日"
    table = pd.DataFrame(screened)
    artifact(ctx,"step3/screen42.csv",table)
    ctx.reports.append(("兩階段淘汰","step3/screen42.csv",table,None))
    winners = [c.id for c in passing if result.summary.set_index("candidate_id").loc[c.id,"decision"]=="Keep"]
    return result,winners


def step4(ctx, screen):
    _, winners = screen
    views = ["wyckoff","futures",*winners]
    try:
        for w in [*ctx.original(),ctx.windows["live52"]]:
            read_scores("sbl",w,E1_SEEDS)
    except MissingInput as error:
        ctx.errors.append(dict(stage="step4",status="Unavailable: missing CV/Live cache",detail=str(error)))
    else:
        views.append("sbl")
    methods = []
    for n in range(1,min(3,len(views))+1):
        for others in combinations(sorted(views),n):
            members = ("base",*others)
            methods.append(Candidate("mix__"+"__".join(members),members))
    table = pd.DataFrame([dict(candidate_id=c.id,views=" + ".join(c.views), weight=1/len(c.views))
                          for c in methods])
    artifact(ctx,"step4/combinations.csv",table)
    ctx.reports.append(("多視角組件","step4/combinations.csv",table,None))
    ctx.trials.extend(c.id for c in methods)
    result = evaluate(ctx,[CONTROL,*methods],ctx.original(),"step4")
    register_cv(ctx,result,"step4")
    live_compare(ctx,methods,"step4")
    return result


def select_one(original_cells: pd.DataFrame) -> Candidate | None:
    if not original_cells.protocol.eq("original").all():
        raise ValueError("Selection accepts original CV only")
    eligible = original_cells.loc[original_cells.decision.eq("Keep")&original_cells.role.eq("候選")]
    if eligible.empty:
        return None
    champion = eligible.sort_values(["selection_mean","n_views","candidate_id"],
                                    ascending=[False,True,True]).iloc[0]
    name = champion.candidate_id
    rule = name if name in {c.rule for c in RULES} else "base_natural"
    return Candidate(name,tuple(champion.views.split(" + ")),rule)


def deflate_sharpe(ctx, daily, winner):
    history_file = RESULTS/"jianxuan_stage11_part4/daily.csv"
    counts_file = RESULTS/"jianxuan_stage10_audit_stats/comparison_counts.csv"
    reality_file = RESULTS/"jianxuan_stage11_part4/reality_check.csv"
    for path in (history_file,counts_file,reality_file):
        if not path.exists():
            raise MissingInput(path)
    hist = pd.read_csv(history_file,dtype={"period":str},parse_dates=["date"])
    historical = hist.loc[hist.period.isin(YEARS)&hist.model.ne("all_zero")].pivot(
        index="date",columns="model",values="official_score").sort_index()
    current = pd.concat(ctx.originals,ignore_index=True).query("estimand == 'deploy_first'")
    current = current.loc[current.candidate_id.isin(ctx.trials)].pivot(
        index="date",columns="candidate_id",values="score").sort_index()
    if not current.index.equals(historical.index) or len(current)!=724:
        raise ValueError("Incompatible DSR calendars")
    family = pd.concat([current.add_prefix("screen/"),historical.add_prefix("part4/")],axis=1)
    if not np.isfinite(family).all().all():
        raise ValueError("Incomplete DSR series")
    family = family.T.drop_duplicates().T
    family = family.loc[:,family.std(ddof=1).gt(0)]
    var = (family.mean()/family.std(ddof=1)).var(ddof=1)
    trials = len(set(ctx.trials))
    counts = pd.read_csv(counts_file).comparisons.sum()
    names = pd.read_csv(reality_file).m_names.unique()
    if len(names)!=1:
        raise ValueError("Ambiguous historical trial count")
    scores = daily.loc[daily.candidate_id.eq(winner.id)&daily.estimand.eq("deploy_first"),"score"]
    sr = scores.mean()/scores.std(ddof=1) if scores.std(ddof=1)>0 else np.nan
    g,k = skew(scores,bias=False),kurtosis(scores,fisher=False,bias=False)
    denom = 1-g*sr+(k-1)*sr**2/4
    result = []
    for name,m in [("M_screen",trials),("M_hist",trials+int(counts)+5+int(names[0]))]:
        sr_star = (np.sqrt(var)*((1-np.euler_gamma)*norm.ppf(1-1/m)+np.euler_gamma*
                                norm.ppf(1-1/(m*np.e)))) if m>1 else np.nan
        dsr = norm.cdf((sr-sr_star)*np.sqrt(len(scores)-1)/np.sqrt(denom)) if denom>0 else np.nan
        result.append(dict(scenario=name,trials=m,sharpe=sr,variance=var,sr_star=sr_star,dsr=dsr,
                           n_dates=len(scores),candidate_id=winner.id,
                           trial_ids=";".join(sorted(set(ctx.trials))),
                           variance_series=";".join(family.columns),
                           missing_original=";".join(sorted(set(ctx.trials)-set(current.columns))),
                           history_sha256=source_sha(history_file),counts_sha256=source_sha(counts_file),
                           reality_sha256=source_sha(reality_file)))
    return pd.DataFrame(result)


def atr_slices(predictions):
    market, glob = inputs()
    market = market.loc[market.date.lt("2026-01-01")]
    glob = glob.loc[glob.date.lt("2026-01-01")]
    from members.jianxuan.daily.daily_retrain import features_t1
    values = features_t1(market,glob)[KEY+["atr_normalized"]].copy()
    values["rank_atr"] = values.groupby("date").atr_normalized.rank(pct=True,method="average")
    frame = predictions.merge(values[KEY+["rank_atr"]],on=KEY,how="left",validate="many_to_one")
    rows = []
    for model, group in frame.groupby("candidate_id"):
        for name, subset in [("low",group.loc[group.rank_atr.le(.25)]),
                             ("high",group.loc[group.rank_atr.gt(.75)])]:
            rows.append(dict(candidate_id=model,atr=name,n_eval=len(subset),
                             n_long=subset.predicted_y.sum(),long_fraction=subset.predicted_y.mean(),
                             missing=group.rank_atr.isna().sum()))
    return pd.DataFrame(rows)


def recent_coverage(ctx, views):
    rows = []
    for w in ctx.windows.values():
        if w.protocol!="recent":
            continue
        previous_date = ctx.market.sort_values(KEY).groupby("stock_id").date.shift()
        keys = ctx.market[KEY].assign(source_date=previous_date)
        keys = keys.merge(w.expected,on=KEY,validate="one_to_one")
        for view in views:
            features = feature_panel(view,w.protocol)
            cols = ["margin_utilization","daytrade_ratio",*EXTRAS[view]]
            view_rows = keys.merge(features[KEY+cols],on=KEY,validate="one_to_one")
            for column in cols:
                rows.append(dict(window=w.name,date=w.dates[0],view=view,field=column,
                                 source_date_min=view_rows.source_date.min(),source_date_max=view_rows.source_date.max(),
                                 n_eval=len(view_rows),n_available=view_rows[column].notna().sum()))
    return pd.DataFrame(rows)


def observed_report(ctx, protocol, daily):
    path=f"step5/{protocol}_daily.csv"
    if daily.empty:
        return
    deployment = daily.query("estimand == 'deploy_first'").sort_values("date").copy()
    deployment["cumulative"] = deployment.groupby("candidate_id").score.cumsum()
    totals = deployment.groupby("candidate_id",as_index=False).agg(
        days=("date","size"),stock_days=("n_eval","sum"),total=("score","sum"),mean=("score","mean"),
        win_rate=("score",lambda v:v.gt(0).mean()))
    totals.insert(1,"training","逐日重訓" if protocol=="recent" else "2026-05-31")
    ctx.reports.append((f"{protocol} 已觀測，僅診斷",path,totals,None))
    if protocol=="recent":
        wide = deployment.pivot(index=["date","train_end"],columns="candidate_id",values=["score","cumulative"])
        wide.columns = [f"{model} {metric}" for metric,model in wide.columns]
        ctx.reports.append(("近期逐日與累計",path,wide.reset_index(),None))


def step5(ctx, winner: Candidate | None):
    if winner is None:
        artifact(ctx,"step5/status.json",json_text({"status":"no_original_keep"}),["step4/winner.json"])
        return "no_original_keep"
    views = tuple(sorted({"base",*winner.views}))
    candidates = [CONTROL,winner]
    purged = [ctx.windows[f"purged_{y}"] for y in YEARS]
    errors = []

    def blocked(part, error):
        errors.append(f"{part} {error}")
        ctx.errors.append(dict(stage=f"step5/{part}",status="blocked-input",detail=str(error)))

    # Original diagnostics depend solely on the already selected score recipe.
    original = evaluate(ctx,candidates,ctx.original(),"step5/original")
    ctx.reports.append(("冠軍原版 CV", "step5/original/cv_summary.csv", original.summary,
                        [*CV_REPORT,"win_rate","ir","top3_net_share"]))
    diagnostic = [("original",original.predictions)]
    purged_result = d = attribution = None
    try:
        purged_result = evaluate(ctx,candidates,purged,"step5",fit_views=views,
                                 names=("purged_cells.csv","purged_daily.csv","purged_summary.csv"))
        diagnostic.append(("purged",purged_result.predictions))
        ctx.reports.append(("冠軍隔離期確認","step5/purged_summary.csv",purged_result.summary,
                           [*CV_REPORT,"win_rate","ir","top3_net_share"]))
        attribution=atr_slices(purged_result.predictions)
        artifact(ctx,"step5/atr_slices.csv",attribution,["step5/purged_daily.csv"])
        ctx.reports.append(("低／高 ATR 看多比例","step5/atr_slices.csv",attribution,None))
        d = deflate_sharpe(ctx,purged_result.daily,winner)
        artifact(ctx,"step5/dsr.csv",d,["step5/purged_daily.csv"])
        ctx.reports.append(("多重比較 DSR","step5/dsr.csv",d,["scenario","trials","sharpe","dsr"]))
    except MissingInput as error:
        blocked("purged",error)
    lag, slices = [], []
    for protocol, predictions in diagnostic:
        regime = gate_frame(pd.DatetimeIndex(predictions.date.unique()))
        residual, ema = diagnose(predictions,ctx.market,regime)
        lag.append(residual.assign(protocol=protocol))
        slices.append(ema.assign(protocol=protocol))
    for name, pieces in (("residual_acf",lag),("ema_slices",slices)):
        result = pd.concat(pieces,ignore_index=True)
        path=f"step5/{name}.csv"
        artifact(ctx,path,result)
        ctx.reports.append((name,path,result,None))

    for protocol in ("phase1","recent"):
        windows=[w for w in ctx.windows.values() if w.protocol==protocol]
        pieces=[]
        for w in windows:
            try:
                pieces.append(evaluate(ctx,[*candidates,ZERO],[w],"step5",fit_views=views,
                                       names=(None,None,None)).daily)
            except MissingInput as error:
                blocked(w.name,error)
        if pieces:
            daily=pd.concat(pieces,ignore_index=True).sort_values("date")
            daily["cumulative"] = daily.groupby(["candidate_id","estimand"]).score.cumsum()
            artifact(ctx,f"step5/{protocol}_daily.csv",daily,
                     [f"step5/oof/{w.name}.csv.gz" for w in windows
                      if w.name in set(daily.window)])
            if len(pieces)==len(windows):
                observed_report(ctx,protocol,daily)
        if len(pieces)!=len(windows):
            if pieces:
                ctx.reports.append((f"{protocol} 已完成日期的部分結果",
                                    f"step5/{protocol}_daily.csv",
                                    daily.query("estimand == 'deploy_first'"),
                                    ["date","train_end","candidate_id","n_eval","score"]))
            absent=[w.name for w in windows if not pieces or w.name not in set(daily.window)]
            ctx.reports.append((f"{protocol} 已觀測，僅診斷",None,
                               pd.DataFrame({"window":absent,"status":"未執行"}),None))
        if protocol=="recent":
            try:
                covered = recent_coverage(ctx,views)
                artifact(ctx,"step5/recent_coverage.csv",covered)
                ctx.reports.append(("近期特徵來源日與涵蓋","step5/recent_coverage.csv",
                                    covered.groupby(["date","view"],as_index=False).agg(
                                        source_date_min=("source_date_min","min"),
                                        source_date_max=("source_date_max","max"),
                                        minimum_available=("n_available","min")),None))
            except MissingInput as error:
                blocked("recent_coverage",error)

    status = "blocked-input" if errors else "complete"
    artifact(ctx,"step5/status.json",json_text(dict(status=status,winner=winner.id,errors=errors)),
             ["step4/winner.json"])
    if errors:
        ctx.verdict=f"暫緩判定｜{winner.id}｜"+"；".join(errors)
    else:
        row = purged_result.summary.set_index("candidate_id").loc[winner.id]
        fractions = attribution.loc[attribution.candidate_id.eq(winner.id)].set_index("atr").long_fraction
        dsr = d.set_index("scenario").loc["M_hist","dsr"]
        criteria = {"purged Keep":row.decision=="Keep","95% CI 下界 > 0":row.lo95>0,
                    "歷史 DSR > 0.95":dsr>.95,"低 ATR 做多比例 > 高 ATR":fractions.low>fractions.high}
        failures=[label for label, passed in criteria.items() if not passed]
        if failures:
            ctx.verdict=f"維持現用 base RF｜{winner.id}｜未過 "+ "、".join(failures)
        else:
            ctx.verdict=(f"建議列入升級候選｜{winner.id}｜Δ {row.paired_mean_delta:.8f}，"
                         f"95% CI [{row.lo95:.8f}, {row.hi95:.8f}]，DSR {dsr:.8f}，"
                         f"低／高 ATR {fractions.low:.8f}/{fractions.high:.8f}")
    return status


LABELS = {"candidate_id":"方法","role":"角色","protocol":"協定","selection_mean":"逐種子三年均分",
          "deploy_mean":"部署三年均分","paired_mean_delta":"配對日均差","lo95":"95% CI 下界",
          "hi95":"95% CI 上界","wins":"勝格 /15","worst_year_diff":"最差年差","decision":"判定",
          "estimand":"估計口徑","total":"總分","base_total":"基準總分","paired_total_delta":"配對總差",
          "iid_total_SE":"IID 總差 SE","block_total_SE":"區塊總差 SE","block_mean_SE":"區塊日均 SE",
          "daily_sd":"模型日分數 SD","days":"日數","stock_days":"股日數","n_eval":"股日數",
          "base_mean":"同種子基準均分","delta":"差","status":"狀態","cells":"完成格數","live":"歷史實戰",
          "views":"組件","weight":"每組件權重","mean":"日均","win_rate":"勝率","ir":"年化 IR",
          "top3_net_share":"前三日占比","training":"訓練截止","below":"低於 EMA21",
          "mean_score":"日均分","mean_delta":"對基準差","fold":"年度","lag":"落後交易日",
          "corr":"自相關","n":"配對數","atr":"ATR 組別","long_fraction":"看多比例",
          "scenario":"情境","trials":"試驗數","sharpe":"日 Sharpe","dsr":"DSR",
          "date":"日期","train_end":"訓練截止","window":"窗口","n_long":"填 1 股日數","missing":"缺值股日數"}


def markdown(table, columns=None):
    table = table if columns is None else table.reindex(columns=columns)
    def display(x):
        if pd.isna(x):
            return "未執行／無法估計"
        if isinstance(x,(float,np.floating)):
            return f"{x:.8f}"
        return str(x).replace("|","\\|").replace("\n"," ")
    lines = ["| "+" | ".join(LABELS.get(c,c) for c in table.columns)+" |",
             "| "+" | ".join("---" for _ in table.columns)+" |"]
    lines.extend("| "+" | ".join(map(display,row))+" |" for row in table.itertuples(index=False,name=None))
    return "\n".join(lines)


def write_report(ctx) -> Path:
    fits = [t for t in ctx.timings if t["kind"]=="fit"]
    sections = ["# MacBook Air 隨機森林快篩",
                "## 執行範圍",
                f"BLAS 單執行緒，RF n_jobs=3。實際擬合 {len(fits)} 次，"
                f"本輪唯一重用記錄 {len(ctx.timings)-len(fits)} 筆，"
                f"擬合與輸出耗時 {sum(t['fit_seconds'] for t in fits):.1f} 秒，"
                f"固定休息 {sum(t['sleep_seconds'] for t in fits)} 秒。",
                "歷史來源時間戳及修訂版本的核驗範圍見來源表。"
                " [來源快照](sources.csv) · [耗時](timings.csv) · [資料截止與試驗登記](run_manifest.json)",
                markdown(pd.DataFrame([dict(window=w.name,train_end=w.train_end,date=w.dates.min())
                                       for w in ctx.windows.values() if w.fold])),
                "估計口徑 seed_first 表示逐種子判方向再平均得分。deploy_first 表示平均連續分數後判方向。"
                "配對 SE 使用候選減基準的日差值。逐方法 CI 採五交易日區塊。"]
    if ctx.winner:
        sections.append(f"唯一冠軍為 {ctx.winner.id}。原版三年逐種子分數排序，"
                        "同分優先較少組件，再依 ID 排序。[鎖定紀錄](step4/winner.json)")
    for title,path,table,columns in ctx.reports:
        title={"residual_acf":"OOF 殘差自相關","ema_slices":"EMA21 分組平均日分"}.get(title,title)
        if table.empty:
            body = "未執行。"
        else:
            body = markdown(table,columns)
        sections.extend([f"## {title}",body+(f"\n\n[完整資料]({path})" if path else "")])
    if ctx.winner is None:
        sections.extend(["## 冠軍確認與已觀測視窗","未執行。 [狀態](step5/status.json)"])
    if ctx.errors:
        sections.extend(["## 資料缺口",markdown(pd.DataFrame(ctx.errors))])
    sections.extend(["## 最終建議",ctx.verdict])
    artifact(ctx,"summary_report.md","\n\n".join(sections)+"\n")
    return R/"summary_report.md"


def run_screen():
    market, glob = inputs()
    ctx = Context(market,glob,make_windows_cached())
    started = datetime.now(timezone.utc).isoformat()
    for w in ctx.windows.values():
        artifact(ctx,f"calendar/{w.name}.csv",w.expected)
    try:
        rule=step1(ctx)
        futures=step2(ctx)
        screen=step3(ctx)
        mixed=step4(ctx,screen)
        ranked = pd.concat([e.summary for e in (rule,futures,screen[0],mixed)],ignore_index=True)
        ctx.winner = select_one(ranked)
        rank_rows = ranked.loc[ranked.role.eq("候選"),
                               ["candidate_id","selection_mean","n_views","decision"]].copy()
        rank_rows["selection_status"] = np.where(rank_rows.decision.eq("Keep"),"未獲最高排名","Keep 未通過")
        if ctx.winner:
            rank_rows.loc[rank_rows.candidate_id.eq(ctx.winner.id),"selection_status"]="冠軍"
        details = {"winner":asdict(ctx.winner) if ctx.winner else None,
                   "locked_at":datetime.now(timezone.utc).isoformat(),
                   "ordering":["selection_mean desc","n_views asc","candidate_id asc"],
                   "candidates":rank_rows.to_dict("records")}
        artifact(ctx,"step4/winner.json",json_text(details),
                 [f"step{i}/cv_summary.csv" for i in range(1,5)])
        step5(ctx,ctx.winner)
    except (FileNotFoundError, ValueError) as exc:
        ctx.errors.append(dict(stage="run",status="blocked-input" if isinstance(exc,MissingInput)
                               else "invalid-input",detail=str(exc)))
        ctx.verdict=f"暫緩判定｜{exc}"
        raise
    finally:
        artifact(ctx,"run_manifest.json",json_text(dict(started=started,rf=RF,seeds=E1_SEEDS,
            packages=packages(),trial_ids=ctx.trials,
            windows={w.name:{"train_start":w.train_start,"train_end":w.train_end,"embargo":w.embargo,
                             "first":w.dates.min(),"last":w.dates.max(),"keys":digest_frame(w.expected)}
                     for w in ctx.windows.values()})))
        for name,records,columns in [
            ("sources",ctx.sources,["view","window","seed","path","filter","hash","reuse_status"]),
            ("timings",ctx.timings,["view","window","seed","kind","fit_seconds","sleep_seconds"]),
            ("errors",ctx.errors,["stage","status","detail"])]:
            artifact(ctx,f"{name}.csv",pd.DataFrame(records,columns=columns))
        print(write_report(ctx),flush=True)


def supervise():
    R.mkdir(parents=True,exist_ok=True)
    with (R/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while production_busy():
            time.sleep(1)
        child = subprocess.Popen([sys.executable,"-u","-m",__spec__.name,"--worker",str(lock.fileno())],
                                 cwd=ROOT,start_new_session=True,pass_fds=(lock.fileno(),))
        paused=False
        try:
            while child.poll() is None:
                busy=production_busy()
                if busy!=paused:
                    try:
                        os.killpg(child.pid,signal.SIGSTOP if busy else signal.SIGCONT)
                    except ProcessLookupError:
                        return child.wait()
                    paused=busy
                time.sleep(1)
            return child.returncode
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the five-step Mac RF screen with three RF threads and resumable score caches.",
        epilog="Logs and reports belong under results/jianxuan_stage11_mac_screen/.",
    )
    parser.add_argument("--worker", type=int, metavar="LOCK_FD", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is not None:
        if not os.path.samestat(os.fstat(args.worker), (R/"run.lock").stat()):
            raise SystemExit("Worker requires the inherited run lock")
        run_screen()
        return 0
    return supervise()


if __name__ == "__main__":
    sys.exit(main())
