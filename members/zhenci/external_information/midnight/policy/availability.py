"""Point-in-time rules for new external inputs only."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

TAIPEI = ZoneInfo("Asia/Taipei")


def utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("An explicit timezone is required")
    return value.astimezone(UTC)


def cutoff(target: date) -> datetime:
    return datetime.combine(target, time(0, 0), tzinfo=TAIPEI)


def validate_run(target: date, run_at: datetime, mode: str) -> None:
    now = utc(run_at)
    boundary = utc(cutoff(target))
    deadline = utc(datetime.combine(target, time(9, 0), tzinfo=TAIPEI))
    if mode == "live" and not boundary <= now < deadline:
        raise ValueError("Live audit must run from 00:00 until before 09:00 Taipei on the target date")
    if mode == "observe" and not boundary > now:
        raise ValueError("A pre-midnight observation must complete before the cutoff")
    if mode not in {"live", "replay", "observe"}:
        raise ValueError("Unknown run mode")


@dataclass(frozen=True)
class Evidence:
    canonical_id: str
    version_hash: str
    available_at: datetime
    source: str


def availability(target: date, canonical_id: str, version_hash: str,
                 event_end: datetime, proof: Evidence | None, *, documented_late=False) -> str:
    boundary = utc(cutoff(target))
    end = utc(event_end)
    if end >= boundary or documented_late:
        return "known_late"
    if proof is None or (proof.canonical_id, proof.version_hash) != (canonical_id, version_hash):
        return "unverified_timing_or_version"
    observed = utc(proof.available_at)
    if not end <= observed < boundary:
        return "unverified_timing_or_version"
    return "known_eligible"
