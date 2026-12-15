"""Frequency definitions for testing against completeness-verified event data."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from policy.availability import cutoff, utc


@dataclass(frozen=True)
class Announcement:
    stock_id: str
    event_id: str
    public_at: datetime
    version_hash: str
    version_known_at: datetime
    corrects_event_id: str | None = None


def count_windows(stock_id: str, target: date, events: list[Announcement],
                  complete_windows: set[int]) -> dict:
    """Coverage flags must be established externally for the exact stock and cutoff."""
    end = utc(cutoff(target))
    known = {}
    unsafe_at = []
    for event in events:
        if event.stock_id != stock_id:
            continue
        posted = utc(event.public_at)
        if posted >= end:
            continue
        if not posted <= utc(event.version_known_at) < end:
            unsafe_at.append((posted, event.event_id))
            continue
        existing = known.get(event.event_id)
        if not event.event_id or (existing and existing != (posted, event.version_hash, event.corrects_event_id)):
            unsafe_at.append((min(existing[0], posted) if existing else posted, None))
        else:
            known[event.event_id] = (posted, event.version_hash, event.corrects_event_id)
    results = {}
    for days in (1, 3, 5):
        start = end - timedelta(days=days)
        complete = days in complete_windows and not any(
            at >= start and (identity not in known or known[identity][0] != at) for at, identity in unsafe_at)
        results[f"mops_count_{days}d"] = sum(start <= posted for posted, _, _ in known.values()) if complete else None
        results[f"mops_missing_{days}d"] = int(not complete)
    return results
