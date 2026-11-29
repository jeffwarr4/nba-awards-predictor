"""Freshness check. Run from the repo root: python -m pytest tests/"""

from datetime import date

from src.checks.freshness import check, last_completed_date

FINAL, PRE, PPD = "STATUS_FINAL", "STATUS_SCHEDULED", "STATUS_POSTPONED"


def board_days(days: dict):
    """fetch() stub: {date: [status, ...]} of regular-season games."""
    return lambda d: [(s, 2) for s in days.get(d, [])]


def inputs(through="2026-11-27", sha="abc", previous=None):
    return {"stats_through": through, "stats_sha256": sha, "previous_run": previous}


def levels(res, level):
    return [m["text"] for m in res.messages if m["level"] == level]


def test_last_completed_date_skips_unfinished_and_empty_days():
    days = {date(2026, 11, 28): [PRE, PRE], date(2026, 11, 27): [FINAL, FINAL, PPD], date(2026, 11, 26): []}
    assert last_completed_date(date(2026, 11, 28), board_days(days), 14) == date(2026, 11, 27)


def test_all_star_break_lookback():
    days = {date(2027, 2, 12): [FINAL]}
    assert last_completed_date(date(2027, 2, 20), board_days(days), 14) == date(2027, 2, 12)
    assert last_completed_date(date(2027, 2, 20), board_days(days), 5) is None


def test_preseason_games_dont_count():
    fetch = lambda d: [(FINAL, 1)] if d == date(2026, 10, 15) else []
    assert last_completed_date(date(2026, 10, 16), fetch, 3) is None


def test_lag_boundary():
    assert check(inputs("2026-11-26"), date(2026, 11, 28), 1, date(2026, 11, 27)).status == "PASS"
    res = check(inputs("2026-11-25"), date(2026, 11, 28), 1, date(2026, 11, 27))
    assert res.status == "FAIL" and "through 2026-11-25" in levels(res, "FAIL")[0]


def test_unchanged_stats_after_new_games_fails():
    prev = {"stats_through": "2026-11-20", "stats_sha256": "abc", "updated_utc": "2026-11-21 15:19"}
    res = check(inputs(previous=prev), date(2026, 11, 28), 1, date(2026, 11, 27))
    assert res.status == "FAIL" and "unchanged since the last run" in levels(res, "FAIL")[0]


def test_unchanged_stats_with_no_new_games_is_info():
    prev = {"stats_through": "2026-11-27", "stats_sha256": "abc", "updated_utc": "2026-11-28 15:19"}
    res = check(inputs(previous=prev), date(2026, 11, 28), 1, date(2026, 11, 27))
    assert res.status == "PASS" and levels(res, "INFO")


def test_scoreboard_down_warns_never_fails():
    res = check(inputs("2026-11-15"), date(2026, 11, 28), 1, None, "HTTP 503", fallback_max_days=5)
    assert res.status == "WARN" and len(levels(res, "WARN")) == 2
    assert check(inputs("2026-11-27"), date(2026, 11, 28), 1, None, "HTTP 503").status == "WARN"


def test_crosscheck():
    games = [("A", 21, 20), ("B", 21, 20), ("C", 20, 20)]
    res = check(inputs(), date(2026, 11, 28), 1, date(2026, 11, 27), leader_games=games)
    assert res.status == "WARN" and "2 of 3 leaders" in levels(res, "WARN")[0]
