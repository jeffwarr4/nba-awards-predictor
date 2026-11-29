"""Simulate the 2026 MLB failure (Pete Crow-Armstrong off every board) on the live NBA board. Run by hand, from the
repo root (it fetches Basketball-Reference once and ESPN, so it isn't part of pytest):

    python -m tests.replay_pca --outdir <scratch>

Basketball-Reference only serves season-to-date pages, so there's no week replay; "last week" is simulated by
moving the schedule's stats_through back a week. Production code has no test hooks; this monkeypatches.
  (a1) stale site: last week's run, then this week's run where the schedule *and* stats are still last week's.
       The run takes the no-new-games skip, which must FAIL against ESPN's scoreboard.
  (a2) stale stats page: last week's run, then this week's run where the schedule moved on but the stats are
       identical (last week's stats fed in as this week's). Must FAIL on the unchanged stats.
  (b)  join miss: the model's No. 1 loses his standings row (as a team-code mismatch would do). Seeded with the
       repo's board and last week's snapshot, so he was on last week's board. Must FAIL and name him.
Exit code 0 only if all three FAILed.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import config
from src import predict_current as pc
from src.checks import run_checks

STANDINGS = ["W", "L", "team_gp", "team_win_pct", "srs", "conference", "conf_rank"]


def fails(report: dict) -> list:
    return [m["text"] for c in report["checks"] for m in c["messages"] if m["level"] == "FAIL"]


def show(title: str, report: dict) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}\n{run_checks.to_markdown(report)}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    season = config.SEASON_END_YEAR

    # One fetch of each live source, reused by every run below
    first, through = pc.season_dates(season)
    players = pc.season_players(season, cache=False)
    last_week = through - timedelta(days=7)
    real_dates, real_players = pc.season_dates, pc.season_players
    pc.season_players = lambda *args, **kw: players.copy()
    ok = True

    def scored_run(outdir: Path, stats_through) -> None:
        pc.season_dates = lambda s: (first, stats_through)
        pc.run(season, outdir, publish=False, force=False, checks=True)

    try:
        # (a1) the whole site is a week stale: the run takes the no-new-games skip
        d = a.outdir / "a1_stale_site"
        shutil.rmtree(d, ignore_errors=True)
        scored_run(d, last_week)                          # last week's real run
        try:
            scored_run(d, last_week)                      # this week: schedule and stats unchanged -> skip path
        except SystemExit:
            pass                                          # the skip (exit 0) or its FAIL (exit 1)
        path = d / "checks" / "checks_latest.json"        # written by the skip check only on a FAIL
        import json
        report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status": "PASS", "checks": []}
        show(f"(a1) STALE SITE: this week's run still says stats through {last_week} (ESPN knows better)", report)
        ok &= report["status"] == "FAIL" and any(last_week.isoformat() in t for t in fails(report))

        # (a2) the schedule moved on, the stats page didn't: last week's stats fed in as this week's
        d = a.outdir / "a2_stale_stats"
        shutil.rmtree(d, ignore_errors=True)
        scored_run(d, last_week)                          # last week's real run
        scored_run(d, through)                            # this week: new stats_through, identical stats
        report = run_checks.run(d)
        show(f"(a2) STALE STATS: this week's run (through {through}) got last week's stats", report)
        ok &= report["status"] == "FAIL" and any("unchanged" in t for t in fails(report))

        # (b) join miss on the current No. 1
        d = a.outdir / "b_join_miss"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        live = config.PREDICTIONS / str(season)
        for f in ("board_mvp_latest.csv", ".prev_board_mvp.csv"):
            shutil.copy(live / f, d / f)
        top = pc.score(players).iloc[0]
        print(f"\nForcing a standings join miss for the model's No. 1: {top['player_name']} ({top['team']})")
        broken = players.copy()
        broken.loc[broken["player_id"] == top["player_id"], STANDINGS] = None
        pc.season_players = lambda *args, **kw: broken.copy()
        pc.season_dates = lambda s: (first, through)
        pc.run(season, d, publish=False, force=True, checks=True)
        report = run_checks.run(d)
        show(f"(b) JOIN MISS: {top['player_name']} dropped by a failed standings join", report)
        ok &= report["status"] == "FAIL" and any(top["player_name"] in t for t in fails(report))
    finally:
        pc.season_dates, pc.season_players = real_dates, real_players

    print(f"\nPCA simulation: {'all three FAILED as they should' if ok else 'NOT CAUGHT'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
