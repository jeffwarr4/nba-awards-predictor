"""
Score the live NBA season and write the weekly MVP board.

Pipeline
1. Every player's season-to-date per-game stats + team record from Basketball-Reference
   (src/nba_common.season_players, the same table builder training uses; live pages, no cache).
2. Week = 7-day blocks from opening night; stats_through = last date with completed games
   (Basketball-Reference schedule pages).
3. Eligibility: ≥ MIN_TEAM_GAME_SHARE of his team's games, ≥ MIN_MINUTES per game, and still
   able to reach ELIGIBLE_GAMES (65-game rule; Basketball-Reference's G undercounts, so 62).
4. Games played projected to an 82-game pace; every other feature is a per-game average.
5. Score with models/nba_mvp_ridge_np.json + the team blend (0.70 ridge, 0.20 win%, 0.10 conf rank),
   min-max'd over the eligible pool. docs/nba-2026-evaluation-and-plan.md has the backtest.

Outputs
  predictions/{season}/...           see src/publish/board.py
  data/processed/outputs/            legacy Google Sheet feed (unchanged columns): model_all_candidates.csv,
                                     web_current_top10.csv, web_meta.csv → src/publish/build_canva_flat_nba.py,
                                     publish_pages.py → GitHub Pages

Exits 0 without writing when there are no completed games yet, or none since the last board
(before opening night, after the regular season). In Actions it sets the step output skipped=true.

Run:
    python -m src.predict_current
    python -m src.predict_current --outdir <scratch> --no-publish   # board CSVs only, elsewhere
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import (
    ELIGIBLE_GAMES, LEGACY_OUT_DIR, MIN_MINUTES, MIN_TEAM_GAME_SHARE,
    MODEL_PATH, PREDICTIONS, SEASON_END_YEAR, SEASON_GAMES, TOP_N,
)
from config import CHECKS_DIRNAME, EXCLUDE_PLAYERS
from src.checks.exclusions import ExclusionLog
from src.data.bbref import fetch_html, parse_table
from src.data.normalize_voting_seed import normalize_name_to_key
from src.model.mvp_models import minmax
from src.nba_common import season_players
from src.publish.board import BOARD_COLS, headshot_key, publish_board, publish_checked, season_week

MONTHS = ["october", "november", "december", "january", "february", "march", "april"]

# Legacy feed (Google Sheet IMPORTDATA of GitHub Pages). Column order is a contract.
LEGACY_TOP10_COLS = [
    "season", "season_end_year", "rank", "player_key", "player_name", "team",
    "mvp_score", "ridge_pred_vote_share", "team_win_pct", "team_conf_rank", "team_conference",
    "pts", "trb", "ast", "stl", "blk", "games_played", "rank_delta", "mover_label", "last_updated_utc",
]
LEGACY_ALL_COLS = [
    "season", "season_end_year", "player_name", "team", "games_played", "minutes_played", "pts", "trb", "ast",
    "stl", "blk", "fg_pct", "fg3_pct", "ft_pct", "player_key", "last_updated_utc", "team_name_lookup",
    "team_win_pct", "team_conf_rank", "team_conference", "ridge_pred_vote_share", "mvp_score", "mvp_rank", "mvp_tier",
]
TEAM_NAMES = {
    "ATL": "Hawks", "BOS": "Celtics", "BKN": "Nets", "CHA": "Hornets", "CHI": "Bulls", "CLE": "Cavaliers",
    "DAL": "Mavericks", "DEN": "Nuggets", "DET": "Pistons", "GSW": "Warriors", "HOU": "Rockets", "IND": "Pacers",
    "LAC": "Clippers", "LAL": "Lakers", "MEM": "Grizzlies", "MIA": "Heat", "MIL": "Bucks", "MIN": "Timberwolves",
    "NOP": "Pelicans", "NYK": "Knicks", "OKC": "Thunder", "ORL": "Magic", "PHI": "76ers", "PHX": "Suns",
    "POR": "Trail Blazers", "SAC": "Kings", "SAS": "Spurs", "TOR": "Raptors", "UTA": "Jazz", "WAS": "Wizards",
}


# ------------------------
# Schedule
# ------------------------
def season_dates(season: int) -> tuple[date | None, date | None]:
    """(opening night, last date with a completed game), from the monthly schedule pages."""
    first = through = None
    for month in MONTHS:
        try:
            rows = parse_table(fetch_html(f"/leagues/NBA_{season}_games-{month}.html", cache=False), "schedule")
        except requests.HTTPError:
            break   # month page not published yet
        days = [(datetime.strptime(r["date_game"], "%a, %b %d, %Y").date(), bool(r.get("home_pts")))
                for r in rows if r.get("date_game")]
        if days and first is None:
            first = min(d for d, _ in days)
        done = [d for d, played in days if played]
        if not done:
            break
        through = max(done)
    return first, through


# ------------------------
# Scoring
# ------------------------
def eligible(df: pd.DataFrame) -> pd.Series:
    share = df["g"] / df["team_gp"].replace(0, np.nan)
    can_reach = df["g"] + (SEASON_GAMES - df["team_gp"]) >= ELIGIBLE_GAMES
    return (share >= MIN_TEAM_GAME_SHARE) & (df["mp"] >= MIN_MINUTES) & can_reach


def filter_eligible(players: pd.DataFrame, log: ExclusionLog) -> pd.DataFrame:
    """eligible(), one rule at a time, so every dropped player is logged with the rule that dropped him
    (src/checks/exclusions.py). Rules that aren't in config (a join miss, missing stats) are unconfigured."""
    df = players.assign(player_key=[headshot_key(n, t) for n, t in zip(players["player_name"], players["team"].fillna(""))])
    df = log.drop(df, ~df["player_id"].isin(list(EXCLUDE_PLAYERS)), "manual", "EXCLUDE_PLAYERS")
    df = log.drop(df, df["team_gp"].notna(), "team_record_join_miss",
                  "no standings row for his team (team_bbref join)", None, configured=False)
    df = log.drop(df, df["team_gp"].gt(0), "zero_team_games", "team_gp is 0", None, configured=False)
    df = log.drop(df, df["g"].notna() & df["mp"].notna(), "missing_stats", "games or minutes blank", None,
                  configured=False)
    df = log.drop(df, df["g"] / df["team_gp"] >= MIN_TEAM_GAME_SHARE, "min_team_game_share", "MIN_TEAM_GAME_SHARE",
                  MIN_TEAM_GAME_SHARE)
    df = log.drop(df, df["mp"] >= MIN_MINUTES, "min_minutes", "MIN_MINUTES", MIN_MINUTES)
    df = log.drop(df, df["g"] + (SEASON_GAMES - df["team_gp"]) >= ELIGIBLE_GAMES, "cannot_reach_games",
                  "ELIGIBLE_GAMES (can still reach)", ELIGIBLE_GAMES)
    # Same players as eligible(): the log must explain every drop, not change who's eligible
    assert set(df.index) == set(players.index[eligible(players)]), "filter_eligible disagrees with eligible()"
    return df


def score(players: pd.DataFrame, log: ExclusionLog | None = None) -> pd.DataFrame:
    """Eligible players, ranked: ridge_pred_vote_share (pace-projected games), mvp_score, mvp_rank.
    Every player dropped is recorded in `log`."""
    payload = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    df = filter_eligible(players, log if log is not None else ExclusionLog()).copy()
    if df.empty:
        return df
    live = pd.DataFrame({
        "games_played": (df["g"] * SEASON_GAMES / df["team_gp"]).clip(upper=SEASON_GAMES),   # 82-game pace
        "minutes_played": df["mp"],
        **{c: df[c] for c in ("pts", "trb", "ast", "stl", "blk")},
        **{c: df[c].fillna(0.0) for c in ("fg_pct", "fg3_pct", "ft_pct")},
    })
    X = (live[payload["features"]].to_numpy(float) - np.array(payload["x_mean"])) / np.array(payload["x_std"])
    df["ridge_pred_vote_share"] = np.c_[np.ones(len(X)), X] @ np.array(payload["intercept_and_weights"])
    df["mvp_score"] = (0.70 * minmax(df["ridge_pred_vote_share"])
                       + 0.20 * minmax(df["team_win_pct"].fillna(0.5))
                       + 0.10 * minmax(-df["conf_rank"].fillna(8)))
    df = df.sort_values("mvp_score", ascending=False).reset_index(drop=True)
    df["mvp_rank"] = np.arange(1, len(df) + 1)
    return df


# ------------------------
# Legacy feed
# ------------------------
def write_legacy(scored: pd.DataFrame, board: pd.DataFrame, season: int, week: int) -> None:
    """model_all_candidates.csv, web_current_top10.csv, web_meta.csv with the old columns and
    old-style player_key (first_last, hyphens dropped). mover_label follows the board's movement."""
    LEGACY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    label = f"{season - 1}-{str(season)[-2:]}"
    d = scored.copy()
    d["season"], d["season_end_year"] = label, season
    d["games_played"], d["minutes_played"] = d["g"].astype(int), d["mp"]
    d["player_key"] = d["player_name"].map(normalize_name_to_key)
    d["last_updated_utc"] = now
    d["team_name_lookup"] = d["team"].map(TEAM_NAMES)
    d["team_conf_rank"], d["team_conference"] = d["conf_rank"], d["conference"]
    d["mvp_tier"] = pd.cut(d["mvp_rank"], [0, 3, 5, 10, np.inf], labels=["Top 3", "Top 5", "6-10", "Outside"])
    d[LEGACY_ALL_COLS].to_csv(LEGACY_OUT_DIR / "model_all_candidates.csv", index=False, encoding="utf-8-sig")

    top = d.head(TOP_N).copy()
    top["rank"] = top["mvp_rank"]
    moves = board.head(TOP_N)
    top["rank_delta"] = pd.to_numeric(moves["rank_delta"], errors="coerce").to_numpy()
    top["mover_label"] = moves["movement"].replace({"–": "—"}).to_numpy()   # the Sheet expects an em dash
    top[LEGACY_TOP10_COLS].to_csv(LEGACY_OUT_DIR / "web_current_top10.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame([{
        "season": label, "season_end_year": season,
        "week_label_current": f"Week {week}", "week_label_prior": f"Week {week - 1}" if week > 1 else "",
        "last_updated_utc": now, "model_version": "ridge_np_v2_hybrid_team",
        "notes": "Ridge (numpy) predicts vote_share; blended with team win% + conf rank. Basketball-Reference stats.",
    }]).to_csv(LEGACY_OUT_DIR / "web_meta.csv", index=False, encoding="utf-8-sig")
    print(f"Legacy feed -> {LEGACY_OUT_DIR}")


# ------------------------
# Main
# ------------------------
def _skip(reason: str) -> None:
    print(f"[SKIP] {reason}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("skipped=true\n")
    raise SystemExit(0)


def feed_fingerprint(players: pd.DataFrame) -> dict:
    """What the freshness check compares between runs: rows, player-games, a hash of the scored inputs."""
    cols = ["player_id", "g", "mp", "pts", "trb", "ast", "stl", "blk", "fg_pct", "fg3_pct", "ft_pct", "W", "L"]
    t = players[cols].sort_values("player_id").round(4)
    return {"rows": int(len(players)), "player_games": int(pd.to_numeric(players["g"], errors="coerce").sum()),
            "stats_sha256": hashlib.sha256(t.to_csv(index=False).encode()).hexdigest()}


def write_check_inputs(outdir: Path, scored: pd.DataFrame, log: ExclusionLog, info: dict, season: int,
                       week: int, through: date, updated_utc: str) -> None:
    """checks/: pool_latest.csv (every eligible player, ranked), exclusions_latest.csv, inputs_latest.json.
    inputs_latest.json keeps the previous run's fingerprint (`previous_run`) for the unchanged-data check."""
    cdir = outdir / CHECKS_DIRNAME
    cdir.mkdir(parents=True, exist_ok=True)
    pool = scored.rename(columns={"mvp_rank": "rank", "pos": "position", "g": "games", "team_gp": "team_games",
                                  "mvp_score": "model_score"})
    pool[["rank", "player_id", "player_key", "player_name", "team", "position", "games", "team_games",
          "model_score"]].to_csv(cdir / "pool_latest.csv", index=False)
    excl = log.frame()
    excl.to_csv(cdir / "exclusions_latest.csv", index=False)
    path = cdir / "inputs_latest.json"
    previous = None
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        previous = {k: old.get(k) for k in ("week", "stats_through", "stats_sha256", "rows", "updated_utc")}
    data = {"season": season, "week": week, "stats_through": through.isoformat(), "updated_utc": updated_utc,
            **info, "previous_run": previous}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    counts = excl.groupby("reason").size().sort_values(ascending=False) if len(excl) else pd.Series(dtype=int)
    print(f"Exclusions -> {cdir / 'exclusions_latest.csv'}: "
          + (", ".join(f"{r} {n}" for r, n in counts.items()) or "none"))


def run(season: int = SEASON_END_YEAR, outdir: Path | None = None, publish: bool = True, force: bool = False,
        checks: bool = True) -> None:
    """Score and write the board. With publish, run the board checks (unless checks=False), then publish."""
    first, through = season_dates(season)
    if first is None or through is None:
        _skip(f"no completed {season - 1}-{str(season)[-2:]} games yet")
    out = Path(outdir or PREDICTIONS / str(season))
    latest = out / "board_mvp_latest.csv"
    if not force and latest.exists():
        prev = pd.read_csv(latest)
        if len(prev) and int(prev["season"].iloc[0]) == season and str(prev["stats_through"].iloc[0]) == through.isoformat():
            # A skip is only legitimate if the independent scoreboard agrees no games finished since then:
            # a stale schedule page would otherwise skip the board quietly.
            if checks:
                from src.checks import run_checks
                report = run_checks.skip_check(season, through, out)
                if report["status"] == "FAIL":
                    run_checks.emit(report, run_checks.to_markdown(report))
            _skip(f"no new games since the last board (stats through {through})")

    dropped: list = []
    players = season_players(season, cache=False, dropped=dropped)
    if players["team_gp"].isna().all():
        raise SystemExit("ERROR: no team records parsed from the standings page")
    log = ExclusionLog()
    if dropped:
        rows = pd.DataFrame({"player_name": [r.get("name_display") for r in dropped],
                             "team": [r.get("team_name_abbr") for r in dropped]})
        avg = rows["player_name"].eq("League Average")
        log.drop(rows, ~avg, "league_average_row", "per-game table summary row (no player)", None, configured=True)
        log.drop(rows, avg, "missing_player_id", "per-game row with no player_id", None, configured=False)
    scored = score(players, log)
    week = season_week(first, through)
    print(f"{len(players)} players, {len(scored)} eligible; week {week}, stats through {through}")

    board = publish_board(scored, season, first, through, outdir=outdir, publish=False)
    write_check_inputs(out, scored, log, feed_fingerprint(players), season, week, through,
                       str(board["updated_utc"].iloc[0]))
    if publish:
        if checks:
            run_board_checks(out)
        else:
            print("  [WARN] --skip-checks: board checks skipped (local runs only).")
        board = publish_checked(board, season, outdir)
    if outdir is None:
        write_legacy(scored, board, season, week)


def run_board_checks(outdir: Path) -> None:
    """Local one-process run: the same checks the workflow runs as its own step. FAIL stops before publishing."""
    from src.checks import run_checks
    report = run_checks.run(outdir)
    print()
    print((outdir / CHECKS_DIRNAME / "checks_latest.md").read_text(encoding="utf-8"))
    if report["status"] == "FAIL":
        raise SystemExit("Board checks FAILED: not publishing. Fix the cause, or --skip-checks for a local run.")


def publish_only(season: int = SEASON_END_YEAR, outdir: Path | None = None, checks: bool = True) -> None:
    """The workflow's publish step: publish the board `--no-publish` wrote, once its checks passed."""
    out = Path(outdir or PREDICTIONS / str(season))
    if checks:
        from src.checks.run_checks import gate
        g = gate(out)
        if g.status == "FAIL":
            raise SystemExit("ERROR: not publishing. " + " ".join(m["text"] for m in g.messages))
    board = pd.read_csv(out / "board_mvp_latest.csv")[BOARD_COLS]
    board[["chips", "why_blurb"]] = board[["chips", "why_blurb"]].fillna("")
    print(f"Publishing {season} week {int(board['week'].iloc[0])} ({len(board)} deep) from {out}")
    publish_checked(board, season, outdir)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # ↑/↓ arrows on a cp1252 console
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--no-publish", action="store_true", help="skip candidates, chips, graphics and caption")
    parser.add_argument("--force", action="store_true", help="rebuild even if no games were played since the last board")
    parser.add_argument("--publish-only", action="store_true",
                        help="publish the board already written (by --no-publish), once its checks passed")
    parser.add_argument("--skip-checks", action="store_true",
                        help="LOCAL RUNS ONLY: skip the board checks and the publish gate")
    args = parser.parse_args()
    if args.publish_only:
        publish_only(SEASON_END_YEAR, args.outdir, checks=not args.skip_checks)
    else:
        run(SEASON_END_YEAR, args.outdir, publish=not args.no_publish, force=args.force, checks=not args.skip_checks)


if __name__ == "__main__":
    main()
