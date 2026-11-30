"""Coverage check: EFF, leader filter, matching, statuses, outage. Run from the repo root: python -m pytest tests/"""

import pandas as pd
import pytest

from src.checks import coverage
from src.checks.coverage import SourceError, check, norm_name, parse_athletes

STATS = {"ppg": ("Points per game", ("offensive.avgPoints",), "ppg"),
         "eff": ("Efficiency per game", ("offensive.avgPoints", "general.avgRebounds"), "eff")}
TEAM_MAP = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}


def pool():
    return pd.DataFrame({
        "rank": [1, 2, 3, 25], "player_id": ["w1", "s1", "j1", "t1"],
        "player_name": ["Victor Wembanyama", "Shai Gilgeous-Alexander", "Nikola Jokić", "Karl-Anthony Towns"],
        "team": ["SAS", "OKC", "DEN", "NYK"], "games": [19, 20, 18, 20],
    })


def excl():
    return pd.DataFrame({
        "player_id": ["x1", "x2"], "player_key": ["ja_morant_mem", "steph_curry_gsw"],
        "player_name": ["Ja Morant", "Stephen Curry"], "team": ["MEM", "GSW"], "position": ["PG", "PG"],
        "games": [8, 20], "team_games": [20, None], "reason": ["min_team_game_share", "team_record_join_miss"],
        "rule": ["MIN_TEAM_GAME_SHARE", "standings join"], "threshold": ["0.6", ""], "configured": [True, False],
    })


def leaders(*rows, stat="ppg"):
    return {stat: pd.DataFrame([{"name": n, "team": t, "value": v, "games": g, "source_id": n} for n, t, v, g in rows])}


def statuses(res):
    return [(r["leader"], r["status"]) for r in res.details["leaders"]]


def run(*rows, warn=15):
    return check(leaders(*rows), [], pool(), excl(), STATS, TEAM_MAP, {}, {"ppg": warn, "eff": warn})


def test_norm_name_accents():
    assert norm_name("Nikola Jokić") == norm_name("Nikola Jokic") == "nikola jokic"


def test_team_codes_and_accents_ok():
    res = run(("Victor Wembanyama", "SA", 30.4, 19), ("Nikola Jokic", "DEN", 29.0, 18),
              ("Karl-Anthony Towns", "NY", 25.0, 20))
    assert statuses(res) == [("Victor Wembanyama", "OK"), ("Nikola Jokic", "OK"), ("Karl-Anthony Towns", "WARN")]


def test_presence_only_threshold():
    assert statuses(run(("Karl-Anthony Towns", "NY", 25.0, 20), warn=None)) == [("Karl-Anthony Towns", "OK")]


def test_rule_and_fail():
    res = run(("Ja Morant", "MEM", 31.0, 8), ("Stephen Curry", "GS", 30.0, 20))
    assert statuses(res) == [("Ja Morant", "RULE"), ("Stephen Curry", "FAIL")]
    assert any("Stephen Curry" in m["text"] for m in res.messages if m["level"] == "FAIL")


def test_absent_and_uncertain():
    res = run(("Nobody Here", "MIA", 30.0, 20), ("Shai Alexander", "OKC", 32.0, 20))
    assert statuses(res) == [("Nobody Here", "FAIL"), ("Shai Alexander", "WARN")]


def espn(athletes):
    names = {"general": ["gamesPlayed", "avgRebounds"],
             "offensive": ["avgPoints", "avgFieldGoalsMade", "avgFieldGoalsAttempted", "avgFreeThrowsMade",
                           "avgFreeThrowsAttempted", "avgAssists", "avgTurnovers"],
             "defensive": ["avgSteals", "avgBlocks"]}
    return {"categories": [{"name": k, "names": v} for k, v in names.items()],
            "athletes": [{"athlete": {"id": i, "displayName": n, "teamShortName": t, "position": {"abbreviation": "C"}},
                          "categories": [{"name": "general", "totals": [str(g), str(reb)]},
                                         {"name": "offensive", "totals": [str(pts), "10", "20", "5", "6", "4", "3"]},
                                         {"name": "defensive", "totals": ["1", "2"]}]}
                         for i, (n, t, g, pts, reb) in enumerate(athletes)]}


def test_eff_formula_and_min_games_filter(tmp_path, monkeypatch):
    payload = espn([("Big Man", "SA", 20, 30, 12), ("Two Games", "NY", 2, 40, 10), ("Guard", "OKC", 19, 32, 5)])
    monkeypatch.setattr(coverage, "fetch_json", lambda *a: payload)
    frames, errors = coverage.fetch_leaders(2027, STATS, "https://x/{season}/{limit}/{sort}", 50, 5, 0.6,
                                            tmp_path, "ua", 1, 0)
    assert errors == []
    assert list(frames["ppg"]["name"]) == ["Guard", "Big Man"]        # 2 games < 60% of 20: not a leader
    # Big Man: 30 + 12 + 4 + 1 + 2 - (20-10) - (6-5) - 3 = 35
    assert frames["eff"].set_index("name").loc["Big Man", "value"] == 35.0


def test_outage_and_changed_format(tmp_path, monkeypatch):
    def boom(*a):
        raise SourceError("HTTP 503")
    monkeypatch.setattr(coverage, "fetch_json", boom)
    frames, errors = coverage.fetch_leaders(2027, STATS, "u{season}{limit}{sort}", 50, 5, 0.6, tmp_path, "ua", 1, 0)
    assert frames == {} and len(errors) == 2
    res = check(frames, errors, pool(), excl(), STATS, TEAM_MAP, {}, 15)
    assert res.status == "WARN"
    with pytest.raises(SourceError):
        parse_athletes({"athletes": []})
