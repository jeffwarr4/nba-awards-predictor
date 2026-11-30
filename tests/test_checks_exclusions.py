"""Exclusion log, eligibility logging and the check. Run from the repo root: python -m pytest tests/"""

import numpy as np
import pandas as pd

from src.checks.exclusions import ExclusionLog, check
from src.predict_current import eligible, filter_eligible


def players():
    return pd.DataFrame({
        "player_id": ["a01", "b01", "c01", "d01", "e01", "f01"],
        "player_name": ["Al One", "Bo Two", "Cy Three", "Di Four", "Ed Five", "Fa Six"],
        "team": ["OKC", "LAL", "SAS", "DEN", "BOS", "NYK"], "pos": ["PG", "SG", "C", "C", "SF", "PF"],
        "g": [20, 5, 20, 20, 20, 2], "mp": [34.0, 30.0, 10.0, 33.0, 32.0, 30.0],
        "team_gp": [20, 20, 20, np.nan, 20, 30],
    })


def build():
    log = ExclusionLog()
    pool = filter_eligible(players(), log).assign(rank=lambda d: range(1, len(d) + 1))
    return log.frame(), pool


def prev(keys):
    return pd.DataFrame({"player_key": keys, "rank": range(1, len(keys) + 1), "week": 5})


def test_filter_matches_eligible_and_logs_each_rule():
    excl, pool = build()
    p = players()
    assert list(pool["player_id"]) == list(p.loc[eligible(p), "player_id"]) == ["a01", "e01"]
    by = dict(zip(excl["player_id"], excl["reason"]))
    assert by == {"d01": "team_record_join_miss", "b01": "min_team_game_share", "c01": "min_minutes",
                  "f01": "min_team_game_share"}
    assert not bool(excl.set_index("player_id").loc["d01", "configured"])


def test_cannot_reach_is_configured():
    p = players().iloc[[0]].assign(g=[40], team_gp=[60])          # 40 + 22 left = 62: still OK
    log = ExclusionLog()
    assert len(filter_eligible(p, log)) == 1
    p = p.assign(g=[40], team_gp=[61])                               # 40 + 21 = 61 < 62 (share 0.66 is fine)
    log = ExclusionLog()
    assert filter_eligible(p, log).empty
    row = log.frame().iloc[0]
    assert row["reason"] == "cannot_reach_games" and bool(row["configured"]) and row["threshold"] == "62"


def test_join_miss_of_last_weeks_player_fails_and_names_him():
    excl, pool = build()
    res = check(excl, pool, prev(["di_four_den", "al_one_okc"]))
    assert res.status == "FAIL"
    fail = [m["text"] for m in res.messages if m["level"] == "FAIL"]
    assert len(fail) == 1 and "No. 1 Di Four (DEN)" in fail[0] and "team_record_join_miss" in fail[0]


def test_join_miss_not_on_last_board_is_warn():
    excl, pool = build()
    res = check(excl, pool, prev(["al_one_okc"]))
    assert res.status == "WARN" and any("Di Four" in m["text"] for m in res.messages if m["level"] == "WARN")


def test_traded_player_matches_by_name_part_of_key():
    excl, pool = build()
    res = check(excl, pool, prev(["al_one_hou"]))                   # last week on HOU, now OKC
    assert not any(m["level"] == "FAIL" for m in res.messages)


def test_configured_drop_is_info_and_missing_player_fails():
    excl, pool = build()
    res = check(excl, pool, prev(["cy_three_sas", "gone_player_mia"]))
    assert any(m["level"] == "INFO" and "Cy Three" in m["text"] for m in res.messages)
    assert any(m["level"] == "FAIL" and "gone_player_mia" in m["text"] and "not_in_feed" in m["text"]
               for m in res.messages)


def test_csv_round_trip(tmp_path):
    excl, pool = build()
    excl.to_csv(tmp_path / "e.csv", index=False)
    back = pd.read_csv(tmp_path / "e.csv", dtype={"player_id": str})
    assert check(back, pool, prev(["di_four_den"])).status == "FAIL"
