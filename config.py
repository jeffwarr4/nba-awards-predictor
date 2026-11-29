# config.py
# ---------------------------------------------------------------
# Single source of truth for nba-awards-predictor: seasons and paths.
#
# Seasons are Basketball-Reference *end* years: 2027 = the 2026–27 season.
# Bump SEASON_END_YEAR and TRAIN_END each season; nothing else hardcodes a year.
# ---------------------------------------------------------------

import os
from pathlib import Path

# ── Seasons ───────────────────────────────────────────────────────
SEASON_END_YEAR = 2027   # season being predicted RIGHT NOW
TRAIN_START     = 1981   # first season of MVP vote history (1980-81)
TRAIN_END       = 2026   # last season with a complete MVP vote

# ── Paths ─────────────────────────────────────────────────────────
ROOT_DIR       = Path(__file__).resolve().parent
DATA_DIR       = ROOT_DIR / "data"
MODELS_DIR     = ROOT_DIR / "models"

VOTING_SEED_CSV = DATA_DIR / "raw" / "voting" / "nba_mvp_voting_history_seed.csv"
HISTORY_CSV     = DATA_DIR / "processed" / "training" / "nba_player_seasons.csv"   # every player-season + votes
MODEL_PATH      = MODELS_DIR / "nba_mvp_ridge_np.json"

# ── In-season scoring ─────────────────────────────────────────────
SEASON_GAMES        = 82
MIN_TEAM_GAME_SHARE = 0.60   # played ≥60% of his team's games (works from week 1)
MIN_MINUTES         = 15     # minutes per game
ELIGIBLE_GAMES      = 62     # must still be able to reach this many games (65-game rule; BBRef's G undercounts)

# ── Weekly board + publishing (src/publish/) ──────────────────────
PREDICTIONS      = ROOT_DIR / "predictions"
CURRENT_PRED_DIR = PREDICTIONS / str(SEASON_END_YEAR)
CANDIDATES_CSV   = PREDICTIONS / "nba_candidates.csv"   # pulled by stinger-assets' headshot sync
LEGACY_OUT_DIR   = DATA_DIR / "processed" / "outputs"     # Google Sheet feed, published to Pages from docs/nba/mvp/
FONTS_DIR        = ROOT_DIR / "assets" / "fonts"

# 1080×1350. The bubble background, overlay and slot geometry come from src/publish/make_bubble_bg.py.
BOARD_BACKGROUND  = ROOT_DIR / "NBA_background.png"
BUBBLE_BACKGROUND = ROOT_DIR / "NBA_Bubble_bg.png"
BUBBLE_OVERLAY    = ROOT_DIR / "NBA_Bubble_overlay.png"
BUBBLE_SLOTS      = ROOT_DIR / "assets" / "bubble_slots.json"

# Sibling repo with headshots/logos. CI checks it out and sets the env var.
STINGER_ASSETS_DIR = Path(os.environ.get("STINGER_ASSETS_DIR", str(ROOT_DIR.parent / "stinger-assets")))

TOP_N            = 10
BOARD_DEPTH      = 30        # saved board depth; everyone on it is a headshot candidate
BUBBLE_RANKS     = (11, 15)  # inclusive; the "On the Bubble" slide

# ── Weekly reel (src/publish/render_reel.py, ported from the NFL and NHL reels) ──
# One story per week as a silent 1080×1920 MP4 plus a narration script Jeff voices over in Instagram.
# Reworked Nov 2026: the first reels lost most viewers in the hook (NHL: ~6 of 27 s watched), so the video is
# ~20 s, frame 0 already shows the player, rank and hook, and it ends on a comment question, not a spoken URL.
REEL_MODEL     = "claude-opus-5-5"   # narration script (chips stay on Haiku)
REEL_SIZE      = (1080, 1920)
REEL_FPS       = 30
# (scene, start s, end s). The script's beats are labelled with these windows, so they stay in sync.
REEL_SCENES    = (("hook", 0, 3), ("proof", 3, 13), ("context", 13, 16), ("ask", 16, 20))
REEL_HOLD_S    = 1         # last frame held so a slightly long voiceover isn't cut off
REEL_SAFE_TOP    = 250     # px kept clear of the platform UI (top bar)
REEL_SAFE_BOTTOM = 400     # px kept clear at the bottom (caption, buttons)
REEL_SAFE_LEFT   = 60
REEL_SAFE_RIGHT  = 120     # Instagram's like/comment/share column
REEL_WORDS     = (40, 50)  # narration length across all four beats
REEL_PROOF_MAX_WORDS = 26  # the proof beat: short sentences, one fact each (a 31-word proof read as wordy)
REEL_WPS       = 3.0       # speaking pace for each beat's word target
REEL_HOOK_MAX_WORDS = 10   # the first beat: one natural sentence, no "No." ("Dak Prescott climbed from 17 to 10 in three weeks.")
REEL_ASK_MAX_WORDS  = 14   # the last beat: one comment question
REEL_TOP_SPOTS = 5         # "top 5" for the climber and drop stories
REEL_MIN_CLIMB = 2         # spots gained to count as a top-5 climber
REEL_MIN_DROP  = 3         # spots lost by a former top-5 player to count as a drop
REEL_LOOKBACK_WEEKS = 3    # the "then" in then-vs-now: up to this many weeks back (or the path hook's week)
# What drove the move, told to the script (reel_script.story_frame): a key per-game stat that moved at least its
# REEL_FLAT_STATS amount (absolute, per game) with his rank makes it his own production ("his numbers moved");
# otherwise a team win rate in the window at least REEL_TEAM_SWING above (or below) its rate before the window, over
# 3+ team games, makes it the team. Absolute, not relative: assists 4.6 -> 5.5 is +20% but nobody would call it a
# change (2027 Week 5: Giannis's 30 -> 3 was Miami going 8-2, not his passing).
REEL_FLAT_STATS = {"pts": 2.0, "reb": 1.5, "ast": 1.5}
REEL_TEAM_SWING = 0.25
# Players fans know by a short name: saying it counts as saying the full name (accents don't matter).
REEL_NICKNAMES = {"Giannis Antetokounmpo": "Giannis", "Victor Wembanyama": "Wemby",
                  "Shai Gilgeous-Alexander": "SGA", "Luka Doncic": "Luka"}
ARCHIVES_TO_KEEP = 4

# ── Board checks (src/checks/) ────────────────────────────────────
# Three guardrails run after scoring and before anything publishes (chips, graphics, commit, Pages, reel), added Nov
# 2026 after MLB's 2026 board missed Pete Crow-Armstrong (the eventual unanimous MVP) until Aug 5: an exclusion bug
# plus stale data that nothing noticed. Port of nfl-awards-predictor's checks. A FAIL stops the publish steps; WARNs
# are listed for review and never block. Outputs: predictions/{season}/checks/. `--skip-checks` is local only.
CHECKS_DIRNAME = "checks"
CHECKS_CACHE   = DATA_DIR / "raw" / "checks_cache"   # independent-source responses, per fetch date (gitignored)

# 1. Freshness: stats_through (Basketball-Reference) may trail the last date with completed games on ESPN's
# scoreboard (independent) by at most this many days; and the stats must change once new games have been played.
# Also checked on the no-new-games skip, so a stale schedule page can't skip the board quietly.
FRESHNESS_MAX_LAG_DAYS     = 1
FRESHNESS_SCOREBOARD_URL   = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={yyyymmdd}"
FRESHNESS_LOOKBACK_DAYS    = 14     # days searched back for completed games (covers the All-Star break)
FRESHNESS_FALLBACK_MAX_DAYS = 5     # scoreboard down: WARN if stats_through is older than this (wall clock)
FRESHNESS_CROSSCHECK_GAMES = 1      # WARN if ESPN shows this many more games for most matched leaders

# 2. Exclusions: every player dropped from the pool is logged with the rule. Configured: MIN_TEAM_GAME_SHARE,
# MIN_MINUTES, ELIGIBLE_GAMES (can't reach), this list (Basketball-Reference player_id -> reason), and the per-game
# table's "League Average" row. Anything else (a standings join miss, a missing id) is flagged, and FAILs for a
# player on last week's board.
EXCLUDE_PLAYERS: dict = {}

# 3. Coverage: top COVERAGE_TOP_N by points per game and by NBA efficiency per game (EFF = PTS+REB+AST+STL+BLK -
# missed FG - missed FT - TOV; ESPN has no PER/BPM) from ESPN's stats JSON (independent of Basketball-Reference),
# among players with at least COVERAGE_MIN_GAMES_SHARE of the most games played in the fetched set.
COVERAGE_SOURCE_URL = ("https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/statistics/byathlete"
                       "?season={season}&seasontype=2&limit={limit}&sort={sort}:desc")
COVERAGE_FETCH_LIMIT = 50
COVERAGE_STATS = {                  # stat: (label, ESPN sort keys fetched (union), value formula in coverage.py)
    "ppg": ("Points per game", ("offensive.avgPoints",), "ppg"),
    "eff": ("Efficiency per game", ("offensive.avgPoints", "general.avgRebounds"), "eff"),
}
COVERAGE_MIN_GAMES_SHARE = 0.60
COVERAGE_TOP_N     = 5
COVERAGE_WARN_RANK = {"ppg": 15, "eff": 15}   # per stat; None = presence only
COVERAGE_TEAM_CODES = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}  # ESPN -> board
COVERAGE_ALIASES: dict = {}         # ESPN display name -> Basketball-Reference name
CHECKS_USER_AGENT  = "awards-checks/1.0 (python-requests; weekly, a few requests)"
CHECKS_REQUEST_GAP_S = 1.0
CHECKS_TIMEOUT_S     = 20
