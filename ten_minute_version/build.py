"""
Build the possession tables for a season, and say how far to trust them.

    uv run python build.py stints --league mens --season 2025 --root ./plays

writes `{out}/league={league}/season={season}/{stints,games,players,shots}.parquet`
and prints the checks: how many games had substitutions, the share of
possessions that came out five on five (or five against a generic team from
outside Division I), how often the points counted match ESPN's final, and
possessions per side per game.

    uv run python build.py evaluate --league mens --season 2025 --train 2024
    uv run python build.py fit --league mens --seasons 2024,2025

score the estimated lineups on games whose real ones are known (see
`ten_minute_version.evaluate`), and fit the on-floor probabilities that ship
in `ten_minute_version/releases/`.
"""

import dataclasses
import json
import pickle
import traceback
import urllib.error
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute  # noqa: F401  (pa.compute)
import pyarrow.csv
import pyarrow.parquet as pq

from ten_minute_version.availability import (
    SeasonGames,
    chances_in,
    expected_net,
    healthy_shares,
)
from ten_minute_version.box_scores import (
    BoxLine,
    game_date,
    lines_from_table,
    parse_box_lines,
    read_box_lines,
    season_lines,
    season_minutes,
)
from ten_minute_version.box_state import (
    BoxPopulation,
    BoxState,
    box_values,
    fit_population,
    read_season_lines,
)
from ten_minute_version.box_state import update as box_update
from ten_minute_version.carryover import (
    GameTerms,
    Result,
    compare,
    game_terms,
    variants,
)
from ten_minute_version.chain import (
    ChainSettings,
    PlayerState,
    SeasonEnd,
    baseline_priors,
    carry,
    chained_priors,
    chained_table,
    league_settings,
    possession_shares,
)
from ten_minute_version.chain import development as chain_development
from ten_minute_version.conferences import (
    conference_data,
    team_conferences,
    with_conferences,
)
from ten_minute_version.context import (
    GameContext,
    context_table,
    final_score,
    parse_context,
    read_context,
    read_summaries,
)
from ten_minute_version.crowds import home_game, read_crowds, write_crowds
from ten_minute_version.crowds import with_season as crowds_with_season
from ten_minute_version.divisions import GENERICS, division_generics, is_generic
from ten_minute_version.estimate import Rules, nearest_action_floors, season_context
from ten_minute_version.estimated import estimated_tables
from ten_minute_version.evaluate import (
    Known,
    accuracy,
    calibration,
    chances_for,
    estimate_season,
    fit_on_floor,
    known_games,
)
from ten_minute_version.flow import GameFlow, game_flow
from ten_minute_version.lineups import SIDES
from ten_minute_version.live import LiveKit, merged, prior_design
from ten_minute_version.live import as_of as live_as_of
from ten_minute_version.luck import (
    BOX,
    centered,
    game_luck,
    luck_rows,
    merged_luck,
    read_luck,
    with_season,
    write_luck,
)
from ten_minute_version.newcomers import (
    MAX_NOISE,
    NEWCOMER_SCHEMA,
    NewcomerEstimate,
    NewcomerPrior,
    normal_eb,
)
from ten_minute_version.opponents import (
    Opponents,
    appearances,
    outside_side,
    schedules,
)
from ten_minute_version.player_events import (
    EVENT_SCHEMA,
    box_agreement,
    event_rows,
    floor_possessions,
    mark_box,
)
from ten_minute_version.players import (
    FIRST_SEASON,
    fitted_team_sides,
    play_chances,
    played_rows,
    players_path,
    prior_team_sides,
    waiting_rows,
    write_players,
)
from ten_minute_version.plays import read_games
from ten_minute_version.posterior import (
    SIGMA,
    Reported,
    covariance,
    covariance_from,
    factor,
    split_half,
    variances,
)
from ten_minute_version.preseason import FEATURES as MINUTES_FEATURES
from ten_minute_version.preseason import (
    History,
    MinutesModel,
    Spell,
    project_teams,
    team_term,
)
from ten_minute_version.preseason import features as minutes_features
from ten_minute_version.preseason import roster as season_roster
from ten_minute_version.priors import FEATURES as BOX_FEATURES
from ten_minute_version.priors import (
    BoxModel,
    box_profile,
    compare_priors,
    exposures,
    player_ratings,
)
from ten_minute_version.probabilities import FEATURES, OnFloorModel
from ten_minute_version.process import (
    ProcessFit,
    Rating,
    Rolling,
    season_sides,
)
from ten_minute_version.ratings import (
    TARGETS,
    Design,
    ProfileInputs,
    Rows,
    cross_validate,
    game_margins,
    penalties,
    ratings_table,
    solve,
    targets,
    weighted_gram,
)
from ten_minute_version.recruiting import (
    Recruit,
    RecruitModel,
    newcomers,
    read_recruits,
)
from ten_minute_version.recruiting import (
    features as recruit_features,
)
from ten_minute_version.rosters import current as roster_current
from ten_minute_version.rosters import fetch as fetch_roster
from ten_minute_version.rosters import roster_rows, roster_table
from ten_minute_version.shot_model import Shots, fit_shot_model
from ten_minute_version.skill_profile import (
    ProfileState,
    read_season_events,
    season_end,
)
from ten_minute_version.stints import season_tables
from ten_minute_version.team_ratings import (
    TEAM_RATING_SCHEMA,
    Floor,
    net_sds,
    shrunk_pace,
    team_rating_rows,
    team_shares,
    team_sides,
)


def stints(
    league: str,
    season: int,
    root: str = "./plays",
    summaries: str = "./summaries",
    out: str = "./stints",
):
    # Read twice: once to count each player's games, which says which sides
    # are teams from outside Division I where a game has no summary, then to
    # build.
    seen = appearances(read_games(root, league, season))
    opponents = Opponents(seen, read_context(summaries, league, season))
    tables = season_tables(read_games(root, league, season), opponents)
    directory = Path(out) / f"league={league}" / f"season={season}"
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables._asdict().items():
        pq.write_table(table, directory / f"{name}.parquet", compression="zstd")
    print(json.dumps(checks(tables.stints, tables.games), indent=2))


def events(
    league: str,
    season: int,
    root: str = "./plays",
    summaries: str = "./summaries",
    tables: str = "./stints",
):
    """
    Each player's events in each game of the season (`player_events`), with
    his possessions on the floor from its stint and estimated rows:
    events.parquet next to its tables. After `stints` and `estimated`.
    Prints how often each count matches the game's box score.
    """
    directory = Path(tables) / f"league={league}" / f"season={season}"
    contexts = read_context(summaries, league, season)
    rows = pq.read_table(directory / "stints.parquet").to_pylist()
    if (directory / "estimated.parquet").exists():
        rows += pq.read_table(directory / "estimated.parquet").to_pylist()
    possessions = floor_possessions(rows)
    del rows
    found = [
        row
        for game in read_games(root, league, season)
        for row in event_rows(game, possessions, contexts.get(game.game_id))
    ]
    box = {
        (line.game_id, line.athlete_id): line.stats
        for line in read_box_lines(summaries, league, season)
    }
    mark_box(found, box)
    table = pa.Table.from_pylist(found, schema=EVENT_SCHEMA)
    pq.write_table(table, directory / "events.parquet", compression="zstd")
    whole = [r for r in found if r["box_ok"]]
    agreement = box_agreement(whole, box)
    games = {r["game_id"]: r["box_ok"] for r in found}
    flagged = sum(ok is False for ok in games.values())
    print(
        f"{league} {season}: {table.num_rows} player-games, wrote events.parquet;"
        f" {flagged} of {len(games)} games off their box score (box_ok false)"
    )
    print(
        f"    {'stat':5s} {'exact':>6s} {'total':>6s}  (events against the box score)"
    )
    for stat, (exact, total) in agreement.items():
        print(f"    {stat:5s} {exact:6.1%} {total:6.3f}")


def context(
    league: str, season: int, summaries: str = "./summaries", out: str = "./stints"
):
    """
    Write who played each game and where (`context.parquet`) where the
    season's stint tables go, and check the side `opponents` plays as generic
    against ESPN's own Division I flag, with the teams they disagree on --
    mostly ones ESPN files under the D1 conference they're in now.
    """
    contexts = read_context(summaries, league, season)
    directory = Path(out) / f"league={league}" / f"season={season}"
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        context_table(contexts), directory / "context.parquet", compression="zstd"
    )
    found = schedules(contexts.values())
    agreement: Counter[str] = Counter()
    disputed: Counter[str] = Counter()
    for game in contexts.values():
        outside = [side for side in SIDES if not game.team(side).division_one]
        called = outside_side(game, found)
        if called is None and not outside:
            verdict = "both D1, none generic"
        elif called is not None and outside == [called]:
            verdict = "outside team generic"
        elif called is None:
            verdict = "ESPN's outside team kept as players"
        else:
            verdict = "ESPN's D1 team generic"
        agreement[verdict] += 1
        for side in outside if called is None else [called]:
            if verdict.startswith("ESPN"):
                team = game.team(side)
                schedule = found[team.team_id]
                disputed[
                    f"{team.name} ({schedule.games} games,"
                    f" {schedule.conference_games} in conference)"
                ] += 1
    stinted = directory / "games.parquet"
    games = pq.read_table(stinted).to_pylist() if stinted.exists() else []
    print(
        json.dumps(
            {
                "summaries": len(contexts),
                "games_with_plays": len(games),
                "with_a_summary": sum(game["game_id"] in contexts for game in games),
                "neutral_site": sum(c.neutral_site for c in contexts.values()),
                "conference_game": sum(c.conference_game for c in contexts.values()),
                "generic_side_vs_espn": dict(agreement),
                "disputed": dict(disputed.most_common()),
            },
            indent=2,
        )
    )


def ratings(
    league: str,
    season: int,
    summaries: str = "./summaries",
    tables: str = "./stints",
    folds: int = 5,
    team_penalty: float = 30,
    anchored_penalty: float = 1000,
):
    """
    Score the rating models and targets on held-out games, then fit the best
    on every game and write `ratings.parquet` next to the season's tables.
    """
    directory = Path(tables) / f"league={league}" / f"season={season}"
    contexts = read_context(summaries, league, season)
    stints = pq.read_table(directory / "stints.parquet")
    # A game ESPN has no summary for has no teams and no venue: left out.
    games = stints.column("game_id").to_pylist()
    stints = stints.filter(pa.array([game_id in contexts for game_id in games]))
    rows = Rows.build(stints, contexts)
    shot_rows = pq.read_table(directory / "shots.parquet").to_pylist()
    scores = cross_validate(rows, shot_rows, folds=folds)
    print(f"{len(rows)} stint rows, {len(set(rows.game_id))} games, {folds} folds")
    best = next(score for score in scores if score.model == "players")
    # The best penalty for each model and target, with how sure its gap to
    # the best players model is: a t statistic on the same held-out games.
    shown: set[tuple[str, str]] = set()
    print(
        f"{'model':9s} {'target':22s} {'penalty':>7s} {'margin RMSE':>11s}"
        f" {'MAE':>6s} {'t vs best':>9s}"
    )
    for score in scores:
        if (score.model, score.target) in shown:
            continue
        shown.add((score.model, score.target))
        t = "" if score is best else f"{score.paired_t(best):.1f}"
        print(
            f"{score.model:9s} {score.target:22s} {score.penalty:7g}"
            f" {score.rmse:11.3f} {score.mae:6.3f} {t:>9s}"
        )
    # The ratings written come from the best target, fitted with team
    # columns: players pulled toward their team rather than toward zero beat
    # players alone on held-out games (`priors`), at these penalties. Pass
    # team_penalty=0 for the players model the table above picked.
    fitted = targets(rows, shot_rows, set(rows.game_id))
    design = Design.build(rows, teams=team_penalty > 0)
    player_penalty = anchored_penalty if team_penalty > 0 else best.penalty
    b = solve(
        design,
        TARGETS[best.target](fitted),
        rows.possessions,
        penalties(design, player=player_penalty, team=team_penalty),
    )
    names = {
        r["athlete_id"]: r["athlete_name"]
        for r in pq.read_table(directory / "players.parquet").to_pylist()
    }
    team_names = {
        c.team(side).team_id: c.team(side).name
        for c in contexts.values()
        for side in ("home", "away")
    }
    table = ratings_table(league, season, rows, design, b, names, team_names)
    pq.write_table(table, directory / "ratings.parquet", compression="zstd")
    home = b[design.home] * 100
    print(
        f"\nwritten: {best.target}, player penalty {player_penalty:g}, team penalty"
        f" {team_penalty:g}. Home edge {home:+.1f} per 100 possessions at each end,"
        f" {2 * home * 0.69:+.1f} points a game"
    )
    played = [r for r in table.to_pylist() if r["offense_possessions"] >= 1000]
    for r in sorted(played, key=lambda r: -r["total"])[:15]:
        print(
            f"  {r['athlete_name'] or r['athlete_id']:24s} {r['team'] or '':28s}"
            f" off {r['offense']:+5.1f} def {r['defense']:+5.1f} total {r['total']:+5.1f}"
        )


def _anchored_fit(
    league: str,
    season: int,
    target: str,
    player_penalty: float,
    team_penalty: float,
    summaries: str,
    tables: str,
    box: BoxModel | None = None,
):
    """
    A season's team-anchored fit on all its games, real and estimated --
    pulled toward `box`'s box-score prior if given: (rows, shots, design, b),
    or None if the season isn't built.
    """
    built = _season_rows(league, season, summaries, tables, with_estimated=True)
    if built is None:
        return None
    rows, shot_rows = built
    y = TARGETS[target](targets(rows, shot_rows, set(rows.game_id)))
    design = Design.build(rows, teams=True)
    pen = penalties(design, player=player_penalty, team=team_penalty)
    prior = None
    if box is not None:
        profile = box_profile(
            read_box_lines(summaries, league, season), set(rows.game_id)
        )
        prior = box.prior(design, profile)
    return rows, shot_rows, design, solve(design, y, rows.possessions, pen, prior=prior)


def box_model(
    league: str,
    season: int = 2025,
    target: str = "half on 3s and FTs",
    player_penalty: float = 1000,
    team_penalty: float = 30,
    summaries: str = "./summaries",
    tables: str = "./stints",
):
    """
    Learn the box-score prior `season_ratings` uses (`priors.BoxModel`) from
    a season with real lineups, and write it to `releases/`: commit what
    this changes.
    """
    built = _anchored_fit(
        league, season, target, player_penalty, team_penalty, summaries, tables
    )
    assert built is not None, f"no tables for {league} {season}"
    rows, _, design, b = built
    games = set(rows.game_id)
    profile = box_profile(read_box_lines(summaries, league, season), games)
    exposure = exposures(rows, np.ones(len(rows), bool))
    model = BoxModel.learn(league, design, b, profile, exposure)
    path = model.save(
        season=season,
        games=len(games),
        target=target,
        player_penalty=player_penalty,
        team_penalty=team_penalty,
    )
    print(f"wrote {path}")
    names = ("intercept", *BOX_FEATURES)
    for name, o, d in zip(names, model.offense, model.defense):
        print(f"    {name:<22}off {100 * o:+6.2f}  def {100 * d:+6.2f}")


def season_ratings(
    league: str,
    first: int = 2013,
    last: int = 2025,
    target: str = "half on 3s and FTs",
    player_penalty: float = 1000,
    team_penalty: float = 30,
    box_prior: bool = True,
    top: int = 15,
    min_possessions: int = 1000,
    summaries: str = "./summaries",
    tables: str = "./stints",
):
    """
    Every season's players rated from all of its games -- real lineups where
    the feed has them, estimated possessions where it doesn't -- with the
    team columns `ratings` writes and, unless `box_prior` is off, pulled
    toward what the box score says (`box_model`'s release) rather than
    toward their team alone. To `season_ratings.parquet` next to each
    season's tables; and each season's best by total, among players on the
    floor for at least `min_possessions` possessions at each end.
    """
    box = BoxModel.load(league) if box_prior else None
    for season in range(first, last + 1):
        built = _anchored_fit(
            league,
            season,
            target,
            player_penalty,
            team_penalty,
            summaries,
            tables,
            box,
        )
        if built is None:
            print(f"{league} {season}: no tables")
            continue
        rows, _, design, b = built
        table = _ratings_table(league, season, rows, design, b, summaries, tables)
        directory = Path(tables) / f"league={league}" / f"season={season}"
        pq.write_table(table, directory / "season_ratings.parquet", compression="zstd")
        played = [
            r
            for r in table.to_pylist()
            if min(r["offense_possessions"], r["defense_possessions"])
            >= min_possessions
        ]
        print(
            f"\n{league} {season}-{(season + 1) % 100:02d}: {len(set(rows.game_id))}"
            f" games, {len(played)} players with {min_possessions}+ possessions",
            flush=True,
        )
        for r in sorted(played, key=lambda r: -r["total"])[:top]:
            print(
                f"  {r['athlete_name'] or r['athlete_id']:24s} {r['team'] or '':28s}"
                f" off {r['offense']:+5.1f} def {r['defense']:+5.1f}"
                f" total {r['total']:+5.1f}",
                flush=True,
            )


def _ratings_table(league, season, rows, design, b, summaries, tables) -> pa.Table:
    directory = Path(tables) / f"league={league}" / f"season={season}"
    names = {
        r["athlete_id"]: r["athlete_name"]
        for r in pq.read_table(directory / "players.parquet").to_pylist()
    }
    contexts = read_context(summaries, league, season)
    team_names = {
        c.team(side).team_id: c.team(side).name
        for c in contexts.values()
        for side in ("home", "away")
    }
    return ratings_table(league, season, rows, design, b, names, team_names)


def estimated(
    league: str,
    season: int,
    root: str = "./plays",
    summaries: str = "./summaries",
    out: str = "./stints",
):
    """
    Possession rows from estimated lineups for the season's games without
    substitutions (`ten_minute_version.estimated`): `estimated.parquet` and
    `estimated_shots.parquet` next to the stint tables.
    """
    contexts = read_context(summaries, league, season)
    box_lines = list(read_box_lines(summaries, league, season))
    seen = appearances(read_games(root, league, season))
    roles = season_context(read_games(root, league, season))
    model = OnFloorModel.load(league, with_box_scores=True)
    rows, shots = estimated_tables(
        read_games(root, league, season),
        box_lines,
        contexts,
        model,
        roles,
        Opponents(seen, contexts),
    )
    directory = Path(out) / f"league={league}" / f"season={season}"
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(rows, directory / "estimated.parquet", compression="zstd")
    pq.write_table(shots, directory / "estimated_shots.parquet", compression="zstd")
    games = len(set(rows.column("game_id").to_pylist()))
    print(
        f"{rows.num_rows} estimated possessions in {games} games, {shots.num_rows} shots"
    )


def _season_rows(
    league: str, season: int, summaries: str, tables: str, with_estimated: bool = False
) -> tuple[Rows, list[dict]] | None:
    """
    A season's stint rows (games with a summary only) and shots, if built --
    and with the estimated possessions of its games without substitutions,
    if asked for and built. A generic side is its team's division's
    (`divisions`).
    """
    directory = Path(tables) / f"league={league}" / f"season={season}"
    if not (directory / "shots.parquet").exists():
        return None
    contexts = read_context(summaries, league, season)
    stints = pq.read_table(directory / "stints.parquet")
    shots = pq.read_table(directory / "shots.parquet")
    columns = [
        "game_id",
        "stint",
        "offense_side",
        "offense_players",
        "offense_weights",
        "defense_players",
        "defense_weights",
        "possessions",
        "points",
    ]
    weights = pa.list_(pa.float32())
    stints = stints.append_column(
        "offense_weights",
        pa.array(
            [[1.0] * len(f) for f in stints.column("offense_players").to_pylist()],
            weights,
        ),
    ).append_column(
        "defense_weights",
        pa.array(
            [[1.0] * len(f) for f in stints.column("defense_players").to_pylist()],
            weights,
        ),
    )
    tables_ = [stints.select(columns).cast(_ROW_SCHEMA)]
    if with_estimated and (directory / "estimated.parquet").exists():
        tables_.append(
            pq.read_table(directory / "estimated.parquet")
            .select(columns)
            .cast(_ROW_SCHEMA)
        )
        shots = pa.concat_tables(
            [shots, pq.read_table(directory / "estimated_shots.parquet")]
        )
    combined = pa.concat_tables(tables_)
    games = combined.column("game_id").to_pylist()
    combined = combined.filter(pa.array([game_id in contexts for game_id in games]))
    return (
        Rows.build(combined, contexts, division_generics(league, season)),
        shots.to_pylist(),
    )


_ROW_SCHEMA = pa.schema(
    [
        ("game_id", pa.string()),
        ("stint", pa.int16()),
        ("offense_side", pa.string()),
        ("offense_players", pa.list_(pa.string())),
        ("offense_weights", pa.list_(pa.float32())),
        ("defense_players", pa.list_(pa.string())),
        ("defense_weights", pa.list_(pa.float32())),
        ("possessions", pa.int16()),
        ("points", pa.int16()),
    ]
)


def priors(
    league: str,
    season: int,
    target: str = "half on 3s and FTs",
    penalty: float = 300,
    summaries: str = "./summaries",
    tables: str = "./stints",
    folds: int = 5,
):
    """
    Score each prior on the ratings against none, on held-out games.
    `target` and `penalty` are what last season's ratings are fitted with,
    for the last-season priors: by default the best of `ratings` on 2025-26.
    Last season is fitted twice where its estimated possessions are built
    (`estimated`): from its real lineups alone, and with them added.
    """
    built = _season_rows(league, season, summaries, tables)
    assert built is not None, f"no tables for {league} {season}: make stints first"
    rows, shot_rows = built
    box_lines = list(read_box_lines(summaries, league, season))
    lasts: dict[str, dict[str, tuple[float, float]]] = {}
    last_directory = Path(tables) / f"league={league}" / f"season={season - 1}"
    for which, with_estimated in (("real lineups", False), ("with estimated", True)):
        if with_estimated and not (last_directory / "estimated.parquet").exists():
            continue
        previous = _season_rows(league, season - 1, summaries, tables, with_estimated)
        if previous is None:
            continue
        last_rows, last_shots = previous
        design = Design.build(last_rows)
        y = TARGETS[target](targets(last_rows, last_shots, set(last_rows.game_id)))
        b = solve(design, y, last_rows.possessions, penalties(design, player=penalty))
        lasts[which] = player_ratings(design, b)
        print(
            f"last season, {which}: {len(lasts[which])} players from"
            f" {len(set(last_rows.game_id))} games, {len(last_rows)} rows",
            flush=True,
        )
    scores = compare_priors(
        rows, shot_rows, box_lines, lasts, target=target, folds=folds
    )
    none = next(score for score in scores if score.target == "none")
    print(
        f"{len(rows)} stint rows, {len(set(rows.game_id))} games, {folds} folds, target {target}"
    )
    print(
        f"{'prior':58s} {'penalty':>7s} {'margin RMSE':>11s} {'MAE':>6s} {'t vs none':>9s}"
    )
    shown: set[str] = set()
    for score in scores:
        if score.target in shown:
            continue
        shown.add(score.target)
        t = "" if score is none else f"{score.paired_t(none):.1f}"
        print(
            f"{score.target:58s} {score.penalty:7g} {score.rmse:11.3f} {score.mae:6.3f} {t:>9s}"
        )


def carryover(
    league: str,
    season: int,
    target: str = "half on 3s and FTs",
    penalty: float = 300,
    team_penalty: float = 30,
    tune_until: str = "",
    test_until: str = "",
    box_prior: bool = True,
    summaries: str = "./summaries",
    tables: str = "./stints",
):
    """
    Whether last season's ratings predict this season's early games
    (`ten_minute_version.carryover`): team carryover, last season's players
    from its real lineups alone (where it has any) and with its estimated
    possessions, as `season_ratings` writes them (team-anchored and pulled
    toward the box score, unless `box_prior` is off), and each with the team
    carryover. Weights are fitted on the
    games through `tune_until` (default: the season's first two weeks, to
    Nov 16 in 2025-26 and Dec 8 in 2020-21, which started late) and scored on
    the rest through `test_until` (default: Dec 31).
    """
    results, tuned, scored = _carryover(
        league,
        season,
        target,
        penalty,
        team_penalty,
        tune_until,
        test_until,
        summaries,
        tables,
        box=BoxModel.load(league) if box_prior else None,
    )
    print(f"weights fitted on {tuned} games, scored on {scored}")
    print(f"{'from last season':34s} {'margin RMSE':>11s} {'t vs team':>9s}")
    for result in results:
        t = "" if result.name == "team carryover" else f"{result.t_vs_team:.1f}"
        print(f"{result.name:34s} {result.rmse:11.3f} {t:>9s}")


def _rating_tables(league: str, tables: str) -> dict[int, list[dict]]:
    """Every season's `season_ratings.parquet` rows, by season."""
    found = {}
    for path in sorted(
        Path(tables).glob(f"league={league}/season=*/season_ratings.parquet")
    ):
        found[int(path.parent.name.split("=")[1])] = pq.read_table(path).to_pylist()
    return found


def _needed(found: Mapping[int, object], seasons: Iterable[int], what: str, step: str):
    """Refuse to go on without `what` for every one of `seasons`.

    Every reader of these tables takes a missing season as an empty one: a
    chain without `season_ratings` carries every returner with no
    development and projects minutes without last season's ratings, and
    says nothing. A backfill built that way on 2026-11-18 came out with its
    preseason ratings pulled toward the middle -- Brier +43e-5 on womens in
    Cassandra -- so a missing season is an error, naming the step to run."""
    missing = sorted(set(seasons) - set(found))
    if missing:
        raise FileNotFoundError(
            f"no {what} for seasons {missing}: run `build.py {step}` for them first"
        )


def development_before(
    ratings: Mapping[int, list[dict]], season: int
) -> dict[int, tuple[float, float]]:
    """How much returners develop (`chain.development`), from the seasons
    before `season` only: what was known going into it. Learned from every
    season, as it was, a backfill's 2015 carried what 2025's players did."""
    return chain_development({s: rows for s, rows in ratings.items() if s < season})


def _recruit_model(
    league: str,
    ratings: Mapping[int, list[dict]],
    recruits: Mapping[str, Recruit],
    leave_out: int | None = None,
) -> RecruitModel:
    """`RecruitModel` learned on every season's newcomers but `leave_out`'s."""
    found = [n for n in newcomers(ratings) if n.season != leave_out]
    return RecruitModel.learn(league, found, recruits)


def recruit_model(league: str, recruits: str = "./recruits", tables: str = "./stints"):
    """
    Learn what a newcomer's recruiting rank says of his first season
    (`recruiting.RecruitModel`) from every season's `season_ratings` (run
    that first), and write it to `releases/`: commit what this changes.
    """
    ratings = _rating_tables(league, tables)
    found = read_recruits(recruits, league)
    model = _recruit_model(league, ratings, found)
    path = model.save(
        seasons=sorted(ratings),
        newcomers=len(newcomers(ratings)),
        ranked=sum(
            recruit_features(found.get(n.athlete_id), n.season)[0] == 1
            for n in newcomers(ratings)
        ),
    )
    print(f"wrote {path}")
    for label, recruit in (
        ("unranked", None),
        ("#100", Recruit("", 0, 100, 0)),
        ("#50", Recruit("", 0, 50, 0)),
        ("#1", Recruit("", 0, 1, 0)),
    ):
        o, d = model.rating(recruit, 0)
        print(
            f"    {label:9s} off {100 * o:+5.1f} def {100 * d:+5.1f} total {100 * (o + d):+5.1f}"
        )


def minutes(
    league: str, season: int, summaries: str = "./summaries", tables: str = "./stints"
):
    """
    Each player's minutes for each team in a season, from the box scores
    (`box_scores.season_minutes`): `minutes.parquet` next to the season's
    tables, for the preseason projection.
    """
    table = season_minutes(summaries, league, season)
    directory = Path(tables) / f"league={league}" / f"season={season}"
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, directory / "minutes.parquet", compression="zstd")
    print(f"{table.num_rows} player-teams")


def box_lines(
    league: str, season: int, summaries: str = "./summaries", tables: str = "./stints"
):
    """
    Every box line of a season, dated (`box_scores.season_lines`):
    `box_lines.parquet` next to the season's tables. The chain's box evidence
    at any cut is read from it rather than from the summaries.
    """
    table = season_lines(summaries, league, season)
    directory = Path(tables) / f"league={league}" / f"season={season}"
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, directory / "box_lines.parquet", compression="zstd")
    print(f"{league} {season}: {table.num_rows} box lines")


def _spells(league: str, tables: str) -> dict[int, list[Spell]]:
    """Every season's `minutes.parquet`, by season."""
    found = {}
    for path in sorted(Path(tables).glob(f"league={league}/season=*/minutes.parquet")):
        found[int(path.parent.name.split("=")[1])] = [
            Spell(r["athlete_id"], r["team_id"], r["share"], r["first_date"])
            for r in pq.read_table(path).to_pylist()
        ]
    return found


def _team_ratings(
    league: str,
    season: int,
    target: str,
    team_penalty: float,
    summaries: str,
    tables: str,
) -> dict[str, tuple[float, float]]:
    """A season's team-only ratings, per possession, as carryover uses them."""
    built = _season_rows(league, season, summaries, tables, with_estimated=True)
    assert built is not None, f"no tables for {league} {season}"
    rows, shots = built
    y = TARGETS[target](targets(rows, shots, set(rows.game_id)))
    design = Design.build(rows, players=False, teams=True)
    b = solve(
        design, y, rows.possessions, penalties(design, player=0, team=team_penalty)
    )
    return {
        team: (
            float(b[design.team_column(i, "offense")]),
            float(b[design.team_column(i, "defense")]),
        )
        for i, team in enumerate(design.teams)
    }


def _histories(league: str, tables: str, spells, found):
    """`preseason.History` for any season, from what the seasons before it
    left: their minutes, their `season_ratings`, the recruits."""
    ratings = {
        season: {
            r["athlete_id"]: (r["offense"] / 100, r["defense"] / 100) for r in rows
        }
        for season, rows in _rating_tables(league, tables).items()
    }
    played: dict[str, set[int]] = {}
    for season, season_spells in spells.items():
        for spell in season_spells:
            played.setdefault(spell.athlete_id, set()).add(season)

    def history(season: int) -> History:
        last_spells: dict[str, list[Spell]] = {}
        for spell in spells.get(season - 1, []):
            last_spells.setdefault(spell.athlete_id, []).append(spell)
        return History(last_spells, ratings.get(season - 1, {}), found, played)

    return history


def _minutes_examples(spells, histories):
    """Each season's (features, shares) for `MinutesModel`: everyone who
    played, by what was known before it."""
    examples = {}
    for season, history in histories.items():
        players = season_roster(spells[season])
        share = {(s.athlete_id, s.team_id): s.share for s in spells[season]}
        x = np.array([minutes_features(p, t, season, history) for p, t in players])
        examples[season] = (x, np.array([share[k] for k in players]))
    return examples


def rosters(
    league: str,
    season: int = 2026,
    root: str = "./rosters",
    summaries: str = "./summaries",
    tables: str = "./stints",
    refetch: bool = False,
    teams: list[str] | None = None,
):
    """
    The coming season's rosters, for every team ESPN filed in Division I
    the season before (`rosters`), or just `teams`: `roster.parquet` in the
    season's tables. ESPN only serves current rosters, so `season` is the
    one about to start; a team whose roster ESPN hasn't moved on to it yet
    is left out, and named, as is one ESPN has no page for. Just `teams` keeps every other team's rows in the
    file: a morning stops fetching a team once it's played, and that last
    roster is who the players' table has for it (`players`).
    """
    rows = []
    if teams is None:
        teams = _division_one(read_context(summaries, league, season - 1))
    else:
        path = Path(tables) / f"league={league}" / f"season={season}" / "roster.parquet"
        if path.exists():
            rows = [
                r for r in pq.read_table(path).to_pylist() if r["team_id"] not in teams
            ]
    stale = []
    for k, team in enumerate(teams):
        try:
            response = fetch_roster(root, league, season, team, refetch)
        except urllib.error.HTTPError as error:
            # ESPN 404s some teams' rosters, some of them only for a while:
            # no reason to lose every other team's, or a morning's ratings.
            if error.code != 404:
                raise
            stale.append(team)
            continue
        if roster_current(response, season):
            rows += roster_rows(team, response)
        else:
            stale.append(team)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1} of {len(teams)} teams", flush=True)
    table = roster_table(rows)
    directory = Path(tables) / f"league={league}" / f"season={season}"
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, directory / "roster.parquet", compression="zstd")
    print(f"{len(teams) - len(stale)} teams, {table.num_rows} players")
    if stale:
        print(
            f"  {len(stale)} teams' rosters are still last season's, left out"
            f" (rerun with --refetch later): {', '.join(stale)}"
        )


def project(
    league: str,
    season: int = 2026,
    first: int = 2014,
    top: int = 25,
    recruits: str = "./recruits",
    summaries: str = "./summaries",
    tables: str = "./stints",
):
    """
    Every team's projected offense and defense before `season` starts
    (`preseason`), from its roster (`rosters`), last season's ratings
    (`season_ratings`), recruits and minutes: `projection.parquet` in the
    season's tables, and the best `top` printed with who carries them.
    The minutes model is learned on every season from `first`.
    """
    spells = _spells(league, tables)
    found = read_recruits(recruits, league)
    history = _histories(league, tables, spells, found)
    past = {s: history(s) for s in range(first, season) if s in spells}
    examples = _minutes_examples(spells, past)
    model = MinutesModel.learn(
        np.vstack([x for x, _ in examples.values()]),
        np.concatenate([y for _, y in examples.values()]),
    )
    recruit = RecruitModel.load(league)
    directory = Path(tables) / f"league={league}" / f"season={season}"
    listed = pq.read_table(directory / "roster.parquet").to_pylist()
    now = history(season)
    players = sorted((r["athlete_id"], r["team_id"]) for r in listed)
    x = np.array([minutes_features(p, t, season, now) for p, t in players])
    shares = model.project(players, x)
    teams = project_teams(shares, season, now, recruit)
    names = {r["athlete_id"]: r["name"] for r in listed}
    contexts = read_context(summaries, league, season - 1)
    team_names = {
        c.team(side).team_id: c.team(side).name
        for c in contexts.values()
        for side in ("home", "away")
    }
    carried: dict[str, list[tuple[float, str, float, float, str]]] = {}
    for (player, team), share in shares.items():
        rating = now.last_ratings.get(player)
        last = {s.team_id for s in now.last_spells.get(player, ())}
        how = "newcomer" if not last else "returning" if team in last else "transfer"
        if rating is None:
            rating = recruit.rating(now.recruits.get(player), season)
            if recruit_features(now.recruits.get(player), season)[0]:
                how = f"recruit #{now.recruits[player].rank}"
        total = 100 * sum(rating)
        carried.setdefault(team, []).append(
            (share * total, names.get(player) or player, total, share, how)
        )
    ranked = sorted(
        ((team, 100 * o, 100 * d) for team, (o, d) in teams.items()),
        key=lambda r: -(r[1] + r[2]),
    )
    rows = [
        {
            "team_id": team,
            "team": team_names.get(team),
            "offense": o,
            "defense": d,
            "net": o + d,
        }
        for team, o, d in ranked
    ]
    pq.write_table(
        pa.Table.from_pylist(rows), directory / "projection.parquet", compression="zstd"
    )
    print(f"{league} {season}-{(season + 1) % 100:02d}, {len(rows)} teams; per 100")
    print(f"{'':4s} {'team':28s} {'net':>6s} {'off':>6s} {'def':>6s}  carried by")
    for rank, (team, o, d) in enumerate(ranked[:top], start=1):
        best = sorted(carried[team], reverse=True)[:3]
        who = "; ".join(
            f"{name} {total:+.1f} x{share:.2f} ({how})"
            for _, name, total, share, how in best
        )
        print(
            f"{rank:3d}. {team_names.get(team) or team:28s} {o + d:+6.1f}"
            f" {o:+6.1f} {d:+6.1f}  {who}"
        )


def preseasons(
    league: str,
    first: int = 2014,
    last: int = 2025,
    target: str = "half on 3s and FTs",
    team_penalty: float = 30,
    recruits: str = "./recruits",
    summaries: str = "./summaries",
    tables: str = "./stints",
):
    """
    How well each season's teams are known before it starts
    (`ten_minute_version.preseason`): every season from `first` to `last`,
    its early games (to Dec 31) predicted from last season's team ratings,
    from its rosters projected (players' ratings times projected minutes),
    and from both -- with the whole season's roster, and with only who's
    played by the end of the first two weeks. The minutes and recruit
    models are learned on every season but the one predicted. Run
    `season_ratings` and `minutes` for every season first.
    """
    spells = _spells(league, tables)
    found = read_recruits(recruits, league)
    history = _histories(league, tables, spells, found)
    seasons = range(first, last + 1)
    histories = {season: history(season) for season in seasons}
    examples = _minutes_examples(spells, histories)
    rating_tables = _rating_tables(league, tables)
    names = [
        "team carryover",
        "projected roster",
        "team + projected roster",
        "team + projected, early roster",
    ]
    pooled: dict[str, list[np.ndarray]] = {name: [] for name in names}
    print(
        f"{'season':>6s} {'games':>6s} {'teams':>7s} {'roster':>7s} {'both':>7s}"
        f" {'t':>6s} {'early':>7s} {'t':>6s}"
    )

    def gap_t(e: np.ndarray, reference: np.ndarray) -> float:
        gap = e**2 - reference**2
        return float(gap.mean() / (gap.std(ddof=1) / np.sqrt(len(gap))))

    def line(head: str, n: int, errors: dict[str, np.ndarray]) -> str:
        rmse = {k: np.sqrt(np.mean(v**2)) for k, v in errors.items()}
        team = errors["team carryover"]
        return (
            f"{head:>6s} {n:6d} {rmse[names[0]]:7.2f} {rmse[names[1]]:7.2f}"
            f" {rmse[names[2]]:7.2f} {gap_t(errors[names[2]], team):6.1f}"
            f" {rmse[names[3]]:7.2f} {gap_t(errors[names[3]], team):6.1f}"
        )

    for season in seasons:
        others = [s for s in seasons if s != season]
        model = MinutesModel.learn(
            np.vstack([examples[s][0] for s in others]),
            np.concatenate([examples[s][1] for s in others]),
        )
        recruit = _recruit_model(league, rating_tables, found, leave_out=season)
        built = _season_rows(league, season, summaries, tables, with_estimated=True)
        assert built is not None, f"no tables for {league} {season}"
        rows, _ = built
        directory = Path(tables) / f"league={league}" / f"season={season}"
        day = {
            r["game_id"]: r["date"]
            for r in pq.read_table(directory / "games.parquet").to_pylist()
        }
        games = sorted({g for g in rows.game_id if day[g] <= date(season, 12, 31)})
        tune_end = min(day[g] for g in games) + timedelta(days=13)
        teams = _team_ratings(
            league, season - 1, target, team_penalty, summaries, tables
        )
        terms = game_terms(rows, games, teams, {})
        generic = histories[season].last_ratings.get("generic", (0.0, 0.0))
        extra = {}
        for name, by in (("projected", None), ("projected, early", tune_end)):
            players = season_roster(spells[season], by)
            x = np.array(
                [minutes_features(p, t, season, histories[season]) for p, t in players]
            )
            projected = project_teams(
                model.project(players, x), season, histories[season], recruit
            )
            extra[name] = team_term(rows, games, projected, generic)
        both = GameTerms(terms.games, terms.actual, {**terms.terms, **extra})
        results = compare(
            both,
            day,
            tune_end,
            {
                names[0]: ["home", "balance", "team"],
                names[1]: ["home", "balance", "projected"],
                names[2]: ["home", "balance", "team", "projected"],
                names[3]: ["home", "balance", "team", "projected, early"],
            },
        )
        errors = {r.name: r.errors for r in results}
        for name in names:
            pooled[name].append(errors[name])
        print(line(str(season), len(errors[names[0]]), errors), flush=True)
    together = {name: np.concatenate(parts) for name, parts in pooled.items()}
    print(line("all", len(together[names[0]]), together))
    print("\nminutes model, every season:")
    model = MinutesModel.learn(
        np.vstack([examples[s][0] for s in seasons]),
        np.concatenate([examples[s][1] for s in seasons]),
    )
    for name, value in zip(("intercept", *MINUTES_FEATURES), model.coefficients):
        print(f"    {name:<16}{value:+.3f}")


def carryovers(
    league: str,
    first: int = 2014,
    last: int = 2025,
    target: str = "half on 3s and FTs",
    penalty: float = 300,
    team_penalty: float = 30,
    box_prior: bool = True,
    recruit_prior: bool = True,
    recruits: str = "./recruits",
    summaries: str = "./summaries",
    tables: str = "./stints",
):
    """
    `carryover` for every season from `first` to `last`, each from the one
    before, a line a season -- and over all of them, every season's scored
    games together. Four ways to predict: last season's teams, teams and
    players fitted without a prior, teams and players as `season_ratings`
    writes them (with the box-score prior, unless `box_prior` is off), and
    those with each ranked newcomer at what his recruiting rank says
    (unless `recruit_prior` is off; learned from every season but the one
    predicted, so run `season_ratings` first). Each `t` is against the
    column before it.
    """
    box = BoxModel.load(league) if box_prior else None
    names = ["team carryover", "team + players, with estimated"]
    if box is not None:
        names.append("team + players, box prior")
    found: dict[str, Recruit] = {}
    ratings: dict[int, list[dict]] = {}
    if box is not None and recruit_prior:
        names.append("team + players, box prior + recruits")
        found = read_recruits(recruits, league)
        ratings = _rating_tables(league, tables)
    pooled: dict[str, list[np.ndarray]] = {name: [] for name in names}
    labels = ("teams", "+ players", "+ box prior", "+ recruits")[: len(names)]
    print(
        f"{'season':>6s} {'games':>6s} "
        + " ".join(
            f"{label:>11s}" + ("" if k == 0 else f" {'t':>6s}")
            for k, label in enumerate(labels)
        )
    )

    def line(head: str, n: int, errors: list[np.ndarray]) -> str:
        cells = []
        for k, e in enumerate(errors):
            cells.append(f"{np.sqrt(np.mean(e**2)):11.2f}")
            if k:
                gap = e**2 - errors[k - 1] ** 2
                cells.append(
                    f"{gap.mean() / (gap.std(ddof=1) / np.sqrt(len(gap))):6.1f}"
                )
        return f"{head:>6s} {n:6d} " + " ".join(cells)

    for season in range(first, last + 1):
        results, _, scored = _carryover(
            league,
            season,
            target,
            penalty,
            team_penalty,
            "",
            "",
            summaries,
            tables,
            quiet=True,
            box=box,
            recruits=found,
            recruit_model=(
                _recruit_model(league, ratings, found, leave_out=season)
                if found
                else None
            ),
        )
        by = {r.name: r for r in results}
        for name in names:
            pooled[name].append(by[name].errors)
        print(
            line(str(season), scored, [by[name].errors for name in names]), flush=True
        )
    together = [np.concatenate(pooled[name]) for name in names]
    print(line("all", len(together[0]), together))


def _carryover(
    league: str,
    season: int,
    target: str,
    penalty: float,
    team_penalty: float,
    tune_until: str,
    test_until: str,
    summaries: str,
    tables: str,
    quiet: bool = False,
    box: BoxModel | None = None,
    anchored_penalty: float = 1000,
    recruits: Mapping[str, Recruit] | None = None,
    recruit_model: RecruitModel | None = None,
) -> tuple[list[Result], int, int]:
    """`carryover`'s results, and how many games it tuned and scored on."""
    test_end = date.fromisoformat(test_until) if test_until else date(season, 12, 31)
    last_directory = Path(tables) / f"league={league}" / f"season={season - 1}"
    lined = pq.read_metadata(last_directory / "stints.parquet").num_rows > 0
    players: dict[str, dict[str, tuple[float, float]]] = {}
    teams: dict[str, tuple[float, float]] = {}
    for name, with_estimated in (("real lineups", False), ("with estimated", True)):
        if not with_estimated and not lined:
            continue
        built = _season_rows(league, season - 1, summaries, tables, with_estimated)
        assert built is not None, f"no tables for {league} {season - 1}"
        last_rows, last_shots = built
        y = TARGETS[target](targets(last_rows, last_shots, set(last_rows.game_id)))
        design = Design.build(last_rows)
        b = solve(design, y, last_rows.possessions, penalties(design, player=penalty))
        players[name] = player_ratings(design, b)
        if with_estimated:
            team_design = Design.build(last_rows, players=False, teams=True)
            pen = penalties(team_design, player=0, team=team_penalty)
            tb = solve(team_design, y, last_rows.possessions, pen)
            teams = {
                t: (
                    tb[team_design.team_column(i, "offense")],
                    tb[team_design.team_column(i, "defense")],
                )
                for i, t in enumerate(team_design.teams)
            }
        if not quiet:
            print(
                f"last season, {name}: {len(players[name])} players,"
                f" {len(set(last_rows.game_id))} games",
                flush=True,
            )
    if box is not None:
        built = _anchored_fit(
            league,
            season - 1,
            target,
            anchored_penalty,
            team_penalty,
            summaries,
            tables,
            box,
        )
        assert built is not None, f"no tables for {league} {season - 1}"
        last_rows, _, design, b = built
        table = ratings_table(league, season - 1, last_rows, design, b, {}, {})
        # per possession, a fifth of his team's included, as the players'
        # sums in `game_terms` need
        players["box prior"] = {
            r["athlete_id"]: (r["offense"] / 100, r["defense"] / 100)
            for r in table.to_pylist()
        }
    # This season's lineups as well: estimated, before there were real ones.
    built = _season_rows(league, season, summaries, tables, with_estimated=True)
    assert built is not None, f"no tables for {league} {season}"
    rows, _ = built
    directory = Path(tables) / f"league={league}" / f"season={season}"
    day = {
        r["game_id"]: r["date"]
        for r in pq.read_table(directory / "games.parquet").to_pylist()
    }
    games = sorted({g for g in rows.game_id if day[g] <= test_end})
    if recruit_model is not None and "box prior" in players:
        # This season's ranked newcomers, at what their rank says; the rest
        # stay newcomers, counted alike.
        rated = players["box prior"]
        ranked = {
            p: recruit_model.rating(recruits.get(p) if recruits else None, season)
            for five in (*rows.offense, *rows.defense)
            for p in five
            if p not in rated
            and recruit_features((recruits or {}).get(p), season)[0] == 1
        }
        players["box prior + recruits"] = {**rated, **ranked}
    first = min(day[g] for g in games)
    tune_end = (
        date.fromisoformat(tune_until) if tune_until else first + timedelta(days=13)
    )
    terms = game_terms(rows, games, teams, players)
    results = compare(terms, day, tune_end, variants(list(players)))
    tuned = sum(day[g] <= tune_end for g in games)
    return results, tuned, len(games) - tuned


def checks(stint_table: pa.Table, game_table: pa.Table) -> dict:
    games = game_table.to_pylist()
    lined = [game for game in games if game["has_substitutions"]]
    n_lined = max(len(lined), 1)
    possessions = sum(game["possessions"] for game in lined)
    dropped = sum(game["possessions_dropped"] for game in lined)
    points_match = sum(
        (game["home_points"], game["away_points"])
        == (game["home_final"], game["away_final"])
        for game in lined
    )
    generic = [game for game in lined if game["generic_side"]]
    return {
        "games": len(games),
        "games_with_substitutions": len(lined),
        "starters_found": round(sum(g["starters_found"] for g in lined) / n_lined, 4),
        "repairs_per_game": round(sum(g["repairs"] for g in lined) / n_lined, 2),
        "possessions_per_side_per_game": round(possessions / n_lined / 2, 1),
        "possessions_five_on_five": round(1 - dropped / max(possessions, 1), 4),
        "games_with_a_generic_side": len(generic),
        "possessions_in_them": sum(game["possessions"] for game in generic),
        "points_match_final": round(points_match / n_lined, 4),
        "stint_rows": stint_table.num_rows,
        "stint_rows_per_game": round(stint_table.num_rows / n_lined, 1),
    }


# Each rule switched on in turn, so the table says what each one adds.
_LADDER = [
    ("persistent, swap where forced", Rules(None, False, False, 0.0, 0.0, 0.0)),
    ("+ backdate swaps a third", Rules(0.36, False, False, 0.0, 0.0, 0.0)),
    ("+ snap to TV timeouts", Rules(0.36, True, False, 0.0, 0.0, 0.0)),
    ("+ starters back at half", Rules(0.36, True, True, 0.0, 0.0, 0.0)),
    ("+ swap like for like", Rules(0.36, True, True, 0.0, 400.0, 0.0)),
    ("+ foul trouble sits", Rules()),
]


def evaluate(
    league: str,
    season: int,
    train: int | None = None,
    root: str = "./plays",
    old_feed: bool = False,
):
    """
    Hard estimates rule by rule, then the on-floor probabilities -- fitted on
    `train` when given (an honest out-of-season score), otherwise the
    shipped release.
    """
    known = known_games(read_games(root, league, season), old_feed)
    print(
        f"{len(known)} games with known lineups, {league} {season}"
        + (", ids stripped as the old feed" if old_feed else "")
    )
    rows = [("nearest action", accuracy(known, _by_game(known, None)))]
    for name, rules in _LADDER:
        rows.append((name, accuracy(known, _by_game(known, rules))))
    rows.append(
        (
            "+ box-score starters and minutes",
            accuracy(known, _by_game(known, Rules(), box=True)),
        )
    )
    print(f"{'hard estimate':<34}{'players right':>14}{'all five right':>16}")
    for name, result in rows:
        print(f"{name:<34}{result.players_right:>14.1%}{result.all_five_right:>16.1%}")

    trained = known_games(read_games(root, league, train), old_feed) if train else None
    print(f"\n{'brier':<34}{'probabilities':>14}{'hard estimate':>16}")
    for box in (False, True):
        if trained is not None:
            model = fit_on_floor(league, trained, box=box)
        else:
            model = OnFloorModel.load(league, box)
        chances = chances_for(model, known, box=box)
        result = calibration(
            known,
            lambda k: chances[k.game.game_id],
            _by_game(known, Rules(), box=box),
        )
        name = "with box scores" if box else "without box scores"
        print(f"{name:<34}{result.brier:>14.4f}{result.hard_brier:>16.4f}")
        if not box:
            print("  calibration (mean chance -> share really on):")
            for mean, real, n in result.deciles:
                print(f"    {mean:5.2f} -> {real:5.2f}  ({n})")


def _by_game(known: list[Known], rules: Rules | None, box: bool = False):
    """Each game's floors under `rules` (None for nearest action), by game."""
    if rules is None:
        floors = [nearest_action_floors(k.game, k.kinds) for k in known]
    else:
        _, floors = estimate_season(known, rules, box)
    by_id = dict(zip((k.game.game_id for k in known), floors))
    return lambda k: by_id[k.game.game_id]


def fit(league: str, seasons, root: str = "./plays", old_feed: bool = False):
    """
    Fit the on-floor probabilities on known games and write the releases.
    `--seasons 2024,2025` (Fire reads that as a tuple) or one season.
    """
    years = [
        int(year)
        for year in (seasons if isinstance(seasons, (tuple, list)) else [seasons])
    ]
    known = [
        k
        for year in years
        for k in known_games(read_games(root, league, year), old_feed)
    ]
    for box in (False, True):
        model = fit_on_floor(league, known, box=box)
        path = model.save(seasons=years, games=len(known), old_feed=old_feed)
        print(f"wrote {path}")
        for name, value in zip(FEATURES, model.coefficients):
            print(f"    {name:<26}{value:+.3f}")


# Where `chain_weeks` caches each season for `chain` and `newcomer_fits`:
# rebuildable, so not committed.
CHAIN_WEEKS = "./chain-weeks"


def _chain_cache(cache: str, league: str, season: int) -> Path:
    return Path(cache) / f"league={league}" / f"season={season}.pkl"


def _load_chain_cache(cache: str, league: str, season: int) -> dict | None:
    path = _chain_cache(cache, league, season)
    if not path.exists():
        return None
    with path.open("rb") as file:
        return pickle.load(file)


def calibrate(
    league: str,
    season: int = 2025,
    side: str = "total",
    prior: str = "half",
    penalty: float = 1000,
    team_penalty: float = 30,
    target: str = "half on 3s and FTs",
    summaries: str = "./summaries",
    tables: str = "./stints",
):
    """
    Are the ratings' posterior variances right? Fit two random halves of the
    season's games apart -- each with targets and, `prior` "half", box-score
    priors from its own games only ("none": no prior) -- and set how far
    each player's two ratings (`side`: total, offense or defense) differ
    against how far `posterior.split_half` says they should: observed over
    predicted, 1 when calibrated.
    """
    built = _season_rows(league, season, summaries, tables, with_estimated=True)
    assert built is not None, f"no tables for {league} {season}"
    rows, shot_rows = built
    design = Design.build(rows, teams=True)
    games = sorted(set(rows.game_id))
    in_a = {g for g in games if zlib.crc32(g.encode()) % 2 == 0}
    halves = {"A": in_a, "B": set(games) - in_a}
    half_a = np.array([g in in_a for g in rows.game_id])
    fitted = {
        h: TARGETS[target](targets(rows, shot_rows, g)) for h, g in halves.items()
    }
    if prior == "half":
        box, lines = (
            BoxModel.load(league),
            list(read_box_lines(summaries, league, season)),
        )
        means = {h: box.prior(design, box_profile(lines, g)) for h, g in halves.items()}
    else:
        means = {h: np.zeros(design.columns) for h in halves}
    found = split_half(
        design,
        Reported.build(rows, design),
        rows.possessions.astype(float),
        half_a,
        fitted,
        means,
        penalties(design, player=penalty, team=team_penalty),
        side,
    )
    before = {
        r["athlete_id"] for r in _rating_tables(league, tables).get(season - 1, [])
    }
    new = np.array([p not in before for p in design.players])
    seen = found.possessions > 0
    print(
        f"{league} {season}, {side}, prior {prior}, penalty {penalty:g}: observed / predicted"
    )
    print(f"    {'':22s} {'n':>5s} {'obs/pred':>8s} {'pred sd':>8s} {'obs sd':>7s}")
    groups = [("all", seen)] + [
        (
            f"{lo}-{hi} possessions",
            seen & (found.possessions >= lo) & (found.possessions < hi),
        )
        for lo, hi in ((0, 100), (100, 300), (300, 1000), (1000, 2000), (2000, 10**9))
    ]
    groups += [
        ("newcomers 300+", seen & new & (found.possessions >= 300)),
        ("returners 300+", seen & ~new & (found.possessions >= 300)),
    ]
    for name, g in groups:
        if g.sum():
            d2, pred = found.difference[g] ** 2, found.predicted[g]
            print(
                f"    {name:22s} {g.sum():5d} {d2.mean() / pred.mean():8.2f}"
                f" {np.sqrt(pred.mean()):8.2f} {np.sqrt(d2.mean()):7.2f}"
            )


def chain_weeks(
    league: str,
    first: int = 2013,
    last: int = 2025,
    weeks: int = 16,
    target: str = "half on 3s and FTs",
    summaries: str = "./summaries",
    tables: str = "./stints",
    cache: str = CHAIN_WEEKS,
    profile: bool = True,
):
    """
    Cache what `chain` and `newcomer_fits` read of each season: its rows and
    design, the whole season's targets and box-score priors, and for each of
    its first `weeks` weeks the games before it, the week's games, and the
    targets and box-score priors from the games before it only. A few
    minutes a season.

    With `profile`, each target's shooters have their skill profiles
    (`ratings.targets`, `skill_profile`), carried season to season: each
    season's cache keeps the profiles it started from ("profile") and the
    ones it ends with ("profile_end"), which the next season -- run now or
    later -- starts from. Needs every season's events (`events`).
    """
    box = BoxModel.load(league)
    carried: ProfileState | None = None
    if profile and first > 2013:
        before = _load_chain_cache(cache, league, first - 1)
        carried = before.get("profile_end") if before else None
    for season in range(first, last + 1):
        built = _season_rows(league, season, summaries, tables, with_estimated=True)
        if built is None:
            print(f"{league} {season}: not built, skipped")
            continue
        rows, shot_rows = built
        design = Design.build(rows, teams=True)
        directory = Path(tables) / f"league={league}" / f"season={season}"
        day = {
            r["game_id"]: r["date"]
            for r in pq.read_table(directory / "games.parquet").to_pylist()
        }
        games = sorted(set(rows.game_id))
        start = min(day[g] for g in games)
        lines = list(read_box_lines(summaries, league, season))
        inputs = None
        if profile:
            if not (directory / "events.parquet").exists():
                raise FileNotFoundError(
                    f"no events.parquet for {league} {season}: run `build.py events` first"
                )
            inputs = ProfileInputs(read_season_events(tables, league, season), carried)

        def box_for(train: set[str]) -> tuple[np.ndarray, np.ndarray]:
            seen_box = box_profile(lines, train)
            seen = set(seen_box.players)
            return box.prior(design, seen_box), np.array(
                [p in seen for p in design.players]
            )

        found = []
        for k in range(weeks + 1):
            cut = start + timedelta(days=7 * k)
            train = {g for g in games if day[g] < cut}
            test = [g for g in games if cut <= day[g] < cut + timedelta(days=7)]
            if not test:
                break
            if train:
                y = TARGETS[target](targets(rows, shot_rows, train, inputs))
                mean, has = box_for(train)
            else:
                y = np.zeros(len(rows))
                mean, has = (
                    np.zeros(design.columns),
                    np.zeros(len(design.players), bool),
                )
            found.append(
                {
                    "cut": cut,
                    "train": train,
                    "test": test,
                    "y": y.astype(np.float32),
                    "box": mean,
                    "has_box": has,
                }
            )
        mean, has = box_for(set(games))
        ended = _profile_end(rows, shot_rows, inputs) if inputs is not None else None
        path = _chain_cache(cache, league, season)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(
                {
                    "rows": rows,
                    "design": design,
                    "day": day,
                    "weeks": found,
                    "y": TARGETS[target](targets(rows, shot_rows, set(games), inputs)),
                    "box": mean,
                    "has_box": has,
                    "profile": carried,
                    "profile_end": ended,
                },
                file,
                protocol=5,
            )
        carried = ended
        print(f"{league} {season}: {len(found)} weeks, wrote {path}", flush=True)


def _profile_end(
    rows: Rows, shot_rows: Sequence[Mapping], inputs: ProfileInputs
) -> ProfileState:
    """The profiles a season leaves the next (`skill_profile.season_end`),
    make rates adjusted on a shot model of all its shots."""
    shots = Shots.from_rows(shot_rows)
    counted = np.array(
        [(s["game_id"], s["stint"], s["offense_side"]) in rows.index for s in shot_rows]
    )
    chance = fit_shot_model(shots.take(counted)).chance(shots)
    return season_end(inputs.events, shots, chance, counted, inputs.carried)


def newcomer_fits(
    league: str,
    first: int = 2014,
    last: int = 2025,
    flat_sd: float = 30.0,
    recruits: str = "./recruits",
    tables: str = "./stints",
    cache: str = CHAIN_WEEKS,
):
    """
    Each season's newcomers -- never in a season's ratings before -- nearly
    unshrunk: every game fitted with returners as `season_ratings` has them
    (box score, penalty 1000) and newcomers at a flat prior (`flat_sd` per
    100 a side, around 0, no box score), with each estimate's noise from the
    posterior covariance. Writes newcomers.parquet next to the season's
    tables, for `newcomer_prior`. Run `chain_weeks` first.
    """
    ratings = _rating_tables(league, tables)
    found_recruits = read_recruits(recruits, league)
    for season in range(first, last + 1):
        data = _load_chain_cache(cache, league, season)
        if data is None:
            print(f"{league} {season}: no chain_weeks cache, skipped")
            continue
        rows, design = data["rows"], data["design"]
        before = {
            p
            for s, found in ratings.items()
            if s < season
            for p in (r["athlete_id"] for r in found)
        }
        new = [p not in before and not is_generic(p) for p in design.players]
        pen = penalties(design, player=1000.0, team=30.0)
        mean = data["box"].copy()
        for i, is_new in enumerate(new):
            if is_new:
                pen[2 * i : 2 * i + 2] = SIGMA**2 / (flat_sd / 100) ** 2
                mean[2 * i : 2 * i + 2] = 0.0
        w = rows.possessions.astype(float)
        b = solve(design, data["y"], w, pen, prior=mean)
        cov = covariance(design, w, pen)
        reported = Reported.build(rows, design)
        offense, defense = reported.means(b)
        var_offense, var_defense, both = reported.variances(cov)
        del cov
        possessions = design.column_squares(w)
        out = []
        for i, p in enumerate(design.players):
            if not new[i]:
                continue
            recruit = found_recruits.get(p)
            ranked = recruit is not None and recruit_features(recruit, season)[0] > 0
            out.append(
                {
                    "season": season,
                    "athlete_id": p,
                    "rank": recruit.rank if recruit is not None and ranked else None,
                    "possessions": possessions[2 * i],
                    "offense": 100 * offense[i],
                    "defense": 100 * defense[i],
                    "var_offense": 1e4 * var_offense[i],
                    "var_defense": 1e4 * var_defense[i],
                    "cov": 1e4 * both[i],
                }
            )
        path = (
            Path(tables) / f"league={league}" / f"season={season}" / "newcomers.parquet"
        )
        pq.write_table(
            pa.Table.from_pylist(out, schema=NEWCOMER_SCHEMA), path, compression="zstd"
        )
        print(f"{league} {season}: {len(out)} newcomers, wrote {path}", flush=True)


def newcomer_prior(
    league: str,
    noise_offense: float = 1.0,
    noise_defense: float = 1.0,
    tables: str = "./stints",
):
    """
    Learn what a newcomer is worth, and how sure, by his recruiting rank
    (`newcomers.NewcomerPrior`) from every season's newcomers.parquet (run
    `newcomer_fits` first), and write it to `releases/`: commit what this
    changes. Each side's noise can be scaled by its `calibrate` result.
    """
    found = [
        NewcomerEstimate(**r)
        for path in sorted(
            Path(tables).glob(f"league={league}/season=*/newcomers.parquet")
        )
        for r in pq.read_table(path).to_pylist()
    ]
    rank = np.array([n.rank or 0 for n in found])
    total = np.array([n.offense + n.defense for n in found])
    noise = np.array([n.var_offense + n.var_defense + 2 * n.cov for n in found])
    print(
        f"{league}: newcomers' first-season total per 100, talent with the noise taken out"
    )
    for name, lo, hi in (
        ("1-5", 1, 5),
        ("6-10", 6, 10),
        ("11-25", 11, 25),
        ("26-50", 26, 50),
        ("51-100", 51, 100),
        ("unranked", 0, 0),
    ):
        g = (rank >= lo) & (rank <= hi) & (noise < 2 * MAX_NOISE)
        mean, sd = normal_eb(total[g], noise[g])
        print(f"    {name:9s} {g.sum():6d}  mean {mean:+5.1f}  sd {sd:4.1f}")
    model = NewcomerPrior.learn(league, found, (noise_offense, noise_defense))
    path = model.save(
        seasons=sorted({n.season for n in found}),
        newcomers=len(found),
        noise_scale={"offense": noise_offense, "defense": noise_defense},
    )
    print(f"wrote {path}")
    for label, recruit in (
        ("#1", 1),
        ("#3", 3),
        ("#10", 10),
        ("#25", 25),
        ("#50", 50),
        ("#100", 100),
        ("unranked", None),
    ):
        r = Recruit("", 0, recruit, 0) if recruit else None
        (mo, vo), (md, vd) = model.side("offense", r, 0), model.side("defense", r, 0)
        print(
            f"    {label:9s} off {100 * mo:+5.1f} ± {100 * np.sqrt(vo):3.1f}"
            f"  def {100 * md:+5.1f} ± {100 * np.sqrt(vd):3.1f}"
        )


@dataclass(frozen=True)
class _WeekFit:
    """One week's fit in the chain: `b` from the games before its cut,
    `train` which of the season's rows those are; `data` is the season's
    `chain_weeks` cache; `penalty` each column's, for its posterior."""

    season: int
    week: int
    train: np.ndarray
    b: np.ndarray
    data: dict
    penalty: np.ndarray | None = None


@dataclass(frozen=True)
class Carried:
    """What a season's end leaves the chain's next season: every player's
    state and the season's end (`chain.SeasonEnd`). `_chain_fits` resumes
    from one."""

    season: int
    states: Mapping[str, PlayerState]
    last_end: SeasonEnd
    # returners' moves by (seasons rated, ranked recruit), for
    # `ChainSettings.development_source` "chain": (offense, defense, weight)
    moves: Mapping[tuple[int, bool], list[tuple[float, float, float]]] = field(
        default_factory=dict
    )


def _learned_steps(
    moves: Mapping[tuple[int, bool], list[tuple[float, float, float]]],
    split: bool,
    least: float = 20000.0,
) -> dict[tuple[int, bool], tuple[float, float]]:
    """Each (seasons rated, ranked) key's possession-weighted mean move, per
    possession (off, def); without `split` both rankings share one. A key with
    under `least` possessions behind it is left out."""
    pooled: dict[tuple[int, bool], list[tuple[float, float, float]]] = {}
    for (n, ranked), found in moves.items():
        pooled.setdefault((n, ranked and split), []).extend(found)
    out = {}
    for key, found in pooled.items():
        a = np.array(found)
        if a[:, 2].sum() >= least:
            w = a[:, 2] / a[:, 2].sum()
            out[key] = (float(w @ a[:, 0]), float(w @ a[:, 1]))
    return out


def _chain_fits(
    league: str,
    settings: ChainSettings,
    first: int,
    last: int,
    weeks: int,
    recruits: str,
    tables: str,
    cache: str,
    *,
    baseline: bool = False,
    carry_home: bool = True,
    at_end: Callable[[int, dict, np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    | None = None,
    final: dict | None = None,
    resume: Carried | None = None,
    carried: Callable[[Carried], None] | None = None,
    box_tables: str | None = None,
    box_release: str | None = None,
) -> Iterator[_WeekFit]:
    """
    The chain (`ten_minute_version.chain`), fitted week by week: every
    season after `first`, its first `weeks` weeks' fits, each on the games
    before it, then the season's end fit carried to the next. `baseline`
    rates every season alone instead. `at_end(season, data, b, penalty,
    weights)`, if given, sees each end fit and returns its columns'
    posterior variances; otherwise only those are computed. `final`, if
    given, gets what the last season carries to the next: its "states" and
    "last_end". `weeks` -1 fits only each season's end. `resume` starts after
    the season it was carried from, as if the seasons before had been fitted;
    `carried`, if given, sees what each season but the last carries, once its
    weeks have been yielded -- the two are how `team_ratings` checkpoints.
    With `settings.box_state`, each fit's box-score prior comes from the
    players' box-rate states (`box_state`) on the season's box_lines.parquet
    under `box_tables` (`tables` unless given), not the cache's, through the
    box-score regression at `box_release` (the shipped one unless given).
    """
    ratings = _rating_tables(league, tables)
    _needed(ratings, range(first, last), "season_ratings.parquet", "season_ratings")
    box_model = (
        BoxModel.load(league, Path(box_release) if box_release else None)
        if settings.box_state
        else None
    )
    box_carried: BoxState | None = None
    box_population: BoxPopulation | None = None
    # Without the box state, `box_release` re-reads the box-score prior the
    # cache's way -- rates steadied toward the league's -- from the season's
    # box lines, through another regression.
    release = (
        BoxModel.load(league, Path(box_release))
        if box_release and not settings.box_state
        else None
    )
    found = read_recruits(recruits, league)
    newcomer_prior_ = NewcomerPrior.load(league)

    def newcomer(p: str, season: int):
        r = found.get(p)
        return newcomer_prior_.side("offense", r, season), newcomer_prior_.side(
            "defense", r, season
        )

    states: dict[str, PlayerState] = dict(resume.states) if resume else {}
    moves: dict[tuple[int, bool], list[tuple[float, float, float]]] = {
        k: list(v) for k, v in (resume.moves if resume else {}).items()
    }
    last_end = resume.last_end if resume else SeasonEnd()
    # each player's box value and main team at his last season's end, for
    # `credit_history` and `transfer_*` (experiments)
    wants_history = settings.credit_history > 0
    wants_moves = (
        settings.transfer_rho != 1.0
        or settings.transfer_sd > 0
        or settings.week_mover_sd > 0
    )
    end_box: dict[str, tuple[float, float]] = {}
    end_team: dict[str, str] = {}
    for season in range((resume.season + 1) if resume else first, last + 1):
        data = _load_chain_cache(cache, league, season)
        assert data is not None, f"no chain_weeks cache for {league} {season}"
        if settings.conference_penalty > 0:
            data = conference_data(data, team_conferences(league, season))
        rows, design = data["rows"], data["design"]
        grown = development_before(ratings, season)
        steps = None
        if settings.development_source == "chain":
            learned = _learned_steps(moves, settings.development_split_ranked)
            steps = {}
            for p in data["design"].players:
                state = states.get(p)
                if state is None or is_generic(p):
                    continue
                n = min(state.seasons, 3)
                r = found.get(p)
                ranked = settings.development_split_ranked and bool(
                    r is not None and r.rank
                )
                step = learned.get((n, ranked)) or learned.get((n, False))
                if step is not None:
                    steps[p] = step

        outside = _outside_teams(tables, league, season)
        players = len(design.players)
        last_box = None
        if wants_history:
            last_box = np.full(2 * players, np.nan)
            for i, p in enumerate(design.players):
                if p in end_box:
                    last_box[2 * i], last_box[2 * i + 1] = end_box[p]
        moved = None
        if wants_moves:
            # the team a player plays for most this season, roster known as
            # `team_ratings`' week-0 projection knows it
            now = possession_shares(design, rows.possessions.astype(float))
            moved = np.array(
                [
                    now.team[i] >= 0
                    and p in end_team
                    and design.teams[now.team[i]] != end_team[p]
                    for i, p in enumerate(design.players)
                ]
            )
        lines = (
            read_season_lines(box_tables or tables, league, season)
            if box_model is not None
            else None
        )
        if lines is not None and box_population is None:
            box_population = fit_population(lines.totals(set(lines.game)))
        raw = (
            lines_from_table(
                pq.read_table(
                    Path(box_tables or tables)
                    / f"league={league}"
                    / f"season={season}"
                    / "box_lines.parquet"
                )
            )
            if release is not None
            else None
        )

        def release_box(games: set[str]) -> tuple[np.ndarray, np.ndarray]:
            """The cache's box-score prior on `games`, through `release`."""
            assert release is not None and raw is not None
            if not games:
                return np.zeros(design.columns), np.zeros(players, bool)
            profile = box_profile(raw, games)
            seen = set(profile.players)
            return release.prior(design, profile), np.array(
                [p in seen for p in design.players]
            )

        def box_of(games: set[str]):
            """The box-score prior from the box-rate states on `games`: (box,
            has, the variance its rates leave, totals, posterior)."""
            assert lines is not None and box_model is not None
            assert box_population is not None
            totals = lines.totals(games)
            m, c = box_update(totals, box_population, box_carried, settings.box_rho)
            values, var = box_values(box_model, totals, m, c)
            at = {a: j for j, a in enumerate(totals.athletes)}
            box = np.zeros(design.columns)
            extra = np.zeros(2 * players)
            has = np.zeros(players, bool)
            for i, p in enumerate(design.players):
                j = at.get(p)
                if j is None or totals.minutes[j] <= 0:
                    continue
                box[2 * i : 2 * i + 2] = values[j]
                extra[2 * i : 2 * i + 2] = settings.box_noise * var[j]
                has[i] = True
            return box, has, extra, totals, m, c

        def priors_for(
            box: np.ndarray,
            has: np.ndarray,
            weight: np.ndarray,
            end: bool = False,
            extra: np.ndarray | None = None,
        ):
            if baseline:
                return baseline_priors(design, box)
            return chained_priors(
                design,
                season,
                states,
                newcomer,
                box,
                has,
                settings,
                grown,
                last_end,
                end,
                outside,
                shares=possession_shares(design, weight)
                if settings.role_offense
                or settings.role_defense
                or settings.credit_box
                or settings.box_exposure
                or settings.box_centered
                else None,
                box_extra=extra,
                last_box=last_box,
                moved=moved,
                steps=steps,
            )

        if season > first:
            b = None
            # each week's games are the last week's and more: its X'WX is
            # the last week's plus the new rows'
            normal, before = None, np.zeros(len(rows), bool)
            for k, week in enumerate(data["weeks"][: weeks + 1]):
                train = np.array([g in week["train"] for g in rows.game_id])
                box, has, extra = week["box"], week["has_box"], None
                if lines is not None:
                    box, has, extra, *_ = box_of(set(week["train"]))
                elif release is not None:
                    box, has = release_box(set(week["train"]))
                mean, pen = priors_for(box, has, rows.possessions * train, extra=extra)
                added = weighted_gram(design, rows.possessions * (train & ~before))
                normal = added if normal is None else normal + added
                before = train
                b = solve(
                    design,
                    week["y"].astype(float),
                    rows.possessions * train,
                    pen,
                    prior=mean,
                    start=b,
                    normal=normal,
                )
                yield _WeekFit(season, k, train, b, data, pen)
        w = rows.possessions.astype(float)
        box, has, extra = data["box"], data["has_box"], None
        if lines is not None:
            box, has, extra, totals, m, c = box_of(set(rows.game_id))
            kept = dict(box_carried.players) if box_carried is not None else {}
            kept.update({a: (m[j], c[j]) for j, a in enumerate(totals.athletes)})
            box_population = fit_population(totals)
            box_carried = BoxState(box_population, kept)
        elif release is not None:
            box, has = release_box(set(rows.game_id))
        mean, pen = priors_for(box, has, w, end=True, extra=extra)
        b = solve(design, data["y"], w, pen, prior=mean)
        if wants_history or wants_moves:
            ended = possession_shares(design, w)
            for i, p in enumerate(design.players):
                if has[i]:
                    end_box[p] = (float(box[2 * i]), float(box[2 * i + 1]))
                if ended.team[i] >= 0:
                    end_team[p] = design.teams[ended.team[i]]
        last_end = SeasonEnd.of(design, b)
        if not carry_home:
            last_end = SeasonEnd(teams=last_end.teams)
        # the last season's covariance is only for its ratings table
        if not baseline and (at_end is not None or season < last or final is not None):
            if at_end is not None:
                square = at_end(season, data, b, pen, w)
            else:
                # carrying needs only each column's variance
                square = variances(design, w, pen, settings.sigma)
            on_floor = design.column_squares(w)
            if settings.development_source == "chain":
                for i, p in enumerate(design.players):
                    state = states.get(p)
                    if (
                        state is None
                        or is_generic(p)
                        or season - state.season > settings.gap
                        or on_floor[2 * i] < settings.development_min_possessions
                    ):
                        continue
                    r = found.get(p)
                    key = (min(state.seasons, 3), bool(r is not None and r.rank))
                    moves.setdefault(key, []).append(
                        (
                            float(b[2 * i] - state.offense),
                            float(b[2 * i + 1] - state.defense),
                            float(on_floor[2 * i]),
                        )
                    )
            states = carry(design, b, square, on_floor, season, states)
            if carried is not None and season < last:
                carried(Carried(season, states, last_end, moves))
    if final is not None:
        final["states"], final["last_end"] = states, last_end


def chain(
    league: str,
    variant: str = "chain",
    first: int = 2013,
    last: int = 2025,
    weeks: int = 10,
    box_sd: float = 2.97,
    drift_sd: float = 1.5,
    week_drift_sd: float = 0.75,
    gap: int = 2,
    team_penalty: float = 300.0,
    grow: bool = True,
    flat_sd: float = 0.0,
    program: float = 1.0,
    outside_sd: float = 10.0,
    role_offense: float | None = None,
    role_defense: float | None = None,
    role_at_end: bool = False,
    carry_home: bool = True,
    conference_penalty: float | None = None,
    write_ratings: bool = True,
    recruits: str = "./recruits",
    tables: str = "./stints",
    cache: str = CHAIN_WEEKS,
    settings: Mapping | None = None,
    score: str = "lineups",
    box_tables: str | None = None,
    box_release: str | None = None,
):
    """
    Chained ratings (`ten_minute_version.chain`), tested week by week: in
    every season after `first`, each of its first `weeks` weeks' games
    predicted from a fit on the games before it, with their real lineups.
    `variant` "baseline" is every season alone, as `season_ratings` rates
    it. `carry_home` starts each season at the last one's home edge, and
    `program` each team at that much of its last column; returners drift
    `week_drift_sd` per season in the weekly fits, `drift_sd` in the
    season-end fit that's carried. `role_offense` and `role_defense` are
    the role slopes (`chain.ROLE`'s for the league unless given; 0 is off),
    and `conference_penalty` the conferences' columns' (`chain.CONFERENCE`'s
    unless given; 0 is none). Real lineups mark a team down for the bench minutes of its blowouts, so
    judge a role change on predictions from shares, not on these. Writes each
    prediction's error under `cache`, and -- the chain, unless
    `write_ratings` is off -- each season's ratings with their sds,
    chained_ratings.parquet next to its tables; prints the errors by week
    against the baseline's, if run. Run `chain_weeks` first (and
    `season_ratings`, for development).

    `settings` overrides any of the chain's settings last, as
    `team_ratings`' does. `score` "shares" predicts each game from its
    sides' players' shares so far instead of its lineups (`_share_margins`):
    how a lineup-composition change has to be judged.
    """
    overrides = dict(settings or {})
    chosen = league_settings(
        league,
        box_sd=box_sd,
        drift_sd=drift_sd,
        week_drift_sd=week_drift_sd,
        gap=gap,
        team_penalty=team_penalty,
        development=grow,
        flat_sd=flat_sd,
        program=program,
        outside_sd=outside_sd,
        role_at_end=role_at_end,
    )
    if conference_penalty is not None:
        chosen = dataclasses.replace(chosen, conference_penalty=conference_penalty)
    if role_offense is not None or role_defense is not None:
        chosen = dataclasses.replace(
            chosen,
            role_offense=role_offense or 0.0,
            role_defense=role_defense or 0.0,
        )
    chosen = dataclasses.replace(chosen, **overrides)
    ratings = _rating_tables(league, tables)
    errors: list[dict] = []

    def write_table(season, data, b, pen, w) -> np.ndarray:
        """The season's chained_ratings.parquet; its covariance's diagonal."""
        rows, design = data["rows"], data["design"]
        cov = covariance(design, w, pen, chosen.sigma)
        square = np.diagonal(cov).copy()
        reported = Reported.build(rows, design)
        names = {r["athlete_id"]: r["athlete_name"] for r in ratings.get(season, [])}
        possessions = design.column_squares(w)
        table = chained_table(
            league, season, design, reported, b, cov, possessions, names
        )
        del cov
        path = (
            Path(tables)
            / f"league={league}"
            / f"season={season}"
            / "chained_ratings.parquet"
        )
        pq.write_table(table, path, compression="zstd")
        return square

    def season_done(season: int) -> None:
        e = np.array([r["error"] for r in errors if r["season"] == season])
        if len(e):
            print(
                f"{league} {season}: weeks 0-{weeks} rmse {np.sqrt(np.mean(e**2)):.3f}",
                flush=True,
            )

    current = None
    for fit in _chain_fits(
        league,
        chosen,
        first,
        last,
        weeks,
        recruits,
        tables,
        cache,
        baseline=variant == "baseline",
        carry_home=carry_home,
        at_end=write_table if write_ratings and variant != "baseline" else None,
        box_tables=box_tables,
        box_release=box_release,
    ):
        if fit.season != current:
            if current is not None:
                season_done(current)
            current = fit.season
        rows, design = fit.data["rows"], fit.data["design"]
        games = np.array(fit.data["weeks"][fit.week]["test"], object)
        if score == "shares":
            games, predicted, actual = _share_margins(
                rows, design, fit.b, fit.train, games
            )
        else:
            predicted, actual = game_margins(rows, design.times(fit.b), games)
        errors += [
            {"season": fit.season, "week": fit.week, "game_id": g, "error": float(e)}
            for g, e in zip(games, predicted - actual)
        ]
    if current is not None:
        season_done(current)
    tag = (
        (
            variant
            if variant == "baseline"
            else (
                f"chain-box{box_sd:g}-drift{drift_sd:g}-week{week_drift_sd:g}"
                + f"-gap{gap}-team{team_penalty:g}"
                + ("" if grow else "-nogrow")
                + (f"-flat{flat_sd:g}" if flat_sd else "")
                + (f"-program{program:g}" if program else "")
                + (f"-outside{outside_sd:g}" if outside_sd != 10.0 else "")
                + f"-role{chosen.role_offense:g},{chosen.role_defense:g}"
                + ("-at-end" if chosen.role_at_end else "")
                + ("" if carry_home else "-nohome")
                + (
                    f"-conference{chosen.conference_penalty:g}"
                    if chosen.conference_penalty
                    else ""
                )
                + "".join(
                    f"-{k}{v:g}" if isinstance(v, (int, float)) else f"-{k}{v}"
                    for k, v in sorted(overrides.items())
                )
            )
        )
        + ("-shares" if score == "shares" else "")
        + (f"-{Path(box_release).stem}" if box_release else "")
    )
    path = Path(cache) / f"{league}-{tag}-errors.parquet"
    pq.write_table(pa.Table.from_pylist(errors), path)
    print(f"wrote {path}")
    reference = Path(cache) / f"{league}-baseline-errors.parquet"
    if variant != "baseline" and reference.exists():
        _chain_summary(errors, pq.read_table(reference).to_pylist())


# `_share_margins`: a player with no share yet, who played, counts at this
# share; a team's rotation (this share so far and up) counts only if he played,
# and its bench at its usual share whether it played or not -- a bench
# player's minutes are usage, not availability.
_SHARE_NEW = 0.05
_SHARE_ROTATION = 0.2


def _share_margins(
    rows: Rows,
    design: Design,
    b: np.ndarray,
    train: np.ndarray,
    games: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Each of `games`' home margin predicted as a game is before it's played:
    each side its team's players at their shares of its possessions in the
    `train` rows (`possession_shares`) -- its rotation if they played, its
    bench as usual, anyone new who played at `_SHARE_NEW` -- scaled to five,
    with its team's columns (and its conference's); at the game's
    possessions. A generic side is its generic players. (games, predicted,
    actual) for the games with both sides in the rows.

    The lineups that played can't judge a change in how a team's credit is
    split: a bench plays most in its team's blowouts, so a bench marked down
    marks its team down in exactly the games it won big.
    """
    players = len(design.players)
    shares = possession_shares(design, (rows.possessions * train).astype(float))
    on_floor = design.matrix.tocsc()[:, 0 : 2 * players : 2].tocsr()
    generic = np.array([is_generic(p) for p in design.players])
    team_at = {t: j for j, t in enumerate(design.teams)}
    wanted = set(games)
    by_game: dict[str, list[int]] = {}
    for i, g in enumerate(rows.game_id):
        if g in wanted:
            by_game.setdefault(g, []).append(i)
    found, predicted, actual = [], [], []
    for g in games:
        idx = np.array(by_game.get(g, []), int)
        if not len(idx):
            continue
        sides = {}
        for home_side in (True, False):
            r = idx[rows.offense_home[idx] == home_side]
            if not len(r):
                break
            sub = on_floor[r]
            played = np.unique(sub.indices[sub.data > 0])
            team_id = rows.offense_team[r[0]]
            team = team_at.get(team_id, -1) if team_id else -1
            if generic[played].any():
                # a generic side is one column, the whole side's
                chosen = played[generic[played]]
                weight = np.ones(len(chosen))
            else:
                mine = (shares.team == team) & (team >= 0)
                share = np.where(np.isnan(shares.share), _SHARE_NEW, shares.share)
                did = np.zeros(players, bool)
                did[played] = True
                chosen = np.flatnonzero(
                    (mine & (share >= _SHARE_ROTATION) & did)
                    | (mine & (share < _SHARE_ROTATION))
                    | (did & ~mine)
                )
                weight = 5 * share[chosen] / share[chosen].sum()
            offense = float((b[2 * chosen] * weight).sum())
            defense = float((b[2 * chosen + 1] * weight).sum())
            if team_id:
                for o, d in design.team_columns(team_id):
                    offense += float(b[o])
                    defense += float(b[d])
            sides[home_side] = (
                offense,
                defense,
                float(rows.home[r[0]]),
                float(rows.possessions[r].sum()),
                float(rows.points[r].sum()),
            )
        if len(sides) < 2:
            continue
        (ho, hd, hh, hp, hpts), (ao, ad, ah, ap, apts) = sides[True], sides[False]
        base, edge = b[design.baseline], b[design.home]
        home_rate = base + hh * edge + ho - ad
        away_rate = base + ah * edge + ao - hd
        found.append(g)
        predicted.append(hp * home_rate - ap * away_rate)
        actual.append(hpts - apts)
    return np.array(found, object), np.array(predicted), np.array(actual)


# How a team's available net (`_available`) values a player who might miss:
# (own, box), his own columns times the first plus his box-score prior times
# the second. Measured on 2025-26 held-out games, a regular's absence cost
# about 0.8 own + 1.2 box womens and 0.3 + 1.0 mens. Womens team-ratings
# backfills, 2014-2025, scored from pregame shares: (0.8, 1.2) Brier
# -1.38e-4 (t -6.3, 11 of 12 seasons), -16.4e-4 on the 6% of games it moves;
# (1, 1) -1.32; (0.5, 1) -0.80; box alone (0, 1) +0.23. Through Cassandra's
# glicko_players at its published fit, 2019-2025: -1.24 +- 0.32e-4. Mens
# backfills through the same, 2014-2025, paired by game: (0.3, 1.0) -0.42 +-
# 0.16e-4 (10 of 12 seasons; 2019-2025 -0.54 +- 0.21); (0.5, 1) -0.42 +-
# 0.15 (8 of 12); (0.8, 1.2) -0.24; (1, 1) -0.11.
ABSENT: dict[str, tuple[float, float]] = {"mens": (0.3, 1.0), "womens": (0.8, 1.2)}


def _available(
    league: str,
    design: Design,
    b: np.ndarray,
    teams: list[str],
    observed: Mapping[str, Mapping[str, float]],
    projected: Mapping[str, Mapping[str, float]],
    season_games: SeasonGames,
    as_of: date,
    box: np.ndarray | None = None,
    absent: tuple[float, float] = (1.0, 0.0),
) -> dict[str, float]:
    """Each of `teams`' net per possession averaged over who might miss its
    next game (`availability.expected_net`), from its games so far. A team
    that hasn't played has nothing yet to say who's missing, and one rated
    as the generic player has no one to miss: neither is here.

    `absent` (own, box) values what a team loses when a player misses: his
    own columns times the first, plus his box-score prior (`box`, over the
    design's columns) times the second, for a player who has one. Only the
    drop is valued that way; the team at full strength stays at its own
    columns, so (1, 0) is the plain expected net. On 2025-26's held-out
    games a regular's absence cost his team about 0.8 of his own columns
    and 1.2 of his box value womens, 0.3 and 1.0 mens."""
    at = {p: i for i, p in enumerate(design.players)}
    values = {p: float(b[2 * i] + b[2 * i + 1]) for p, i in at.items()}
    blend = None
    if box is not None and absent != (1.0, 0.0):
        own_w, box_w = absent
        blend = {
            p: own_w * values[p] + box_w * float(box[2 * i] + box[2 * i + 1])
            if box[2 * i] or box[2 * i + 1]
            else values[p]
            for p, i in at.items()
        }
    out = {}
    for team in teams:
        games = season_games.before(team, as_of)
        expected = team_shares(observed, projected, team)
        if not games.shares or any(is_generic(p) for p in expected):
            continue
        healthy = healthy_shares(expected, games)
        chances = chances_in(league, list(healthy), games)
        net = expected_net(healthy, values, chances, games)
        if blend is not None:
            everyone = {p: 1.0 for p in healthy}
            full = expected_net(healthy, values, everyone, games)
            lost = expected_net(healthy, blend, everyone, games) - expected_net(
                healthy, blend, chances, games
            )
            net = full - lost
        for o, d in design.team_columns(team):
            net += float(b[o] + b[d])
        out[team] = net
    return out


def team_ratings(
    league: str,
    first: int = 2013,
    last: int = 2025,
    weeks: int = 24,
    recruits: str = "./recruits",
    summaries: str = "./summaries",
    tables: str = "./stints",
    cache: str = CHAIN_WEEKS,
    out: str = "./team-ratings",
    checkpoint: str | None = None,
    settings: Mapping | None = None,
    absent_own: float | None = None,
    absent_box: float | None = None,
    hindsight: str | None = None,
):
    """
    Every team's rating as of each week's cut in every season after
    `first` (`ten_minute_version.team_ratings`), from the chain's weekly
    fits: `{out}/{league}_player_ratings.csv`, the file Cassandra's mens
    and womens models read. Run `chain_weeks` with at least `weeks` weeks
    first, so the cuts reach the season's end. Each season's week-0 shares
    are projected by a minutes model learned on the seasons before it.

    A team's projection, before its first game, is over everyone who played
    for it that season: ESPN serves only current rosters, so that's the
    nearest a past season has to the roster a morning reads. Counting only
    those who'd played within three weeks of the opener -- leaving out a
    transfer who arrived in December -- read further from a real roster,
    not nearer: it drops everyone who starts a season hurt, whom a roster
    lists. Womens Brier in Cassandra +56e-5 against everyone.

    `checkpoint`, a file path, makes the backfill resumable: after each
    season it saves what the chain carries into the next and the rows so
    far, and a run that finds a save for the same league, seasons and weeks
    starts after its season. A league is one to four hours, and a spot
    reclaim otherwise costs all of it. The rows come out the same either way.

    `settings` overrides the chain's (`chain.league_settings`), e.g.
    `{"role_offense": 0.75}`: how a setting is judged on predictions from
    pregame shares, the way a game is predicted, rather than on the real
    lineups `chain` scores -- which a role change can't be judged on.
    `absent_own` and `absent_box` value a missing player in the available
    net (`_available`); `ABSENT`'s for the league unless given.
    """
    default_own, default_box = ABSENT[league]
    absent_own = default_own if absent_own is None else absent_own
    absent_box = default_box if absent_box is None else absent_box
    spells = _spells(league, tables)
    _needed(spells, range(first, last + 1), "minutes.parquet", "minutes")
    _needed(
        _rating_tables(league, tables),
        range(first, last),
        "season_ratings.parquet",
        "season_ratings",
    )
    history = _histories(league, tables, spells, read_recruits(recruits, league))
    histories = {season: history(season) for season in spells}
    examples = _minutes_examples(spells, histories)

    def projected_shares(season: int) -> dict[str, dict[str, float]]:
        if season not in spells:
            return {}
        before = [s for s in examples if s < season] or [
            s for s in examples if s != season
        ]
        model = MinutesModel.learn(
            np.vstack([examples[s][0] for s in before]),
            np.concatenate([examples[s][1] for s in before]),
        )
        players = season_roster(spells[season])
        x = np.array(
            [minutes_features(p, t, season, histories[season]) for p, t in players]
        )
        projected: dict[str, dict[str, float]] = {}
        for (player, team), share in model.project(players, x).items():
            projected.setdefault(team, {})[player] = share
        return projected

    def team_names(season: int) -> dict[str, str | None]:
        return {
            c.team(side).team_id: c.team(side).name
            for c in read_context(summaries, league, season).values()
            for side in ("home", "away")
        }

    found: list[dict] = []
    floor: Floor | None = None
    last_pace: dict[str, float] = {}
    projected: dict[str, dict[str, float]] = {}
    names: dict[str, str | None] = {}
    season_games: SeasonGames | None = None
    day: dict[str, date] = {}
    row_day = np.array([], object)
    generic = division_generics(league, first)
    key = {
        "league": league,
        "first": first,
        "last": last,
        "weeks": weeks,
        "settings": dict(settings or {}),
        "absent": [absent_own, absent_box],
        "hindsight": hindsight,
    }
    saved = _load_checkpoint(checkpoint, key)
    if saved is not None:
        found = saved["found"]
        print(f"{league}: resuming after {saved['carried'].season}", flush=True)

    def save(carried: Carried) -> None:
        _save_checkpoint(checkpoint, {**key, "carried": carried, "found": found})

    # An experiment (claude/joint-state): `hindsight` "shares" rates each row's
    # team at its players' shares over the whole season, as played; "quality"
    # at its shares as of the row, through the season-end fit's columns;
    # "both" both. `available` keeps the row's own shift for who might miss.
    # The season-end fit has seen the games the rows predict: correct for each
    # game's own pull downstream.
    chosen = league_settings(league, **(settings or {}))
    # ... and "quality_players", "quality_team", "quality_offense" and
    # "quality_defense" take only those of the season-end fit's columns (its
    # players', its teams' and conferences', one side's), the rest the row's
    # own fit's: which part of hindsight's quality is worth what.
    pending: list[tuple[dict, str, Mapping[str, float], np.ndarray]] = []

    def mixed(design: Design, live: np.ndarray, end: np.ndarray) -> np.ndarray:
        if hindsight in ("quality", "both"):
            return end
        take = np.zeros(len(end), bool)
        players = 2 * len(design.players)
        if hindsight == "quality_players":
            take[:players] = True
        elif hindsight == "quality_team":
            take[players : design.baseline] = True
        else:
            side = 0 if hindsight == "quality_offense" else 1
            take[side : design.baseline : 2] = True
        return np.where(take, end, live)

    def rerate(row: dict, design: Design, b: np.ndarray, team: str, shares) -> None:
        offense, defense = team_sides(design, b, team, shares, generic)
        shift = row["available"] - row["net"]
        row["offense"], row["defense"] = offense * 100, defense * 100
        row["net"] = (offense + defense) * 100
        row["available"] = row["net"] + shift

    def at_end(season, data, b, pen, w):
        made: dict[int, np.ndarray] = {}
        for row, team, shares, live in pending:
            if id(live) not in made:
                made[id(live)] = mixed(data["design"], live, b)
            rerate(row, data["design"], made[id(live)], team, shares)
        pending.clear()
        return variances(data["design"], w, pen, chosen.sigma)

    whole: dict = {}
    for fit in _chain_fits(
        league,
        chosen,
        first,
        last,
        weeks,
        recruits,
        tables,
        cache,
        resume=saved["carried"] if saved else None,
        carried=save if checkpoint else None,
        at_end=at_end if hindsight not in (None, "shares") else None,
    ):
        if fit.week == 0:
            generic = division_generics(league, fit.season)
            if floor is None:
                before = _load_chain_cache(cache, league, fit.season - 1)
                floor = Floor.build(before["rows"]) if before else None
            if floor is not None:
                last_pace = floor.pace(np.ones(len(floor.rows), bool))
            floor = Floor.build(fit.data["rows"])
            projected = projected_shares(fit.season)
            names = team_names(fit.season)
            day = fit.data["day"]
            season_games = SeasonGames.build(floor, day)
            row_day = np.array([day[g] for g in floor.rows.game_id], object)
            whole = floor.shares(np.ones(len(floor.rows), bool))
        assert floor is not None and season_games is not None
        week = fit.data["weeks"][fit.week]
        cut = week["cut"]
        # Every team at the cut, on the games before it; then, the day after
        # each of the week's game days, the teams that played on it -- the row
        # a team's next game reads, so its availability has seen its last
        # game. A day the next cut reaches is the next fit's.
        stops: list[tuple[date, list[str], np.ndarray]] = [
            (cut, floor.teams, fit.train)
        ]
        for played_on in sorted({day[g] for g in week["test"]}):
            as_of = played_on + timedelta(days=1)
            if as_of >= cut + timedelta(days=7):
                continue
            teams = sorted(
                {
                    t
                    for g in week["test"]
                    if day[g] == played_on
                    for t in (floor.home_team.get(g), floor.away_team.get(g))
                    if t
                }
            )
            stops.append((as_of, teams, row_day < as_of))
        assert fit.penalty is not None
        lower = factor(
            fit.data["design"], floor.rows.possessions * fit.train, fit.penalty
        )
        for as_of, teams, train in stops:
            pace = floor.pace(train)
            games = floor.games(train)
            typical = float(np.mean(list((pace or last_pace or {"": 68.0}).values())))
            observed = floor.shares(train)
            made = team_rating_rows(
                league,
                fit.season,
                as_of,
                fit.data["design"],
                fit.b,
                teams,
                observed,
                projected,
                shrunk_pace(pace, games, last_pace, typical, floor.teams),
                games,
                names,
                _available(
                    league,
                    fit.data["design"],
                    fit.b,
                    teams,
                    observed,
                    projected,
                    season_games,
                    as_of,
                    fit.data["weeks"][fit.week]["box"],
                    (absent_own, absent_box),
                ),
                net_sds(
                    fit.data["design"],
                    lower,
                    {t: team_shares(observed, projected, t, generic) for t in teams},
                    generic=generic,
                ),
                generic,
            )
            if hindsight is not None:
                for row, team in zip(made, teams):
                    shares = team_shares(
                        whole if hindsight in ("shares", "both") else observed,
                        projected,
                        team,
                        generic,
                    )
                    if hindsight == "shares":
                        rerate(row, fit.data["design"], fit.b, team, shares)
                    else:
                        pending.append((row, team, shares, fit.b))
            found += made
        del lower
        if fit.week == 0:
            print(f"{league} {fit.season}: {len(floor.teams)} teams", flush=True)
    found.sort(key=lambda r: (r["season"], r["as_of"], r["team_id"]))
    path = Path(out) / f"{league}_player_ratings.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pyarrow.csv.write_csv(pa.Table.from_pylist(found, TEAM_RATING_SCHEMA), path)
    print(f"wrote {path}: {len(found)} rows")


def _load_checkpoint(path: str | None, key: Mapping) -> dict | None:
    """A `team_ratings` save at `path` for the same run (`key`), or None:
    no path, no file, or a save from other seasons or settings."""
    if path is None or not Path(path).exists():
        return None
    with Path(path).open("rb") as file:
        saved = pickle.load(file)
    if any(saved.get(k) != v for k, v in key.items()):
        print(f"{path}: a save for another run, ignored", flush=True)
        return None
    return saved


def _save_checkpoint(path: str | None, saved: Mapping) -> None:
    """`saved` to `path`, whole or not at all: written beside it, then moved
    over it, so a reclaim mid-write leaves the last save."""
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    with partial.open("wb") as file:
        pickle.dump(dict(saved), file, protocol=5)
    partial.replace(target)


LIVE_KIT = "./live"


def _kit_path(kit: str, league: str, season: int) -> Path:
    return Path(kit) / f"{league}-{season}.pkl"


def _outside_teams(tables: str, league: str, season: int) -> frozenset[str]:
    """The teams from outside Division I in a season's games, by its
    context table; none if the table isn't built."""
    path = Path(tables) / f"league={league}" / f"season={season}" / "context.parquet"
    if not path.exists():
        return frozenset()
    found: set[str] = set()
    for r in pq.read_table(path).to_pylist():
        for side in ("home", "away"):
            if not r[f"{side}_division_one"]:
                found.add(r[f"{side}_team_id"])
    return frozenset(found)


def _division_one(contexts: Mapping[str, GameContext]) -> list[str]:
    """Every team ESPN files in Division I, in a season's games."""
    return sorted(
        {
            c.team(side).team_id
            for c in contexts.values()
            for side in ("home", "away")
            if c.team(side).division_one
        }
    )


def live_kit(
    league: str,
    season: int = 2026,
    first: int = 2013,
    minutes_from: int = 2014,
    recruits: str = "./recruits",
    summaries: str = "./summaries",
    tables: str = "./stints",
    cache: str = CHAIN_WEEKS,
    out: str = LIVE_KIT,
    ratings: str = "./team-ratings",
):
    """
    What carries into `season` (`ten_minute_version.live.LiveKit`), fitted
    once from every season before it: `{out}/{league}-{season}.pkl`, what
    `live` reads each morning. Needs the `chain_weeks` cache through the
    season before, and `season_ratings` and `minutes` for every season; the
    box-score process fit reads the `summaries` and the team ratings in
    `ratings` (`{league}_player_ratings.csv`).
    """
    final: dict = {}
    for _ in _chain_fits(
        league,
        league_settings(league),
        first,
        season - 1,
        -1,
        recruits,
        tables,
        cache,
        final=final,
    ):
        pass
    spells = _spells(league, tables)
    _needed(spells, range(minutes_from, season), "minutes.parquet", "minutes")
    history = _histories(league, tables, spells, read_recruits(recruits, league))
    past = {s: history(s) for s in range(minutes_from, season) if s in spells}
    examples = _minutes_examples(spells, past)
    model = MinutesModel.learn(
        np.vstack([x for x, _ in examples.values()]),
        np.concatenate([y for _, y in examples.values()]),
    )
    before = _load_chain_cache(cache, league, season - 1)
    assert before is not None, f"no chain_weeks cache for {league} {season - 1}"
    rows = before["rows"]
    last = read_context(summaries, league, season - 1)
    kit = LiveKit(
        league,
        season,
        final["states"],
        final["last_end"],
        development_before(_rating_tables(league, tables), season),
        model,
        history(season),
        Floor.build(rows).pace(np.ones(len(rows), bool)),
        {
            c.team(side).team_id: c.team(side).name
            for c in last.values()
            for side in ("home", "away")
        },
        _division_one(last),
        _process_fit(league, season, summaries, ratings),
        before.get("profile_end"),
    )
    _print_fit(league, season, kit.process)
    path = _kit_path(out, league, season)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(kit, file, protocol=5)
    print(f"wrote {path}: {len(kit.states)} players carried")


def live(
    league: str,
    season: int = 2026,
    today: str | None = None,
    build_tables: bool = True,
    target: str = "half on 3s and FTs",
    kit: str = LIVE_KIT,
    root: str = "./plays",
    recruits: str = "./recruits",
    summaries: str = "./summaries",
    tables: str = "./stints",
    out: str = "./team-ratings",
):
    """
    Every team's rating as of `today` (default: the date now), from the
    season's games before it on the kit's priors (`ten_minute_version.live`),
    into `{out}/{league}_player_ratings.csv` -- replacing any rows already
    there for the day -- and the luck of each game before it not yet in
    `{out}/{league}_luck.csv` (`ten_minute_version.luck`). `build_tables` first rebuilds the season's stint
    tables, context and estimated possessions from `root` and `summaries`.
    A team that hasn't played is its roster (`rosters`, and anyone who has
    played for it) at projected minutes.
    """
    with _kit_path(kit, league, season).open("rb") as file:
        frozen: LiveKit = pickle.load(file)
    cut = live_as_of(today)
    directory = Path(tables) / f"league={league}" / f"season={season}"
    if build_tables and Path(root, f"league={league}", f"season={season}").exists():
        stints(league, season, root, summaries, tables)
        context(league, season, summaries, tables)
        estimated(league, season, root, summaries, tables)
        events(league, season, root, summaries, tables)
    found = read_recruits(recruits, league)
    newcomer_prior_ = NewcomerPrior.load(league)

    def newcomer(p: str, season: int):
        r = found.get(p)
        return newcomer_prior_.side("offense", r, season), newcomer_prior_.side(
            "defense", r, season
        )

    settings = league_settings(league)
    played: dict[str, dict[str, float]] = {}
    games: dict[str, int] = {}
    pace: dict[str, float] = {}
    likely: dict[str, float] = {}
    fitted: tuple[Design, np.ndarray, np.ndarray] | None = None
    season_games: SeasonGames | None = None
    built = _season_rows(league, season, summaries, tables, with_estimated=True)
    if built is not None:
        rows, shot_rows = built
        day = {
            r["game_id"]: r["date"]
            for r in pq.read_table(directory / "games.parquet").to_pylist()
        }
        before = {g for g in set(rows.game_id) if day[g] < cut}
        if before:
            design = Design.build(rows, teams=True)
            if settings.conference_penalty > 0:
                design, _ = with_conferences(
                    design,
                    np.asarray(rows.offense_team, object),
                    np.asarray(rows.defense_team, object),
                    team_conferences(league, season),
                )
            train = np.array([g in before for g in rows.game_id])
            lines = list(read_box_lines(summaries, league, season))
            profile = box_profile(lines, before)
            seen = set(profile.players)
            mean, pen = chained_priors(
                design,
                season,
                frozen.states,
                newcomer,
                box_prior := BoxModel.load(league).prior(design, profile),
                np.array([p in seen for p in design.players]),
                settings,
                frozen.grown,
                frozen.last_end,
                outside=_outside_teams(tables, league, season),
                shares=possession_shares(
                    design, (rows.possessions * train).astype(float)
                ),
            )
            inputs = None
            if frozen.profile is not None and (directory / "events.parquet").exists():
                inputs = ProfileInputs(
                    read_season_events(tables, league, season), frozen.profile
                )
            fitted_targets = targets(rows, shot_rows, before, inputs)
            y = TARGETS[target](fitted_targets)
            luck_path = Path(out) / f"{league}_luck.csv"
            known = read_luck(luck_path)
            seen = {r["game_id"] for r in known}
            contexts = read_context(summaries, league, season)
            write_luck(
                luck_path,
                merged_luck(
                    known,
                    luck_rows(
                        league,
                        season,
                        cut,
                        centered(
                            game_luck(rows, fitted_targets, before),
                            before - seen,
                            contexts,
                        ),
                        contexts,
                        day,
                    ),
                ),
            )
            write_luck(
                luck_path,
                _with_season_flow(
                    read_luck(luck_path),
                    league,
                    season,
                    root,
                    summaries,
                    cut,
                    process=frozen.process,
                ),
            )
            b = solve(design, y, rows.possessions * train, pen, prior=mean)
            fitted = design, b, factor(design, rows.possessions * train, pen)
            floor = Floor.build(rows)
            played = floor.shares(train)
            games = floor.games(train)
            pace = floor.pace(train)
            season_games = SeasonGames.build(floor, day)
            likely = _available(
                league,
                design,
                b,
                sorted(played),
                played,
                {},
                season_games,
                cut,
                box_prior,
                ABSENT[league],
            )
    listed = (
        [
            (r["athlete_id"], r["team_id"])
            for r in pq.read_table(directory / "roster.parquet").to_pylist()
        ]
        if (directory / "roster.parquet").exists()
        else []
    )
    roster = sorted(
        set(listed) | {(p, t) for t, shares in played.items() for p in shares}
    )
    roster = [(p, t) for p, t in roster if not is_generic(p)]
    x = np.array(
        [minutes_features(p, t, season, frozen.history) for p, t in roster]
    ).reshape(len(roster), len(MINUTES_FEATURES))
    projected: dict[str, dict[str, float]] = {}
    for (player, team), share in frozen.minutes.project(roster, x).items():
        projected.setdefault(team, {})[player] = share
    teams = sorted(set(projected) | set(played))
    unplayed = [t for t in teams if not games.get(t)]
    generic = division_generics(league, season)
    conference = (
        team_conferences(league, season) if settings.conference_penalty > 0 else None
    )
    blank = prior_design(
        [p for p, _ in roster] + list(GENERICS),
        [*frozen.last_end.teams, *unplayed],
        {t: c for t in unplayed if (c := conference(t))} if conference else None,
    )
    prior_mean, prior_penalty = chained_priors(
        blank,
        season,
        frozen.states,
        newcomer,
        np.zeros(blank.columns),
        np.zeros(len(blank.players), bool),
        settings,
        frozen.grown,
        frozen.last_end,
        outside=frozenset(t for t in unplayed if t not in set(frozen.division_one)),
    )
    typical = float(np.mean(list((pace or frozen.pace or {"": 68.0}).values())))
    paces = shrunk_pace(pace, games, frozen.pace, typical, teams)
    names = dict(frozen.names)
    for c in read_context(summaries, league, season).values():
        for side in ("home", "away"):
            names[c.team(side).team_id] = c.team(side).name
    new = team_rating_rows(
        league,
        season,
        cut,
        blank,
        prior_mean,
        unplayed,
        {},
        projected,
        paces,
        games,
        names,
        sds=net_sds(
            blank,
            factor(blank, np.empty(0), prior_penalty),
            {t: team_shares({}, projected, t, generic) for t in unplayed},
            generic=generic,
        ),
        generic=generic,
    )
    if fitted is not None:
        design, b, lower = fitted
        rated = [t for t in teams if games.get(t)]
        new += team_rating_rows(
            league,
            season,
            cut,
            design,
            b,
            rated,
            played,
            projected,
            paces,
            games,
            names,
            likely,
            net_sds(
                design,
                lower,
                {t: team_shares(played, projected, t, generic) for t in rated},
                generic=generic,
            ),
            generic,
        )
    path = Path(out) / f"{league}_player_ratings.csv"
    existing = (
        pyarrow.csv.read_csv(
            path,
            convert_options=pyarrow.csv.ConvertOptions(column_types=TEAM_RATING_SCHEMA),
        ).to_pylist()
        if path.exists()
        else []
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pyarrow.csv.write_csv(
        pa.Table.from_pylist(merged(existing, new), TEAM_RATING_SCHEMA), path
    )
    print(
        f"{league} {cut}: {len(new)} teams, {len(teams) - len(unplayed)} played;"
        f" wrote {path}"
    )
    crowd_path = Path(out) / f"{league}_crowds.csv"
    write_crowds(
        crowd_path,
        _with_season_crowds(read_crowds(crowd_path), league, season, summaries, cut),
    )
    # After the file predictions read is safe: a page's table is worth a
    # morning's log line, not its ratings.
    try:
        _write_live_players(
            league,
            season,
            cut,
            None
            if fitted is None
            else (design, rows, rows.possessions * train, b, lower),
            blank,
            prior_mean,
            prior_penalty,
            roster,
            projected,
            names,
            season_games,
            summaries,
            tables,
            out,
        )
    except Exception:
        traceback.print_exc()
        print(f"{league} {cut}: no players' table")


def _write_live_players(
    league: str,
    season: int,
    cut: date,
    fit: tuple[Design, Rows, np.ndarray, np.ndarray, np.ndarray] | None,
    blank: Design,
    prior_mean: np.ndarray,
    prior_penalty: np.ndarray,
    roster: list[tuple[str, str]],
    projected: Mapping[str, Mapping[str, float]],
    teams: Mapping[str, str | None],
    season_games: SeasonGames | None,
    summaries: str,
    tables: str,
    out: str,
) -> None:
    """A morning's players' table (`ten_minute_version.players`): everyone
    rated so far, and everyone on a roster who isn't, at his prior."""
    directory = Path(tables) / f"league={league}" / f"season={season}"
    names = {r["athlete_id"]: r["name"] for r in _roster_rows(directory)}
    found = directory / "players.parquet"
    if found.exists():
        names |= {
            r["athlete_id"]: r["athlete_name"]
            for r in pq.read_table(found).to_pylist()
            if r["athlete_name"]
        }
    sides = prior_team_sides(blank, prior_mean, prior_penalty)
    chances = play_chances(league, roster, season_games, cut)
    rated: list[dict] = []
    if fit is not None:
        design, rows, weight, b, lower = fit
        cov = covariance_from(lower)
        sides |= fitted_team_sides(design, b, cov)
        rated = played_rows(
            chained_table(
                league,
                season,
                design,
                Reported.build(rows, design),
                b,
                cov,
                design.column_squares(weight),
                names,
            ).to_pylist(),
            season_minutes(summaries, league, season, before=cut).to_pylist(),
            teams,
            cut,
            chances,
        )
    seen = {r["athlete_id"] for r in rated}
    waiting = waiting_rows(
        league,
        season,
        cut,
        [(p, t) for p, t in roster if p not in seen],
        projected,
        blank,
        prior_mean,
        prior_penalty,
        sides,
        names,
        teams,
        chances=chances,
    )
    path = players_path(out, league, season)
    write_players(path, rated + waiting)
    print(f"{league} {cut}: {len(rated)} played, {len(waiting)} waiting; wrote {path}")


def _roster_rows(directory: Path) -> list[dict]:
    path = directory / "roster.parquet"
    return pq.read_table(path).to_pylist() if path.exists() else []


def players(
    league: str,
    first: int | None = None,
    last: int = 2025,
    summaries: str = "./summaries",
    tables: str = "./stints",
    out: str = "./team-ratings",
):
    """
    Each finished season's players' table (`ten_minute_version.players`), from
    its `chained_ratings.parquet` (`chain`) and `minutes.parquet` (`minutes`):
    `{out}/{league}_players_{season}.csv`, from the league's first season
    worth showing unless `first` says otherwise.
    """
    for season in range(FIRST_SEASON[league] if first is None else first, last + 1):
        directory = Path(tables) / f"league={league}" / f"season={season}"
        teams = {
            c.team(side).team_id: c.team(side).name
            for c in read_context(summaries, league, season).values()
            for side in ("home", "away")
        }
        rows = played_rows(
            pq.read_table(directory / "chained_ratings.parquet").to_pylist(),
            pq.read_table(directory / "minutes.parquet").to_pylist(),
            teams,
        )
        path = players_path(out, league, season)
        write_players(path, rows)
        print(f"{league} {season}: {len(rows)} players; wrote {path}", flush=True)


def luck(
    league: str,
    first: int = 2013,
    last: int = 2025,
    weeks: int = 24,
    summaries: str = "./summaries",
    tables: str = "./stints",
    out: str = "./team-ratings",
    cache: str = CHAIN_WEEKS,
):
    """
    Every game's shooting luck in `first`-`last` (`ten_minute_version.luck`),
    each from the first weekly cut after it -- the shot model and skills
    fitted on the games before that cut, as `chain_weeks` cuts them; a
    season's last games, after its last cut, from every game of it -- into
    `{out}/{league}_luck.csv`, replacing those seasons' rows. Shooters'
    skills are their profiles where the season's `chain_weeks` cache carries
    them (and its events are built), as the ratings' targets have them.
    """
    path = Path(out) / f"{league}_luck.csv"
    rebuilt = set(range(first, last + 1))
    found = [r for r in read_luck(path) if r["season"] not in rebuilt]
    for season in range(first, last + 1):
        built = _season_rows(league, season, summaries, tables, with_estimated=True)
        if built is None:
            print(f"{league} {season}: not built, skipped")
            continue
        rows, shot_rows = built
        directory = Path(tables) / f"league={league}" / f"season={season}"
        day = {
            r["game_id"]: r["date"]
            for r in pq.read_table(directory / "games.parquet").to_pylist()
        }
        contexts = read_context(summaries, league, season)
        games = sorted(set(rows.game_id))
        start = min(day[g] for g in games)
        done: set[str] = set()
        cached = _load_chain_cache(cache, league, season) or {}
        inputs = None
        if "profile" in cached and (directory / "events.parquet").exists():
            inputs = ProfileInputs(
                read_season_events(tables, league, season), cached["profile"]
            )
        del cached
        for k in range(weeks + 2):
            cut = start + timedelta(days=7 * k)
            train = {g for g in games if day[g] < cut} if k <= weeks else set(games)
            if k > weeks:
                cut = max(day[g] for g in games) + timedelta(days=1)
            new = train - done
            if not new:
                continue
            fitted = targets(rows, shot_rows, train, inputs)
            luck_so_far = game_luck(rows, fitted, train)
            found += luck_rows(
                league,
                season,
                cut,
                centered(luck_so_far, new, contexts),
                contexts,
                day,
            )
            done |= new
        print(f"{league} {season}: {len(done)} games", flush=True)
    write_luck(path, merged_luck([], found))
    print(f"wrote {path}: {len(found)} games")


@dataclass(frozen=True)
class _SeasonBox:
    """What a season's summaries say of its games: who played where, each
    player's box line, the day, the final score."""

    contexts: dict[str, GameContext]
    lines: list[BoxLine]
    day: dict[str, date]
    finals: dict[str, tuple[int, int]]


def _season_box(league: str, season: int, summaries: str) -> _SeasonBox:
    box = _SeasonBox({}, [], {}, {})
    for game_id, summary in read_summaries(summaries, league, season):
        found = parse_context(game_id, summary)
        played = game_date(summary)
        if found is None or played is None:
            continue
        box.contexts[game_id] = found
        box.day[game_id] = played
        box.lines.extend(parse_box_lines(game_id, summary))
        final = final_score(summary)
        if final is not None:
            box.finals[game_id] = final
    return box


def _with_season_flow(
    known: list[dict],
    league: str,
    season: int,
    root: str,
    summaries: str,
    cut: date | None = None,
    process: ProcessFit | None = None,
    box: _SeasonBox | None = None,
) -> list[dict]:
    """The luck file's rows with a season's flow readings, box-score luck and
    box-score process readings (read with `process`) added
    (`luck.with_season`), from its plays under `root` and its `summaries`
    (or `box`, already read from them): the games before `cut`, filed as of
    it and what's there kept; or with no cut the whole season, rebuilt."""
    box = box or _season_box(league, season, summaries)
    contexts, lines, finals = box.contexts, box.lines, box.finals
    day = dict(box.day)
    flows: dict[str, GameFlow] = {}
    for game in read_games(root, league, season):
        # The plays' day is the one the game is filed under everywhere else;
        # a summary's is UTC, a day on for a late tip.
        day[game.game_id] = game.date
        flowed = game_flow(game)
        # Only a path that ends on the game's real score is one to read.
        if flowed is not None and flowed.points == finals.get(game.game_id):
            flows[game.game_id] = flowed
    if cut is not None:
        before = {g for g, d in day.items() if d < cut}
        contexts = {g: c for g, c in contexts.items() if g in before}
        lines = [line for line in lines if line.game_id in before]
        flows = {g: f for g, f in flows.items() if g in before}
    return with_season(
        known,
        league,
        season,
        flows,
        lines,
        contexts,
        day,
        as_of=cut,
        replace=cut is None,
        finals=finals,
        process=process,
    )


def _process_ratings(league: str, ratings: str) -> dict[str, list[Rating]]:
    """The team ratings' rows by team, in date order, from
    `{ratings}/{league}_player_ratings.csv` (`team_ratings`): the expectation
    the box-score process fit measures games against. Empty without the file."""
    path = Path(ratings) / f"{league}_player_ratings.csv"
    if not path.exists():
        return {}
    table = pyarrow.csv.read_csv(
        path,
        convert_options=pyarrow.csv.ConvertOptions(column_types=TEAM_RATING_SCHEMA),
    )
    found: dict[str, list[Rating]] = {}
    for row in sorted(table.to_pylist(), key=lambda r: r["as_of"]):
        found.setdefault(row["team_id"], []).append(
            Rating(row["as_of"], row["net"], row["pace"], row["home_edge"])
        )
    return found


def _first_rated(ratings: dict[str, list[Rating]]) -> int | None:
    """The season the team ratings begin: the first one with sides to fit."""
    days = [rows[0].as_of for rows in ratings.values() if rows]
    return _season_of(min(days)) if days else None


def _season_of(day: date) -> int:
    """The season a day is in: one starting in the fall carries its year."""
    return day.year if day.month >= 7 else day.year - 1


def _process_sides(league: str, season: int, box: _SeasonBox, ratings):
    return season_sides(season, box.lines, box.contexts, box.finals, box.day, ratings)


def _print_fit(league: str, season: int, fit: ProcessFit | None) -> None:
    if fit is None:
        print(f"{league} {season}: no box-score process fit yet", flush=True)
        return
    print(
        f"{league} {season}: process fit on {fit.rows} team-games; "
        + " ".join(f"{s} {v:+.3f}" for s, v in fit.coef.items()),
        flush=True,
    )


def _process_fit(
    league: str, season: int, summaries: str, ratings: str
) -> ProcessFit | None:
    """`season`'s box-score process fit, on every season before it the team
    ratings cover; None short of `process.MIN_ROWS` team-games."""
    found = _process_ratings(league, ratings)
    first = _first_rated(found)
    if first is None:
        return None
    rolling = Rolling()
    for earlier in range(first, season):
        rolling.add(
            _process_sides(
                league, earlier, _season_box(league, earlier, summaries), found
            )
        )
    return rolling.fit(season)


def flow(
    league: str,
    first: int = 2010,
    last: int = 2025,
    root: str = "./plays",
    summaries: str = "./summaries",
    out: str = "./team-ratings",
):
    """
    Every game's flow readings in `first`-`last` (`ten_minute_version.flow`)
    into `{out}/{league}_luck.csv`, beside the shooting luck already there,
    and a row of box-score luck for each game the file has none for
    (`luck.box_luck`): every game before the plays begin in 2013-14, and the
    ones since that the shot model never saw. Reads only the plays and the
    summaries, so it needs no stint tables; run it after `luck`, which
    writes a season's rows without them.

    Each season's box-score process readings too, with that season's
    rolling fit (`process.Rolling`): on every season before it that the team
    ratings beside the file (`{out}/{league}_player_ratings.csv`) cover,
    read from the summaries here, those before `first` included.
    """
    path = Path(out) / f"{league}_luck.csv"
    rows = read_luck(path)
    ratings = _process_ratings(league, out)
    rated = _first_rated(ratings)
    rolling = Rolling()
    if rated is not None:
        for earlier in range(rated, first):
            rolling.add(
                _process_sides(
                    league, earlier, _season_box(league, earlier, summaries), ratings
                )
            )
    for season in range(first, last + 1):
        before = len(rows)
        box = _season_box(league, season, summaries)
        fit = rolling.fit(season) if rated is not None else None
        _print_fit(league, season, fit)
        rows = _with_season_flow(
            rows, league, season, root, summaries, process=fit, box=box
        )
        if rated is not None and season >= rated:
            rolling.add(_process_sides(league, season, box, ratings))
        mine = [r for r in rows if r["league"] == league and r["season"] == season]
        print(
            f"{league} {season}: {len(mine)} games, "
            f"{sum(r.get('jumpers') is not None for r in mine)} with flow, "
            f"{sum(r.get('source') == BOX for r in mine)} from box scores, "
            f"{sum(r.get('process') is not None for r in mine)} with a process reading "
            f"({len(rows) - before:+d} rows)",
            flush=True,
        )
    write_luck(path, rows)
    print(f"wrote {path}: {len(rows)} games")


def _with_season_crowds(
    known: list[dict],
    league: str,
    season: int,
    summaries: str,
    cut: date | None = None,
) -> list[dict]:
    """The crowds file's rows with a season's rebuilt from its `summaries`
    (`crowds.with_season`): the home games before `cut`, given one."""
    games = [
        game
        for game_id, summary in read_summaries(summaries, league, season)
        if (game := home_game(game_id, summary)) is not None
    ]
    return crowds_with_season(known, league, season, games, cut)


def crowds(
    league: str,
    first: int = 2010,
    last: int = 2025,
    summaries: str = "./summaries",
    out: str = "./team-ratings",
):
    """
    Every team's home crowd reading through `first`-`last`
    (`ten_minute_version.crowds`) into `{out}/{league}_crowds.csv`, replacing
    those seasons' rows. In season order, each on the readings the one before
    left, so a backfill starts at the first season there are summaries for.
    """
    path = Path(out) / f"{league}_crowds.csv"
    rows = read_crowds(path)
    for season in range(first, last + 1):
        rows = _with_season_crowds(rows, league, season, summaries)
        mine = [r for r in rows if r["league"] == league and r["season"] == season]
        print(
            f"{league} {season}: {len(mine)} rows, "
            f"{len({r['team_id'] for r in mine if r['crowd'] is not None})} teams"
            " with a reading",
            flush=True,
        )
    write_crowds(path, rows)
    print(f"wrote {path}: {len(rows)} rows")


def morning(
    league: str,
    season: int = 2026,
    today: str | None = None,
    kit: str = LIVE_KIT,
    root: str = "./plays",
    recruits: str = "./recruits",
    summaries: str = "./summaries",
    tables: str = "./stints",
    roster_root: str = "./rosters",
    out: str = "./team-ratings",
):
    """
    A morning, in order: the season's stint tables, context and estimated
    possessions from `root` and `summaries`; fresh rosters from ESPN for the
    Division I teams that haven't played before `today` (none, after the
    season's first weeks); then `live`. Needs only this season's plays and
    summaries, the recruits and the kit.
    """
    with _kit_path(kit, league, season).open("rb") as file:
        frozen: LiveKit = pickle.load(file)
    cut = live_as_of(today)
    directory = Path(tables) / f"league={league}" / f"season={season}"
    if Path(root, f"league={league}", f"season={season}").exists():
        stints(league, season, root, summaries, tables)
        context(league, season, summaries, tables)
        estimated(league, season, root, summaries, tables)
        events(league, season, root, summaries, tables)
    played: set[str] = set()
    if (directory / "games.parquet").exists():
        day = {
            r["game_id"]: r["date"]
            for r in pq.read_table(directory / "games.parquet").to_pylist()
        }
        for game_id, c in read_context(summaries, league, season).items():
            if game_id in day and day[game_id] < cut:
                played |= {c.home.team_id, c.away.team_id}
    waiting = [t for t in frozen.division_one if t not in played]
    if waiting:
        rosters(league, season, roster_root, summaries, tables, True, waiting)
    live(
        league,
        season,
        today,
        False,
        kit=kit,
        root=root,
        recruits=recruits,
        summaries=summaries,
        tables=tables,
        out=out,
    )


def _chain_summary(errors: list[dict], baseline: list[dict]) -> None:
    """Home-margin rmse by week of the season, and the paired t of the gap
    to the baseline's on the same games."""
    base = {(r["season"], r["week"], r["game_id"]): r["error"] for r in baseline}
    print(f"    {'':10s} {'baseline':>9s} {'chain':>9s} {'t':>6s}")
    for name, lo, hi in (
        ("week 0", 0, 0),
        ("weeks 1-2", 1, 2),
        ("weeks 3-5", 3, 5),
        ("weeks 6-10", 6, 10),
        ("weeks 1-10", 1, 10),
    ):
        pairs = np.array(
            [
                (r["error"], base[(r["season"], r["week"], r["game_id"])])
                for r in errors
                if lo <= r["week"] <= hi
                and (r["season"], r["week"], r["game_id"]) in base
            ]
        )
        if not len(pairs):
            continue
        gap = pairs[:, 0] ** 2 - pairs[:, 1] ** 2
        t = gap.mean() / (gap.std(ddof=1) / np.sqrt(len(gap)))
        print(
            f"    {name:10s} {np.sqrt(np.mean(pairs[:, 1] ** 2)):9.3f}"
            f" {np.sqrt(np.mean(pairs[:, 0] ** 2)):9.3f} {t:+6.1f}"
        )


def kit_process(
    league: str,
    season: int,
    kit: str = LIVE_KIT,
    summaries: str = "./summaries",
    ratings: str = "./team-ratings",
):
    """
    Refit the box-score process fit in an existing kit
    (`{kit}/{league}-{season}.pkl`) and write the kit back, everything else
    as it was: for a kit built before kits carried one. `live_kit` fits it
    with the rest, so a new season's kit needs nothing more.
    """
    path = _kit_path(kit, league, season)
    with path.open("rb") as file:
        frozen: LiveKit = pickle.load(file)
    fit = _process_fit(league, season, summaries, ratings)
    _print_fit(league, season, fit)
    with path.open("wb") as file:
        pickle.dump(dataclasses.replace(frozen, process=fit), file, protocol=5)
    print(f"wrote {path}")


# Every command, by the name the CLI (`build.py` at the repo root) runs it as.
COMMANDS = {
    "stints": stints,
    "events": events,
    "context": context,
    "ratings": ratings,
    "season_ratings": season_ratings,
    "box_model": box_model,
    "recruit_model": recruit_model,
    "minutes": minutes,
    "box_lines": box_lines,
    "preseasons": preseasons,
    "rosters": rosters,
    "project": project,
    "priors": priors,
    "estimated": estimated,
    "carryover": carryover,
    "carryovers": carryovers,
    "calibrate": calibrate,
    "chain_weeks": chain_weeks,
    "newcomer_fits": newcomer_fits,
    "newcomer_prior": newcomer_prior,
    "chain": chain,
    "team_ratings": team_ratings,
    "luck": luck,
    "flow": flow,
    "kit_process": kit_process,
    "crowds": crowds,
    "live_kit": live_kit,
    "live": live,
    "morning": morning,
    "players": players,
    "evaluate": evaluate,
    "fit": fit,
}
