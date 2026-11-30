"""
A column for each Division I conference, on top of its teams' own.

A team's column carries its program from season to season, and its players
carry theirs, but nothing carries what a conference's teams have in common.
Only non-conference games tell the conferences apart -- a third of a season,
most of it in November and December -- and each team's column learns from
its own few of them, pulled back toward its prior the whole time. So a
level the conference shares is learned a team at a time, and slowly: in
weeks 0-10 of 2014-2025, womens, the chain's home margin missed a
non-conference game by about a point per step of the conference gap
(low, mid, upper mid, power), the stronger conference's way, and the miss
didn't shrink from week 0 to week 10.

A conference plays as a team does (`conference_id` among the design's
teams): every row puts its offense team's conference on the offense
column and its defense team's on the defense column. In a conference game
the two cancel in the home margin, so the column moves only on games
between conferences -- every one of a conference's, pooled. It's carried
season to season as a team's column is (`chain.SeasonEnd`), at its own
width (`ChainSettings.conference_penalty`). A team outside Division I has
no conference column: its division's generic player (`divisions`) is
already that. A team's rating (`team_ratings.team_sides`) is its players,
its team column and its conference's (`Design.team_columns`); a player's
own rating is his columns and a fifth of his team's, as before.

At penalty 3000 (`chain.CONFERENCE`), weeks 1-10 of 2014-2025, womens margin
rmse goes 13.024 -> 12.981 (t -7.8), non-conference Division I games 13.196
-> 13.112, conference games 11.994 -> 11.983; mens 11.957 -> 11.948 (t
-3.8). The womens miss per conference step goes +1.04 -> +0.74 points. Most
of the gain is in 2014-2017 (-0.19 to -0.29 a season womens); since 2018,
-0.07 to +0.003. What's left of the miss isn't the box score's prior: at
box_sd 5 (a weaker one) it's +1.10, and rmse is worse everywhere.

The 2026-27 season's first three weeks (to Nov 19), womens, miss by +1.21
points a step, more than any season before, and the column takes it only to
+1.09 (rmse 15.191 -> 15.164): at this width a conference is held near last
season's level, and this season's shift is new.
"""

from collections.abc import Callable, Mapping

import numpy as np
from call_it_what_you_want import default_classifications

from .ratings import Design

CONFERENCE = "conference"
# call-it-what-you-want's league for each of this package's
_LEAGUE = {"mens": "ncaambb", "womens": "ncaawbb"}
_DIVISION_I = "NCAA Division I"


def conference_id(name: str) -> str:
    """The design's team id for a conference."""
    return f"{CONFERENCE}:{name}"


def is_conference(team: str) -> bool:
    return team.startswith(f"{CONFERENCE}:")


def team_conferences(league: str, season: int) -> Callable[[str], str | None]:
    """Each team's conference in `season` (this package's season: 2025-26 is
    2025, call-it-what-you-want's 2026), or None for a team outside Division
    I or one it doesn't place in a conference."""
    classes = default_classifications("ncaa")
    found: dict[str, str | None] = {}

    def conference(team: str) -> str | None:
        if team not in found:
            c = classes.classification_in(team, season + 1, _LEAGUE[league])
            ok = c is not None and c.division == _DIVISION_I and c.conference
            found[team] = conference_id(c.conference) if ok else None
        return found[team]

    return conference


def with_conferences(
    design: Design,
    offense_team: np.ndarray,
    defense_team: np.ndarray,
    conference: Callable[[str], str | None],
) -> tuple[Design, Callable[[np.ndarray], np.ndarray]]:
    """`design` with a column pair for each conference of its teams, after
    the teams' own and before the baseline, and every row's offense and
    defense team's conference entered on them as the teams' columns are
    (+1 offense, -1 defense); with a function that widens any vector over
    `design`'s columns to the new design's, the conferences' entries 0."""
    of = {t: conference(t) for t in design.teams}
    names = sorted({c for c in of.values() if c is not None})
    teams = [*design.teams, *names]
    wide = Design(
        np.empty(0, int), np.empty(0, int), np.empty(0), design.rows,
        design.players, teams,
    )  # fmt: skip
    first = 2 * len(design.players) + 2 * len(design.teams)
    added = 2 * len(names)
    col = np.where(design.col >= first, design.col + added, design.col)
    at = {
        c: wide.team_column(len(design.teams) + k, "offense")
        for k, c in enumerate(names)
    }
    rows, cols, vals = [design.row], [col], [design.val]
    for side, teams_of, value in (
        (0, offense_team, 1.0),
        (1, defense_team, -1.0),
    ):
        column = np.array([at.get(of.get(t) or "", -1) for t in teams_of])
        keep = np.flatnonzero(column >= 0)
        rows.append(keep)
        cols.append(column[keep] + side)
        vals.append(np.full(len(keep), value))
    wide = Design(
        np.concatenate(rows), np.concatenate(cols), np.concatenate(vals),
        design.rows, design.players, teams,
        {t: c for t, c in of.items() if c is not None},
    )  # fmt: skip

    def widen(v: np.ndarray) -> np.ndarray:
        return np.concatenate([v[:first], np.zeros(added, v.dtype), v[first:]])

    return wide, widen


def conference_data(data: Mapping, conference: Callable[[str], str | None]) -> dict:
    """A season's `chain_weeks` cache with the conferences' columns in its
    design, and every vector over the design's columns (each week's box
    prior and the season's) widened to match."""
    rows = data["rows"]
    design, widen = with_conferences(
        data["design"],
        np.asarray(rows.offense_team, object),
        np.asarray(rows.defense_team, object),
        conference,
    )
    weeks = [{**w, "box": widen(w["box"])} for w in data["weeks"]]
    return {**data, "design": design, "box": widen(data["box"]), "weeks": weeks}
