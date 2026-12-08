"""
Ratings that carry from season to season, each with how sure it is.

`season_ratings` rates each season alone: every player starts at his box
score with the same prior width (penalty 1000), whether he's a fifth-year
starter or a freshman. Here each player's prior is what's known of him
going in, mean and variance (`chained_priors`):

- **a returner** -- rated within the last `gap` seasons -- starts at his
  last season's posterior for his own columns, plus the average
  development of players with as many seasons behind them
  (`development`), his variance widened per season since: by
  `week_drift_sd` in the weekly fits before a season's end, by `drift_sd`
  in the end's fit, the one carried;
- **a newcomer** starts at what his recruiting rank says
  (`newcomers.NewcomerPrior`), mean and width;
- either is then combined, by precision, with the box-score prior from the
  games so far (`priors.BoxModel`, at the width penalty 1000 gives it), if
  he has a box score yet.

At a season's end, every game fitted, each player's posterior (the dense
covariance, `posterior.covariance`) is carried to the next (`carry`) --
and so is what it leaves besides its players (`SeasonEnd`):

- **the home edge**, which before a season's first game nothing else
  sets: at zero, every week-0 prediction had no home edge (mens home
  margins came out 6.7 points under, on average);
- **each team's column**, its next season's prior mean (`program` of it),
  at a tighter width than a season alone gives it (`team_penalty` 300, ~5
  per 100 per side, against 30's ~17). Restarted at zero, a team's
  strength carried only in its returners' fifths, so last season's strong
  programs came out under all season; and nearly free, a team's first
  games swung it too far (weeks 1-2 too extreme, slope +0.24 of the
  error on the prediction). All of it predicts best (0.75 and 1.25 both
  worse);
- **each conference's column** (`conferences`), the level its teams share,
  which only games between conferences tell apart: carried as a team's
  is, at its own width (`conference_penalty`).

A returner carries his own columns, not his rating as reported: that has a
fifth of his team's column in it, which the team's carried column counts
again. Carried twice, a strong program's returners came in too strong and
a weak one's too weak: carrying the own columns, mens margin rmse goes
14.36 -> 14.10 at week 0 and 12.055 -> 12.021 over weeks 1-10, womens
16.44 -> 16.01 and 13.148 -> 13.102. (Taking the old team's fifth out for
transfers alone does nothing: it's the players who stay.)

The two drifts differ because the two fits do different jobs. Week 0's
predictions are the carried end-of-season fit's alone, and want it loose
(drift 1.5): at 0.75 there, mens week-0 rmse goes 14.10 -> 14.13 and womens
16.01 -> 16.10. Each later week's fit, a few games on top of that, wants its
returners held tighter: anything that does -- less drift, a larger sigma,
narrower newcomers -- helps weeks 1-10 and, applied to the end's fit too,
hurts week 0. Split, week 0 is untouched, and weekly drift 0.5, 0.75 and
1.0 take mens weeks 1-10 from 12.021 to 12.005, 12.007 and 12.010 (t
-11 to -13), womens 0.75, 1.0 and 1.25 from 13.102 to 13.089, 13.092 and
13.096 (t -8 to -10), most of it in weeks 1-2. Nothing else moved off its
setting, both leagues: box_sd 2.5 and 3.5, gap 1 and 3, team_penalty 150
and 600, sigma 0.8 and 1.1 at every fit, and newcomer variances halved or
doubled are all flat or worse over weeks 1-10.

Tested week by week (`build.py chain`): each week's games predicted from a
fit on the games before it, against the same with every season alone. In
2014-2025 the chain is better at every week of the first ten (mens margin
rmse 13.17 -> 12.10, womens 14.57 -> 13.18, weeks 1-10; 12.60 and 13.74
of that without the teams), and the per-player variances themselves --
against every prior at one width (`flat_sd`) -- earn most in the first two
weeks, and the more of a game's minutes are newcomers', the more.

**Within a season** players change too, but not where it matters: by
class, against returners, ranked newcomers improve no faster (-0.2 +- 0.3
per 100 per 100 days, both sides together) and unranked ones a little
(+0.8 +- 0.2 mens, +1.1 +- 0.2 womens) -- a few tenths of a point a game.
Letting older games count less (an exponential forgetting factor, as a
random-walk Kalman filter would) did nothing at a 120-day memory and hurt
at 60.

**A player's role** says what his few possessions can't. A player who's
barely played sits at his prior, against his team's column: at his team's
level, give or take what's known of him. But a coach plays his best players
most, so his bench is below his team's level, and the fit gave it his
regulars' credit: each week's held-out lineups, per player on the floor
against one with 45%+ of his team's possessions so far, came out (per 100,
own offense less opponents', weeks 1-10 of 2014-2025)

    share so far     <10%         10-20%       20-30%       30-45%
    mens             -3.7 +- 0.3  -1.7 +- 0.2  -0.8 +- 0.2  -0.4 +- 0.1
    womens           -4.9 +- 0.3  -2.9 +- 0.2  -1.7 +- 0.2  -1.1 +- 0.1

and lineups of regulars alone 1.7 (mens) and 1.5 (womens) over, so the team
as a whole was about right. Close to straight in log share, so each player's
prior moves by a slope per side times log(share / 0.45) -- less his team's
share-weighted average of it, or the team's level drops with its bench (that
was worse every season) -- in the weekly fits only (`ChainSettings.role_*`,
`ROLE`).

It can't be scored against the lineups that played: a bench plays most when
its team is far ahead, so marking a team down for its bench minutes marks
it down in its blowout wins, and `chain`'s margin rmse goes up (mens 2014
11.46 -> 11.53). Scored as a game is predicted -- each side at its players'
shares so far, its rotation (20%+) as it played and its bench as usual,
whoever played the game known but not how much -- weeks 1-10 of 2014-2025:
mens 11.827 -> 11.812 (t -6.3, better in 12 of 12 seasons), womens 12.785
-> 12.771 (t -4.3, 9 of 12); with a regular out, mens -0.021 and womens
-0.030; with none, -0.011 and -0.005. Half the slopes do less (womens
-0.009); half again more, a little more (mens -0.018, womens -0.016) at
lower t, flattening -- the slopes as measured are kept.
"""

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import pyarrow as pa

from .conferences import is_conference
from .divisions import is_generic
from .posterior import SIGMA, Reported
from .ratings import Design, penalties

# (mean, variance) per possession of a newcomer's offense and defense
NewcomerSides = tuple[tuple[float, float], tuple[float, float]]
# a newcomer's prior by athlete id and season
Newcomer = Callable[[str, int], NewcomerSides]


@dataclass(frozen=True)
class ChainSettings:
    """Per side, per 100 possessions where they're widths."""

    box_sd: float = 2.97  # the box-score prior: what penalty 1000 means at SIGMA
    drift_sd: float = 1.5  # added per season since a player was last rated, at the end
    week_drift_sd: float = 0.75  # the same, in the weekly fits before it
    gap: int = 2  # seasons a player can miss and still carry his rating
    team_penalty: float = 300.0  # a team's column: ~5 per 100 per side
    development: bool = True
    flat_sd: float = 0.0  # >0: every carried and newcomer prior at this width instead
    program: float = 1.0  # how much of a team's column its next season starts at
    sigma: float = SIGMA
    # >0: a team from outside Division I's column at this width instead of
    # `team_penalty`'s -- such teams vary far more around the generic player
    # than a program does around its last season. Weeks 0-10 of 2014-2025,
    # margin rmse: 0 (team_penalty's ~5) 12.284 mens / 13.481 womens; 10
    # 12.239 / 13.428 (t -5.8, -5.4); 15, 20 and 30 worse. Division I's own
    # games gain too (11.592 -> 11.567 mens): an outside team's results land
    # on its column instead of on the players who played it. Wider helps
    # those a little more and the outside teams' own games a lot less.
    outside_sd: float = 10.0
    # A generic player's (`divisions`) prior width each season, on top of
    # its last season's posterior however long ago (or the newcomer prior,
    # before it's played): its division's level is learned again each
    # season, not held. Held to a player's drift, it stays within ~1 per 100
    # of last season's and the season's shift lands on its teams' columns
    # (outside teams' columns averaged -2 to -14 at the season's end); and a
    # generic gone longer than `gap` came back as a newcomer, an average
    # Division I player -- womens' outside teams are scarce before 2019.
    # Weeks 0-10 of 2014-2025, margin rmse, one generic player: 12.239 mens,
    # 13.428 womens; a generic per division at 20, relearned every season:
    # 12.153 / 13.227 (t -7.5, -8.3); at 20 but lapsing after `gap` as a
    # player does: 12.167 / 13.357. Division I's own games gain too (11.567
    # -> 11.558 mens, 12.675 -> 12.666 womens).
    generic_sd: float = 20.0
    # A player's prior mean, per side, moved by his share of his team's
    # possessions in the games so far (`possession_shares`): by `role_offense`
    # and `role_defense` per 100 for each unit of log(share / `role_full`)
    # below `role_full` (a share under `role_floor` counts as it), less his
    # team's average of the same (`role_shift`), so a team's credit moves
    # from its bench to its regulars and its usual lineup's sum stays put.
    # Nothing for a player who hasn't played yet, or with every side at 0
    # (the default: `league_settings` has each league's). See the module's
    # docstring.
    role_offense: float = 0.0
    role_defense: float = 0.0
    role_full: float = 0.45
    role_floor: float = 0.03
    # Whether the season-end fit, the one carried, moves its priors too. It
    # shouldn't: a role doesn't carry as a rating does -- this season's
    # bench freshman is next season's starter -- and carried, womens week-0
    # rmse goes 15.42 -> 15.55.
    role_at_end: bool = False
    # >0: a column for each Division I conference (`conferences`), at this
    # penalty (300 is a team column's ~5 per 100 a side; 3000 ~1.6), carried
    # season to season as a team's is; 0 has none. `league_settings` has each
    # league's (`CONFERENCE`).
    conference_penalty: float = 0.0
    # A player's prior mean, per side, moved by `credit_box` times his
    # box-score prior's distance from his team's (`box_shift`): less his
    # team's share-weighted average of it, so a team's usual lineup sums to
    # what it did and credit moves to the players whose box scores produce.
    # The fit leaves a team's regulars' credit among them and its column
    # (they're on the floor together), short of what they're worth when one
    # is out or moves on. Nothing for a player who hasn't played yet, or at
    # 0 (the default: `league_settings` has each league's, `CREDIT`). The
    # season-end fit, the one carried, moves too; leaving it out measured the
    # same, as each season's own box scores move a returner again.
    credit_box: float = 0.0
    # Experiments toward one joint player state (claude/joint-state).
    # A returner's carried own columns kept at `carry_rho` per season since
    # he was rated, the rest pulled to 0 (his team's level): an AR(1) carry.
    # With `carry_sd` > 0 his variance follows it to the stationary
    # `carry_sd` per 100 a side (rho^2 v + (1 - rho^2) sd^2); at 0 only the
    # mean moves. Drift is added either way.
    carry_rho: float = 1.0
    carry_sd: float = 0.0
    # The box-score prior's value times this: >1 undoes the attenuation of a
    # BoxModel learned on shrunk ratings, level and all (`credit_box` scales
    # only what's within a team).
    box_scale: float = 1.0
    # >0: the box-score prior's variance times (1 + this / the player's
    # possessions on the floor so far), so a few games' box score counts for
    # less than a season's; 0 gives every box score `box_sd`.
    box_exposure: float = 0.0
    # The box-score prior from each player's box-rate state (`box_state`):
    # his rates' posterior from Poisson noise over his minutes, linked across
    # rates and carried from last season at `box_rho`, in place of rates
    # steadied 40 minutes toward the league's; its width `box_sd`'s plus
    # `box_noise` times what the rates' posterior leaves in the value.
    box_state: bool = False
    box_rho: float = 0.9
    box_noise: float = 1.0
    # The box-score prior measured against the player's teammates: his box
    # value less his team's share-weighted average of it, before it's
    # combined with what's carried, so the box says who has a team's credit
    # and its level is left to the stints and the team's column. A box score
    # from a player not yet on a team's floor counts for nothing.
    box_centered: bool = False
    # `credit_box`'s shift by how much of a season each box score is: each
    # player's box value times possessions / (possessions + this) before it's
    # measured against his team's, so a few games' box score moves him less.
    # 0 is every box score in full.
    credit_exposure: float = 0.0
    # For a returner, `credit_box`'s box value this much last season's end
    # box value and the rest this season's: his box history in the shift.
    credit_history: float = 0.0
    # A returner on a new team (`moved`): his carried own columns kept at
    # this (the rest pulled to his new team's level), and widened by
    # `transfer_sd` per 100 a side.
    transfer_rho: float = 1.0
    transfer_sd: float = 0.0
    # In the weekly fits only (not the carried season-end fit): every
    # player's prior widened by `week_player_sd` per 100 a side, and a mover's
    # or a newcomer's by `week_mover_sd` more, so a season's games can move
    # its players as far as they really move (the per-part martingale test:
    # in-season, players moved 1.3-3x what their posteriors allowed, the team
    # column ~0.7x).
    week_player_sd: float = 0.0
    week_mover_sd: float = 0.0
    # Added to every returner's carried total, per 100, half to each side, on
    # top of `development`: the average step learned from season ratings came
    # out short of how far returners really moved to the season's end.
    returner_shift: float = 0.0
    # Where a returner's development step comes from: "ratings", the average
    # change of `season_ratings` between seasons (`development`), whose
    # ratings are shrunk, so the step came out short; or "chain", the chain's
    # own returners' moves from their carried columns to the season-end fit's,
    # by seasons rated, weighted by possessions, over the seasons before (at
    # least `development_min_possessions` on the floor), split by whether he
    # was a ranked recruit with `development_split_ranked`.
    development_source: str = "ratings"
    development_min_possessions: float = 300.0
    development_split_ranked: bool = False


# Each league's (role_offense, role_defense): the slopes of the held-out
# residuals on log share, weeks 1-10 of 2014-2025 (see the module's docstring).
ROLE = {"mens": (1.3, 0.35), "womens": (1.5, 0.9)}

# Each league's `conference_penalty`. Weeks 1-10 of 2014-2025, margin rmse
# (mse change, paired by game):
#
#     penalty        womens                       mens
#     none           13.024                       11.957
#     300            13.001 (-0.61 +- 0.30)       --
#     1000           12.980 (-1.16 +- 0.23)       11.954 (-0.08 +- 0.10)
#     3000           12.981 (-1.12 +- 0.14)       11.948 (-0.22 +- 0.06)
#
# 3000 is better in 11 of 12 seasons womens and 9 of 12 mens; the looser
# ones gain more in 2014-2017 and give some back after.
CONFERENCE = {"mens": 3000.0, "womens": 3000.0}

# Each league's `credit_box`. Team-ratings backfills, 2014-2025, through
# Cassandra's glicko_players at its published fit, Brier change paired by
# game against neither this nor `build.ABSENT`'s box value (e-4):
#
#     credit_box   ABSENT     womens          mens
#     0            yes        -0.93 +- 0.20   -0.42 +- 0.16
#     0.25         no         -1.10 +- 0.23   -0.56 +- 0.18
#     0.5          no         -1.38 +- 0.46   -0.58 +- 0.36
#     0.5          yes        -1.70 +- 0.55   -0.99 +- 0.36
#     1.0          no         +0.49 +- 0.91   +0.99 +- 0.72
#
# 0.5 with ABSENT against ABSENT alone: womens -0.77 +- 0.44 (9 of 12
# seasons), mens -0.57 +- 0.31 (9 of 12); together about -0.65 +- 0.25.
# Scored from the ratings themselves, womens 0.5 is -3.87e-4 (12 of 12
# seasons), mostly early in the season: Cassandra's absence_weight already
# covers much of it, and refit it falls from 13.2 to 8.3. 2.0 is far worse.
CREDIT = {"mens": 0.5, "womens": 0.5}


def league_settings(league: str, **changes) -> ChainSettings:
    """The chain's settings for `league`: the defaults, its `ROLE` slopes,
    its `CONFERENCE` penalty, its `CREDIT`, and `changes`."""
    offense, defense = ROLE[league]
    found = ChainSettings(
        role_offense=offense,
        role_defense=defense,
        conference_penalty=CONFERENCE[league],
        credit_box=CREDIT[league],
    )
    return replace(found, **changes)


@dataclass(frozen=True)
class Shares:
    """Each of a design's players' share of his team's possessions, NaN for
    one who hasn't played (or a generic one), and that team's index in the
    design's teams, -1 for none."""

    share: np.ndarray
    team: np.ndarray
    # each player's offensive possessions on the floor
    possessions: np.ndarray | None = None


def possession_shares(design: Design, weight: np.ndarray) -> Shares:
    """
    Each of `design`'s players' share of his team's offensive possessions,
    over the rows `weight` (possessions, 0 for a row left out) counts: his
    possessions on the floor over his team's, his team the one he was on
    the floor for most.
    """
    players = len(design.players)
    share, team = np.full(players, np.nan), np.full(players, -1)
    # a conference's column (`conferences`) is on the floor with every one of
    # its teams' players, and is none of theirs
    real = np.flatnonzero([not is_conference(t) for t in design.teams])
    if not len(real):
        return Shares(share, team)
    x = design.matrix.tocsc()
    on_floor = x[:, 0 : 2 * players : 2].tocsr()
    on_offense = x[:, 2 * players + 2 * real].tocsr()
    together = (on_floor.T @ on_offense.multiply(weight[:, None])).tocsr()
    most = np.asarray(together.argmax(axis=1)).ravel()
    own = on_floor.T @ weight
    whole = (on_offense.T @ weight)[most]
    played = (
        (own > 0) & (whole > 0) & ~np.array([is_generic(p) for p in design.players])
    )
    share[played] = own[played] / whole[played]
    team[played] = real[most[played]]
    return Shares(share, team, np.asarray(own, float))


def role_shift(shares: Shares, settings: ChainSettings) -> np.ndarray:
    """
    Per player, how far below his team's regulars his share puts him -- log
    of it over `role_full`, floored, capped at 0 -- less his team's average
    of that, weighted by share: what moves off the bench goes to the
    regulars, and a team's lineups on average move not at all. 0 for a
    player who hasn't played.
    """
    played = shares.team >= 0
    found = np.clip(shares.share[played], settings.role_floor, settings.role_full)
    below = np.log(found / settings.role_full)
    teams = shares.team[played]
    weight = shares.share[played]
    total = np.bincount(teams, weights=weight)
    average = np.bincount(teams, weights=weight * below) / np.maximum(total, 1e-12)
    out = np.zeros(len(shares.share))
    out[played] = below - average[teams]
    return out


def box_shift(shares: Shares, box: np.ndarray, has_box: np.ndarray) -> np.ndarray:
    """
    Per column of a design's players (offense, defense interleaved), each
    played player's box-score prior less his team's average of it, weighted
    by share: what a team's usual lineup sums to stays put. 0 for a player
    who hasn't played or has no box score.
    """
    players = len(shares.share)
    out = np.zeros(2 * players)
    played = np.flatnonzero((shares.team >= 0) & has_box[:players])
    if not len(played):
        return out
    teams = shares.team[played]
    weight = shares.share[played]
    total = np.maximum(np.bincount(teams, weights=weight), 1e-12)
    for side in (0, 1):
        found = box[2 * played + side]
        average = np.bincount(teams, weights=weight * found) / total
        out[2 * played + side] = found - average[teams]
    return out


@dataclass(frozen=True)
class SeasonEnd:
    """What a season's end leaves the next besides its players, per
    possession: the baseline, the home edge, and each team's (offense,
    defense) columns."""

    baseline: float = 0.0
    home: float = 0.0
    teams: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def of(cls, design: Design, b: np.ndarray) -> SeasonEnd:
        return cls(
            float(b[design.baseline]),
            float(b[design.home]),
            {
                t: (
                    float(b[design.team_column(j, "offense")]),
                    float(b[design.team_column(j, "defense")]),
                )
                for j, t in enumerate(design.teams)
            },
        )


@dataclass(frozen=True)
class PlayerState:
    """A player's posterior at the end of the last season he played, per
    possession."""

    season: int
    offense: float
    defense: float
    var_offense: float
    var_defense: float
    seasons: int  # seasons he's had possessions in


def development(
    tables: Mapping[int, Iterable[Mapping]], min_possessions: int = 300
) -> dict[int, tuple[float, float]]:
    """
    How much a returner's (offense, defense) changes from one season to the
    next, per possession, by how many seasons he'd been rated before (1, 2,
    3 or more): from `season_ratings.parquet` rows by season, players with
    `min_possessions` both seasons.
    """
    by_season = {s: {r["athlete_id"]: r for r in rows} for s, rows in tables.items()}
    seasons = sorted(by_season)
    changes: dict[int, list[tuple[float, float]]] = {1: [], 2: [], 3: []}
    for s in seasons:
        if s - 1 not in by_season:
            continue
        for p, r in by_season[s].items():
            q = by_season[s - 1].get(p)
            if q is None:
                continue
            if (
                min(r["offense_possessions"], q["offense_possessions"])
                < min_possessions
            ):
                continue
            n = sum(1 for t in seasons if t < s and p in by_season[t])
            changes[min(n, 3)].append(
                (
                    (r["offense"] - q["offense"]) / 100,
                    (r["defense"] - q["defense"]) / 100,
                )
            )
    return {
        n: (
            float(np.mean([c[0] for c in found])),
            float(np.mean([c[1] for c in found])),
        )
        if found
        else (0.0, 0.0)
        for n, found in changes.items()
    }


def baseline_priors(design: Design, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`season_ratings`' priors: every player at his box score, penalty 1000,
    and each team at penalty 30."""
    return box.copy(), penalties(design, player=1000.0, team=30.0)


def chained_priors(
    design: Design,
    season: int,
    states: Mapping[str, PlayerState],
    newcomer: Newcomer,
    box: np.ndarray,
    has_box: np.ndarray,
    settings: ChainSettings = ChainSettings(),
    grown: Mapping[int, tuple[float, float]] | None = None,
    last: SeasonEnd = SeasonEnd(),
    end: bool = False,
    outside: Collection[str] = frozenset(),
    shares: Shares | None = None,
    box_extra: np.ndarray | None = None,
    last_box: np.ndarray | None = None,
    moved: np.ndarray | None = None,
    steps: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(prior mean, penalty) for every column of `design` in `season`: see
    the module's docstring. `box` is the box-score prior from the games so
    far and `has_box` which players have one; `grown` is `development`;
    `last` the last season's end. Its baseline and home edge are
    unpenalised, so they're their prior only until a game touches them --
    but before the first game, without them, every prediction is at no home
    edge. A team starts at `program` of its last column. `end` is the
    season-end fit, the one carried: its returners drift by `drift_sd`,
    the weekly fits' by `week_drift_sd`. A team in `outside` (from outside
    Division I) has its column at `outside_sd`, if set. `shares`, if given,
    are the players' shares of their teams' possessions so far
    (`possession_shares`), to move their means by (`ChainSettings.role_*`).
    `box_extra`, if given, adds to each player column's box-score variance
    (`box_state.box_values`). `last_box` is each player column's box value
    at last season's end (NaN for none), for `credit_history`; `moved` which
    players are on another team than last season's, for `transfer_*`."""
    players = len(design.players)
    pen = penalties(design, player=1000.0, team=settings.team_penalty)
    mean = np.zeros(design.columns)
    mean[design.baseline], mean[design.home] = last.baseline, last.home
    for j, t in enumerate(design.teams):
        if t in last.teams:
            o, d = last.teams[t]
            mean[design.team_column(j, "offense")] = settings.program * o
            mean[design.team_column(j, "defense")] = settings.program * d
        if settings.outside_sd > 0 and t in outside:
            for side in ("offense", "defense"):
                pen[design.team_column(j, side)] = (
                    settings.sigma**2 / (settings.outside_sd / 100) ** 2
                )
        if is_conference(t):
            for side in ("offense", "defense"):
                pen[design.team_column(j, side)] = settings.conference_penalty
    var = np.zeros(2 * players)
    if settings.box_centered and shares is not None:
        box = box.copy()
        box[: 2 * players] = box_shift(shares, box, has_box)
        has_box = has_box[:players] & (shares.team >= 0)
    box_var = (settings.box_sd / 100) ** 2
    drift = ((settings.drift_sd if end else settings.week_drift_sd) / 100) ** 2
    for i, p in enumerate(design.players):
        o, d = 2 * i, 2 * i + 1
        state = states.get(p)
        generic = is_generic(p)
        # a generic player is a division: it carries however long since it
        # last played, and doesn't grow up
        if state is not None and (generic or season - state.season <= settings.gap):
            gap = season - state.season
            step = (grown or {}).get(min(state.seasons, 3), (0.0, 0.0))
            if steps is not None and p in steps:
                step = steps[p]
            if not settings.development or generic:
                step = (0.0, 0.0)
            keep = 1.0 if generic else settings.carry_rho**gap
            mover = moved is not None and bool(moved[i]) and not generic
            if mover:
                keep *= settings.transfer_rho
            bump = 0.0 if generic else settings.returner_shift / 200
            mean[o] = keep * state.offense + step[0] + bump
            mean[d] = keep * state.defense + step[1] + bump
            if settings.carry_sd > 0 and not generic:
                stationary = (1 - keep**2) * (settings.carry_sd / 100) ** 2
                var[o] = keep**2 * state.var_offense + stationary + drift * gap
                var[d] = keep**2 * state.var_defense + stationary + drift * gap
            else:
                var[o] = state.var_offense + drift * gap
                var[d] = state.var_defense + drift * gap
            if mover and settings.transfer_sd > 0:
                var[o] += (settings.transfer_sd / 100) ** 2
                var[d] += (settings.transfer_sd / 100) ** 2
        else:
            (mean[o], var[o]), (mean[d], var[d]) = newcomer(p, season)
            mover = not generic
        if not end and not generic:
            extra = (settings.week_player_sd / 100) ** 2
            if mover:
                extra += (settings.week_mover_sd / 100) ** 2
            var[o] += extra
            var[d] += extra
        if generic:
            var[o] += (settings.generic_sd / 100) ** 2
            var[d] += (settings.generic_sd / 100) ** 2
        if settings.flat_sd > 0:
            var[o] = var[d] = (settings.flat_sd / 100) ** 2
        if has_box[i]:
            seen_var = box_var
            if (
                settings.box_exposure > 0
                and shares is not None
                and shares.possessions is not None
            ):
                seen_var = box_var * (
                    1 + settings.box_exposure / max(shares.possessions[i], 1.0)
                )
            for c in (o, d):
                seen = seen_var + (box_extra[c] if box_extra is not None else 0.0)
                weight = 1 / var[c] + 1 / seen
                mean[c] = (
                    mean[c] / var[c] + settings.box_scale * box[c] / seen
                ) / weight
                var[c] = 1 / weight
    if shares is not None and (settings.role_offense or settings.role_defense):
        if not end or settings.role_at_end:
            below = role_shift(shares, settings)
            mean[0 : 2 * players : 2] += settings.role_offense / 100 * below
            mean[1 : 2 * players : 2] += settings.role_defense / 100 * below
    if shares is not None and settings.credit_box:
        value = settings.box_scale * box[: 2 * players].copy()
        if settings.credit_history > 0 and last_box is not None:
            known = ~np.isnan(last_box)
            value[known] = (1 - settings.credit_history) * value[
                known
            ] + settings.credit_history * last_box[known]
        if settings.credit_exposure > 0 and shares.possessions is not None:
            seen = np.maximum(shares.possessions, 0.0)
            value *= np.repeat(seen / (seen + settings.credit_exposure), 2)
        mean[: 2 * players] += settings.credit_box * box_shift(shares, value, has_box)
    pen[: 2 * players] = settings.sigma**2 / var
    return mean, pen


def carry(
    design: Design,
    b: np.ndarray,
    square: np.ndarray,
    possessions: np.ndarray,
    season: int,
    states: Mapping[str, PlayerState],
) -> dict[str, PlayerState]:
    """`states` with every player who had possessions in `season` (by
    column, `Design.column_squares`) at his own columns' posterior from it:
    without his team's fifth, which the team's carried column has.
    `square` is every column's posterior variance (`posterior.variances`,
    or the covariance's diagonal)."""
    out = dict(states)
    columns = 2 * len(design.players)
    offense, defense = b[0:columns:2], b[1:columns:2]
    var_offense, var_defense = square[0:columns:2], square[1:columns:2]
    for i, p in enumerate(design.players):
        if possessions[2 * i] <= 0 and possessions[2 * i + 1] <= 0:
            continue
        before = states.get(p)
        out[p] = PlayerState(
            season,
            float(offense[i]),
            float(defense[i]),
            float(var_offense[i]),
            float(var_defense[i]),
            (before.seasons if before else 0) + 1,
        )
    return out


CHAINED_SCHEMA = pa.schema(
    [
        pa.field("league", pa.string(), nullable=False),
        pa.field("season", pa.int16(), nullable=False),
        pa.field("athlete_id", pa.string(), nullable=False),
        pa.field("athlete_name", pa.string()),
        pa.field("team_id", pa.string()),
        pa.field("possessions", pa.int32(), nullable=False),
        # per 100 possessions, as `ratings.RATINGS_SCHEMA` reports them
        # (his column plus a fifth of his team's), and how sure each is
        pa.field("offense", pa.float32(), nullable=False),
        pa.field("defense", pa.float32(), nullable=False),
        pa.field("total", pa.float32(), nullable=False),
        pa.field("offense_sd", pa.float32(), nullable=False),
        pa.field("defense_sd", pa.float32(), nullable=False),
        pa.field("total_sd", pa.float32(), nullable=False),
        # his columns alone: what he adds to his team, without its fifth
        pa.field("offense_vs_team", pa.float32(), nullable=False),
        pa.field("defense_vs_team", pa.float32(), nullable=False),
    ]
)


def chained_table(
    league: str,
    season: int,
    design: Design,
    reported: Reported,
    b: np.ndarray,
    cov: np.ndarray,
    possessions: np.ndarray,
    names: Mapping[str, str | None],
) -> pa.Table:
    """Every player with possessions in the season, at his posterior: mean
    and sd per 100."""
    offense, defense = reported.means(b)
    var_offense, var_defense, both = reported.variances(cov)
    first_team = 2 * len(design.players)
    out = []
    for i, p in enumerate(design.players):
        if possessions[2 * i] <= 0 and possessions[2 * i + 1] <= 0:
            continue
        team = reported.team[i]
        out.append(
            {
                "league": league,
                "season": season,
                "athlete_id": p,
                "athlete_name": names.get(p),
                "team_id": design.teams[(team - first_team) // 2]
                if team >= 0
                else None,
                "possessions": int(possessions[2 * i]),
                "offense": 100 * offense[i],
                "defense": 100 * defense[i],
                "total": 100 * (offense[i] + defense[i]),
                "offense_sd": 100 * np.sqrt(var_offense[i]),
                "defense_sd": 100 * np.sqrt(var_defense[i]),
                "total_sd": 100
                * np.sqrt(var_offense[i] + var_defense[i] + 2 * both[i]),
                "offense_vs_team": 100 * b[reported.offense[i]],
                "defense_vs_team": 100 * b[reported.defense[i]],
            }
        )
    return pa.Table.from_pylist(out, schema=CHAINED_SCHEMA)
