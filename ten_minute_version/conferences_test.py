from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from .chain import (
    CONFERENCE,
    ChainSettings,
    SeasonEnd,
    chained_priors,
    league_settings,
    possession_shares,
)
from .conferences import (
    conference_data,
    conference_id,
    is_conference,
    team_conferences,
    with_conferences,
)
from .context import GameContext, Team
from .ratings import Design, Rows
from .team_ratings import team_sides


def _season() -> tuple[Rows, Design]:
    """Two games: H (in conference X) hosts A (in X), then B (in Y); B's
    opponent in a third game, C, is in no conference."""
    keys = ("game_id", "stint", "offense_side", "offense_players", "defense_players")
    h, a = ["h1", "h2", "h3", "h4", "h5"], ["a1", "a2", "a3", "a4", "a5"]
    b, c = ["b1", "b2", "b3", "b4", "b5"], ["c1", "c2", "c3", "c4", "c5"]

    def stint(g, side, o, d, pts):
        return dict(zip(keys, (g, 1, side, o, d))) | {"possessions": 10, "points": pts}

    table = pa.Table.from_pylist(
        [
            stint("g1", "home", h, a, 11),
            stint("g1", "away", a, h, 9),
            stint("g2", "home", h, b, 12),
            stint("g2", "away", b, h, 8),
            stint("g3", "home", b, c, 13),
            stint("g3", "away", c, b, 7),
        ]
    )
    team = lambda t: Team(t, t, None, None, True)  # noqa: E731
    contexts = {
        "g1": GameContext("g1", False, False, team("H"), team("A")),
        "g2": GameContext("g2", False, False, team("H"), team("B")),
        "g3": GameContext("g3", False, False, team("B"), team("C")),
    }
    rows = Rows.build(table, contexts)
    return rows, Design.build(rows, teams=True)


CONFERENCES = {"H": "X", "A": "X", "B": "Y"}


def _conference(team: str) -> str | None:
    found = CONFERENCES.get(team)
    return conference_id(found) if found else None


def test_a_conference_is_a_team_id_nothing_else_has():
    assert is_conference(conference_id("Big Ten"))
    assert not is_conference("2509")


def test_each_conference_gets_a_column_pair_before_the_baseline():
    rows, design = _season()
    wide, widen = with_conferences(
        design, rows.offense_team, rows.defense_team, _conference
    )
    assert wide.teams == [*design.teams, conference_id("X"), conference_id("Y")]
    assert wide.columns == design.columns + 4
    # every old entry is where it was, the baseline and home edge moved past
    # the conferences
    old = design.matrix.toarray()
    new = wide.matrix.toarray()
    first = 2 * len(design.players) + 2 * len(design.teams)
    np.testing.assert_array_equal(new[:, :first], old[:, :first])
    np.testing.assert_array_equal(new[:, wide.baseline], old[:, design.baseline])
    np.testing.assert_array_equal(new[:, wide.home], old[:, design.home])
    # a vector over the old columns lines up with the new
    v = np.arange(design.columns, dtype=float)
    w = widen(v)
    assert w[wide.baseline] == v[design.baseline] and w[wide.home] == v[design.home]
    assert np.all(w[first : first + 4] == 0)


def test_a_rows_teams_put_their_conferences_on_the_offense_and_defense():
    rows, design = _season()
    wide, _ = with_conferences(
        design, rows.offense_team, rows.defense_team, _conference
    )
    x = wide.matrix.toarray()
    j = len(design.teams)
    x_off, x_def = wide.team_column(j, "offense"), wide.team_column(j, "defense")
    y_off, y_def = (
        wide.team_column(j + 1, "offense"),
        wide.team_column(j + 1, "defense"),
    )
    for i in range(len(rows)):
        offense, defense = rows.offense_team[i], rows.defense_team[i]
        assert x[i, x_off] == (CONFERENCES.get(offense) == "X")
        assert x[i, y_off] == (CONFERENCES.get(offense) == "Y")
        assert x[i, x_def] == -(CONFERENCES.get(defense) == "X")
        assert x[i, y_def] == -(CONFERENCES.get(defense) == "Y")


def test_a_conference_game_cancels_in_the_home_margin():
    rows, design = _season()
    wide, _ = with_conferences(
        design, rows.offense_team, rows.defense_team, _conference
    )
    j = len(design.teams)
    b = np.zeros(wide.columns)
    b[wide.team_column(j, "offense")] = 0.05  # X scores more
    b[wide.team_column(j, "defense")] = 0.02
    value = wide.times(b)
    sign = np.where(rows.offense_home, 1.0, -1.0)
    margin = {}
    for g, s, v in zip(rows.game_id, sign, value):
        margin[g] = margin.get(g, 0.0) + s * v
    assert margin["g1"] == pytest.approx(0.0)  # H and A, both X
    assert margin["g2"] == pytest.approx(0.05 + 0.02)  # X hosts Y


def test_the_cache_widens_every_box_prior():
    rows, design = _season()
    box = np.ones(design.columns)
    data = {
        "rows": rows,
        "design": design,
        "box": box,
        "weeks": [{"box": box, "y": np.zeros(len(rows))}],
    }
    wide = conference_data(data, _conference)
    columns = wide["design"].columns
    assert wide["box"].shape == (columns,) and wide["weeks"][0]["box"].shape == (
        columns,
    )
    assert data["design"] is design  # the cache it read is left as it was


def test_a_conference_column_is_at_its_penalty_and_starts_where_it_ended():
    rows, design = _season()
    wide, _ = with_conferences(
        design, rows.offense_team, rows.defense_team, _conference
    )
    j = len(design.teams)
    settings = replace(ChainSettings(), conference_penalty=1000.0)
    last = SeasonEnd(teams={conference_id("X"): (0.03, -0.01)})
    mean, pen = chained_priors(
        wide,
        2024,
        {},
        lambda p, s: ((0.0, 1e-4), (0.0, 1e-4)),
        np.zeros(wide.columns),
        np.zeros(len(wide.players), bool),
        settings,
        last=last,
    )
    o, d = wide.team_column(j, "offense"), wide.team_column(j, "defense")
    assert pen[o] == pen[d] == 1000.0
    assert mean[o] == pytest.approx(0.03) and mean[d] == pytest.approx(-0.01)
    # a team's column keeps the team penalty
    assert pen[wide.team_column(0, "offense")] == settings.team_penalty


def test_a_team_has_its_division_i_conference_a_season_on():
    womens = team_conferences("womens", 2025)
    assert womens("41") == conference_id("Big East")  # UConn
    assert womens("2579") == conference_id("Southeastern")  # South Carolina
    # Division II's Lander has none
    assert team_conferences("mens", 2025)("2322") is None


def test_a_teams_rating_adds_its_conferences_columns_to_its_own():
    rows, design = _season()
    wide, _ = with_conferences(
        design, rows.offense_team, rows.defense_team, _conference
    )
    j = len(design.teams)
    b = np.zeros(wide.columns)
    h = wide.teams.index("H")
    b[wide.team_column(h, "offense")], b[wide.team_column(h, "defense")] = 0.01, 0.02
    b[wide.team_column(j, "offense")], b[wide.team_column(j, "defense")] = 0.03, 0.04
    assert team_sides(wide, b, "H", {}) == pytest.approx((0.04, 0.06))
    # C has no conference: its own column alone
    assert len(wide.team_columns("C")) == 1
    # a design without conferences is as it was
    assert team_sides(design, np.zeros(design.columns), "H", {}) == (0.0, 0.0)


def test_each_league_has_conference_columns_unless_told_otherwise():
    for league in ("mens", "womens"):
        assert league_settings(league).conference_penalty == CONFERENCE[league] > 0
    assert league_settings("womens", conference_penalty=0.0).conference_penalty == 0


def test_a_players_share_is_of_his_team_never_his_conference():
    rows, design = _season()
    wide, _ = with_conferences(
        design, rows.offense_team, rows.defense_team, _conference
    )
    w = np.asarray(rows.possessions, float)
    plain, shared = possession_shares(design, w), possession_shares(wide, w)
    np.testing.assert_array_equal(plain.share, shared.share)
    np.testing.assert_array_equal(plain.team, shared.team)
    assert not any(is_conference(wide.teams[t]) for t in shared.team if t >= 0)
