from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from .chain import (
    CREDIT,
    ROLE,
    ChainSettings,
    PlayerState,
    SeasonEnd,
    Shares,
    TransferPrior,
    box_shift,
    carry,
    chained_priors,
    chained_table,
    development,
    league_settings,
    learned_development,
    learned_transfer,
    possession_shares,
    returner_moves,
    role_shift,
    transfer_moves,
    transfer_tier,
)
from .context import GameContext, Team
from .posterior import Reported
from .ratings import Design, Rows


def _design() -> tuple[Rows, Design]:
    keys = ("game_id", "stint", "offense_side", "offense_players", "defense_players")
    home, away = ["old", "new", "h3", "h4", "h5"], ["a1", "a2", "a3", "a4", "a5"]
    table = pa.Table.from_pylist(
        [
            dict(zip(keys, ("g1", 1, "home", home, away)))
            | {"possessions": 10, "points": 11},
            dict(zip(keys, ("g1", 1, "away", away, home)))
            | {"possessions": 10, "points": 9},
        ]
    )
    team = lambda t: Team(t, t, None, None, True)  # noqa: E731
    rows = Rows.build(
        table, {"g1": GameContext("g1", False, False, team("H"), team("A"))}
    )
    return rows, Design.build(rows, teams=True)


def _newcomer(p: str, season: int):
    return (0.03, 0.04**2), (0.02, 0.02**2)


SETTINGS = ChainSettings(
    box_sd=3.0, drift_sd=2.0, week_drift_sd=1.0, gap=2, team_penalty=30.0, sigma=1.0
)


def test_a_returner_starts_at_his_last_posterior_grown_and_widened():
    rows, design = _design()
    states = {"old": PlayerState(2023, 0.02, 0.01, 0.01**2, 0.015**2, 2)}
    grown = {1: (0.0, 0.0), 2: (0.004, 0.002), 3: (0.0, 0.0)}
    no_box = np.zeros(len(design.players), bool)
    mean, pen = chained_priors(
        design,
        2024,
        states,
        _newcomer,
        np.zeros(design.columns),
        no_box,
        SETTINGS,
        grown,
    )
    o = design.player_column(design.players.index("old"), "offense")
    assert np.isclose(mean[o], 0.024) and np.isclose(mean[o + 1], 0.012)
    assert np.isclose(pen[o], 1 / (0.01**2 + 0.01**2))
    n = design.player_column(design.players.index("new"), "offense")
    assert np.isclose(mean[n], 0.03) and np.isclose(pen[n], 1 / 0.04**2)
    t = design.team_column(0, "offense")
    assert pen[t] == 30.0 and pen[design.baseline] == 0.0


def test_a_generic_player_is_relearned_each_season_and_doesnt_grow():
    rows, design = _design()
    # "old" standing in for a division's generic player
    renamed = Design(
        design.row,
        design.col,
        design.val,
        design.rows,
        ["generic:d2" if p == "old" else p for p in design.players],
        design.teams,
    )
    states = {"generic:d2": PlayerState(2023, -0.3, -0.2, 0.001**2, 0.001**2, 9)}
    grown = {3: (0.004, 0.002)}
    no_box = np.zeros(len(design.players), bool)
    settings = replace(SETTINGS, generic_sd=5.0)
    mean, pen = chained_priors(
        renamed,
        2024,
        states,
        _newcomer,
        np.zeros(design.columns),
        no_box,
        settings,
        grown,
    )
    o = renamed.player_column(renamed.players.index("generic:d2"), "offense")
    assert np.isclose(mean[o], -0.3) and np.isclose(mean[o + 1], -0.2)
    assert np.isclose(pen[o], 1 / (0.001**2 + 0.01**2 + 0.05**2))
    # seasons since it last played don't make it a newcomer
    mean, pen = chained_priors(
        renamed, 2030, states, _newcomer, np.zeros(design.columns), no_box, settings
    )
    assert np.isclose(mean[o], -0.3)
    assert np.isclose(pen[o], 1 / (0.001**2 + 7 * 0.01**2 + 0.05**2))


def test_the_season_end_fit_drifts_by_drift_sd_and_the_weeks_by_week_drift_sd():
    rows, design = _design()
    states = {"old": PlayerState(2023, 0.02, 0.01, 0.01**2, 0.015**2, 2)}
    no_box = np.zeros(len(design.players), bool)
    settings = ChainSettings(drift_sd=2.0, week_drift_sd=1.0, sigma=1.0)
    o = design.player_column(design.players.index("old"), "offense")
    for end, drift in ((False, 0.01), (True, 0.02)):
        _, pen = chained_priors(
            design,
            2024,
            states,
            _newcomer,
            np.zeros(design.columns),
            no_box,
            settings,
            end=end,
        )
        assert np.isclose(pen[o], 1 / (0.01**2 + drift**2))


def test_a_player_away_longer_than_the_gap_starts_as_a_newcomer():
    rows, design = _design()
    states = {"old": PlayerState(2020, 0.05, 0.05, 0.0001, 0.0001, 3)}
    no_box = np.zeros(len(design.players), bool)
    mean, _ = chained_priors(
        design, 2024, states, _newcomer, np.zeros(design.columns), no_box, SETTINGS
    )
    assert np.isclose(
        mean[design.player_column(design.players.index("old"), "offense")], 0.03
    )


def test_the_box_score_joins_by_precision():
    rows, design = _design()
    box = np.zeros(design.columns)
    i = design.players.index("new")
    box[design.player_column(i, "offense")] = 0.06
    has = np.zeros(len(design.players), bool)
    has[i] = True
    mean, pen = chained_priors(design, 2024, {}, _newcomer, box, has, SETTINGS)
    o = design.player_column(i, "offense")
    w_new, w_box = 1 / 0.04**2, 1 / 0.03**2
    assert np.isclose(mean[o], (0.03 * w_new + 0.06 * w_box) / (w_new + w_box))
    assert np.isclose(pen[o], w_new + w_box)


def test_flat_puts_every_prior_at_one_width():
    rows, design = _design()
    no_box = np.zeros(len(design.players), bool)
    flat = ChainSettings(flat_sd=2.0, sigma=1.0)
    _, pen = chained_priors(
        design, 2024, {}, _newcomer, np.zeros(design.columns), no_box, flat
    )
    assert np.allclose(pen[: 2 * len(design.players)], 1 / 0.02**2)


def test_carry_moves_who_played_and_counts_their_seasons():
    rows, design = _design()
    b = np.zeros(design.columns)
    cov = np.eye(design.columns) * 1e-4
    possessions = design.column_squares(rows.possessions)
    states = {
        "old": PlayerState(2023, 0.0, 0.0, 1.0, 1.0, 2),
        "gone": PlayerState(2023, 0.1, 0.1, 1.0, 1.0, 1),
    }
    out = carry(design, b, np.diagonal(cov), possessions, 2024, states)
    assert out["old"].season == 2024 and out["old"].seasons == 3
    assert out["new"].seasons == 1
    assert out["gone"] == states["gone"]
    assert np.isclose(out["old"].var_offense, 1e-4)


def test_carry_leaves_the_teams_fifth_to_the_teams_column():
    rows, design = _design()
    b = np.zeros(design.columns)
    i = design.players.index("old")
    b[design.player_column(i, "offense")] = 0.02
    for j in range(len(design.teams)):
        b[design.team_column(j, "offense")] = 0.05
    cov = np.eye(design.columns) * 1e-4
    possessions = design.column_squares(rows.possessions)
    out = carry(design, b, np.diagonal(cov), possessions, 2024, {})
    assert np.isclose(out["old"].offense, 0.02)


def test_development_is_the_average_change_by_seasons_before():
    def row(p, o, d):
        return {"athlete_id": p, "offense": o, "defense": d, "offense_possessions": 500}

    tables = {
        2022: [row("a", 1.0, 0.0)],
        2023: [row("a", 2.0, 1.0), row("b", 0.0, 0.0)],
        2024: [row("a", 2.5, 1.0), row("b", 1.0, 2.0)],
    }
    grown = development(tables)
    assert np.allclose(grown[1], ((1.0 + 1.0) / 2 / 100, (1.0 + 2.0) / 2 / 100))
    assert np.allclose(grown[2], (0.005, 0.0))


def test_a_returners_move_is_from_his_carried_columns_to_the_season_end_fit():
    rows, design = _design()
    b = np.zeros(design.columns)
    at = {p: i for i, p in enumerate(design.players)}
    b[2 * at["old"]], b[2 * at["old"] + 1] = 0.03, -0.01
    b[2 * at["h3"]] = 0.05
    states = {
        "old": PlayerState(2024, 0.01, 0.01, 1e-4, 1e-4, 1),
        "h3": PlayerState(2024, 0.02, 0.0, 1e-4, 1e-4, 4),
        # away longer than the gap: a newcomer, not a returner
        "a1": PlayerState(2020, 0.0, 0.0, 1e-4, 1e-4, 2),
    }
    possessions = np.full(design.columns, 400.0)
    moves = returner_moves(design, b, possessions, 2025, states, SETTINGS)
    assert sorted(moves) == [1, 3]
    assert np.allclose(moves[1], [(0.02, -0.02, 400.0)])
    assert np.allclose(moves[3], [(0.03, 0.0, 400.0)])
    # under the floor of possessions on the floor, not counted
    thin = np.full(design.columns, 100.0)
    assert returner_moves(design, b, thin, 2025, states, SETTINGS) == {}


def test_learned_development_is_the_possession_weighted_move_by_seasons():
    moves = {
        1: [(0.02, 0.0, 30000.0), (0.0, 0.02, 10000.0)],
        2: [(0.05, 0.05, 1000.0)],
    }
    learned = learned_development(moves)
    assert np.allclose(learned[1], (0.015, 0.005))
    # too few possessions behind it: left for `development` to stand in
    assert 2 not in learned
    assert learned_development(moves, least=0.0)[2] == (0.05, 0.05)


def test_league_settings_learn_development_from_the_chain():
    for league in ("mens", "womens"):
        assert league_settings(league).development_source == "chain"
        assert league_settings(league).transfer_source == "chain"
    assert ChainSettings().development_source == "ratings"
    assert ChainSettings().transfer_source == "none"


def test_a_transfers_tier_is_his_new_teams_level_less_his_old_ones():
    state = PlayerState(2023, 0.0, 0.0, 1e-4, 1e-4, 2)
    levels = {2023: {"X": 0.05}, 2024: {"H": 0.12}}
    tier = transfer_tier("p", "H", 2025, state, {"p": "X"}, levels)
    assert tier is not None and np.isclose(tier, 0.07)
    # stayed; a level unknown; no last team
    assert transfer_tier("p", "X", 2025, state, {"p": "X"}, levels) is None
    assert transfer_tier("p", "A", 2025, state, {"p": "X"}, levels) is None
    assert transfer_tier("q", "H", 2025, state, {"p": "X"}, levels) is None


def test_transfer_moves_are_from_carried_plus_development():
    rows, design = _design()
    b = np.zeros(design.columns)
    b[design.player_column(design.players.index("old"), "offense")] = 0.03
    states = {"old": PlayerState(2024, 0.01, 0.0, 1e-4, 1e-4, 1)}
    possessions = design.column_squares(rows.possessions)
    settings = replace(SETTINGS, development_min_possessions=1.0)
    moved = transfer_moves(
        design,
        b,
        possessions,
        2025,
        states,
        {1: (0.002, 0.0)},
        {"old": "H"},
        {"old": "X"},
        {2024: {"X": 0.0, "H": 0.1}},
        settings,
    )
    assert len(moved) == 1
    tier, o, d, _ = moved[0]
    assert np.isclose(tier, 0.1) and np.isclose(o, 0.03 - 0.01 - 0.002) and d == 0.0
    # one who stayed on his team isn't a transfer
    stayed = transfer_moves(
        design,
        b,
        possessions,
        2025,
        states,
        {},
        {"old": "X"},
        {"old": "X"},
        {2024: {"X": 0.0}},
        settings,
    )
    assert stayed == []


def test_learned_transfer_is_the_weighted_line_through_the_moves():
    tiers = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    moves = [(t, 0.01 - 0.5 * t, 0.0, 10000.0) for t in tiers]
    fitted = learned_transfer(moves)
    assert fitted is not None
    (a_o, c_o), (a_d, c_d) = fitted
    assert np.allclose((a_o, c_o, a_d, c_d), (0.01, -0.5, 0.0, 0.0))
    # too few possessions behind it
    assert learned_transfer(moves[:1]) is None


def test_a_transfer_prior_shifts_each_transfer_along_its_line():
    states = {
        "moved": PlayerState(2024, 0.0, 0.0, 1e-4, 1e-4, 2),
        "stayed": PlayerState(2024, 0.0, 0.0, 1e-4, 1e-4, 2),
        "long ago": PlayerState(2019, 0.0, 0.0, 1e-4, 1e-4, 2),
    }
    prior = TransferPrior(
        ((0.001, -0.05), (0.0, -0.02)),
        {"moved": "X", "stayed": "H", "long ago": "X"},
        {2024: {"X": 0.0, "H": 0.1}, 2019: {"X": 0.0}},
    )
    teams = {"moved": "H", "stayed": "H", "long ago": "H", "new": "H"}
    shifts = prior.shifts(teams, 2025, states, SETTINGS)
    assert list(shifts) == ["moved"]
    assert np.allclose(shifts["moved"], (0.001 - 0.005, -0.002))
    # nothing learned yet: no steps
    assert (
        TransferPrior(None, prior.last_team, prior.levels).shifts(
            teams, 2025, states, SETTINGS
        )
        == {}
    )


def test_a_shifted_returner_starts_further_on():
    rows, design = _design()
    states = {"old": PlayerState(2023, 0.02, 0.01, 1e-4, 1e-4, 1)}
    no_box = np.zeros(len(design.players), bool)
    args = (design, 2024, states, _newcomer, np.zeros(design.columns), no_box, SETTINGS)
    plain, plain_pen = chained_priors(*args)
    mean, pen = chained_priors(
        *args, shifted={"old": (-0.01, 0.005), "new": (1.0, 1.0)}
    )
    o = design.player_column(design.players.index("old"), "offense")
    assert np.isclose(mean[o], plain[o] - 0.01)
    assert np.isclose(mean[o + 1], plain[o + 1] + 0.005)
    # a newcomer has no carried rating to shift
    n = design.player_column(design.players.index("new"), "offense")
    assert mean[n] == plain[n]
    assert np.array_equal(pen, plain_pen)


def test_the_chained_table_reports_sds_per_100():
    rows, design = _design()
    reported = Reported.build(rows, design)
    cov = np.eye(design.columns) * 1e-4
    possessions = design.column_squares(rows.possessions)
    table = chained_table(
        "mens", 2024, design, reported, np.zeros(design.columns), cov, possessions, {}
    ).to_pylist()
    row = next(r for r in table if r["athlete_id"] == "new")
    assert row["team_id"] == "H"
    assert np.isclose(row["offense_sd"], 100 * np.sqrt(1e-4 * (1 + 1 / 25)), rtol=1e-5)


def test_the_chained_table_keeps_a_players_own_columns_apart_from_his_teams():
    rows, design = _design()
    reported = Reported.build(rows, design)
    b = np.zeros(design.columns)
    i = design.players.index("new")
    b[design.player_column(i, "offense")] = 0.02
    b[design.team_column(design.teams.index("H"), "offense")] = 0.05
    table = chained_table(
        "mens",
        2024,
        design,
        reported,
        b,
        np.eye(design.columns) * 1e-4,
        design.column_squares(rows.possessions),
        {},
    ).to_pylist()
    row = next(r for r in table if r["athlete_id"] == "new")
    assert np.isclose(row["offense"], 3.0)
    assert np.isclose(row["offense_vs_team"], 2.0)


def test_the_home_edge_and_some_of_each_team_carry_from_the_last_season():
    rows, design = _design()
    no_box = np.zeros(len(design.players), bool)
    b = np.zeros(design.columns)
    b[design.baseline], b[design.home] = 1.0, 0.03
    b[design.team_column(design.teams.index("H"), "offense")] = 0.04
    last = SeasonEnd.of(design, b)
    assert last.teams["H"] == (0.04, 0.0)
    mean, pen = chained_priors(
        design,
        2024,
        {},
        _newcomer,
        np.zeros(design.columns),
        no_box,
        ChainSettings(program=0.5, sigma=1.0),
        last=last,
    )
    assert mean[design.baseline] == 1.0 and mean[design.home] == 0.03
    assert pen[design.baseline] == 0.0 and pen[design.home] == 0.0
    assert np.isclose(
        mean[design.team_column(design.teams.index("H"), "offense")], 0.02
    )


def test_an_outside_teams_column_is_as_wide_as_outside_sd():
    _, design = _design()
    box = np.zeros(design.columns)
    has = np.zeros(len(design.players), bool)
    team = design.teams[0]
    j = design.team_column(0, "offense")
    wide = ChainSettings(outside_sd=15.0)
    _, plain = chained_priors(design, 2024, {}, _newcomer, box, has, wide)
    _, out = chained_priors(
        design, 2024, {}, _newcomer, box, has, wide, outside=frozenset({team})
    )
    assert plain[j] == pytest.approx(wide.team_penalty)
    assert out[j] == pytest.approx(wide.sigma**2 / 0.15**2)
    # 0 is off
    flat = replace(SETTINGS, outside_sd=0.0)
    _, off = chained_priors(
        design, 2024, {}, _newcomer, box, has, flat, outside=frozenset({team})
    )
    assert off[j] == pytest.approx(flat.team_penalty)


def _rotation() -> tuple[Rows, Design]:
    """A home side that plays "sub" for 2 of its 20 possessions, "starter"
    for the other 18, and a generic visitor."""
    keys = ("game_id", "stint", "offense_side", "offense_players", "defense_players")
    four = ["h1", "h2", "h3", "h4"]
    away = ["generic"]
    table = pa.Table.from_pylist(
        [
            dict(zip(keys, ("g1", 1, "home", [*four, "sub"], away)))
            | {"possessions": 2, "points": 2},
            dict(zip(keys, ("g1", 2, "home", [*four, "starter"], away)))
            | {"possessions": 18, "points": 20},
            dict(zip(keys, ("g1", 2, "away", away, [*four, "starter"])))
            | {"possessions": 20, "points": 15},
        ]
    )
    team = lambda t: Team(t, t, None, None, True)  # noqa: E731
    rows = Rows.build(
        table, {"g1": GameContext("g1", False, False, team("H"), team("A"))}
    )
    return rows, Design.build(rows, teams=True)


def test_possession_shares_are_of_the_team_on_the_rows_weighted():
    rows, design = _rotation()
    shares = possession_shares(design, rows.possessions.astype(float))
    at = {p: shares.share[i] for i, p in enumerate(design.players)}
    assert at["h1"] == pytest.approx(1.0)
    assert at["sub"] == pytest.approx(0.1) and at["starter"] == pytest.approx(0.9)
    assert np.isnan(at["generic"])
    home = design.teams.index("H")
    team = {p: shares.team[i] for i, p in enumerate(design.players)}
    assert team["sub"] == home and team["generic"] == -1
    # a row left out counts for nothing: "sub" hasn't played
    weight = rows.possessions * np.array([0.0, 1.0, 1.0])
    left = possession_shares(design, weight.astype(float))
    assert np.isnan(left.share[design.players.index("sub")])
    assert left.share[design.players.index("starter")] == pytest.approx(1.0)


def test_a_small_share_moves_credit_from_a_player_to_his_teams_regulars():
    rows, design = _rotation()
    shares = possession_shares(design, rows.possessions.astype(float))
    box = np.zeros(design.columns)
    has = np.zeros(len(design.players), bool)
    settings = replace(SETTINGS, role_offense=2.0, role_defense=1.0)
    plain, _ = chained_priors(design, 2024, {}, _newcomer, box, has, settings)
    moved, _ = chained_priors(
        design, 2024, {}, _newcomer, box, has, settings, shares=shares
    )
    below = np.log(0.1 / 0.45)
    average = 0.1 * below / 5  # shares add to 5
    sub = design.player_column(design.players.index("sub"), "offense")
    assert moved[sub] - plain[sub] == pytest.approx(0.02 * (below - average))
    assert moved[sub + 1] - plain[sub + 1] == pytest.approx(0.01 * (below - average))
    starter = design.player_column(design.players.index("starter"), "offense")
    assert moved[starter] - plain[starter] == pytest.approx(-0.02 * average)
    # the team's lineups, weighted by share, move not at all
    offense = np.array(
        [moved[2 * i] - plain[2 * i] for i in range(len(design.players))]
    )
    played = shares.team >= 0
    assert (shares.share[played] * offense[played]).sum() == pytest.approx(0.0)
    # the end fit only if asked
    weekly = replace(settings, role_at_end=False)
    end, _ = chained_priors(
        design, 2024, {}, _newcomer, box, has, weekly, end=True, shares=shares
    )
    assert end[sub] == plain[sub]


def test_role_shift_floors_small_shares_and_skips_who_hasnt_played():
    settings = ChainSettings(role_full=0.5, role_floor=0.05)
    shares = Shares(
        np.array([0.01, 0.05, 0.25, 0.9, np.nan]), np.array([0, 0, 0, 0, -1])
    )
    below = np.array([np.log(0.1), np.log(0.1), np.log(0.5), 0.0])
    weight = shares.share[:4]
    expected = below - (weight * below).sum() / weight.sum()
    assert role_shift(shares, settings) == pytest.approx([*expected, 0.0])


def test_box_shift_centres_each_team_on_its_share_weighted_box():
    # two players on team 0, one on team 1, one unplayed, one without a box
    shares = Shares(
        np.array([0.75, 0.25, 0.5, np.nan, 0.5]), np.array([0, 0, 1, -1, 1])
    )
    box = np.array([0.04, -0.02, 0.0, 0.02, 0.03, 0.01, 0.05, 0.05, 0.09, 0.09])
    has_box = np.array([True, True, True, True, False])
    shift = box_shift(shares, box, has_box)
    # team 0's offense average 0.75*0.04 + 0.25*0.0 = 0.03; defense -0.01
    assert shift[:4] == pytest.approx([0.01, -0.01, -0.03, 0.03])
    # team 1's only boxed player is its own average
    assert shift[4:] == pytest.approx([0.0] * 6)
    weight = shares.share[:2]
    assert (weight * shift[0:4:2]).sum() == pytest.approx(0.0)


def test_league_settings_has_each_leagues_role_slopes_and_keeps_them_weekly():
    mens = league_settings("mens")
    assert (mens.role_offense, mens.role_defense) == ROLE["mens"]
    assert not mens.role_at_end
    changed = league_settings("womens", gap=3)
    assert changed.gap == 3 and changed.role_offense == ROLE["womens"][0]


def test_league_settings_has_each_leagues_credit():
    for league in ("mens", "womens"):
        assert league_settings(league).credit_box == CREDIT[league] > 0
    assert league_settings("mens", credit_box=0.0).credit_box == 0


def test_credit_box_moves_the_priors_by_its_share_of_box_shift_weekly_and_at_end():
    rows, design = _design()
    box = np.zeros(design.columns)
    for k, p in enumerate(design.players):
        box[design.player_column(k, "offense")] = 0.01 * k
        box[design.player_column(k, "defense")] = -0.005 * k
    has_box = np.ones(len(design.players), bool)
    shares = possession_shares(design, rows.possessions.astype(float))
    expected = 0.5 * box_shift(shares, box, has_box)
    assert np.abs(expected).max() > 0
    columns = 2 * len(design.players)
    for end in (False, True):
        args = (design, 2024, {}, _newcomer, box, has_box)
        without, _ = chained_priors(*args, SETTINGS, end=end, shares=shares)
        moved, _ = chained_priors(
            *args, replace(SETTINGS, credit_box=0.5), end=end, shares=shares
        )
        assert moved[:columns] - without[:columns] == pytest.approx(expected)
        assert np.array_equal(moved[columns:], without[columns:])
