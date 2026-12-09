from .build import Carried, _load_checkpoint, _save_checkpoint, coach_departures
from .chain import COACH_GROUPS, SeasonEnd

KEY = {"league": "womens", "first": 2013, "last": 2025, "weeks": 24}


def test_a_save_comes_back_for_the_same_run_and_not_for_another(tmp_path):
    path = str(tmp_path / "checkpoint" / "0-team_ratings.pkl")
    carried = Carried(2019, {}, SeasonEnd(baseline=1.0))
    _save_checkpoint(path, {**KEY, "carried": carried, "found": [{"row": 1}]})
    saved = _load_checkpoint(path, KEY)
    assert saved is not None
    assert saved["carried"] == carried and saved["found"] == [{"row": 1}]
    # other seasons or weeks: a save from another run, ignored
    assert _load_checkpoint(path, {**KEY, "last": 2024}) is None
    assert _load_checkpoint(path, {**KEY, "weeks": 16}) is None


def test_no_path_or_no_file_is_no_save(tmp_path):
    assert _load_checkpoint(None, KEY) is None
    assert _load_checkpoint(str(tmp_path / "none.pkl"), KEY) is None
    _save_checkpoint(None, {})  # nothing to do


def test_a_save_replaces_the_last_whole_and_leaves_no_partial(tmp_path):
    path = tmp_path / "save.pkl"
    for season in (2019, 2020):
        _save_checkpoint(
            str(path), {**KEY, "carried": Carried(season, {}, SeasonEnd()), "found": []}
        )
    saved = _load_checkpoint(str(path), KEY)
    assert saved is not None and saved["carried"].season == 2020
    assert [p.name for p in tmp_path.iterdir()] == ["save.pkl"]


def test_a_save_keeps_the_returners_moves_and_an_old_one_has_none(tmp_path):
    path = str(tmp_path / "save.pkl")
    carried = Carried(2019, {}, SeasonEnd(), {1: [(0.01, 0.0, 400.0)]})
    _save_checkpoint(path, {**KEY, "carried": carried, "found": []})
    saved = _load_checkpoint(path, KEY)
    assert saved is not None and saved["carried"].moves == {1: [(0.01, 0.0, 400.0)]}
    assert Carried(2019, {}, SeasonEnd()).moves == {}


def test_a_save_keeps_the_team_columns_moves(tmp_path):
    path = str(tmp_path / "save.pkl")
    carried = Carried(2019, {}, SeasonEnd(), {}, {"left_for_job": [(-0.03, 0.0)]})
    _save_checkpoint(path, {**KEY, "carried": carried, "found": []})
    saved = _load_checkpoint(path, KEY)
    assert saved is not None
    assert saved["carried"].team_moves == {"left_for_job": [(-0.03, 0.0)]}
    assert Carried(2019, {}, SeasonEnd()).team_moves == {}


def test_coach_departures_by_season_from_say_youll_remember_me():
    mens = coach_departures("mens")
    # Auburn (ESPN 2) fired Jeff Lebo after 2009-10; the change is 2010's
    assert mens[2010]["2"] == "fired"
    # mid-season changes aren't a season's departure: Wyoming (2751) fired
    # Heath Schroyer in February 2011
    assert "2751" not in mens.get(2010, {})
    assert set(coach_departures("womens")[2024].values()) <= set(COACH_GROUPS)
