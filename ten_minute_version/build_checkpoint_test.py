from .build import Carried, _load_checkpoint, _save_checkpoint
from .chain import SeasonEnd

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


def test_a_save_keeps_newcomers_and_transfers(tmp_path):
    path = str(tmp_path / "save.pkl")
    carried = Carried(
        2019,
        {},
        SeasonEnd(),
        {},
        {"top25": [(-0.03, 0.0, 500.0)]},
        [(0.1, -0.004, 0.0, 600.0)],
        {"p": "H"},
        {2019: {"H": 0.1}},
    )
    _save_checkpoint(path, {**KEY, "carried": carried, "found": []})
    saved = _load_checkpoint(path, KEY)
    assert saved is not None and saved["carried"] == carried
    old = Carried(2019, {}, SeasonEnd())
    assert old.newcomer_moves == {} and old.transfer_moves == [] and old.levels == {}
