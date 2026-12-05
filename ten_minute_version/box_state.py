"""
A player's box-score rates as a Bayesian state carried season to season --
stage 2 of one joint player state (claude/joint-state, an experiment).

The box-score prior (`priors.BoxModel`) reads each player's per-40 rates
steadied toward the league's by 40 minutes, each rate alone, and gives what it
says the same width (`ChainSettings.box_sd`) after one game as after thirty.
Here the rates are a state instead:

- **the rates** (`RATES`): per 40 minutes, every box count but points (two a
  field goal, one more a three, one a free throw: they're the makes) and
  minutes;
- **seen with noise**: a player's season-to-date rate is his true rate plus
  Poisson noise at the population's rate over his minutes, so a few minutes
  say little and a season a lot;
- **linked**: the rates' true covariance across players (`fit_population`,
  their moments less that noise) lets one inform another, as the skill
  profile's do (`skill_profile`);
- **carried**: a season's posterior is the next season's prior, `rho` of the
  way from the population's mean (`priors`); a newcomer starts at the
  population's.

`box_values` reads the posterior through the box-score regression -- its
rates in place of the steadied ones -- and gives each player's box value with
its own width: `box_sd`'s, the regression's own miss, plus what the rates'
posterior leaves unknown, which falls as he plays.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .priors import FEATURES, BoxModel
from .skill_profile import NOTHING, posterior

RATES = (
    "fgm",
    "fga",
    "tpm",
    "tpa",
    "ftm",
    "fta",
    "oreb",
    "dreb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
)
# points per 40 from the rates: two a field goal, one more a three, one a free throw
_POINTS = np.array([2.0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])


@dataclass(frozen=True)
class BoxPopulation:
    """The rates' mean (per 40) and true covariance across players."""

    mean: np.ndarray
    cov: np.ndarray


@dataclass(frozen=True)
class BoxState:
    """What a season leaves the next: its population and every player's
    posterior (mean, covariance) of his rates at its end."""

    population: BoxPopulation
    players: Mapping[str, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Totals:
    """Each athlete's box totals over a set of games."""

    athletes: list[str]
    counts: np.ndarray  # athletes x RATES
    minutes: np.ndarray
    games: np.ndarray
    starts: np.ndarray
    forward: np.ndarray  # games listed as a forward
    center: np.ndarray


@dataclass(frozen=True)
class SeasonLines:
    """A season's box lines (`box_scores.season_lines`), as arrays."""

    game: np.ndarray  # object
    athlete: np.ndarray  # object
    counts: np.ndarray  # lines x RATES
    minutes: np.ndarray
    starter: np.ndarray
    forward: np.ndarray
    center: np.ndarray

    def totals(self, games: set[str]) -> Totals:
        keep = np.array([g in games for g in self.game], bool)
        athletes, inv = np.unique(self.athlete[keep], return_inverse=True)
        n = len(athletes)

        def total(x: np.ndarray) -> np.ndarray:
            return np.bincount(inv, weights=x[keep].astype(float), minlength=n)

        return Totals(
            [str(a) for a in athletes],
            np.column_stack([total(self.counts[:, k]) for k in range(len(RATES))])
            if n
            else np.zeros((0, len(RATES))),
            total(self.minutes),
            total(np.ones(len(self.game))),
            total(self.starter),
            total(self.forward),
            total(self.center),
        )


def read_season_lines(tables: str | Path, league: str, season: int) -> SeasonLines:
    path = Path(tables) / f"league={league}" / f"season={season}" / "box_lines.parquet"
    t = pq.read_table(path).to_pydict()
    position = np.array([p or "" for p in t["position"]], object)
    return SeasonLines(
        game=np.array(t["game_id"], object),
        athlete=np.array(t["athlete_id"], object),
        counts=np.column_stack([np.array(t[r], float) for r in RATES]),
        minutes=np.maximum(np.array(t["minutes"], float), 0.0),
        starter=np.array(t["starter"], bool),
        forward=position == "F",
        center=position == "C",
    )


def _rates(totals: Totals) -> tuple[np.ndarray, np.ndarray]:
    """Per-40 rates, and the minutes they're over (0 rates over none)."""
    m = totals.minutes
    x = np.where(m[:, None] > 0, 40 * totals.counts / np.maximum(m, 1e-9)[:, None], 0)
    return x, m


def noise(mean: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    """Each rate's sampling variance: Poisson at the population's rate, per
    40, over a player's minutes; NOTHING over none."""
    per = 40 * mean[None, :] / np.maximum(minutes, 1e-9)[:, None]
    return np.where(minutes[:, None] > 0, per, NOTHING)


def fit_population(totals: Totals, min_minutes: float = 200.0) -> BoxPopulation:
    """The rates' pooled mean, and their true covariance: the moments of
    players with `min_minutes`, weighted by minutes, less their mean noise,
    made positive definite."""
    x, m = _rates(totals)
    mean = 40 * totals.counts.sum(0) / max(m.sum(), 1e-9)
    good = m >= min_minutes
    w = m[good] / m[good].sum()
    d = x[good] - mean
    cov = (d * w[:, None]).T @ d
    cov -= np.diag((noise(mean, m[good]) * w[:, None]).sum(0))
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-3 * max(float(vals.max()), 1e-9))
    return BoxPopulation(mean, (vecs * vals) @ vecs.T)


def priors(
    athletes: Sequence[str],
    population: BoxPopulation,
    carried: BoxState | None,
    rho: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Each athlete's prior: his last posterior, `rho` of the way from the
    population's mean and widened to match, or the population's."""
    mean = np.tile(population.mean, (len(athletes), 1))
    cov = np.tile(population.cov, (len(athletes), 1, 1))
    players = carried.players if carried is not None and rho > 0 else {}
    for i, a in enumerate(athletes):
        last = players.get(a)
        if last is not None:
            mean[i] = population.mean + rho * (last[0] - population.mean)
            cov[i] = rho**2 * last[1] + (1 - rho**2) * population.cov
    return mean, cov


def update(
    totals: Totals, population: BoxPopulation, carried: BoxState | None, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    """Every athlete's posterior rates (mean, covariance) from his totals."""
    x, m = _rates(totals)
    prior_mean, prior_cov = priors(totals.athletes, population, carried, rho)
    if not len(x):
        return prior_mean, prior_cov
    return posterior(prior_mean, prior_cov, x, noise(population.mean, m))


def box_values(
    model: BoxModel, totals: Totals, mean: np.ndarray, cov: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each athlete's box value (athletes x 2: offense, defense, per
    possession) from his posterior rates through `model`, and the variance
    those rates leave in it (athletes x 2)."""
    assert FEATURES[: 1 + len(RATES)] == ("points_per_40",) + tuple(
        f"{r}_per_40" for r in RATES
    )
    appeared = np.maximum(totals.games, 1.0)
    rest = np.column_stack(
        [
            totals.minutes / appeared,
            totals.starts / appeared,
            totals.forward / appeared,
            totals.center / appeared,
        ]
    )
    features = np.hstack([(mean @ _POINTS)[:, None], mean, rest])
    z = (features - np.array(model.mean)) / np.array(model.sd)
    out, var = np.zeros((len(mean), 2)), np.zeros((len(mean), 2))
    sd = np.array(model.sd)
    for side, beta in enumerate((model.offense, model.defense)):
        b = np.array(beta)
        out[:, side] = b[0] + z @ b[1:]
        # the value's slope on each rate: its own term, and through points
        g = b[2 : 2 + len(RATES)] / sd[1 : 1 + len(RATES)] + b[1] / sd[0] * _POINTS
        var[:, side] = np.einsum("j,ijk,k->i", g, cov, g)
    return out, var
