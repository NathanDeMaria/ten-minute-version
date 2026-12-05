import numpy as np

from .box_state import (
    RATES,
    BoxPopulation,
    BoxState,
    Totals,
    box_values,
    fit_population,
    priors,
    update,
)
from .priors import FEATURES, BoxModel


def _totals(counts, minutes) -> Totals:
    n = len(minutes)
    return Totals(
        [f"p{i}" for i in range(n)],
        np.array(counts, float),
        np.array(minutes, float),
        np.full(n, 10.0),
        np.full(n, 5.0),
        np.zeros(n),
        np.zeros(n),
    )


def _model(rng) -> BoxModel:
    k = len(FEATURES)
    return BoxModel(
        "womens",
        tuple(rng.uniform(0, 5, k)),
        tuple(rng.uniform(0.5, 2, k)),
        tuple(rng.normal(0, 0.01, k + 1)),
        tuple(rng.normal(0, 0.01, k + 1)),
    )


def test_population_recovers_the_mean_and_a_positive_definite_cov():
    rng = np.random.default_rng(0)
    true = rng.uniform(1, 6, (400, len(RATES)))
    minutes = rng.uniform(300, 900, 400)
    counts = rng.poisson(true * minutes[:, None] / 40)
    found = fit_population(_totals(counts, minutes))
    assert np.allclose(found.mean, 40 * counts.sum(0) / minutes.sum(), rtol=1e-9)
    assert np.linalg.eigvalsh(found.cov).min() > 0


def test_few_minutes_stay_near_the_prior_and_many_move_to_the_rate():
    k = len(RATES)
    population = BoxPopulation(np.full(k, 2.0), np.eye(k))
    rate = np.full(k, 6.0)
    minutes = np.array([4.0, 4000.0])
    counts = rate[None, :] * minutes[:, None] / 40
    mean, cov = update(_totals(counts, minutes), population, None, 0.9)
    assert np.all(np.abs(mean[0] - 2.0) < np.abs(mean[0] - 6.0))
    assert np.allclose(mean[1], 2 + 4 / 1.02, atol=1e-6)
    assert np.all(np.diag(cov[1]) < np.diag(cov[0]))


def test_a_returner_starts_rho_of_the_way_from_the_mean():
    k = len(RATES)
    population = BoxPopulation(np.zeros(k), np.eye(k))
    carried = BoxState(population, {"p0": (np.full(k, 10.0), 0.5 * np.eye(k))})
    mean, cov = priors(["p0", "p1"], population, carried, 0.9)
    assert np.allclose(mean[0], 9.0) and np.allclose(mean[1], 0.0)
    assert np.allclose(cov[0], 0.81 * 0.5 * np.eye(k) + 0.19 * np.eye(k))
    none, _ = priors(["p0"], population, carried, 0.0)
    assert np.allclose(none[0], 0.0)


def test_box_values_read_points_from_the_makes_and_their_variance_by_slope():
    rng = np.random.default_rng(1)
    model = _model(rng)
    k = len(RATES)
    totals = _totals(np.zeros((1, k)), [300.0])
    mean = rng.uniform(1, 5, (1, k))
    cov = np.diag(rng.uniform(0.1, 0.5, k))[None]
    values, var = box_values(model, totals, mean, cov)
    # by hand: features are points, the rates, then the role features
    rates = mean[0]
    points = 2 * rates[0] + rates[2] + rates[4]
    rest = [30.0, 0.5, 0.0, 0.0]
    x = np.concatenate([[points], rates, rest])
    z = (x - np.array(model.mean)) / np.array(model.sd)
    assert np.isclose(values[0, 0], model.offense[0] + z @ np.array(model.offense[1:]))
    # the variance is the delta method on the (linear) value
    step = 1e-6
    grad = np.array(
        [
            (
                box_values(model, totals, mean + step * np.eye(k)[j], cov)[0][0, 1]
                - values[0, 1]
            )
            / step
            for j in range(k)
        ]
    )
    assert np.isclose(var[0, 1], grad @ cov[0] @ grad, rtol=1e-4)
