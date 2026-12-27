"""One test for each change of this fork. Expected values are calculated here from the definitions."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from quantstats import reports, stats, utils

DAYS = pd.date_range("2024-01-01", periods=730, freq="D")


@pytest.fixture
def r():
    return pd.Series(np.random.default_rng(0).normal(0.001, 0.02, 730), DAYS)


def annual(r, periods=365):
    return (1 + r).prod() ** (periods / len(r)) - 1


def drawdowns(r):
    e = np.r_[1, (1 + r).cumprod()]
    return (e / np.maximum.accumulate(e) - 1)[1:]


def test_365_days_by_default(r):
    assert stats.sharpe(r) == pytest.approx(r.mean() / r.std() * 365**0.5)
    assert stats.volatility(r) == pytest.approx(r.std() * 365**0.5)
    assert stats.cagr(r) == pytest.approx(annual(r))
    assert stats.sharpe(r, periods=252) == pytest.approx(r.mean() / r.std() * 252**0.5)


@pytest.mark.parametrize("periods", [252, 365])
def test_rar_uses_periods(r, periods):
    r = r.where(np.arange(730) % 4 != 0, 0.0)
    assert stats.rar(r, periods=periods) == pytest.approx(annual(r, periods) / (r != 0).mean())


def test_ratios_with_an_annual_risk_free_rate_use_the_annual_return(r):
    b = 0.5 * r + 0.5 * r.sample(frac=1, random_state=0).set_axis(DAYS)
    beta = np.cov(r, b)[0, 1] / b.var()
    assert stats.treynor_ratio(r, b, rf=0.03) == pytest.approx((annual(r) - 0.03) / beta)
    ulcer = np.sqrt((drawdowns(r) ** 2).mean())
    assert stats.ulcer_index(r) == pytest.approx(ulcer)
    assert stats.ulcer_performance_index(r, rf=0.03) == pytest.approx((annual(r) - 0.03) / ulcer)


def test_recovery_factor_of_a_loser_is_negative():
    r = pd.Series([0.1, -0.5, 0.05], DAYS[:3])
    assert stats.recovery_factor(r) == pytest.approx((1.1 * 0.5 * 1.05 - 1) / 0.5)


def test_exposure_is_not_rounded():
    r = pd.Series([0.01] * 101 + [0.0] * 899, pd.date_range("2024", periods=1000))
    assert stats.exposure(r) == pytest.approx(0.101)


@pytest.mark.parametrize("values, days", [([-0.1, 0.01, 0.01], 3), ([-0.1, 0.2, 0.01], 1)])
def test_drawdown_that_starts_on_the_first_day(values, days):
    d = stats.drawdown_details(stats.to_drawdown_series(pd.Series(values, DAYS[:3])))
    assert len(d) == 1 and d["days"].iloc[0] == days
    assert d["start"].iloc[0] == "2024-01-01" and d["max drawdown"].iloc[0] == pytest.approx(-10)


def test_no_drawdown():
    assert stats.drawdown_details(stats.to_drawdown_series(pd.Series(0.01, DAYS[:5]))).empty


def test_weeks_at_the_end_of_the_year_are_not_joined_with_january():
    r = pd.Series(0.0, DAYS)
    r["2024-01-02"], r["2024-12-30"] = 0.2, 0.1
    assert stats.best(r, "eow") == pytest.approx(0.2)


def test_weeks_run_from_monday_to_sunday():
    r = pd.Series(np.arange(1, 15) / 1000, DAYS[:14])  # 1 January 2024 is a Monday
    assert stats.distribution(r, compounded=False)["Weekly"]["values"] == pytest.approx([0.028, 0.077])


@pytest.mark.parametrize("today, start", [((2025, 5, 20), "2025-04-01"), ((2025, 1, 2), "2025-01-01"), ((2025, 12, 31), "2025-10-01")])
def test_quarter_to_date(r, monkeypatch, today, start):
    class Clock(dt.datetime):
        @classmethod
        def now(cls):
            return cls(*today)

    monkeypatch.setattr(utils._dt, "datetime", Clock)
    assert utils._qtd(r).index[0] == pd.Timestamp(start)


def test_a_benchmark_without_weekends_is_not_known_early():
    b = pd.Series(0.0, pd.bdate_range("2024-01-01", periods=10))
    b["2024-01-08"] = 0.05  # a Monday
    got = utils._prepare_benchmark(b, pd.date_range("2024-01-02", "2024-01-11"))
    assert got["2024-01-08"] == pytest.approx(0.05) and got.drop("2024-01-08").abs().max() < 1e-12


def test_a_longer_benchmark_keeps_its_first_day(r):
    got = utils._prepare_benchmark(r, DAYS[10:20])
    pd.testing.assert_series_equal(got, r[10:20], check_names=False, check_freq=False)


def test_benchmark_moves_on_dates_without_strategy_are_compounded(r):
    dates = DAYS[[0, 1, 5]]
    got = utils._prepare_benchmark(r, dates)
    assert got.iloc[2] == pytest.approx((1 + r[2:6]).prod() - 1)


def test_monte_carlo_gives_a_distribution(r):
    c = stats.montecarlo_cagr(r, sims=300, seed=1)
    s = stats.montecarlo_sharpe(r, sims=300, seed=1)
    assert c["percentile_5"] < annual(r) < c["percentile_95"]
    assert s["std"] == pytest.approx((365 / 730) ** 0.5, rel=0.15)  # standard error of an annual Sharpe
    assert 0 < stats.montecarlo(r, sims=300, goal=annual(r), seed=1).goal_probability < 1
    half = stats.montecarlo_cagr(r, sims=2, seed=1, periods=182.5)["max"]
    assert (1 + half) ** 2 == pytest.approx(1 + stats.montecarlo_cagr(r, sims=2, seed=1)["max"])


def test_windows_of_the_report():
    days = pd.date_range(end="2024-12-31", periods=365 * 6, freq="D")
    r = pd.Series(np.random.default_rng(2).normal(0.001, 0.02, len(days)), days)
    m = reports.metrics(r, display=False, mode="basic").iloc[:, 0]
    assert float(m["1Y"]) == pytest.approx((1 + r["2024"]).prod() - 1, abs=0.006)
    assert float(m["3M"]) == pytest.approx((1 + r["2024-10":]).prod() - 1, abs=0.006)
    assert float(m["3Y (ann.)"]) == pytest.approx(annual(r["2022":]), abs=0.006)


def test_no_long_return_from_a_short_history(r):
    m = reports.metrics(r, display=False, mode="basic").iloc[:, 0]
    assert m["3Y (ann.)"] in ("-", "nan") or pd.isna(m["3Y (ann.)"])
    assert float(m["All-time (ann.)"]) == pytest.approx(annual(r), abs=0.006)


def test_each_bar_of_the_yearly_chart_has_its_own_year():
    from quantstats import plots

    days = pd.date_range("2023-01-01", "2026-12-19")
    f = plots.yearly_returns(pd.Series(0.001, days, name="Strategy"), show=False)
    f.canvas.draw()
    ax = f.axes[0]
    assert dict(zip(ax.get_xticks(), [t.get_text() for t in ax.get_xticklabels()], strict=True)) == {0: "2023", 1: "2024", 2: "2025", 3: "2026"}
    assert [round(b.get_x() + b.get_width() / 2) for b in ax.patches] == [0, 1, 2, 3]
