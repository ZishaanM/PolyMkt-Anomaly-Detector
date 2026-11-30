import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from market_lab.anomaly import (
    CANDIDATE_FEATURES,
    MODEL_FEATURES,
    MODEL_NAMES,
    RETROSPECTIVE_FIELDS,
    STATISTICAL_FEATURES,
    DetectorConfig,
    EventTrades,
    _lead_test,
    _percentile_ranks,
    _trailing_distinct,
    _trailing_max,
    analyze_categories,
    detect_price_jumps,
    detect_volume_spikes,
    drop_shared_surge_flags,
    event_features,
    feature_correlation,
    fit_anomaly_models,
    infer_event_id,
    key64,
    list_market_refs,
    matched_strata,
    statistical_anomaly_score,
    wallet_history,
    write_anomaly_report,
)
from market_lab.events import EventInfo, read_event_index, update_event_index


START = datetime(2026, 1, 1, tzinfo=timezone.utc)
T0 = int(START.timestamp())
CONFIG = DetectorConfig(feature_floor_dollars=1.0)


def event_trades(rows, markets=1, resolution=None, resolved_after_hours=200):
    """rows: (transaction, wallet, market, seconds after start, side, outcome, quantity, price)."""
    return EventTrades(
        tx=np.array([row[0] for row in rows], dtype=np.uint64),
        wallet=np.array([row[1] for row in rows], dtype=np.uint64),
        market=np.array([row[2] for row in rows], dtype=np.int32),
        ts=np.array([T0 + row[3] for row in rows], dtype=np.int64),
        buy=np.array([row[4] == "buy" for row in rows], dtype=np.bool_),
        yes=np.array([row[5] == "yes" for row in rows], dtype=np.bool_),
        quantity=np.array([row[6] for row in rows], dtype=np.float64),
        price=np.array([row[7] for row in rows], dtype=np.float64),
        resolution=np.array(resolution or [1] * markets, dtype=np.int8),
        resolved_ts=np.full(markets, T0 + resolved_after_hours * 3600, dtype=np.int64),
        start_ts=np.full(markets, -1, dtype=np.int64),
        end_ts=np.full(markets, -1, dtype=np.int64),
    )


def test_gamma_event_id_wins_and_question_text_is_only_a_weather_fallback():
    info = EventInfo("m1", "777", "slug", "Who wins?", "Candidate A", True, None, None)
    assert infer_event_id("elections", "Will A win?", "m1", info) == "event:777"
    first = infer_event_id("weather", "Will the highest temperature in Dallas be between 52-53°F on December 8?", "m1")
    second = infer_event_id("weather", "Will the highest temperature in Dallas be 54°F or higher on December 8?", "m2")
    assert first == second
    assert infer_event_id("elections", "Will A win?", "m1") == "market:m1"


def test_event_index_links_markets_and_survives_overwritten_listing_pages(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    root = tmp_path / "data"

    def page(markets):
        (raw / "polymarket_markets_elections_000000.json").write_text(json.dumps({"markets": markets}), encoding="utf-8")

    def market(condition, event, item):
        return {
            "conditionId": condition,
            "groupItemTitle": item,
            "startDate": "2026-01-01T00:00:00Z",
            "endDate": "2026-02-01T00:00:00Z",
            "events": [{"id": event, "slug": "race", "title": "Race winner", "enableNegRisk": True}],
        }

    page([market("0xAA", "9", "Alice"), market("0xBB", "9", "Bob"), {"conditionId": "0xCC", "events": []}])
    (raw / "polymarket_markets_elections-2028_000000.json").write_text(
        json.dumps({"markets": [market("0xEE", "5", "Other tag")]}), encoding="utf-8"
    )
    counts = update_event_index(raw, root, "elections")
    assert counts["markets_indexed"] == 2 and counts["rows_without_event"] == 1
    index = read_event_index(root, "elections")
    assert index["0xaa"].event_id == index["0xbb"].event_id == "9"
    assert index["0xaa"].mutually_exclusive and index["0xaa"].scheduled_end == "2026-02-01T00:00:00Z"

    page([market("0xDD", "12", "Dana")])
    update_event_index(raw, root, "elections")
    assert set(read_event_index(root, "elections")) == {"0xaa", "0xbb", "0xdd"}


def test_keys_are_stable_for_hex_and_other_ids():
    keys = key64(["0x00000000000000ff11", "0X00000000000000FF22", "not-hex", "not-hex"])
    assert keys[0] == keys[1] == 255
    assert keys[2] == keys[3] and keys[2] != 255


def test_distinct_wallets_in_the_trailing_window():
    pairs = sorted({(0, 0), (0, 1), (0, 9), (1, 1), (2, 4), (2, 5), (3, 8)})
    wallet = np.array([pair[0] for pair in pairs])
    at_bin = np.array([pair[1] for pair in pairs])
    counted = _trailing_distinct(wallet, at_bin, bins=12, lookback=3)
    for current in range(12):
        expected = len({w for w, b in pairs if current - 3 <= b < current})
        assert counted[current] == expected


def test_trailing_max_matches_a_direct_calculation():
    values = np.random.default_rng(3).normal(size=60)
    result = _trailing_max(values, 7)
    for position in range(60):
        assert result[position] == values[max(0, position - 6):position + 1].max()


def test_a_surge_must_beat_the_weeks_highest_window_and_the_dollar_floor():
    # Perfectly regular trading never beats its own weekly high.
    assert not detect_volume_spikes(np.full(400, 5000.0)).surging.any()

    burst = np.array([100.0 + index % 5 for index in range(120)] + [10_000.0, 10_000.0, 10_000.0])
    signal = detect_volume_spikes(burst)
    assert signal.start.tolist() == [120]
    assert signal.width.tolist() == [4]
    # The week's busiest hour held about $412, so the $1,000 floor is the bar.
    assert signal.level[0] == pytest.approx(1000.0)
    assert signal.rolling[0] == pytest.approx(10_000 + 102 + 103 + 104)
    assert signal.surging[120:].all()

    # No surge in the first day: there is no week to compare with yet.
    assert not detect_volume_spikes(np.array([10.0] * 50 + [50_000.0])).surging.any()
    # A new high under the floor is noise in a thin market. Over six hours, $10 a bin plus
    # $900 would pass the floor, so the 6-hour window fires on that one.
    assert not detect_volume_spikes(np.array([10.0] * 120 + [700.0])).surging.any()
    assert detect_volume_spikes(np.array([10.0] * 120 + [900.0])).width.tolist() == [24]

    # One trade a day, always the same size, is that market's normal. Four times that size is not.
    daily = np.zeros(96 * 10 + 1)
    daily[::96] = 5000.0
    assert not detect_volume_spikes(daily).surging.any()
    daily[-1] = 20_000.0
    assert detect_volume_spikes(daily).start.tolist() == [960]


def test_the_six_hour_window_catches_a_slow_build_the_hourly_one_misses():
    volume = np.full(724, 100.0)
    volume[200] = 1500.0
    volume[700:] = 300.0
    signal = detect_volume_spikes(volume)
    # Every hour of the build ($1,200) stays under the week's busiest hour ($1,800);
    # six hours of it pass the busiest six hours ($3,800) after eight bins.
    assert signal.start[-1] == 707 and signal.width[-1] == 24
    assert signal.level[-1] == pytest.approx(3800.0)


def test_price_jumps_must_be_large_and_last():
    bins = np.arange(40)
    lasting = np.array([0.40] * 20 + [0.50] * 20)
    signal = detect_price_jumps(bins, lasting)
    assert signal.start.tolist() == [20] and signal.move[0] == pytest.approx(0.10)

    # One print at the far side of the spread, then back: not a jump.
    blip = np.array([0.40] * 20 + [0.60] + [0.40] * 19)
    assert len(detect_price_jumps(bins, blip).start) == 0

    # Three cents is under the five-cent minimum.
    small = np.array([0.40] * 20 + [0.43] * 20)
    assert len(detect_price_jumps(bins, small).start) == 0

    # Half the move giving back within the hour still counts; more than half does not.
    partial = np.array([0.40] * 20 + [0.50, 0.50] + [0.46] * 18)
    assert detect_price_jumps(bins, partial).start.tolist() == [20]
    faded = np.array([0.40] * 20 + [0.50, 0.50] + [0.44] * 18)
    assert not (detect_price_jumps(bins, faded).move > 0).any()


def test_a_transaction_counts_once_in_event_volume():
    rows = [
        (1, 10, 0, 0, "buy", "yes", 10, 0.4),
        (1, 11, 0, 0, "buy", "no", 10, 0.6),
        (2, 10, 0, 60, "buy", "yes", 5, 0.5),
        (2, 11, 0, 60, "buy", "no", 5, 0.5),
        (3, 12, 0, 3600, "buy", "yes", 20, 0.5),
        (3, 11, 0, 3600, "sell", "yes", 20, 0.5),
    ]
    features = event_features(event_trades(rows), CONFIG)["featured"]
    last = np.flatnonzero(features["wallet_key"] == 12)[0]
    assert features["trailing_event_volume"][last] == pytest.approx(6.0 + 2.5)
    assert features["dollars"][last] == pytest.approx(10.0)
    assert features["won"][last]
    # 13 yes shares bought for 4 + 2.5, 15 no shares for 6 + 2.5.
    assert len(features["dollars"]) == 5


def baseline_rows(bins=100, start_tx=100):
    """$10 of trading every 15 minutes, so the event is past its first day before anything happens."""
    rows = []
    for index in range(bins):
        rows.append((start_tx + index, 1, 0, index * 900, "buy", "yes", 20, 0.5))
        rows.append((start_tx + index, 2, 0, index * 900, "sell", "yes", 20, 0.5))
    return rows


def test_a_wallets_own_later_buying_is_not_its_own_spike():
    quiet = 100 * 900
    rows = baseline_rows() + [
        (300, 7, 0, quiet + 10, "buy", "yes", 300, 0.5),
        (300, 2, 0, quiet + 10, "sell", "yes", 300, 0.5),
        (301, 8, 0, quiet + 20, "buy", "yes", 300, 0.5),
        (301, 2, 0, quiet + 20, "sell", "yes", 300, 0.5),
        (302, 7, 0, quiet + 2 * 900 + 5, "buy", "yes", 10_000, 0.5),
        (302, 2, 0, quiet + 2 * 900 + 5, "sell", "yes", 10_000, 0.5),
    ]
    features = event_features(event_trades(rows), CONFIG)["featured"]
    first_of_seven = np.flatnonzero((features["wallet_key"] == 7) & (features["dollars"] == 150))[0]
    eight = np.flatnonzero(features["wallet_key"] == 8)[0]
    assert not features["in_volume_spike"][eight]
    assert np.isnan(features["minutes_to_volume_spike"][first_of_seven])
    assert features["minutes_to_volume_spike"][eight] == pytest.approx((2 * 900 + 5 - 20) / 60)
    # Without wallet 8's own $150, the surge hour held $10 + $150 + $5,000 against a $1,000 bar.
    assert features["next_volume_spike_ratio"][eight] == pytest.approx(5.16)
    # A single-market event: the market's surge is the event's surge.
    assert features["minutes_to_market_spike"][eight] == pytest.approx(features["minutes_to_volume_spike"][eight])


def test_lead_time_runs_to_the_trade_that_crossed_the_bar_even_in_the_same_bucket():
    quiet = 100 * 900
    rows = baseline_rows() + [
        (400, 5, 0, quiet + 100, "buy", "yes", 1200, 0.5),
        (400, 2, 0, quiet + 100, "sell", "yes", 1200, 0.5),
        (401, 9, 0, quiet + 200, "buy", "yes", 100, 0.5),
        (401, 2, 0, quiet + 200, "sell", "yes", 100, 0.5),
        (402, 6, 0, quiet + 500, "buy", "yes", 1800, 0.5),
        (402, 2, 0, quiet + 500, "sell", "yes", 1800, 0.5),
    ]
    features = event_features(event_trades(rows), CONFIG)["featured"]
    nine = np.flatnonzero(features["wallet_key"] == 9)[0]
    # $30 from the hour before plus $600 is short of $1,000; the $900 at +500 seconds crosses it.
    assert features["minutes_to_volume_spike"][nine] == pytest.approx(300 / 60)
    # Without wallet 5's own $600 the hour holds $980: wallet 5 made that surge, it did not lead it.
    five = np.flatnonzero(features["wallet_key"] == 5)[0]
    assert np.isnan(features["minutes_to_volume_spike"][five])


def test_passive_sides_and_complete_sets_are_labelled():
    rows = [
        # Wallet 10 pays $60 for yes, wallet 11 $40 for no in the same match: 11 is the passive side.
        (1, 10, 0, 0, "buy", "yes", 100, 0.6),
        (1, 11, 0, 0, "buy", "no", 100, 0.4),
        # Wallet 12 buys both sides of market 0 at once.
        (2, 12, 0, 60, "buy", "yes", 50, 0.5),
        (2, 12, 0, 60, "buy", "no", 50, 0.5),
        # Wallet 13 buys yes in both markets of the event at once; wallet 14 only in one.
        (3, 13, 0, 120, "buy", "yes", 50, 0.5),
        (3, 13, 1, 120, "buy", "yes", 50, 0.5),
        (4, 14, 1, 180, "buy", "yes", 50, 0.5),
    ]
    features = event_features(event_trades(rows, markets=2), CONFIG)["featured"]
    wallet = features["wallet_key"]
    assert features["passive"][wallet == 11].all() and not features["passive"][wallet != 11].any()
    assert features["complete_set"][(wallet == 12) | (wallet == 13)].all()
    assert not features["complete_set"][(wallet == 10) | (wallet == 11) | (wallet == 14)].any()


def test_markouts_fall_back_to_the_settled_value_after_the_last_trade():
    rows = [
        (1, 5, 0, 0, "buy", "yes", 100, 0.20),
        (1, 6, 0, 0, "sell", "yes", 100, 0.20),
        (2, 5, 0, 1800, "buy", "yes", 100, 0.30),
        (2, 6, 0, 1800, "sell", "yes", 100, 0.30),
        (3, 5, 0, 3600, "buy", "yes", 100, 0.35),
        (3, 6, 0, 3600, "sell", "yes", 100, 0.35),
    ]
    features = event_features(event_trades(rows, resolved_after_hours=2), CONFIG)["featured"]
    assert features["markout_1h"][0] == pytest.approx(0.15)
    assert np.isnan(features["markout_1h"][1])
    assert features["markout_24h"][0] == pytest.approx(0.80)


def test_wallet_history_counts_strictly_earlier_purchases_across_files(tmp_path: Path):
    def shard(name, wallets, times, dollars):
        path = tmp_path / name
        np.savez(
            path,
            a_wallet=np.array(wallets, dtype=np.uint64),
            a_ts=np.array(times, dtype=np.int64),
            a_dollars=np.array(dollars, dtype=np.float32),
            a_market=np.zeros(len(wallets), dtype=np.int32),
            f_row=np.arange(len(wallets), dtype=np.int64),
        )
        return path

    first = shard("a.npz", [1, 1, 2], [10, 30, 10], [100, 100, 50])
    second = shard("b.npz", [1, 1, 3], [20, 20, 5], [400, 400, 9])
    keep = {first: np.array([True]), second: np.array([True])}
    history = wallet_history([first, second], keep, partition_rows=2)
    assert history[first][0].tolist() == [0, 3, 0]
    assert history[second][0].tolist() == [1, 1, 0]
    assert np.isnan(history[first][1][0])
    assert history[first][1][1] == pytest.approx((np.log(100) + 2 * np.log(400)) / 3, rel=1e-5)


def test_percentile_ranks_share_ties():
    assert _percentile_ranks(np.array([5.0, 1.0, 5.0, 9.0])).tolist() == pytest.approx([0.5, 0.0, 0.5, 1.0])


def test_statistical_score_max_keeps_single_axis_extremes():
    # Row 0 is extreme only on longshotness; mean aggregation buries it, max keeps it top.
    n = 100
    values = {name: np.zeros(n) for name in STATISTICAL_FEATURES}
    for name in STATISTICAL_FEATURES:
        values[name] = np.linspace(0.0, 1.0, n)
    values["longshotness"] = np.zeros(n)
    values["longshotness"][0] = 10.0
    mean_score = statistical_anomaly_score(values, aggregation="mean")
    max_score = statistical_anomaly_score(values, aggregation="max")
    assert max_score.argmax() == 0
    assert mean_score[0] < max_score[0]
    assert set(STATISTICAL_FEATURES) <= set(CANDIDATE_FEATURES)


def test_detector_config_excludes_near_certain_buy_prices():
    config = DetectorConfig()
    assert config.max_entry_price == pytest.approx(0.95)
    assert config.min_entry_price == pytest.approx(0.05)
    # Buys at 0.999 are outside the detector band; buys at 0.90 remain eligible.
    assert 0.999 >= config.max_entry_price
    assert 0.90 < config.max_entry_price
    # Sell floor: prices at or below min are wave-riding the other way.
    assert 0.04 < config.min_entry_price
    assert 0.10 > config.min_entry_price


def test_models_rank_an_obvious_outlier_highest_and_use_no_hindsight():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(400, len(MODEL_FEATURES)))
    fitted = fit_anomaly_models(matrix, random_state=1, maximum_components=3)
    odd = np.vstack([matrix[:50], np.full((1, len(MODEL_FEATURES)), 8.0)])
    isolation, mixture = fitted.score(odd)
    assert isolation.argmax() == 50 and mixture.argmax() == 50
    assert 1 <= fitted.components <= 3
    assert not set(CANDIDATE_FEATURES) & set(RETROSPECTIVE_FIELDS)
    assert set(MODEL_FEATURES) <= set(CANDIDATE_FEATURES)


def test_matched_lead_test_compares_flagged_purchases_with_their_own_group():
    rng = np.random.default_rng(0)
    # Two groups. In each, half the purchases come early; the flagged ones always do.
    strata = np.repeat([0, 1], 100)
    before = np.tile(np.r_[np.ones(50, bool), np.zeros(50, bool)], 2)
    flagged = np.zeros(200, bool)
    flagged[[0, 1, 2, 3, 4, 100, 101, 102, 103, 104]] = True
    result = _lead_test(strata, flagged, before, rng, draws=500)
    assert result["matched_flagged_rate"] == 1.0
    assert result["matched_rate_expected"] == pytest.approx(0.5)
    assert result["p_value"] < 0.01

    # A group in which every purchase is flagged has nothing to compare with.
    strata = np.r_[strata, [2, 2]]
    result = _lead_test(strata, np.r_[flagged, True, True], np.r_[before, False, False], rng, draws=100)
    assert result["flagged_without_a_match"] == 2 and result["flagged_trades"] == 12

    columns = {
        "event": np.array([0, 0, 0, 1]),
        "dollars": np.array([600.0, 900.0, 5000.0, 600.0]),
        "hours_to_scheduled_end": np.array([30.0, 50.0, 30.0, 30.0]),
    }
    groups = matched_strata(columns)
    assert groups[0] == groups[1] and len(set(groups.tolist())) == 3


def test_shared_surge_flags_are_all_dropped():
    # Two quiet leaders of the same later surge, plus one lone leader of another.
    n = 4
    columns = {
        "event": np.zeros(n, np.int64),
        "market": np.zeros(n, np.int64),
        "timestamp": np.array([1000, 2000, 10_000, 50_000], np.int64),
        "before_volume_spike_24h": np.array([True, True, False, True]),
        "before_market_spike_24h": np.array([False, False, False, False]),
        "in_volume_spike": np.array([False, False, True, False]),
        "in_market_spike": np.array([False, False, False, False]),
        # Rows 0 and 1 both point at the surge crossed at t=10_000; row 2 is inside it.
        "minutes_to_volume_spike": np.array([150.0, 8000 / 60, np.nan, 60.0]),
        "minutes_to_market_spike": np.full(n, np.nan),
        "isolation_flag": np.array([True, True, True, True]),
        "gmm_flag": np.array([True, False, False, True]),
        "statistical_flag": np.zeros(n, bool),
        "votes": np.array([2, 1, 1, 2], np.int8),
        "consensus_flag": np.array([True, False, False, True]),
    }
    dropped = drop_shared_surge_flags(columns, window_hours=6.0)
    assert dropped["isolation"] == 3
    assert not columns["isolation_flag"][:3].any()
    assert columns["isolation_flag"][3]
    # GMM only flagged the lone leader and one of the pair; the pair mate was unflagged, so no share.
    assert dropped["gmm"] == 0 and columns["gmm_flag"].tolist() == [True, False, False, True]
    assert columns["votes"][3] == 2 and columns["consensus_flag"][3]
    assert not columns["consensus_flag"][:3].any()


def test_feature_correlation_sees_that_longshotness_mirrors_the_price():
    rng = np.random.default_rng(1)
    count = 500
    columns = {
        "dollars": rng.lognormal(6, 1, count),
        "quantity": rng.lognormal(7, 1, count),
        "entry_price": rng.uniform(0.02, 0.98, count),
        "relative_size": rng.lognormal(0, 1, count),
        "trailing_event_volume": rng.lognormal(10, 1, count),
        "hours_to_scheduled_end": rng.uniform(0, 500, count),
        "market_age_hours": rng.uniform(0, 500, count),
        "pre_volume_surge": rng.lognormal(0, 1, count),
        "pre_price_move": rng.normal(0, 0.05, count),
        "trailing_active_wallets": rng.integers(0, 100, count).astype(float),
        "wallet_prior_trades": rng.integers(0, 100, count).astype(float),
        "wallet_amount_ratio": rng.lognormal(0, 1, count),
        "market_amount_ratio": rng.lognormal(0, 1, count),
        "event_markets": rng.integers(1, 10, count).astype(float),
    }
    result = feature_correlation(columns)
    names = result["features"]
    spearman = np.array(result["spearman"])
    assert spearman.shape == (len(CANDIDATE_FEATURES), len(CANDIDATE_FEATURES))
    assert np.allclose(spearman, spearman.T) and np.allclose(np.diag(spearman), 1.0)
    assert spearman[names.index("entry_price"), names.index("longshotness")] == pytest.approx(-1.0)


def write_market(root: Path, category: str, market_id: str, resolved_at: datetime, trades) -> None:
    folder = root / category / "markets"
    folder.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(folder / f"{market_id}.sqlite3")
    connection.executescript(
        """CREATE TABLE markets (market_id TEXT PRIMARY KEY, question TEXT, outcome TEXT, resolution INTEGER, resolved_at TEXT, category TEXT);
           CREATE TABLE trades (trade_id TEXT PRIMARY KEY, wallet TEXT, market_id TEXT, timestamp TEXT, side TEXT, outcome TEXT, quantity TEXT, price TEXT, fee TEXT);
           CREATE TABLE wallets (wallet TEXT PRIMARY KEY, user_name TEXT);"""
    )
    connection.execute(
        "INSERT INTO markets VALUES (?, ?, 'yes', 1, ?, ?)", (market_id, f"Question {market_id}?", resolved_at.isoformat(), category)
    )
    for number, (wallet, moment, side, outcome, quantity, price) in enumerate(trades):
        transaction = f"0x{number // 2 + int(market_id[-4:], 16) * 100000:016x}" + "0" * 48
        connection.execute(
            "INSERT INTO trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, '0')",
            (f"{transaction}:{wallet}:token:{side}:{quantity}:{price}", wallet, market_id, moment.isoformat(), side, outcome, str(quantity), str(price)),
        )
        connection.execute("INSERT OR IGNORE INTO wallets VALUES (?, ?)", (wallet, f"user-{wallet[-4:]}"))
    connection.commit()
    connection.close()
    with (root / category / "completed.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"market_id": market_id, "question": f"Question {market_id}?", "resolved_at": resolved_at.isoformat(), "trades": len(trades)})
            + "\n"
        )


def synthetic_trades(seed: int, start: datetime, pairs: int = 100):
    rng = np.random.default_rng(seed)
    trades = []
    for number in range(pairs):
        moment = start + timedelta(minutes=20 * number)
        buyer = f"0x{int(rng.integers(1, 9)):040x}"
        quantity = float(rng.integers(200, 900))
        price = float(rng.integers(20, 80)) / 100
        trades.append((buyer, moment, "buy", "yes", quantity, price))
        trades.append((f"0x{99:040x}", moment, "sell", "yes", quantity, price))
    return trades


def test_pipeline_groups_related_markets_caches_by_month_and_reports(tmp_path: Path):
    pytest.importorskip("sklearn")
    root = tmp_path / "data"
    raw = tmp_path / "raw"
    raw.mkdir()
    first = "0x" + "a" * 60 + "0001"
    second = "0x" + "a" * 60 + "0002"
    january = datetime(2026, 1, 20, tzinfo=timezone.utc)
    write_market(root, "elections", first, january, synthetic_trades(1, START))
    write_market(root, "elections", second, january, synthetic_trades(2, START + timedelta(minutes=5)))
    listing = [
        {"conditionId": market_id, "groupItemTitle": title, "endDate": "2026-01-19T00:00:00Z", "startDate": "2025-12-30T00:00:00Z",
         "events": [{"id": "41", "slug": "race", "title": "Race winner", "enableNegRisk": True}]}
        for market_id, title in ((first, "Alice"), (second, "Bob"))
    ]
    (raw / "polymarket_markets_elections_000000.json").write_text(json.dumps({"markets": listing}), encoding="utf-8")
    no_warmup = DetectorConfig(feature_floor_dollars=1.0, warmup_hours=0.0)

    def run(config=no_warmup, minimum_dollars=40.0):
        return analyze_categories(
            root, ["elections"], cache=tmp_path / "features", raw_directory=raw, config=config,
            minimum_dollars=minimum_dollars, workers=1, log=lambda message: None,
        )[0]

    result = run()
    refs = list_market_refs(root, "elections")
    assert {ref.event_id for ref in refs} == {"event:41"} and refs[0].mutually_exclusive
    assert result.summary["event_groups"] == 1
    assert result.summary["markets_in_multi_market_events"] == 2
    assert result.summary["months_recomputed"] == 1
    assert result.summary["all_buy_executions_seen"] == 200
    assert result.summary["left_out_as_passive_side"] == 0
    assert (result.columns["event_markets"] == 2).all()
    assert result.columns["wallet_prior_trades"].max() > 5
    columns = result.columns
    votes = sum(columns[f"{name}_flag"].astype(int) for name in MODEL_NAMES)
    assert (columns["votes"] == votes).all()
    assert (columns["consensus_flag"] == (votes >= 2)).all()
    assert 0 <= columns["consensus_score"].min() and columns["consensus_score"].max() <= 1
    # Ranked by votes first.
    assert (np.diff(columns["votes"][columns["benign_label"] == 0]) <= 0).all()
    model = result.summary["model"]
    assert set(model["flagged"]) == set(MODEL_NAMES) and sum(model["votes"].values()) == len(columns["dollars"])
    assert set(result.summary["validation"]["lead_time_within_24h"]) == {*MODEL_NAMES, "consensus"}
    assert len(result.summary["feature_correlation"]["spearman"]) == len(CANDIDATE_FEATURES)
    record = result.summary["all_scored_underdog_record"]
    underdogs = columns["entry_price"] < 0.5
    assert record["purchases"] == underdogs.sum() and record["wins"] == (underdogs & columns["won"]).sum()
    confirmed = result.summary["flagged_won_before_surge"]
    leaders = columns["won_before_surge"]
    assert not (leaders & (columns["in_volume_spike"] | columns["in_market_spike"] | ~columns["won"])).any()
    assert set(confirmed) == {*MODEL_NAMES, "consensus"}
    assert all(confirmed[name] <= model["flagged"][name] for name in MODEL_NAMES)

    report, summary = write_anomaly_report(tmp_path / "out.jsonl", result, root, top=5)
    rows = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 5
    assert rows[0]["event_title"] == "Race winner" and rows[0]["item_title"] in {"Alice", "Bob"}
    assert all(row["question"] in {f"Question {first}?", f"Question {second}?"} for row in rows)
    assert len(rows[0]["wallet"]) == 42 and len(rows[0]["transaction_hash"]) == 66
    assert rows[0]["user_name"].startswith("user-")
    assert {"votes", "consensus_flag", "benign_label", "isolation_flag"} <= set(rows[0])
    saved = json.loads(summary.read_text(encoding="utf-8"))
    assert "validation" in saved and "hours_to_resolution" in saved["retrospective_fields_excluded_from_models"]

    assert run().summary["months_recomputed"] == 0

    # Cheap purchases with a large payout are scored too.
    payout = run(DetectorConfig(feature_floor_dollars=1.0, warmup_hours=0.0, minimum_payout=700.0), minimum_dollars=1000.0)
    scored = payout.columns
    assert ((scored["dollars"] >= 1000) | (scored["quantity"] >= 700)).all()
    assert (scored["dollars"] < 1000).any()

    third = "0x" + "a" * 60 + "0003"
    write_market(root, "elections", third, datetime(2026, 3, 2, tzinfo=timezone.utc), synthetic_trades(3, START + timedelta(days=40)))
    later = run()
    assert later.summary["months"] == 2 and later.summary["months_recomputed"] >= 1
    assert later.summary["event_groups"] == 2
    # The report names the right event for a market in a later monthly file.
    newest = int(np.flatnonzero(later.columns["timestamp"] > T0 + 39 * 86400)[0])
    market = later.markets[int(later.columns["market"][newest])]
    assert market["market_id"] == third
    assert later.events[market["event"]]["key"] == f"market:{third}"
    assert later.events[int(later.columns["event"][newest])]["key"] == f"market:{third}"

    # By default, purchases in an event's first day are not scored.
    default = run(CONFIG)
    assert default.summary["left_out_as_too_early_in_event"] > 0
    assert default.columns["event_age_hours"].min() >= 24
