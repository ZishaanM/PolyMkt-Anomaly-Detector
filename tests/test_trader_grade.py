from market_lab.trader_grade import grade_letter, trader_score


def test_few_trades_cannot_clear_the_c_plus_cap():
    score = trader_score(fills=15, volume=40_000, profit=410_000, wins=4, positions=4)
    assert score == 64
    assert grade_letter(score) == "C+"


def test_net_loss_cannot_clear_a_d():
    score = trader_score(fills=800, volume=50_000, profit=-100, wins=10, positions=40)
    assert score <= 45
    assert grade_letter(score) in {"D", "F"}


def test_under_500_fills_cannot_reach_a_plus():
    score = trader_score(fills=499, volume=100_000, profit=500_000, wins=80, positions=80)
    assert score <= 92
    assert grade_letter(score) != "A+"


def test_large_profitable_record_can_reach_a_plus():
    score = trader_score(fills=800, volume=1_000_000, profit=1_000_000, wins=70, positions=80)
    assert score > 92
    assert grade_letter(score) == "A+"
