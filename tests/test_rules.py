from spendsense.rules import match_rule, predict_rules


def test_known_merchants():
    assert match_rule("POS 4421 CARREFOUR MOE 12/03") == "Groceries"
    assert match_rule("UBER *TRIP HELP.UBER.COM") == "Transport"
    assert match_rule("NETFLIX.COM 866-579-7172") == "Entertainment & Subscriptions"
    assert match_rule("TRF TO AHMED K REF 88231") == "Transfers"
    assert match_rule("SALARY ACME TECH FZ LLC") == "Income"


def test_word_boundaries():
    # "du" (the telecom) must not match inside other words like "dubai".
    assert match_rule("GOLDEN PALM DUBAI") is None


def test_unknown_falls_back():
    assert predict_rules(["ZZZ UNKNOWN THING"]) == ["Other"]
    assert predict_rules(["ZZZ UNKNOWN THING"], fallback=None) == [None]
