"""#1618: the gpu_busy wait text names the card and counts minutes on read."""

from dw.server.dispatch import _card_busy_message, _gpu_busy_message


def test_one_card_is_worded_for_one_card():
    text = _gpu_busy_message([("cuda:0", 1000.0)], 0, now=1000.0 + 6 * 60)
    assert "behind the running job on cuda:0, 6 min in" in text
    assert "every card" not in text and "a card," not in text


def test_minutes_follow_now():
    running = [("mps", 0.0)]
    assert "0 min in" in _gpu_busy_message(running, 0, now=30)
    assert "10 min in" in _gpu_busy_message(running, 0, now=600)


def test_several_cards_are_listed():
    text = _gpu_busy_message([("cuda:0", None), ("cuda:1", 0.0)], 2, now=120)
    assert "2 running jobs on every card (cuda:0; cuda:1, 2 min in)" in text
    assert "2 queued job(s) ahead" in text


def test_card_busy_message_with_minutes():
    text = _card_busy_message("cuda:0", "abc123", 1000.0, now=1000.0 + 7 * 60)
    assert text == "waiting for cuda:0 (pinned): running job abc123, 7 min in"


def test_card_busy_message_without_minutes():
    text = _card_busy_message("cuda:1", "abc123", None)
    assert text == "waiting for cuda:1 (pinned): running job abc123"
    assert "min in" not in text


def test_card_busy_minutes_never_go_negative():
    assert "0 min in" in _card_busy_message("cuda:0", "j", 500.0, now=100.0)
