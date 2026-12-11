from typesafe_computer_use import wake
from typesafe_computer_use.wake import WakePhrase, after, restarted, words


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def listener():
    clock, events = Clock(), []
    heard = WakePhrase(
        "jarvis wake up",
        on_utterance=lambda text: events.append(("request", text)),
        reset=lambda: events.append(("reset",)),
        on_wake=lambda: events.append(("wake",)),
        clock=clock,
    )
    return heard, clock, events


def test_the_phrase_matches_whatever_the_case_and_punctuation():
    assert after(words("Jarvis wake up"), "Okay. Jarvis, wake-up! Open GitHub.") == "Open GitHub."
    assert after(words("jarvis wake up"), "Jarvis, wake up.") == ""
    assert after(words("jarvis wake up"), "Jarvis woke up and opened GitHub") is None
    assert after(words("jarvis wake up"), "Wake up, Jarvis") is None  # the words in order only


def test_the_request_after_the_phrase_ends_with_a_silence():
    heard, clock, events = listener()
    heard.heard(1, "Jarvis wake up")
    heard.heard(1, "Jarvis wake up open")
    heard.heard(1, "Jarvis, wake up. Open GitHub.")
    clock.now += wake.END_SILENCE - 0.1
    heard.tick()
    assert events == [("wake",)]
    clock.now += 0.2
    heard.tick()
    assert events == [("wake",), ("reset",), ("request", "Open GitHub.")]
    assert not heard.awake


def test_a_pause_after_the_phrase_hears_the_request_in_a_fresh_segment():
    heard, clock, events = listener()
    heard.heard(1, "Jarvis wake up.")
    clock.now += wake.SETTLE + 0.01
    heard.tick()
    assert heard.awake and events == [("wake",), ("reset",)]  # a fresh segment, still awake
    clock.now += wake.END_SILENCE
    heard.tick()
    assert events == [("wake",), ("reset",)]  # only once
    heard.heard(2, "Open notes")
    clock.now += wake.END_SILENCE
    heard.tick()
    assert events[-1] == ("request", "Open notes")


def test_the_phrase_alone_times_out_as_nothing():
    heard, clock, events = listener()
    heard.heard(1, "Jarvis wake up")
    clock.now += wake.WAIT_FOR_REQUEST
    heard.tick()
    assert events[-1] == ("request", "") and not heard.awake


def test_a_request_carries_on_into_the_next_segment():
    heard, clock, events = listener()
    heard.heard(4, "Jarvis wake up, open GitHub")
    heard.heard(5, "and search for typesafe")
    clock.now += wake.END_SILENCE
    heard.tick()
    assert events[-1] == ("request", "open GitHub and search for typesafe")


def test_after_a_request_the_old_segment_cannot_wake_it_again():
    heard, clock, events = listener()
    heard.heard(3, "Jarvis wake up open notes")
    clock.now += wake.END_SILENCE
    heard.tick()
    heard.heard(3, "Jarvis wake up open notes please")  # a late revision of the dropped segment
    assert not heard.awake and events.count(("wake",)) == 1
    heard.heard(4, "Jarvis wake up, stop")
    assert heard.awake


def test_talk_without_the_phrase_does_nothing_and_is_started_over_when_quiet():
    heard, clock, events = listener()
    heard.heard(1, "I think Jarvis is a nice name, wake me up later")
    clock.now += wake.IDLE_RESET
    heard.tick()
    assert events == [("reset",)] and not heard.texts and heard.floor == 2


def test_a_revision_that_loses_the_phrase_keeps_the_request_so_far():
    heard, clock, events = listener()
    heard.heard(1, "Jarvis wake up open notes")
    heard.heard(1, "Jarvis wakeup open notes")
    clock.now += wake.END_SILENCE
    heard.tick()
    assert events[-1] == ("request", "open notes")


def test_a_long_request_is_cut_off():
    heard, clock, events = listener()
    heard.heard(1, "Jarvis wake up type")
    for i in range(int(wake.LONGEST)):
        clock.now += 1
        heard.heard(1, "Jarvis wake up type" + " word" * (i + 1))
        heard.tick()
    assert events[-1][0] == "request" and not heard.awake


def test_the_phrase_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv(wake.PHRASE_ENV, raising=False)
    assert wake.phrase() == wake.DEFAULT_PHRASE
    monkeypatch.setenv(wake.PHRASE_ENV, "  okay mister robot ")
    assert wake.phrase() == "okay mister robot"


def test_a_pause_after_the_phrase_where_the_recognizer_starts_over():
    # What JevEars reported for "Jarvis, wake up." ... "Open GitHub.", in one segment.
    heard, clock, events = listener()
    for text in ["Jarvis", "Jarvis wake", "Jarvis wake up wake", "Jarvis wake up", "Open", "Open GitHub"]:
        heard.heard(1, text)
        clock.now += 0.3
        heard.tick()
    clock.now += wake.END_SILENCE
    heard.tick()
    assert events == [("wake",), ("reset",), ("request", "Open GitHub")]  # quick enough for no fresh segment


def test_the_phrase_is_found_across_a_restart_while_waiting():
    heard, clock, events = listener()
    for text in ["Okay", "Okay so", "Jarvis wake up", "Jarvis wake up open notes"]:
        heard.heard(1, text)
    clock.now += wake.END_SILENCE
    heard.tick()
    assert events[-1] == ("request", "open notes")


def test_a_restart_is_a_new_first_word():
    assert restarted("Jarvis wake up", "Open") and restarted("Open GitHub", "and search")
    assert not restarted("Jar", "Jarvis wake") and not restarted("Jarvis wake up wake", "Jarvis wake up")
    assert not restarted("", "Open") and not restarted("Open", "")
