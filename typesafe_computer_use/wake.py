"""A wake phrase: always listening, and a request is what follows the phrase.

JevEars, run with --continuous, keeps the microphone on and reports what it hears in numbered
segments, each revised as more is heard. `WakePhrase` watches them for the phrase; once it is
heard, the words after it are the request, until the speaker has been quiet for END_SILENCE
seconds. Then the request is reported, JevEars is told to start a fresh segment, so the phrase just
said cannot wake it again, and it goes back to waiting.

After a pause, macOS's recognizer starts its text over within the same segment, without saying the
earlier text was final: "Jarvis wake up" becomes "Open", then "Open GitHub". So a segment's text
is kept as what came before each restart plus what is being heard now (`restarted`). It also
often misses the words after such a restart, so when the phrase is followed by a pause, JevEars
is told to start a fresh segment for the request (SETTLE).

The phrase is matched word for word, ignoring case and punctuation, so "Jarvis, wake up!" matches
"jarvis wake up". Pick words the recognizer knows, that are never said together otherwise.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Callable

DEFAULT_PHRASE = "jarvis wake up"
PHRASE_ENV = "JEV_WAKE_PHRASE"
END_SILENCE = 1.5  # seconds of quiet that end a request
WAIT_FOR_REQUEST = 8.0  # seconds to wait, after the phrase alone, for the request to start
LONGEST = 30.0  # seconds after the phrase when a request is cut off however it goes
SETTLE = 0.6  # seconds of quiet after the phrase alone before a fresh segment is started for the request
IDLE_RESET = 4.0  # seconds of quiet, while waiting, after which the segment is started over
WORD = re.compile(r"[\w']+")
SOUNDS = {"wake": "Tink", "heard": "Pop", "nothing": "Bottle"}


def phrase() -> str:
    return os.environ.get(PHRASE_ENV, "").strip() or DEFAULT_PHRASE


def words(text: str) -> list[str]:
    return [w.lower().strip("'") for w in WORD.findall(text)]


def after(wake: list[str], text: str) -> str | None:
    """The text after the first time the wake words are said in `text`, or None if they are not."""
    found = list(WORD.finditer(text))
    said = [m.group().lower().strip("'") for m in found]
    for i in range(len(said) - len(wake) + 1):
        if said[i : i + len(wake)] == wake:
            return text[found[i + len(wake) - 1].end() :].lstrip(" ,.!?;:-").strip()
    return None


def restarted(before: str, now: str) -> bool:
    """Whether `now` is the recognizer starting over after a pause, rather than revising `before`.

    A revision keeps the first word, or grows or trims it ("Jar" to "Jarvis"); a restart begins
    with another word.
    """
    old, new = words(before), words(now)
    if not old or not new:
        return False
    return not (new[0].startswith(old[0]) or old[0].startswith(new[0]))


def chime(name: str) -> None:
    """A macOS system sound, without waiting for it to finish."""
    sound = f"/System/Library/Sounds/{SOUNDS[name]}.aiff"
    if os.path.exists(sound):
        subprocess.Popen(["afplay", sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class WakePhrase:
    """Turns JevEars' continuous segments into requests.

    `heard(segment, text)` is called for each line JevEars writes and `tick()` every poll, both from
    the same thread. `on_utterance(text)` gets each request ("" when nothing followed the phrase),
    `on_wake()` fires when the phrase is heard, `on_partial(text)` shows the request as it comes,
    and `reset()` tells JevEars to start a new segment.
    """

    def __init__(
        self,
        wake: str,
        on_utterance: Callable[[str], None],
        reset: Callable[[], None],
        on_wake: Callable[[], None] = lambda: None,
        on_partial: Callable[[str], None] = lambda text: None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.wake = wake
        self.words = words(wake)
        if not self.words:
            raise ValueError("the wake phrase has no words")
        self.on_utterance = on_utterance
        self.reset_ears = reset
        self.on_wake = on_wake
        self.on_partial = on_partial
        self.clock = clock
        self.texts: dict[int, str] = {}  # segment: all its text so far, across the recognizer's restarts
        self.raw: dict[int, str] = {}  # segment: the text JevEars last reported, since the last restart
        self.kept: dict[int, str] = {}  # segment: the text from before the last restart
        self.floor = 0  # segments below this were dropped
        self.woke: int | None = None  # the segment the phrase was heard in, while taking a request
        self.head = ""  # what followed the phrase in that segment
        self.woke_at = 0.0
        self.fresh = False  # a fresh segment was started for this request
        self.changed = clock()

    @property
    def awake(self) -> bool:
        return self.woke is not None

    def heard(self, segment: int, text: str) -> None:
        if segment < self.floor or self.raw.get(segment) == text:
            return
        before = self.raw.get(segment, "")
        self.raw[segment] = text
        if restarted(before, text):
            self.kept[segment] = f"{self.kept.get(segment, '')} {before}".strip()
        text = f"{self.kept.get(segment, '')} {text}".strip()
        self.texts[segment] = text
        self.changed = self.clock()
        if self.woke is None:
            rest = after(self.words, text)
            if rest is None:
                return
            self.woke, self.head, self.woke_at, self.fresh = segment, rest, self.changed, False
            self.on_wake()
        elif segment == self.woke:
            rest = after(self.words, text)
            if rest is not None:  # else the recognizer revised the phrase away: keep what it was
                self.head = rest
        self.on_partial(self.request())

    def request(self) -> str:
        if self.woke is None:
            return ""
        later = [self.texts[s] for s in sorted(self.texts) if s > self.woke]
        return " ".join(part for part in [self.head, *later] if part).strip()

    def tick(self) -> None:
        now = self.clock()
        if self.woke is None:
            if now - self.changed >= IDLE_RESET and any(self.texts.values()):
                self.start_over()
            return
        request = self.request()
        quiet = now - self.changed
        if (request and quiet >= END_SILENCE) or now - self.woke_at >= LONGEST:
            self.finish(request)
        elif not request and now - self.woke_at >= WAIT_FOR_REQUEST:
            self.finish("")
        elif not request and not self.fresh and quiet >= SETTLE:
            self.fresh = True  # the phrase, then a pause: hear the request in a new segment
            self.reset_ears()

    def finish(self, request: str) -> None:
        self.woke = None
        self.head = ""
        self.start_over()
        self.on_utterance(request)

    def start_over(self) -> None:
        """Forget what was heard, and have JevEars start a new segment."""
        if self.raw:
            self.floor = max(self.raw) + 1
        self.texts.clear()
        self.raw.clear()
        self.kept.clear()
        self.changed = self.clock()
        self.reset_ears()


class WakeTrigger:
    """What voice.start needs of a trigger, for the wake phrase: nothing to start or stop."""

    def __init__(self, wake: str):
        self.wake = wake

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def instructions(self) -> str:
        return f'say "{self.wake}", then a request. it goes back to waiting after each one'
