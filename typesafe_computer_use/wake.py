"""A wake phrase: always listening, and a request is what follows the phrase.

JevEars, run with --continuous, keeps the microphone on and reports what it hears in numbered
segments, each revised as more is heard. `WakePhrase` watches them for the phrase; once it is
heard, the words after it are the request, until the speaker has been quiet for END_SILENCE
seconds. Then the request is reported, JevEars is told to start a fresh segment, so the phrase just
said cannot wake it again, and it goes back to waiting.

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
        self.texts: dict[int, str] = {}  # segment: its text so far
        self.floor = 0  # segments below this were dropped
        self.woke: int | None = None  # the segment the phrase was heard in, while taking a request
        self.head = ""  # what followed the phrase in that segment
        self.woke_at = 0.0
        self.changed = clock()

    @property
    def awake(self) -> bool:
        return self.woke is not None

    def heard(self, segment: int, text: str) -> None:
        if segment < self.floor or self.texts.get(segment) == text:
            return
        self.texts[segment] = text
        self.changed = self.clock()
        if self.woke is None:
            rest = after(self.words, text)
            if rest is None:
                return
            self.woke, self.head, self.woke_at = segment, rest, self.changed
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

    def finish(self, request: str) -> None:
        self.woke = None
        self.head = ""
        self.start_over()
        self.on_utterance(request)

    def start_over(self) -> None:
        """Forget what was heard, and have JevEars start a new segment."""
        if self.texts:
            self.floor = max(self.texts) + 1
        self.texts.clear()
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
