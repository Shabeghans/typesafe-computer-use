"""Command-line entry points: `clicker`, `clicker-inspect` and `clicker-voice`."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from . import config, macos
from . import voice as voice_mode
from .actions import Context
from .apple_speech import AppleEars, EarsError
from .hotkey import DEFAULT_KEY, KEYS, HoldKey
from .perception import capture, perceive
from .report import annotate, ax_count, render_payload
from .runner import RunConfig, run
from .timing import format_timing
from .wake import WakePhrase, WakeTrigger, chime
from .wake import phrase as wake_phrase
from .wake import words as wake_words
from .writer import make_writer

DOTENV = Path.cwd() / ".env"
CLEAR_LINE = "\r\033[K"


def _prepare() -> None:
    config.load_dotenv(DOTENV)
    if not (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("TYPESAFE_API_KEY")):
        sys.exit("OPENROUTER_API_KEY is not set (export it or put it in .env)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="clicker",
        description="Drive this computer toward a goal: screen OCR, a TypeSafe classifier, deterministic actions.",
    )
    parser.add_argument("goal", help="what you want done on this computer")
    parser.add_argument("--act", action="store_true", help="actually click and type (default: dry run, one step)")
    parser.add_argument("--steps", type=int, default=config.DEFAULT_STEPS, help="max actions before stopping")
    parser.add_argument("--min-confidence", type=float, default=config.DEFAULT_MIN_CONFIDENCE, help="stop below this confidence")
    parser.add_argument("--delay", type=float, default=config.DEFAULT_DELAY, help="seconds to wait after each action")
    parser.add_argument("--out", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"), help="run folder")
    parser.add_argument("--image", type=Path, help="replay a saved capture instead of the live screen (never acts)")
    parser.add_argument("--app", help="frontmost app to report during replay")
    parser.add_argument("--url", help="browser URL to report during replay")
    args = parser.parse_args(argv)

    _prepare()
    if args.act and not macos.accessibility_trusted():
        sys.exit("this terminal lacks Accessibility permission; grant it in System Settings > Privacy & Security")
    writer = make_writer()
    if writer is None:
        print(
            "writer disabled: no OPENROUTER_API_KEY or ANTHROPIC_API_KEY; type_text, writer-proposed URLs and the final answer need it"
        )

    cfg = RunConfig(
        goal=args.goal,
        out=args.out,
        act=args.act,
        steps=args.steps,
        min_confidence=args.min_confidence,
        delay=args.delay,
        image=args.image,
        app=args.app,
        url=args.url,
    )

    def ctx_factory(typesafe, history):
        return Context(
            goal=args.goal,
            browser=config.browser(),
            email=config.email(),
            typesafe=typesafe,
            writer=writer,
            history=history,
        )

    state = run(cfg, ctx_factory)
    if state.outcome.startswith("aborted"):
        sys.exit(130)


def inspect(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="clicker-inspect",
        description="Count down, capture the screen, and show exactly what the clicker would send to TypeSafe.",
    )
    parser.add_argument("goal", nargs="?", default="(no goal given)")
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--no-open", action="store_true", help="write files without opening them")
    parser.add_argument("--out", type=Path, default=Path("inspections") / time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args(argv)
    config.load_dotenv(DOTENV)
    args.out.mkdir(parents=True, exist_ok=True)

    for n in range(args.countdown, 0, -1):
        print(f"{n}...", end=" ", flush=True)
        time.sleep(1)
    print("capture")

    browser = config.browser()
    timing: dict[str, float] = {}
    screen = capture(browser=browser, timing=timing)
    items = perceive(screen, config.MAX_OPTIONS, args.goal, timing)
    annotated = args.out / "annotated.png"
    text = args.out / "state.txt"
    screen.image.save(args.out / "raw.png")
    annotate(screen, items, chosen="", out=annotated)
    text.write_text(render_payload(args.goal, screen, items, [], browser, config.email()))

    print(
        f"app={screen.app!r} url={screen.url!r} items={len(items)} ax={ax_count(items)} "
        f"offscreen={len(screen.offscreen)} field={screen.field.role if screen.field else None}"
    )
    print(format_timing(timing))
    print(f"  {annotated}\n  {text}")
    if not args.no_open:
        subprocess.run(["open", str(annotated)], check=False)
        subprocess.run(["open", "-t", str(text)], check=False)


def voice(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="clicker-voice",
        description="Say the wake phrase and then a request, and it is done; or hold a key while you speak (--key).",
    )
    parser.add_argument("--act", action="store_true", help="actually click and type (default: one dry-run step per request)")
    parser.add_argument(
        "--wake",
        default=None,
        help="the wake phrase (default: $JEV_WAKE_PHRASE from the environment or .env, else 'jarvis wake up')",
    )
    parser.add_argument(
        "--key",
        nargs="?",
        const=DEFAULT_KEY,
        choices=sorted(KEYS),
        default=None,
        help=f"push to talk instead of the wake phrase: hold this key while speaking (alone: {DEFAULT_KEY})",
    )
    parser.add_argument("--steps", type=int, default=config.DEFAULT_STEPS, help="max actions for each request")
    parser.add_argument("--min-confidence", type=float, default=config.DEFAULT_MIN_CONFIDENCE, help="stop a request below this")
    parser.add_argument("--delay", type=float, default=config.DEFAULT_DELAY, help="seconds to wait after each action")
    parser.add_argument("--out", type=Path, default=Path("runs") / time.strftime("voice-%Y%m%d-%H%M%S"), help="session folder")
    args = parser.parse_args(argv)

    _prepare()
    if not macos.accessibility_trusted():
        sys.exit("this terminal lacks Accessibility permission, which the key and driving need; grant it in System Settings")
    writer = make_writer()
    if writer is None:
        print("writer disabled: no OPENROUTER_API_KEY or ANTHROPIC_API_KEY; type_text and unknown sites need it")

    session = voice_mode.Session(out=args.out)

    def partial(text: str) -> None:
        print(f"{CLEAR_LINE}  ... {text}", end="", flush=True)  # rewritten in place as more is heard

    def utterance(text: str) -> None:
        print(CLEAR_LINE, end="")
        session.heard(text)

    if args.key:
        ears = AppleEars(on_utterance=utterance, on_partial=partial)

        def down() -> None:
            ears.hold()
            print("listening...")

        trigger = HoldKey(args.key, on_down=down, on_up=ears.release)
    else:
        phrase = args.wake or wake_phrase()
        if not wake_words(phrase):
            sys.exit(f"the wake phrase {phrase!r} has no words")

        def woke() -> None:
            chime("wake")
            print("listening...")

        def request(text: str) -> None:
            chime("heard" if text else "nothing")
            utterance(text)

        listener = WakePhrase(phrase, on_utterance=request, reset=lambda: ears.reset(), on_wake=woke, on_partial=partial)
        ears = AppleEars(on_segment=listener.heard, on_tick=listener.tick, expect=[phrase])
        trigger = WakeTrigger(phrase)

    def make_config(request: str, out: Path) -> RunConfig:
        return RunConfig(
            goal=request, out=out, act=args.act, steps=args.steps, min_confidence=args.min_confidence, delay=args.delay
        )

    def ctx_factory(goal, typesafe, history):
        return Context(
            goal=goal,
            browser=config.browser(),
            email=config.email(),
            typesafe=typesafe,
            writer=writer,
            history=history,
        )

    try:
        voice_mode.start(session, ctx_factory, make_config, ears, trigger)
    except (EarsError, PermissionError) as e:  # a permission refused, or no Xcode tools to build JevEars
        sys.exit(str(e))
