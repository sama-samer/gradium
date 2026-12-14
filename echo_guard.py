"""
echo_guard.py - lets you interrupt the bot WITHOUT headphones.

Problem: the mic hears the bot's own voice from the speakers, Gradium
transcribes it, and the bot "interrupts itself" or answers its own words.

Idea: we know exactly what the bot is saying. When Gradium hears a turn while
the bot is thinking or talking, we HOLD that turn and keep checking every new
piece of text against the bot's words (fuzzy, because echo is often misheard:
"Niva" -> "Neva", "Zyrtec" -> "Zertex"):
    - new words that are not the bot's    -> it's you  -> interrupt, let it through
                                             (the echo part at the front is cut off)
    - turn ends with only the bot's words -> it's echo -> throw the turn away

Two pieces:
    BotSpeech  - shared memory: is the bot thinking/talking, and what is it saying
    EchoGuard  - the processor that sits right after the STT
"""

import re
import time
from collections import deque
from difflib import get_close_matches
from enum import Enum

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# ============================ tuning knobs ==================================
# One of these words (if the bot didn't say it) is enough to interrupt
STOP_WORDS = {"stop", "wait", "hold", "pause", "no", "enough", "sorry", "excuse", "hey"}

# How many new (non-bot) words are needed to decide it's you
NEW_WORDS_TO_INTERRUPT = 2

# A "you" decision must be seen in this many text updates in a row before we
# interrupt. Gradium's early partial text is rough; its final text is trusted.
CONFIRMATIONS_NEEDED = 2

# Words shorter than this are ignored as evidence (too easy to mishear),
# except stop words like "no"
MIN_WORD_LEN = 3

# Short replies that mean "I'm listening", not "stop talking"
BACKCHANNEL = {
    "okay", "ok", "yeah", "yes", "yep", "perfect", "thanks", "thank", "you",
    "right", "sure", "mhm", "hmm", "uhm", "great", "good", "alright", "cool", "fine",
}

# Numbers never count as evidence: the bot writes "6", the echo comes back "six"
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million",
    "half", "quarter", "first", "second", "third", "once", "twice",
}

# How similar a heard word must be to a bot word to count as echo (0-1).
# Long words (drug/medical names) get misheard more, so they get a looser
# match; normal words need a close match ("hello" must not match "help").
FUZZY_MATCH_SHORT = 0.75  # 4-6 letters
FUZZY_MATCH_LONG = 0.65   # 7+ letters ("macrolytes" ~ "macrolide")
LONG_WORD = 7

# Echo still arrives a moment after the bot stops (speaker -> mic -> STT).
# Keep it short, or your own quick replies get mistaken for echo.
ECHO_TAIL_SECONDS = 0.6
# ============================================================================


def _norm(token: str) -> list[str]:
    """
    One written token -> the spoken words in it.
      "It’s,"        -> ["its"]            (any apostrophe style)
      "Side‑effect"  -> ["side", "effect"] (any hyphen/dash, incl. special ones)
      "“lucertin"    -> ["lucertin"]       (quotes, brackets, dots removed)
    """
    token = token.lower().replace("’", "").replace("‘", "").replace("'", "")
    return re.findall(r"[a-z0-9]+", token)


class BotSpeech:
    """Shared state, written by the bot side, read by EchoGuard."""

    def __init__(self, max_words: int = 400):
        self.speaking = False
        self.thinking = False  # LLM / tool lookup running, nothing spoken yet
        self.stopped_at = 0.0
        self._recent = deque(maxlen=max_words)
        # The LLM streams text in small pieces that can split a word in two
        # ("pharyn" + "gitis"). We keep the unfinished end here until the
        # word is complete, so we always store whole words.
        self._unfinished = ""

    def add_text(self, text: str):
        """Call with everything the bot is about to say (any size of piece)."""
        text = self._unfinished + text
        if text and not text[-1].isspace():
            # last word may continue in the next piece: keep it for now
            cut = max(text.rfind(" "), text.rfind("\n"), text.rfind("\t"))
            self._unfinished = text[cut + 1:]
            text = text[: cut + 1]
        else:
            self._unfinished = ""
        for token in text.split():
            self._recent.extend(_norm(token))

    def flush(self):
        """Call when a reply ends: store the last word too."""
        if self._unfinished:
            self._recent.extend(_norm(self._unfinished))
            self._unfinished = ""

    def is_active(self) -> bool:
        """Bot is thinking, talking, or only just stopped (echo may still arrive)."""
        return (
            self.speaking
            or self.thinking
            or (time.monotonic() - self.stopped_at) < ECHO_TAIL_SECONDS
        )

    def _known(self) -> set[str]:
        # include the unfinished last word, in case its echo arrives first
        return set(self._recent) | set(_norm(self._unfinished))

    def said_exactly(self, word: str) -> bool:
        return word in self._known()

    def said(self, word: str) -> bool:
        """Did the bot say this word (or something that sounds like it)?"""
        known = self._known()
        if word in known:
            return True
        if len(word) >= LONG_WORD:
            return bool(get_close_matches(word, known, n=1, cutoff=FUZZY_MATCH_LONG))
        if len(word) >= 4:
            return bool(get_close_matches(word, known, n=1, cutoff=FUZZY_MATCH_SHORT))
        return False


class _Mode(Enum):
    PASS = "pass"  # normal: everything goes through
    HOLD = "hold"  # bot is busy: keep checking until we know it's you


class EchoGuard(FrameProcessor):
    def __init__(self, bot_speech: BotSpeech, debug: bool = True):
        super().__init__()
        self.bot = bot_speech
        self.debug = debug
        self._mode = _Mode.PASS
        self._held = []           # frames of the turn we're holding, in order
        self._stripping = False   # cut echo off the rest of this turn's text
        self._confirmations = 0   # text updates in a row that said "it's you"

    # ------------------------------------------------------------------ frames
    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        # keep track of when the bot is talking (comes back from the speaker)
        if isinstance(frame, BotStartedSpeakingFrame):
            self.bot.speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.bot.speaking = False
            self.bot.stopped_at = time.monotonic()

        # only filter what flows down from the STT
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        # a new turn starts
        if isinstance(frame, ProposedUserStartedSpeakingFrame):
            self._held = []
            self._stripping = False
            self._confirmations = 0
            if self.bot.is_active():
                self._mode = _Mode.HOLD
                self._held.append(frame)
            else:
                self._mode = _Mode.PASS  # bot is quiet: it can't be echo
                await self.push_frame(frame, direction)
            return

        is_text = isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame))
        is_turn_frame = is_text or isinstance(frame, ProposedUserStoppedSpeakingFrame)

        if not is_turn_frame:
            await self.push_frame(frame, direction)
            return

        if self._mode == _Mode.PASS:
            if is_text and self._stripping:
                self._strip_echo(frame)
            await self.push_frame(frame, direction)
            if isinstance(frame, TranscriptionFrame):
                self._stripping = False
            return

        # HOLD: collect frames and check every new piece of text
        self._held.append(frame)
        if not is_text:
            return

        is_final = isinstance(frame, TranscriptionFrame)
        if self._has_user_words(frame.text):
            self._confirmations += 1
            # the final text is reliable; rough partials must agree twice in a row
            if is_final or self._confirmations >= CONFIRMATIONS_NEEDED:
                await self._let_user_through()
        elif is_final:
            # the turn ended and we only ever heard the bot
            self._log(f"🔇 ignored echo: {frame.text}")
            self._held = []
            self._mode = _Mode.PASS
        else:
            self._confirmations = 0  # this update looked like echo -> start over

    # --------------------------------------------------------------- judging
    def _is_neutral(self, word: str) -> bool:
        """Words that never count as evidence either way."""
        return (
            word.isdigit()
            or word in NUMBER_WORDS
            or word in BACKCHANNEL
            or (len(word) < MIN_WORD_LEN and word not in STOP_WORDS)
        )

    def _new_words(self, token: str) -> list[str]:
        return [w for w in _norm(token) if not self.bot.said(w) and not self._is_neutral(w)]

    def _has_user_words(self, text: str) -> bool:
        """Enough new (non-bot) words, or a stop word, to say it's you?"""
        count = 0
        for token in text.split():
            for word in self._new_words(token):
                if word in STOP_WORDS:
                    return True
                count += 1
                if count >= NEW_WORDS_TO_INTERRUPT:
                    return True
        return False

    # ------------------------------------------------------------ echo cutting
    def _cut_point(self, tokens: list[str], first_new: int) -> int:
        """
        Move the cut back over fillers like "okay" and short words that only
        *sound* like the bot ("what" ~ "that"), so "Okay, what about Zyrtec"
        stays whole. Long misheard words ("macrolytes") are echo: stop there.
        """
        i = first_new
        while i > 0:
            words = _norm(tokens[i - 1])
            if not words:
                i -= 1
                continue
            filler = all(w in BACKCHANNEL for w in words)
            short_fuzzy = all(
                len(w) < LONG_WORD and not self.bot.said_exactly(w) for w in words
            )
            if not (filler or short_fuzzy):
                break
            i -= 1
        return i

    def _strip_echo(self, frame):
        """Cut the bot's echo off the front of THIS frame's own text."""
        tokens = frame.text.split()
        first_new = next((i for i, t in enumerate(tokens) if self._new_words(t)), None)
        if first_new is None:
            if isinstance(frame, InterimTranscriptionFrame):
                frame.text = ""  # only echo so far in this partial
            return
        frame.text = " ".join(tokens[self._cut_point(tokens, first_new):])

    async def _let_user_through(self):
        if self.bot.is_active():
            self._log("✋ you interrupted the bot")
            # stops the LLM/tool lookup, clears the TTS, stops the speaker
            await self.broadcast_frame(InterruptionFrame)

        for held in self._held:
            if isinstance(held, (InterimTranscriptionFrame, TranscriptionFrame)):
                self._strip_echo(held)
            await self.push_frame(held, FrameDirection.DOWNSTREAM)

        # if the final text hasn't arrived yet, keep cutting echo until it does
        self._stripping = not any(isinstance(h, TranscriptionFrame) for h in self._held)
        self._held = []
        self._mode = _Mode.PASS

    def _log(self, msg: str):
        if self.debug:
            print(msg)