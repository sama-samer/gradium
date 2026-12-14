"""
echo_guard.py - lets you interrupt the bot WITHOUT headphones.

Problem: the mic hears the bot's own voice from the speakers, Gradium
transcribes it, and the bot "interrupts itself" or answers its own words.

Idea: we know exactly what the bot is saying. When Gradium hears a turn while
the bot is talking, we HOLD that turn and keep checking every new piece of
text against the bot's words (with fuzzy matching, because echo is often
misheard: "Niva" -> "Neva", "Panadol" -> "Panado"):
    - new words that are not the bot's   -> it's you  -> interrupt, let it through
                                            (the echo part at the start is cut off)
    - turn ends with only the bot's words -> it's echo -> throw the turn away

Two pieces:
    BotSpeech  - shared memory: is the bot talking, and what is it saying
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

# ----------------------------- tuning knobs ---------------------------------
# One of these words (if the bot didn't say it) is enough to interrupt
STOP_WORDS = {"stop", "wait", "hold", "pause", "no", "enough", "sorry", "excuse", "hey"}

# How many new (non-bot) words are needed to decide it's you
NEW_WORDS_TO_INTERRUPT = 2

# Words shorter than this are ignored as evidence (too easy to mishear),
# except stop words like "no"
MIN_WORD_LEN = 3

# Short replies that mean "I'm listening", not "stop talking" - never interrupt
BACKCHANNEL = {
    "okay", "ok", "yeah", "yes", "yep", "perfect", "thanks", "thank", "you",
    "right", "sure", "mhm", "hmm", "uhm", "great", "good", "alright", "cool", "fine",
}

# How similar a heard word must be to a bot word to count as echo (0-1).
# Long words (drug names!) get misheard more, so they get a looser match.
FUZZY_MATCH_SHORT = 0.75  # 4 letters
FUZZY_MATCH_LONG = 0.65   # 5+ letters ("Zertex" ~ "Zyrtec")

# Echo still arrives a bit after the bot stops (speaker -> mic -> STT delay)
ECHO_TAIL_SECONDS = 1.5
# ----------------------------------------------------------------------------


def _norm(token: str) -> list[str]:
    """
    One written token -> the spoken words in it.
      "It’s,"        -> ["its"]           (any apostrophe style)
      "Side‑effect"  -> ["side", "effect"] (any hyphen/dash, incl. special ones)
      "U.S."         -> ["u", "s"]
    """
    token = token.lower().replace("’", "").replace("‘", "").replace("'", "")
    return re.findall(r"[a-z0-9]+", token)


class BotSpeech:
    """Shared state, written by the bot side, read by EchoGuard."""

    def __init__(self, max_words: int = 200):
        self.speaking = False
        self.thinking = False  # LLM / tool lookup running, nothing spoken yet
        self.stopped_at = 0.0
        self._recent = deque(maxlen=max_words)

    def add_text(self, text: str):
        """Call with everything the bot is about to say."""
        for token in text.split():
            self._recent.extend(_norm(token))

    def is_active(self) -> bool:
        """
        Bot is thinking, talking, or only just stopped (echo may still arrive).
        While active, every new turn is checked before it can cancel the reply.
        """
        return (
            self.speaking
            or self.thinking
            or (time.monotonic() - self.stopped_at) < ECHO_TAIL_SECONDS
        )

    def said_exactly(self, word: str) -> bool:
        return word in set(self._recent)

    def said(self, word: str) -> bool:
        """Did the bot say this word (or something that sounds like it)?"""
        recent = set(self._recent)
        if word in recent:
            return True
        if len(word) >= 5:
            return bool(get_close_matches(word, recent, n=1, cutoff=FUZZY_MATCH_LONG))
        if len(word) == 4:
            return bool(get_close_matches(word, recent, n=1, cutoff=FUZZY_MATCH_SHORT))
        return False


class _Mode(Enum):
    PASS = "pass"  # normal: everything goes through
    HOLD = "hold"  # bot is talking: keep checking until we know it's you


class EchoGuard(FrameProcessor):
    def __init__(self, bot_speech: BotSpeech, debug: bool = True):
        super().__init__()
        self.bot = bot_speech
        self.debug = debug
        self._mode = _Mode.PASS
        self._held = []          # frames of the turn we're holding, in order
        self._echo_prefix = 0    # how many leading tokens were the bot's echo

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        # --- keep track of when the bot is talking (comes from the speaker) ---
        if isinstance(frame, BotStartedSpeakingFrame):
            self.bot.speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.bot.speaking = False
            self.bot.stopped_at = time.monotonic()

        # only filter what flows down from the STT
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        # --- a new turn starts ---
        if isinstance(frame, ProposedUserStartedSpeakingFrame):
            self._held = []
            self._echo_prefix = 0
            if self.bot.is_active():
                self._mode = _Mode.HOLD
                self._held.append(frame)
            else:
                self._mode = _Mode.PASS
                await self.push_frame(frame, direction)
            return

        is_text = isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame))
        is_turn_frame = is_text or isinstance(frame, ProposedUserStoppedSpeakingFrame)

        if not is_turn_frame:
            await self.push_frame(frame, direction)
            return

        if self._mode == _Mode.PASS:
            if is_text and self._echo_prefix:
                self._cut_echo(frame)
            await self.push_frame(frame, direction)
            if isinstance(frame, TranscriptionFrame):
                self._echo_prefix = 0
            return

        # --- HOLD: collect frames and check every new piece of text ---
        self._held.append(frame)
        if not is_text:
            return

        user_starts_at = self._find_user_words(frame.text)
        if user_starts_at is not None:
            await self._let_user_through(user_starts_at)
        elif isinstance(frame, TranscriptionFrame):
            # the turn ended and we only ever heard the bot
            self._log(f"🔇 ignored echo: {frame.text}")
            self._held = []
            self._mode = _Mode.PASS

    def _find_user_words(self, text: str) -> int | None:
        """
        Returns the token index where YOUR words start, or None if
        everything so far sounds like the bot.
        """
        tokens = text.split()
        new_count = 0
        first_new = None
        for i, token in enumerate(tokens):
            for word in _norm(token):
                if self.bot.said(word):
                    continue
                if word in STOP_WORDS:
                    return self._cut_point(tokens, i if first_new is None else first_new)
                if word in BACKCHANNEL or len(word) < MIN_WORD_LEN:
                    continue
                new_count += 1
                if first_new is None:
                    first_new = i
                if new_count >= NEW_WORDS_TO_INTERRUPT:
                    return self._cut_point(tokens, first_new)
        return None

    def _cut_point(self, tokens: list[str], first_new: int) -> int:
        """
        Move the cut back over words that only *sound* like the bot (fuzzy) or
        are fillers like "okay", so "Okay, what about Zyrtec" stays whole.
        We stop at the last word that EXACTLY matches what the bot said.
        """
        i = first_new
        while i > 0:
            words = _norm(tokens[i - 1])
            if words and all(self.bot.said_exactly(w) for w in words):
                break
            i -= 1
        return i

    async def _let_user_through(self, user_starts_at: int):
        if self.bot.is_active():
            self._log("✋ you interrupted the bot")
            # stops the LLM/tool lookup, clears the TTS, stops the speaker
            await self.broadcast_frame(InterruptionFrame)

        # cut the bot's echo off the front of what you said
        self._echo_prefix = user_starts_at
        for held in self._held:
            if isinstance(held, (InterimTranscriptionFrame, TranscriptionFrame)):
                self._cut_echo(held)
            await self.push_frame(held, FrameDirection.DOWNSTREAM)

        if any(isinstance(h, TranscriptionFrame) for h in self._held):
            self._echo_prefix = 0
        self._held = []
        self._mode = _Mode.PASS

    def _cut_echo(self, frame):
        tokens = frame.text.split()
        frame.text = " ".join(tokens[self._echo_prefix:])

    def _log(self, msg: str):
        if self.debug:
            print(msg)