"""
main.py - wires everything together and runs the voice bot.

    mic -> STT -> EchoGuard -> printer -> user_aggregator -> LangGraph
        -> TTS -> speaker -> assistant_aggregator

Run:
    python main.py
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

from bot import LangGraphProcessor, build_graph, create_tts
from echo_guard import BotSpeech, EchoGuard
from stt import TranscriptPrinter, create_stt

GREETING = (
    "Hi, I'm Niva, your medical assistant. I can tell you what a medication is "
    "used for, its usual doses, and answer your health questions. "
    "I'm not a doctor, so always check with yours. How can I help you today?"
)


def load_keys():
    try:
        env_path = Path(__file__).parent / ".env"
    except NameError:  # running in a notebook
        env_path = Path.cwd() / ".env"
    load_dotenv(env_path, override=True)

    gradium = os.getenv("GRADIUM_API_KEY", "").strip()
    groq = os.getenv("GROQ_API_KEY", "").strip()
    if not gradium or not groq:
        raise SystemExit("❌ Missing GRADIUM_API_KEY or GROQ_API_KEY in .env")
    return gradium, groq


async def main():
    gradium_key, groq_key = load_keys()

    transport = LocalAudioTransport(
        LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True)
    )

    # Shared memory between the bot (writes what it says) and EchoGuard (reads it)
    bot_speech = BotSpeech()

    # Conversation history. Interruptions are OFF here because EchoGuard
    # decides when to interrupt (otherwise the bot's own echo would do it).
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=ExternalUserTurnStrategies(enable_interruptions=False),
        ),
    )

    pipeline = Pipeline([
        transport.input(),                                      # 🎙️ mic audio
        create_stt(gradium_key),                                # 👂 audio -> text + turns
        EchoGuard(bot_speech),                                  # 🔇 drop echo / ✋ interrupt
        TranscriptPrinter(),                                    # 🖨️ "YOU: ..."
        user_aggregator,                                        # 📝 your turn -> conversation
        LangGraphProcessor(build_graph(groq_key), bot_speech),  # 🧠 conversation -> reply text
        create_tts(gradium_key),                                # 👄 text -> audio
        transport.output(),                                     # 🔊 speaker
        assistant_aggregator,                                   # 📝 save what the bot said
    ])

    task = PipelineTask(pipeline)

    # Greeting spoken directly by TTS when the bot starts
    bot_speech.add_text(GREETING)
    await task.queue_frames([TTSSpeakFrame(GREETING)])

    print("🎙️  Talk to the bot... (Ctrl+C to stop)")
    await PipelineRunner(handle_sigint=False).run(task)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n Stopped")