"""
stt.py - the "ears" of the bot.

- create_stt(): builds the Gradium speech-to-text service.
- TranscriptPrinter: prints what Gradium heard and passes every frame on.

Run this file on its own to test only the STT:
    python stt.py
"""

import os

from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.gradium.stt import GradiumSTTService
from pipecat.transcriptions.language import Language


def create_stt(api_key: str) -> GradiumSTTService:
    """Gradium STT with server-side turn detection."""
    stt = GradiumSTTService(
        api_key=api_key,
        enable_turn_detection=True,
        settings=GradiumSTTService.Settings(
            language=Language.EN,
            delay_in_frames=8,
            eot_horizon_s=3.0,
            eot_threshold=0.6,  # higher = waits longer before ending your turn
        ),
    )

    @stt.event_handler("on_connected")
    async def on_connected(service):
        print("🔌 Gradium STT connected")

    @stt.event_handler("on_connection_error")
    async def on_connection_error(service, error):
        print(f" Gradium STT connection error: {error}")

    return stt


class TranscriptPrinter(FrameProcessor):
    """Prints transcripts. Set show_interim=True to also see partial text."""

    def __init__(self, show_interim: bool = False):
        super().__init__()
        self.show_interim = show_interim

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InterimTranscriptionFrame) and self.show_interim:
            print(f"  ...{frame.text}")
        elif isinstance(frame, TranscriptionFrame):
            print(f" YOU: {frame.text}")

        await self.push_frame(frame, direction)

if __name__ == "__main__":
    import asyncio
    from pathlib import Path

    from dotenv import load_dotenv
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineTask
    from pipecat.transports.local.audio import (
        LocalAudioTransport,
        LocalAudioTransportParams,
    )

    load_dotenv(Path(__file__).parent / ".env", override=True)
    key = os.getenv("GRADIUM_API_KEY", "").strip()
    if not key:
        raise SystemExit(" GRADIUM_API_KEY missing in .env")

    async def test_stt():
        transport = LocalAudioTransport(LocalAudioTransportParams(audio_in_enabled=True))
        pipeline = Pipeline([
            transport.input(),
            create_stt(key),
            TranscriptPrinter(show_interim=True),
        ])
        print("  STT test - start talking (Ctrl+C to stop)")
        await PipelineRunner(handle_sigint=False).run(PipelineTask(pipeline))

    try:
        asyncio.run(test_stt())
    except KeyboardInterrupt:
        print("\n Stopped")