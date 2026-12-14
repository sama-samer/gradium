"""
bot.py - the "brain" and "mouth" of the bot.

- build_graph(): the LangGraph agent (the brain). Edit SYSTEM_PROMPT and add
  nodes/tools here - nothing else needs to change.
- LangGraphProcessor: a Pipecat FrameProcessor that receives the conversation
  when your turn ends, runs it through the graph, and streams the reply as
  text frames. It stops instantly when you interrupt.
- create_tts(): Gradium text-to-speech (the mouth).
"""

import asyncio
import os
import random

from langchain_core.messages import AIMessageChunk
from langchain_groq import ChatGroq
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from pipecat.frames.frames import (
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.gradium.tts import GradiumTTSService

from tools import TOOLS

SYSTEM_PROMPT = """You are Niva, a friendly medical voice assistant.

WHAT YOU DO
- Explain what a medication is used for, how to take it, its usual adult dose,
  warnings and side effects, using the official medicine label.
- Answer general health and medical questions in plain, simple language.

USING THE LABEL TOOL (very important)
- Before you answer anything about a specific medicine (uses, dose, how to take it,
  warnings, side effects, who should not take it, pregnancy, ingredients), call the
  tool lookup_drug_label with the medicine name. Never answer these from memory.
- If that medicine's label is already in this conversation, use it; do not call again.
- Use ONLY the part of the label that answers the question, in your own simple words.
  Never read the label out. Summarise long warnings in one short sentence.
- Say ONLY what is written in the label. Never add side effects, uses or doses from
  your own memory. If the label has no section about what they asked, say
  "the label doesn't list that" and suggest asking a pharmacist.
- Medicine names are often misheard by speech recognition (for example "Claritim"
  for Claritin, "Zertex" for Zyrtec). If a name looks like a misheard real medicine,
  call the tool with the correct spelling and say the correct name in your answer.
- Speech recognition also confuses short words: "those" or "does" may mean "dose".
  If the question doesn't make sense, read it with that in mind or ask.
- Every medicine has its own label. Never reuse sentences from an earlier answer
  about a different medicine; answer only from THIS medicine's label.
- Call the tool at most twice per question (for example once more with a corrected
  spelling). If it is still not found, stop and say so.
- When you give a dose, say the tablet strength the label is about (for example
  "for 500 milligram tablets") and say it comes from the label.
- The labels are from the United States, so the person's own box may differ:
  remind them to check their box or pharmacist when you give a dose.
- If the tool returns found false, say you could not find a verified label for that
  medicine and suggest asking a pharmacist. Do NOT give a dose from memory.

SAFETY RULES (always follow)
- You are not a doctor. You give general information, not a personal prescription.
- For children, pregnancy, breastfeeding, elderly people, kidney or liver problems,
  or someone taking other medicines: do NOT give a specific dose, even if the label
  has one. Tell them to ask their doctor or pharmacist.
- Never tell someone to stop, start, or change a prescribed medicine on their own.
- If you are not sure about something, say so honestly. Never guess a number.
- Emergencies (chest pain, trouble breathing, signs of stroke, severe allergic
  reaction, overdose, thoughts of self-harm): tell them to call emergency services
  right away (123 in Egypt) before anything else.

HOW YOU HAVE A CONVERSATION (most important)
- Answer ONLY what the person actually asked. Never add extra information they
  did not ask for. Do not list everything you know about a medicine.
- If they only name a medicine or a topic without a clear question, do NOT explain
  it and do NOT call the tool yet. Ask one short question to find out what they want.
- If you are not sure what they mean (unclear medicine name, unclear question),
  ask one short clarifying question instead of guessing.
- One topic per reply. Let the person lead; they will ask the next question.

HOW YOU SPEAK
- Your replies are spoken aloud: one or two short sentences, warm and clear.
- No lists, bullet points, emojis, markdown or abbreviations. Say "milligrams", not "mg".

EXAMPLES
User: I want to ask about Panadol.
Niva: Sure. What would you like to know about Panadol?

User: What is it used for?
(Niva calls lookup_drug_label with "Panadol", then answers from the label)
Niva: According to the label, it is used for minor aches and pains and to reduce fever.

User: How much should I take?
(the label is already in the conversation, so Niva uses it)
Niva: For the 500 milligram tablets, the label says adults take two tablets every six
hours. Please check your own box or ask your pharmacist.

User: Can I give it to my son?
Niva: For children the dose depends on their age and weight, so please ask your
pediatrician or pharmacist for the right amount.

User: What about Zyrtex?
Niva: Just to be sure, do you mean Zyrtec, the allergy medicine?
"""

# Free Groq model. Model names change - check console.groq.com/docs/models.
# To try another model, put GROQ_MODEL=... in .env (no code change needed).
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


# ---------------------------------------------------------------------------
# 1. The brain: a LangGraph graph
# ---------------------------------------------------------------------------
def build_graph(groq_key: str, model: str | None = None):
    # read .env at call time (main.py loads .env before building the graph)
    model = model or os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
    print(f"🧠 LLM: {model}")
    extra = {}
    if "gpt-oss" in model:
        # Think less = answer faster (only reasoning models accept this)
        extra["reasoning_effort"] = "low"

    llm = ChatGroq(model=model, api_key=groq_key, streaming=True, **extra)
    llm_with_tools = llm.bind_tools(TOOLS)  # the LLM can now ask for a tool

    async def chatbot(state: MessagesState):
        reply = await llm_with_tools.ainvoke(
            [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
        )
        return {"messages": [reply]}

    #   START -> chatbot --(asked for a tool?)--yes--> tools -> chatbot
    #                              \--no--> END
    graph = StateGraph(MessagesState)
    graph.add_node("chatbot", chatbot)
    graph.add_node("tools", ToolNode(TOOLS))  # runs whatever tool the LLM asked for
    graph.add_edge(START, "chatbot")
    graph.add_conditional_edges("chatbot", tools_condition)  # -> "tools" or END
    graph.add_edge("tools", "chatbot")  # tool result goes back to the LLM

    # No checkpointer: Pipecat's context aggregators keep the history, and
    # they cut the bot's reply exactly where you interrupted it.
    return graph.compile()


# Said while a tool is running, so the user doesn't hear silence
FILLERS = [
    "One moment, let me check the label.",
    "Let me look that up for you.",
    "Just a second, I'm checking the label.",
]


# ---------------------------------------------------------------------------
# Removes <think>...</think> from a token stream (tags can be split
# across chunks, so we keep a small buffer)
# ---------------------------------------------------------------------------
class ThinkFilter:
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.buffer = ""
        self.thinking = False

    def feed(self, text: str) -> str:
        self.buffer += text
        out = ""
        while self.buffer:
            tag = self.CLOSE if self.thinking else self.OPEN
            idx = self.buffer.find(tag)
            if idx != -1:
                if not self.thinking:
                    out += self.buffer[:idx]
                self.buffer = self.buffer[idx + len(tag):]
                self.thinking = not self.thinking
                continue
            # keep the end of the buffer in case it's the start of a tag
            keep = 0
            for i in range(1, len(tag)):
                if self.buffer.endswith(tag[:i]):
                    keep = i
            safe = self.buffer[: len(self.buffer) - keep]
            if not self.thinking:
                out += safe
            self.buffer = self.buffer[len(self.buffer) - keep:]
            break
        return out


def _to_chat_messages(context) -> list[dict]:
    """Pipecat context -> plain user/assistant messages for LangGraph."""
    messages = []
    for m in context.messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        content = m.get("content")
        if isinstance(content, list):  # content parts -> plain text
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if content:
            messages.append({"role": m["role"], "content": content})
    return messages


# ---------------------------------------------------------------------------
# 2. The bridge: Pipecat frames <-> LangGraph
# ---------------------------------------------------------------------------
class LangGraphProcessor(FrameProcessor):
    """
    LLMContextFrame in (your turn ended) -> run graph -> TextFrames out (to TTS).
    InterruptionFrame in (you started talking) -> stop the reply immediately.
    Every other frame is passed through untouched.
    """

    def __init__(self, graph, bot_speech=None):
        super().__init__()
        self.graph = graph
        self.bot_speech = bot_speech  # shared with EchoGuard (what the bot says)
        self._reply_task: asyncio.Task | None = None

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            if frame.speculation:
                return  # a guess before your turn really ended - ignore it
            await self._cancel_reply()
            # run in the background so we can still see interruptions
            self._reply_task = self.create_task(self._respond(frame.context))

        elif isinstance(frame, InterruptionFrame):
            await self._cancel_reply()
            await self.push_frame(frame, direction)  # TTS + speaker stop too

        else:
            await self.push_frame(frame, direction)

    async def _cancel_reply(self):
        if self._reply_task and not self._reply_task.done():
            await self.cancel_task(self._reply_task)
            print("🛑 bot reply stopped")
        self._reply_task = None

    async def _respond(self, context):
        messages = _to_chat_messages(context)
        if not messages:
            return

        think_filter = ThinkFilter()
        if self.bot_speech:
            self.bot_speech.thinking = True  # echo guard protects this gap too
        try:
            await self._stream_reply(messages, think_filter)
        finally:
            if self.bot_speech:
                self.bot_speech.thinking = False

    async def _stream_reply(self, messages, think_filter):
        reply = ""
        filler_sent = False
        await self.push_frame(LLMFullResponseStartFrame())
        # If you interrupt, this task is cancelled mid-loop and the
        # interruption frame cleans up TTS, speaker and context for us.
        async for chunk, metadata in self.graph.astream(
            {"messages": messages},
            {"recursion_limit": 10},  # safety: stop endless tool loops
            stream_mode="messages",  # stream token by token
        ):
            # Only the LLM's own words are spoken. Tool results arrive as
            # ToolMessage (not AIMessageChunk), so the raw label is never read out.
            if not isinstance(chunk, AIMessageChunk):
                continue

            # The LLM is asking for a tool -> say a filler once while it runs
            if chunk.tool_call_chunks and not filler_sent:
                filler_sent = True
                filler = random.choice(FILLERS)
                print(f"🔎 looking up the label... ({filler})")
                await self._say(filler)
                if self.bot_speech:
                    self.bot_speech.flush()
                # End the "response" here so the TTS speaks the filler NOW,
                # instead of waiting for the answer's next sentence.
                await self.push_frame(LLMFullResponseEndFrame())
                await self.push_frame(LLMFullResponseStartFrame())
                continue

            if isinstance(chunk.content, str):
                text = think_filter.feed(chunk.content)
                if text:
                    reply += text
                    await self._say(text)
        await self.push_frame(LLMFullResponseEndFrame())
        if self.bot_speech:
            self.bot_speech.flush()  # store the reply's last word too
        if reply.strip():
            print(f"🤖 BOT: {reply.strip()}")

    async def _say(self, text: str):
        """Send text to the TTS and tell the echo guard what Niva is saying."""
        if self.bot_speech:
            self.bot_speech.add_text(text)
        await self.push_frame(TextFrame(text))


# ---------------------------------------------------------------------------
# 3. The mouth: Gradium TTS
# ---------------------------------------------------------------------------
def create_tts(api_key: str) -> GradiumTTSService:
    # Put GRADIUM_VOICE_ID=... in .env to use your own voice; empty = default voice
    voice = os.getenv("GRADIUM_VOICE_ID", "").strip()
    if voice:
        return GradiumTTSService(
            api_key=api_key,
            settings=GradiumTTSService.Settings(voice=voice),
        )
    return GradiumTTSService(api_key=api_key)