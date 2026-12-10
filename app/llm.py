"""Local LLM that answers questions for the avatar, streamed sentence by sentence."""
import os
import re
import threading
import time

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria,
                          StoppingCriteriaList, TextIteratorStreamer)

LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
MAX_NEW_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "220"))

SYSTEM_PROMPT = os.environ.get(
    "LLM_SYSTEM_PROMPT",
    "You are a friendly, knowledgeable person on a live video call. Your replies are "
    "spoken aloud, so answer in natural conversational speech: usually one to three short "
    "sentences, longer only if the caller asks for detail. Never use markdown, bullet "
    "points, emojis, code blocks or URLs. Write numbers and symbols the way you would say them.",
)

# Sentence end: . ! ? followed by whitespace (avoids splitting "3.5" or "e.g." mid-token).
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_MIN_CHARS = 25  # merge very short fragments so clips are not too choppy
# The first clip may end at a clause break (comma, dash, colon) so the avatar starts talking sooner.
_CLAUSE_END = re.compile(r"(?<=[,;:\u2014])\s+")
_FIRST_CLAUSE_MIN = 30


def clean_for_speech(text):
    text = re.sub(r"[*_#`>~|]", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


class _StopFlag(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


class LocalLLM:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        t0 = time.time()
        print(f"[LLM] Loading {LLM_MODEL} on cuda:0 (fp16)...")
        self.tok = AutoTokenizer.from_pretrained(LLM_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL, dtype=torch.float16, device_map="cuda:0", attn_implementation="sdpa"
        ).eval()
        self.lock = threading.Lock()
        # Warm up kernels so the first real question is fast.
        for _ in self.stream_sentences("Say hello.", max_new_tokens=8):
            pass
        print(f"[LLM] Ready in {time.time() - t0:.1f}s")

    def _messages(self, question, history, persona_name=None):
        system = SYSTEM_PROMPT + (f" Your name is {persona_name}." if persona_name else "")
        msgs = [{"role": "system", "content": system}]
        for m in (history or [])[-8:]:
            if m.get("role") in ("user", "assistant") and m.get("content"):
                msgs.append({"role": m["role"], "content": str(m["content"])[:2000]})
        msgs.append({"role": "user", "content": question})
        return msgs

    def stream_sentences(self, question, history=None, stop_event=None, max_new_tokens=MAX_NEW_TOKENS, persona_name=None):
        """Yields speakable sentences as soon as each one is complete."""
        stop_event = stop_event or threading.Event()
        prompt = self.tok.apply_chat_template(
            self._messages(question, history, persona_name), tokenize=False, add_generation_prompt=True
        )
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            **inputs, streamer=streamer, max_new_tokens=max_new_tokens,
            do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.05,
            stopping_criteria=StoppingCriteriaList([_StopFlag(stop_event)]),
        )

        def _run():
            with self.lock, torch.inference_mode():
                self.model.generate(**kwargs)

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        buf = ""
        first = True
        try:
            for piece in streamer:
                buf += piece
                if first and not _SENT_END.search(buf):
                    for m in _CLAUSE_END.finditer(buf):
                        if m.end() >= _FIRST_CLAUSE_MIN:
                            sent = clean_for_speech(buf[:m.end()])
                            buf = buf[m.end():]
                            if sent:
                                first = False
                                yield sent
                            break
                while True:
                    m = _SENT_END.search(buf)
                    if not m:
                        break
                    cut = m.end()
                    if len(buf[:cut].strip()) < _MIN_CHARS:
                        nxt = _SENT_END.search(buf, cut)
                        if not nxt:
                            break
                        cut = nxt.end()
                    sent = clean_for_speech(buf[:cut])
                    buf = buf[cut:]
                    if sent:
                        first = False
                        yield sent
            tail = clean_for_speech(buf)
            if tail:
                yield tail
        finally:
            stop_event.set()
            th.join(timeout=30)
