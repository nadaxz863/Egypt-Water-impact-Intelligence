"""Gemini chatbot using the official `google-genai` SDK with function calling over the whitelisted tools.
The model name is configurable (GEMINI_MODEL); the API key comes from st.secrets / environment only.

Why this file reads the response itself instead of trusting `response.text`:
`GenerateContentResponse.text` returns None whenever the first candidate has no plain-text part. A turn that
only asks for a tool, a turn that only carries the model's "thought" parts, a response stopped by safety
filters, and an answer cut off by the output-token limit all give text=None. Printing "(empty response)" then
hides the real reason, so the chat looks broken while the API was actually telling us what happened. Here we
(1) answer leftover tool calls until the model writes text, (2) collect text from the parts ourselves,
(3) report the real finish/block reason, and (4) list the models the key can actually use.
"""
from __future__ import annotations
import os
from typing import Optional
from src.chatbot.tools import TOOL_FUNCTIONS, call_tool

# gemini-2.5-flash is being retired (existing-user access only, requests route to gemini-3.5-flash-lite from
# 1 Dec 2026), so a fresh API key cannot use it. Override with GEMINI_MODEL in secrets/env.
DEFAULT_MODEL = "gemini-3.5-flash-lite"

MAX_AFC_REMOTE_CALLS = 8   # cap on the SDK's own automatic function-calling loop
MAX_TOOL_ROUNDS = 8        # our own extra tool rounds when a tool call comes back without text
MAX_EMPTY_RETRIES = 1      # one plain-text nudge when the model ends a turn without any answer text
MAX_ERROR_CHARS = 300      # keep API errors short enough for a chat bubble

EMPTY_RETRY_PROMPT = ("Answer the last question now in plain text, using only the tool results already returned "
                      "in this conversation. Do not call more tools. If the data is not available, say so in one sentence.")

SYSTEM_PROMPT = """You are the assistant of 'Egypt Water Intelligence', a student project about water, agriculture, electricity, climate and economy in Egypt (data 2000-2023).
STRICT RULES:
1. Every number you state about Egypt MUST come from a tool result in this conversation. Never invent or recall figures. If a tool returns an error or no data, say so plainly.
2. Always label what you give: HISTORICAL ACTUAL (from the datasets), MODEL PREDICTION (forecast for 2024), HYPOTHETICAL SCENARIO (simulation), or GENERAL EXPLANATION (no project numbers).
3. For numbers include the year, unit and indicator name; mention the source file when the tool provides it.
4. Mention data-quality warnings the tools return (imputed/static water values, unit corrections, small samples).
5. Report model results honestly: if the tool says ML was not adopted / baseline is declared, say that. Never claim accuracy beyond the test metrics returned. Scenarios are not causal proof.
6. Correlation is not causation. Do not run or write code. Answer in the user's language (Arabic or English); keep indicator names in English.
7. If the question is outside the project data, say you cannot answer from the project data.
8. If a tool returns "error", never say the tools are unavailable: quote the error briefly, use its hint/valid_* fields to retry once with corrected arguments, and only then report that the value cannot be produced. When a scenario result carries no_change_note, weak_signal_note, extrapolation_note or declared_model_note, state their meaning in your answer."""


class ChatbotUnavailable(RuntimeError):
    """Raised with a message that is safe to show in the UI (no API key inside)."""


# ------------------------------------------------------------------ secrets / client
def _secret(name: str):
    v = os.environ.get(name)
    if v:
        return v
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def get_api_key():
    return _secret("GEMINI_API_KEY") or _secret("GOOGLE_API_KEY")


def _normalise_model(name: Optional[str]) -> str:
    """Accept 'gemini-3.5-flash-lite', 'models/gemini-3.5-flash-lite', ' "gemini-3.5-flash-lite" '."""
    if not name:
        return DEFAULT_MODEL
    clean = str(name).strip().strip("'\"")
    if clean.startswith("models/"):
        clean = clean[len("models/"):]
    return clean or DEFAULT_MODEL


def get_model_name() -> str:
    return _normalise_model(_secret("GEMINI_MODEL") or DEFAULT_MODEL)


def _types():
    try:
        from google.genai import types
    except ImportError as e:  # pragma: no cover - requirements pin the package
        raise ChatbotUnavailable("The 'google-genai' package is not installed. Run: pip install -r requirements.txt") from e
    return types


def make_client(api_key: str | None = None):
    key = api_key or get_api_key()
    if not key:
        raise ChatbotUnavailable("No Gemini API key configured. Add GEMINI_API_KEY to .streamlit/secrets.toml "
                                 "(local) or to the app's Secrets (Streamlit Cloud), or set the GEMINI_API_KEY environment variable.")
    try:
        from google import genai
    except ImportError as e:
        raise ChatbotUnavailable("The 'google-genai' package is not installed.") from e
    return genai.Client(api_key=key)


def _scrub(text: str) -> str:
    key = get_api_key()
    if key:
        text = text.replace(key, "***")
    return text


# ------------------------------------------------------------------ response inspection
def _candidates(resp) -> list:
    cands = getattr(resp, "candidates", None)
    try:
        return list(cands) if cands else []
    except TypeError:
        return []


def _response_parts(resp) -> list:
    """Parts of the first candidate (the only one we ask for). Works with SDK objects and duck-typed fakes."""
    for cand in _candidates(resp):
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if parts:
            return list(parts)
    return []


def _collect_text(resp) -> tuple[str, str]:
    """Return (answer_text, thought_text). Thought parts are the model's reasoning, never the answer."""
    answer: list[str] = []
    thoughts: list[str] = []
    for part in _response_parts(resp):
        piece = getattr(part, "text", None)
        if not isinstance(piece, str) or not piece:
            continue
        (thoughts if getattr(part, "thought", False) else answer).append(piece)
    return "".join(answer).strip(), "".join(thoughts).strip()


def response_text(resp) -> tuple[str, str]:
    """(answer, thoughts) for any response shape; falls back to `.text` for duck-typed/older responses."""
    answer, thoughts = _collect_text(resp)
    if not answer and not _response_parts(resp):
        legacy = getattr(resp, "text", None)   # simple fakes / older response shapes
        if isinstance(legacy, str):
            answer = legacy.strip()
    return answer, thoughts


def _tool_calls(resp) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []
    for part in _response_parts(resp):
        fc = getattr(part, "function_call", None)
        if fc is None:
            continue
        name = getattr(fc, "name", None)
        if not name:
            continue
        args = getattr(fc, "args", None)
        if args is None:
            args = {}
        elif not isinstance(args, dict):
            try:
                args = dict(args)
            except Exception:
                args = {}
        calls.append((str(name), args))
    return calls


def _enum_name(value) -> Optional[str]:
    if value is None:
        return None
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else str(value)


def finish_reason(resp) -> Optional[str]:
    for cand in _candidates(resp):
        name = _enum_name(getattr(cand, "finish_reason", None))
        if name:
            return name
    return None


def block_reason(resp) -> Optional[str]:
    feedback = getattr(resp, "prompt_feedback", None)
    return _enum_name(getattr(feedback, "block_reason", None)) if feedback is not None else None


def _token_note(resp) -> str:
    usage = getattr(resp, "usage_metadata", None)
    if usage is None:
        return ""
    bits = []
    for label, field in (("prompt", "prompt_token_count"), ("output", "candidates_token_count"),
                         ("thoughts", "thoughts_token_count")):
        value = getattr(usage, field, None)
        if isinstance(value, int):
            bits.append(f"{label} {value}")
    return ", ".join(bits)


_SAFETY_FINISH = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY",
                  "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "IMAGE_OTHER", "MODEL_ARMOR", "JAILBREAK"}


def _explain(finish: Optional[str], block: Optional[str], thoughts: str, calls: list[tuple[str, dict]],
             rounds: int, used: Optional[list[str]] = None) -> tuple[str, str]:
    """(what happened, what to try) in plain language."""
    if block:
        return (f"the request was blocked by the safety filters (block_reason={block}) before the model answered.",
                "Rephrase the question in a neutral way, or ask about the data without sensitive wording.")
    if finish == "MAX_TOKENS":
        return ("the output-token limit was reached before any answer text was written (thinking tokens count "
                "towards that limit).",
                "Ask a shorter, more specific question, or use a model with a bigger output budget.")
    if finish in _SAFETY_FINISH:
        return (f"safety filters stopped the answer (finish_reason={finish}).",
                "Rephrase the question, or ask it in smaller parts.")
    if finish == "MALFORMED_FUNCTION_CALL":
        return ("the model produced an invalid tool call instead of an answer.",
                "Ask again; if it repeats, use a different GEMINI_MODEL.")
    if finish in {"TOO_MANY_TOOL_CALLS", "UNEXPECTED_TOOL_CALL"}:
        return (f"the model kept calling tools and never wrote an answer (finish_reason={finish}).",
                "Ask a narrower question about one indicator or one crop.")
    if calls:
        return (f"the model only asked for tools and never wrote an answer after {rounds} tool round(s).",
                "Ask again, or ask about one indicator at a time.")
    if used and rounds >= MAX_TOOL_ROUNDS:
        return (f"the model kept calling tools ({', '.join(sorted(set(used)))}) and never wrote an answer, "
                f"even after {rounds} tool round(s) and a plain-text nudge.",
                "Ask a narrower question about one indicator or one crop.")
    if thoughts:
        return ("the model returned only its reasoning ('thought') text and no final answer.",
                "Ask again, or pick a model that answers without long internal reasoning.")
    if finish:
        return (f"the API returned a candidate with no text parts (finish_reason={finish}).",
                "Ask again; if it repeats, change GEMINI_MODEL.")
    return ("the API returned no answer text at all.",
            "Ask again; if it repeats, check the model name with 'Model check' and change GEMINI_MODEL.")


def describe_response(resp, model: str, rounds: int = 0, used_tools: Optional[list[str]] = None) -> str:
    """One compact, UI-safe paragraph explaining a response that carried no answer text."""
    answer, thoughts = response_text(resp)
    calls = _tool_calls(resp)
    finish = finish_reason(resp)
    block = block_reason(resp)
    happened, todo = _explain(finish, block, thoughts, calls, rounds, used_tools)

    facts = [f"model `{model}`"]
    if finish:
        facts.append(f"finish_reason={finish}")
    if block:
        facts.append(f"block_reason={block}")
    tokens = _token_note(resp)
    if tokens:
        facts.append(tokens)
    if used_tools:
        facts.append("tools run: " + ", ".join(used_tools))
    if not _candidates(resp):
        facts.append("no candidates returned")

    lines = [f"Gemini returned no answer text ({'; '.join(facts)}).",
             f"What happened: {happened}",
             f"What to do: {todo}"]
    if thoughts and not answer:
        preview = thoughts[:160].replace("\n", " ")
        lines.append(f"Reasoning preview: {preview}{'...' if len(thoughts) > 160 else ''}")
    return _scrub("\n".join(lines))


def api_error_message(err: BaseException, model: str) -> str:
    """A short, safe message for an exception raised by the SDK, with a hint when it is a model/key problem."""
    code = getattr(err, "code", None) or getattr(err, "status", None)
    detail = str(err) or err.__class__.__name__
    head = f"Gemini request failed ({err.__class__.__name__}{'' if code is None else f' {code}'})"
    text = f"{head}: {detail[:MAX_ERROR_CHARS]}"
    low = detail.lower()
    if "not found" in low or "is not supported" in low or "does not exist" in low or "not supported for" in low:
        text += (f"\nModel `{model}` does not look available for this API key. "
                 "Open 'Model check' to list the models this key can use, then set GEMINI_MODEL to one of them.")
    elif "api key" in low or "unauthenticated" in low or "permission" in low or "forbidden" in low:
        text += "\nCheck GEMINI_API_KEY in .streamlit/secrets.toml (local) or in the app Secrets (Streamlit Cloud)."
    elif "quota" in low or "rate" in low or "resource_exhausted" in low:
        text += "\nThe key hit a rate limit or its quota; wait a minute and ask again."
    return _scrub(text)


# ------------------------------------------------------------------ model listing
def list_models(client=None, generate_only: bool = True) -> list[str]:
    """Model ids (without the 'models/' prefix) that this key can use, from the API itself."""
    c = client or make_client()
    names: list[str] = []
    try:
        for m in c.models.list():
            name = getattr(m, "name", None) or ""
            actions = getattr(m, "supported_actions", None) or []
            if generate_only and "generateContent" not in actions:
                continue
            clean = _normalise_model(name)
            if clean:
                names.append(clean)
    except Exception as e:
        raise ChatbotUnavailable(api_error_message(e, get_model_name())) from e
    return sorted(set(names))


def model_status(name: Optional[str] = None, client=None) -> dict:
    """{'model', 'available' (True/False/None when unknown), 'models', 'error'} for the UI check."""
    model = _normalise_model(name or get_model_name())
    try:
        models = list_models(client)
    except ChatbotUnavailable as e:
        return {"model": model, "available": None, "models": [], "error": str(e)}
    return {"model": model, "available": model in models, "models": models, "error": None}


# ------------------------------------------------------------------ chat
class ChatSession:
    """Wraps a google-genai chat with function calling over TOOL_FUNCTIONS and readable failures."""

    def __init__(self, client=None, model: str | None = None):
        types = _types()
        self.client = client or make_client()
        self.model = _normalise_model(model) if model else get_model_name()
        cfg = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration.from_callable_with_api_option(callable=f, api_option="GEMINI_API")
                for f in TOOL_FUNCTIONS])],
            temperature=0.2,
            # We run the tool loop ourselves (_ask), so the SDK's strict argument conversion
            # (which rejects e.g. an int for a float parameter) never gets in the way.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        self.chat = self.client.chats.create(model=self.model, config=cfg)

    # -- tool answers -------------------------------------------------
    def _function_response_parts(self, calls: list[tuple[str, dict]]) -> list:
        types = _types()
        parts = []
        for name, args in calls:
            try:
                result = call_tool(name, **args)
                payload = result if isinstance(result, dict) else {"result": result}
            except TypeError as e:
                payload = {"error": f"Bad arguments for tool '{name}': {e}"}
            except Exception as e:  # a tool must never break the conversation
                payload = {"error": f"Tool '{name}' failed: {e}"}
            parts.append(types.Part.from_function_response(name=name, response=payload))
        return parts

    # -- public -------------------------------------------------------
    def ask(self, text: str) -> str:
        try:
            return self._ask(text)
        except ChatbotUnavailable:
            raise
        except Exception as e:  # never leak keys; show a short, safe message with the real reason
            raise ChatbotUnavailable(api_error_message(e, self.model)) from e

    def _ask(self, text: str) -> str:
        resp = self.chat.send_message(text)
        rounds = 0
        retries = 0
        used: list[str] = []
        while True:
            answer, _ = response_text(resp)
            if answer:
                return answer
            calls = _tool_calls(resp)
            # A tool-call-only turn is not an answer: run the tools and let the model continue.
            if calls and rounds < MAX_TOOL_ROUNDS:
                parts = self._function_response_parts(calls)
                if parts:
                    rounds += 1
                    used.extend(name for name, _ in calls)
                    resp = self.chat.send_message(parts)
                    continue
            # The model ended its turn with reasoning and/or tools but no text: ask once, in plain words.
            if retries < MAX_EMPTY_RETRIES and _candidates(resp):
                retries += 1
                resp = self.chat.send_message(EMPTY_RETRY_PROMPT)
                continue
            break

        answer, _ = response_text(resp)
        if answer:
            return answer
        raise ChatbotUnavailable(describe_response(resp, self.model, rounds=rounds, used_tools=used))
