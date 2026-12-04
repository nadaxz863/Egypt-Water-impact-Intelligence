"""Chatbot robustness: a Gemini response with no plain text must never become a blank reply.

Every case is built from the real google-genai response types with a fake client, so no API key and no
network are needed. These are the shapes that produced "(empty response)" before: tool-call-only turns,
thought-only turns (Gemini 3.x thinking), safety blocks, and MAX_TOKENS cut-offs.
"""
import pytest
from google.genai import types
from src.chatbot import gemini


# ---------------------------------------------------------------- builders
def _text(t):
    return types.Part(text=t)


def _thought(t):
    return types.Part(text=t, thought=True)


def _call(name, args=None):
    return types.Part(function_call=types.FunctionCall(name=name, args=args or {}))


def _resp(parts, finish=None, block=None):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block) if block else None,
    )


class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def send_message(self, message):
        self.sent.append(message)
        if not self.responses:
            raise AssertionError("the chatbot asked the model more times than the test expected")
        return self.responses.pop(0)


class FakeChats:
    def __init__(self, responses):
        self._responses = responses
        self.model = None
        self.config = None

    def create(self, model, config):
        self.model, self.config = model, config
        return FakeChat(self._responses)


class FakeClient:
    def __init__(self, responses):
        self.chats = FakeChats(responses)


def _session(responses):
    return gemini.ChatSession(client=FakeClient(responses), model="gemini-3.5-flash-lite")


# ---------------------------------------------------------------- text answers
def test_plain_text_answer_is_returned():
    assert _session([_resp([_text("HISTORICAL ACTUAL: 61.35 billion m3 (2020).")])]).ask("q").startswith("HISTORICAL ACTUAL")


def test_text_split_over_several_parts_is_joined():
    assert _session([_resp([_text("61.35 "), _text("billion m3")])]).ask("q") == "61.35 billion m3"


def test_legacy_duck_typed_response_still_works():
    """The old fake-client shape (only .text) must keep working: that is what the existing test suite uses."""
    class R:
        text = "echo:hi"
    class Chat:
        def send_message(self, t):
            return R()
    class Chats:
        def create(self, model, config):
            return Chat()
    class Client:
        chats = Chats()
    assert gemini.ChatSession(client=Client(), model="test-model").ask("hi") == "echo:hi"


# ---------------------------------------------------------------- tool-call-only turns
def test_tool_call_only_turn_is_executed_and_the_answer_returned(monkeypatch):
    seen = {}

    def fake_tool(name, **kwargs):
        seen["name"], seen["kwargs"] = name, kwargs
        return {"kind": "historical actual value", "value": 61.35}

    monkeypatch.setattr(gemini, "call_tool", fake_tool)
    s = _session([_resp([_call("get_indicator_value", {"indicator": "Agricultural water withdrawal", "year": 2020})]),
                  _resp([_text("HISTORICAL ACTUAL: 61.35 billion m3.")])])
    assert s.ask("water 2020") == "HISTORICAL ACTUAL: 61.35 billion m3."
    assert seen == {"name": "get_indicator_value",
                    "kwargs": {"indicator": "Agricultural water withdrawal", "year": 2020}}
    follow_up = s.chat.sent[1]
    assert follow_up[0].function_response.name == "get_indicator_value"
    assert follow_up[0].function_response.response["value"] == 61.35


def test_unknown_tool_name_is_reported_back_to_the_model_not_raised(monkeypatch):
    monkeypatch.setattr(gemini, "call_tool", lambda name, **kw: {"error": f"Unknown tool '{name}'."})
    s = _session([_resp([_call("exec_python", {"code": "import os"})]), _resp([_text("I cannot run code.")])])
    assert s.ask("run code") == "I cannot run code."
    sent = s.chat.sent[1]
    assert "Unknown tool" in sent[0].function_response.response["error"]


def test_tool_loop_is_capped_and_explained(monkeypatch):
    monkeypatch.setattr(gemini, "call_tool", lambda name, **kw: {"ok": True})
    endless = [_resp([_call("search_indicators", {"query": "water"})]) for _ in range(gemini.MAX_TOOL_ROUNDS + 1)]
    endless.append(_resp([], finish="STOP"))          # the plain-text nudge also comes back empty
    with pytest.raises(gemini.ChatbotUnavailable) as err:
        _session(endless).ask("q")
    msg = str(err.value)
    assert "tools run: search_indicators" in msg and "never wrote an answer" in msg
    assert "gemini-3.5-flash-lite" in msg


def test_tool_round_then_empty_text_reports_rounds(monkeypatch):
    monkeypatch.setattr(gemini, "call_tool", lambda name, **kw: {"ok": True})
    s = _session([_resp([_call("list_crops", {})]), _resp([], finish="STOP"), _resp([], finish="STOP")])
    with pytest.raises(gemini.ChatbotUnavailable) as err:
        s.ask("q")
    assert "tools run: list_crops" in str(err.value)


def test_tool_call_without_text_is_answered_after_one_plain_text_nudge(monkeypatch):
    """The model asks for a tool, gets the result, then ends the turn without text: nudge it once, then answer."""
    monkeypatch.setattr(gemini, "call_tool", lambda name, **kw: {"ok": True})
    s = _session([_resp([_call("list_crops", {})]), _resp([_thought("Wheat, rice, maize.")]),
                  _resp([_text("The crops in the dataset are wheat, rice and maize.")])])
    assert s.ask("which crops?") == "The crops in the dataset are wheat, rice and maize."
    assert s.chat.sent[2] == gemini.EMPTY_RETRY_PROMPT


# ---------------------------------------------------------------- empty / blocked / cut-off
def test_thought_only_response_is_recovered_by_the_nudge():
    """Gemini 3.x thinking models can return reasoning parts and no answer text (response.text is None)."""
    s = _session([_resp([_thought("The user asks about 2020 water withdrawal, so I should call a tool.")], finish="STOP"),
                  _resp([_text("HISTORICAL ACTUAL: 61.35 billion m3 (2020), flagged as imputed.")])])
    assert s.ask("water 2020").startswith("HISTORICAL ACTUAL")


def test_thought_only_response_is_explained_when_the_nudge_also_fails():
    with pytest.raises(gemini.ChatbotUnavailable) as err:
        _session([_resp([_thought("Reasoning only.")], finish="STOP"),
                  _resp([_thought("Still reasoning only.")], finish="STOP")]).ask("q")
    msg = str(err.value)
    assert "only its reasoning" in msg and "finish_reason=STOP" in msg
    assert "Reasoning preview" in msg


def test_safety_block_with_no_candidates_is_explained():
    blocked = types.GenerateContentResponse(
        candidates=[],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=types.BlockedReason.SAFETY))
    with pytest.raises(gemini.ChatbotUnavailable) as err:
        _session([blocked]).ask("q")
    msg = str(err.value)
    assert "block_reason=SAFETY" in msg and "safety filters" in msg and "no candidates returned" in msg


def test_max_tokens_cut_off_is_explained():
    with pytest.raises(gemini.ChatbotUnavailable) as err:
        _session([_resp([], finish="MAX_TOKENS"), _resp([], finish="MAX_TOKENS")]).ask("q")
    assert "MAX_TOKENS" in str(err.value) and "output-token limit" in str(err.value)


def test_empty_text_part_is_not_treated_as_an_answer():
    with pytest.raises(gemini.ChatbotUnavailable):
        _session([_resp([_text("   ")], finish="STOP"), _resp([_text("")], finish="STOP")]).ask("q")


# ---------------------------------------------------------------- API errors
def test_api_error_keeps_the_real_message_and_hides_the_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-SECRET-123")
    class Boom:
        def send_message(self, message):
            raise RuntimeError("400 INVALID_ARGUMENT: model not found (key sk-SECRET-123)")
    class Chats:
        def create(self, model, config):
            return Boom()
    class Client:
        chats = Chats()
    with pytest.raises(gemini.ChatbotUnavailable) as err:
        gemini.ChatSession(client=Client(), model="gemini-9-nope").ask("q")
    msg = str(err.value)
    assert "INVALID_ARGUMENT" in msg and "sk-SECRET-123" not in msg
    assert "Model check" in msg and "gemini-9-nope" in msg


# ---------------------------------------------------------------- model listing
class _Model:
    def __init__(self, name, actions):
        self.name, self.supported_actions = name, actions


class _ModelClient:
    class models:
        @staticmethod
        def list():
            return [_Model("models/gemini-3.5-flash-lite", ["generateContent", "countTokens"]),
                    _Model("models/gemini-3.8-flash", ["generateContent"]),
                    _Model("models/gemini-embedding-001", ["embedContent"])]


def test_list_models_returns_chat_models_without_prefix():
    assert gemini.list_models(client=_ModelClient()) == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_model_status_flags_an_unknown_model():
    ok = gemini.model_status("models/gemini-3.5-flash-lite", client=_ModelClient())
    assert ok["available"] is True and ok["error"] is None
    bad = gemini.model_status("gemini-2.5-flash", client=_ModelClient())
    assert bad["available"] is False and "gemini-3.8-flash" in bad["models"]


def test_model_name_normalisation(monkeypatch):
    monkeypatch.setattr(gemini, "_secret", lambda n: ' "models/gemini-3.5-flash-lite" ' if n == "GEMINI_MODEL" else None)
    assert gemini.get_model_name() == "gemini-3.5-flash-lite"
    assert gemini.DEFAULT_MODEL == "gemini-3.5-flash-lite"   # 2.5 models are closed to new keys
