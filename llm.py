"""LLM access behind a tiny interface so the agent can be tested with a fake model.
Neutral message format used everywhere:
  {"role":"user","content":str} | {"role":"assistant","content":str,"tool_calls":[{"name","args","sig"}]}
  | {"role":"tool","name":str,"content":json-str}"""
import base64
import json
import time
from dataclasses import dataclass, field

from google.genai import errors
from pydantic import ValidationError

from . import config


@dataclass
class ToolCall:
    name: str
    args: dict
    signature: str | None = None  # Gemini "thought signature" (base64); must be sent back with the call


@dataclass
class LLMTurn:
    text: str = ""
    tool_calls: list = field(default_factory=list)


class GeminiClient:
    def __init__(self, api_key=None, model=None):
        from google import genai
        self._genai_types = __import__("google.genai.types", fromlist=["x"])
        self.client = genai.Client(api_key=api_key or config.GEMINI_API_KEY)
        self.model = model or config.GEMINI_MODEL

    def _call(self, **kwargs):
        """Retry temporary Google errors (429 rate limit, 500/503 overload) with a growing wait."""
        delay = 2
        for attempt in range(4):
            try:
                return self.client.models.generate_content(**kwargs)
            except (errors.ServerError, errors.ClientError) as e:
                if getattr(e, "code", None) not in (429, 500, 503) or attempt == 3:
                    raise
                time.sleep(delay)
                delay *= 2  # waits 2s, 4s, 8s between tries

    def _contents(self, messages):
        t, out, prev_tool = self._genai_types, [], False
        for m in messages:
            if m["role"] == "user":
                out.append(t.Content(role="user", parts=[t.Part.from_text(text=m["content"])]))
                prev_tool = False
            elif m["role"] == "assistant":
                parts = [t.Part.from_text(text=m["content"])] if m.get("content") else []
                for c in m.get("tool_calls", []):
                    sig = c.get("sig")
                    parts.append(t.Part(function_call=t.FunctionCall(name=c["name"], args=c["args"]),
                                        thought_signature=base64.b64decode(sig) if sig else None))
                out.append(t.Content(role="model", parts=parts))
                prev_tool = False
            else:  # tool results: consecutive ones go into ONE user turn
                part = t.Part.from_function_response(name=m["name"], response={"result": json.loads(m["content"])})
                if prev_tool:
                    out[-1].parts.append(part)
                else:
                    out.append(t.Content(role="user", parts=[part]))
                prev_tool = True
        return out

    def generate(self, messages, tools, system):
        t = self._genai_types
        cfg = t.GenerateContentConfig(
            system_instruction=system,
            tools=[t.Tool(function_declarations=[t.FunctionDeclaration(**spec) for spec in tools])],
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True))
        resp = self._call(model=self.model, contents=self._contents(messages), config=cfg)
        turn = LLMTurn()
        parts = (resp.candidates[0].content.parts or []) if resp.candidates and resp.candidates[0].content else []
        for p in parts:
            if getattr(p, "function_call", None):
                sig = getattr(p, "thought_signature", None)
                turn.tool_calls.append(ToolCall(p.function_call.name, dict(p.function_call.args or {}),
                                                base64.b64encode(sig).decode() if sig else None))
            elif getattr(p, "text", None):
                turn.text += p.text
        return turn

    def generate_structured(self, prompt, schema):
        t, last = self._genai_types, None
        for _ in range(2):  # one retry if the model returns invalid JSON
            resp = self._call(
                model=self.model, contents=prompt,
                config=t.GenerateContentConfig(response_mime_type="application/json", response_schema=schema))
            try:
                return schema.model_validate_json(resp.text)
            except (ValidationError, ValueError) as e:
                last = e
        raise ValueError(f"Model did not return valid {schema.__name__}: {last}")
    