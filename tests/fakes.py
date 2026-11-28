from jobmatch.llm import LLMTurn, ToolCall


class FakeLLM:
    """Plays back a scripted list of turns; records what it was sent."""
    def __init__(self, turns=None, structured=None):
        self.turns, self.structured, self.calls = list(turns or []), list(structured or []), []

    def generate(self, messages, tools, system):
        self.calls.append([dict(m) for m in messages])
        return self.turns.pop(0)

    def generate_structured(self, prompt, schema):
        return self.structured.pop(0)


def call(name, **args):
    return ToolCall(name, args)


def turn(text="", *calls):
    return LLMTurn(text=text, tool_calls=list(calls))
