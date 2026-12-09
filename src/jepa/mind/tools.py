"""The six tools a chat turn may call, and the format the base model calls them in (row **A17**).

Decision 25 of `docs/plan/endgame.md` (2026-09-20): "the chat route may call the memory as a tool
-- recall, remember, forget, explain -- and a calculator and a clock, through the base model's
function-calling format, so a task can look something up in the middle of being done." This module
is the tools and the format; `jepa.mind.bridge` is the loop that runs them.

**The format is the installed tokenizer's, read out of it and not assumed.** Qwen2.5-1.5B-Instruct
(the reader's own base model, decision 20) carries a chat template that takes a ``tools`` argument,
writes each tool into a ``<tools>`` block in the system message as **JSON exactly as it is given**
(``{{- tool | tojson }}``), and asks for a call back as::

    <tool_call>
    {"name": <function-name>, "arguments": <args-json-object>}
    </tool_call>

A tool result goes back as a message with ``role="tool"``, which the template renders as
``<tool_response>...</tool_response>`` inside a user turn. Because the template dumps whatever
object it is handed, the *shape* of a schema is ours to choose, and `Tool.schema` writes the
OpenAI function shape (``{"type": "function", "function": {...}}``) that Qwen's own documentation
and `transformers.utils.get_json_schema` both produce -- so a different base model with a
template that reads the fields rather than dumping them still finds what it expects.

Three rules this module keeps:

* **Nothing here invents a call.** `parse_tool_calls` reads the model's own output and returns
  what was in it; a block that does not parse comes back as an error and never as a call. The
  row is scored on those records ("a call the model did not make is never credited"), so a
  record built from anything but the model's text would be the measurement measuring itself.
* **`remember` writes through `Mind.tell` and nothing else writes at all.** The gate applies to a
  remembered line exactly as it does to a told one, and its verdict is what the model is shown;
  the chat route has no other way to reach the memory (`system.Mind.converse` stores nothing).
* **`calculate` never calls `eval`.** It walks an `ast` over a whitelist of literals and seven
  operators, with a length, a depth and a magnitude cap, so a model that writes
  ``__import__('os')`` or ``9**99999`` into an argument gets a refusal and not a shell or a
  ten-thousand-digit integer.

The standard library only -- no numpy and no torch -- so the whole of it is testable on the VPS's
system interpreter (`tests/test_tools.py`), which is the arrangement `bridge.py` and `correct.py`
already use for their prompts and their rules.

**Row A45** (pre-registered 2026-10-03, `docs/plan/endgame.md`: "a tool call that fires") adds a
`ToolProtocol`, **off unless a box is built with one**. Without it a `ToolBox` is row A17's box byte
for byte: its schemas, its results and its records. With it:

* **A17's three fixes** (``fixes``): ``forget`` takes the words of what to delete and resolves them
  through ``recall`` -- the single best match above the recall floor is deleted, two near-equal
  matches are refused as ambiguous -- so no id is ever an argument; one scheme names an entry
  everywhere, its words, so no result prints an id either (the chat prompt's list numbers are list
  positions that no tool reads); and a call-shaped reply that missed its tags is repaired into a call
  (`parse_tool_calls` with ``repair``) instead of falling through as prose.
* **a grammar on the call body** (``grammar``, `CallGrammar` and `TokenMasker`): once the model has
  written ``<tool_call>``, the JSON after it is held to the offered tools' names and argument schemas.
  The think block and the prose are never constrained; `bridge` applies it as a logits processor.
* **a tool-centric system prompt** (``prompt``): row A45's arm without the memory framing.

**Row A45 v2** (pre-registered 2026-10-05, `docs/plan/endgame.md`: "tools offered only when a gate says the turn
needs one") adds two more settings to the protocol, each off unless given:

* ``v2``, the verifier's fixes (A45's guards found the model copying the descriptions' examples into its calls --
  "148 + 92" in 31 benchmark replies -- repeating identical calls, and ending a turn empty once its budget was
  spent): the six tools described with no concrete example value (`ToolBox._build_v2`, the fixed set with every
  example taken out and nothing else changed), and in the bridge's loop a repeated identical call refused and one
  more generation without tools after a spent budget (`bridge.TextBridge._chat_with_tools_a45`).
* ``gated``, the offer is gated: `system.Mind.turn_detail` reads the box's gate (``head``) on the whole message
  before routing; a message it takes is answered on the chat route with the tools offered and the call's opening
  prefilled, and every other message is the tool-less `Mind`'s turn, byte for byte.

Only the v2 line's descriptions change; row A17's set (`ToolBox._build`) and A45's fixed set (`_build_fixed`) are
what they were, so A45 v1's arms and A17's records read as they did.
"""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Callable, Sequence

# What a tool may be asked to compute, bounded three ways. The caps are here and not in the
# evaluator's body because each is a claim about what an *argument from a language model* may
# contain, and a reader of this module should be able to see all three at once.
MAX_EXPRESSION_CHARS = 120     # "how much did those two cost together" is under twenty
MAX_EXPRESSION_DEPTH = 12      # nested *operations* -- parentheses leave no node in the tree
MAX_EXPONENT = 64              # 2**64 is a number; 9**99999 is a denial of service
MAX_RESULT_BITS = 1024         # ...and (10**60)**60 gets past an exponent cap alone
# How many entries `recall` may ask for. The floor is 1 because a model that asks for 0 has asked
# for nothing; the ceiling is what the reader can hold in front of itself at all.
MAX_RECALL_K = 10
DEFAULT_RECALL_K = 4
# The six, in the order row A17 names them. A constant because `ToolBox.counts` starts at zero for
# each -- a per-tool count that only exists once a tool has been called cannot show that one never
# was -- and because `docs/plan/a17-rubric.md` is written against this list.
TOOL_NAMES = ("recall", "remember", "forget", "explain", "calculate", "today")


class ToolError(ValueError):
    """A tool refused what it was given. Its message is what the model is shown.

    A separate type because `ToolBox.run` treats the two cases differently in what it *says*: a
    `ToolError` is a refusal the tool meant ("the expression has no numbers in it"), anything else
    is a fault the tool did not expect and is reported with its class name so that a bug here is
    visible in the transcript as a bug and not as an opinion.
    """


# ----- the safe arithmetic evaluator ---------------------------------------------------------

# The whole grammar. Anything not in these two tables -- a name, an attribute, a call, a
# subscript, a comparison, a string -- is refused by `_walk`'s else branch, so the list of what is
# *allowed* is the list of what exists, and a new node type cannot arrive by default.
_BIN_OPS: dict[type, Callable] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_UNARY_OPS: dict[type, Callable] = {ast.USub: lambda a: -a, ast.UAdd: lambda a: +a}
_OP_NAMES = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//",
             ast.Mod: "%", ast.Pow: "**"}


def safe_eval(expression: str) -> int | float:
    """``expression`` as a number, by walking its syntax tree over a whitelist.

    Numbers, parentheses, unary minus and plus, and ``+ - * / // % **``. No names, so there is
    nothing to call and nothing to import; no attributes, so ``(1).__class__`` is a refusal; no
    strings, so nothing can be concatenated into a megabyte. The three caps at the top of this
    module bound the rest: the text's length, the tree's depth, and the size of any intermediate
    result, because an exponent cap alone does not stop ``(10**60)**60``.

    Raises `ToolError` with a sentence a language model can act on. Every refusal is one: a
    traceback in a ``<tool_response>`` is a prompt injection with extra steps.
    """
    text = str(expression).strip()
    if not text:
        raise ToolError("the expression is empty")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise ToolError(f"the expression is {len(text)} characters long and at most "
                        f"{MAX_EXPRESSION_CHARS} are allowed")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"that is not an arithmetic expression ({exc.msg})") from None
    value = _walk(tree.body, 0)
    return value


def _walk(node: ast.AST, depth: int) -> int | float:
    """One node of the tree, with its depth, or a `ToolError` naming what was not allowed."""
    if depth > MAX_EXPRESSION_DEPTH:
        raise ToolError(f"the expression is nested more than {MAX_EXPRESSION_DEPTH} deep")
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError(f"{node.value!r} is not a number")
        return _bounded(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _bounded(_UNARY_OPS[type(node.op)](_walk(node.operand, depth + 1)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _walk(node.left, depth + 1), _walk(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ToolError(f"an exponent of {right} is larger than the limit of {MAX_EXPONENT}")
        try:
            return _bounded(_BIN_OPS[type(node.op)](left, right))
        except ZeroDivisionError:
            raise ToolError("that divides by zero") from None
        except ToolError:
            # The magnitude cap, which `_bounded` already phrased. It is a `ValueError` and would
            # otherwise be caught below and wrapped in a second sentence.
            raise
        except (OverflowError, ValueError) as exc:
            raise ToolError(f"that could not be computed ({exc})") from None
    where = _OP_NAMES.get(type(getattr(node, "op", None)), type(node).__name__)
    raise ToolError(f"{where} is not allowed here: only numbers, parentheses and "
                    f"{' '.join(_OP_NAMES.values())}")


def _bounded(value):
    """``value``, or a `ToolError` if it is too large to be an answer to a question about a life."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"{value!r} is not a number")
    if isinstance(value, int) and value.bit_length() > MAX_RESULT_BITS:
        raise ToolError(f"the result has {value.bit_length()} bits and at most {MAX_RESULT_BITS} are allowed")
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        raise ToolError("the result is not a finite number")
    return value


def render_number(value: int | float) -> str:
    """A number as a person would write it: an integer with no point, a float with no tail of zeros."""
    if isinstance(value, int):
        return str(value)
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


# ----- the model's call format ----------------------------------------------------------------

# The tags Qwen2.5's chat template asks for, read out of the installed tokenizer's
# ``chat_template`` (see this module's docstring). Constants because the parser and the tests are
# two readings of one format and a second spelling of it is how they would drift apart.
CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"
_CALL_BLOCK = re.compile(re.escape(CALL_OPEN) + r"\s*(.*?)\s*" + re.escape(CALL_CLOSE), re.S)
# What is left when the model opened a call and never closed it: the generation ran out of tokens
# in the middle of the JSON. It is a malformed call and not prose, so it is reported as one.
_DANGLING = re.compile(re.escape(CALL_OPEN) + r"(?!.*" + re.escape(CALL_CLOSE) + r")", re.S)


@dataclass(frozen=True)
class ParsedCall:
    """One call the model actually made. ``raw`` is the text it was read out of, kept so that a
    record can always be traced back to the generation that produced it. ``repaired`` (row A45) is
    True for a call read out of a call-shaped JSON the model wrote without its tags."""

    name: str
    arguments: dict
    raw: str
    repaired: bool = False


def parse_tool_calls(text: str, *, repair: bool = False,
                     names: Sequence[str] | None = None) -> tuple[list[ParsedCall], list[str]]:
    """``(calls, errors)`` from one generated reply: what the model asked for, and what could not
    be read as a request at all.

    The errors are sentences meant for the model, because that is where they go: a malformed call
    is handed back once as a tool response and the turn ends if the next one is malformed too
    (`bridge.MAX_TOOL_CALLS` and the loop around it). Nothing is guessed -- a block whose JSON
    does not parse, or that has no ``name``, is an error and never a call with a made-up name,
    which is the rule row A17 is scored under.

    ``arguments`` is accepted as an object, as a JSON *string* holding one (some instruct models
    emit it that way) or as absent, which is ``{}``: a tool with no arguments is the clock.

    ``repair`` (row A45's third fix, off by default): a reply holding no tagged block -- none at all,
    or one opened and never closed -- is read for call-shaped JSON instead, an object whose ``name``
    is one of ``names`` (any name when None) and which has an ``arguments`` object (or ``parameters``),
    and each such object is a call with ``repaired`` True. A17's turn 17 wrote exactly that, and it
    fell through as prose and stored nothing. It is still the model's own text: nothing is guessed,
    and an object without both keys is left as the prose it was.
    """
    calls: list[ParsedCall] = []
    errors: list[str] = []
    blocks = _CALL_BLOCK.findall(str(text))
    if repair and not blocks:
        found = _bare_calls(str(text), names)
        if found:
            return [call for call, _ in found], []
    for raw in blocks:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"that tool call was not valid JSON ({exc.msg}): {raw.strip()[:120]}")
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str) or not payload["name"].strip():
            errors.append('a tool call must be an object with a "name" and an "arguments" object, '
                          f"and this was: {raw.strip()[:120]}")
            continue
        arguments = payload.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                arguments = None
        if arguments is None or not isinstance(arguments, dict):
            errors.append(f'the "arguments" of a call to {payload["name"]} must be a JSON object, '
                          f"and this was: {raw.strip()[:120]}")
            continue
        calls.append(ParsedCall(name=payload["name"].strip(), arguments=arguments, raw=raw.strip()))
    if _DANGLING.search(str(text)):
        errors.append(f"a {CALL_OPEN} was never closed with {CALL_CLOSE}")
    return calls, errors


def strip_tool_calls(text: str, *, repair: bool = False, names: Sequence[str] | None = None) -> str:
    """Whatever the model said *besides* calling tools, which is what a turn ends with when its
    budget is spent or its second call is malformed. With ``repair`` (row A45) the call-shaped JSON
    `parse_tool_calls` repaired is taken out too, and a code fence it leaves empty."""
    text = str(text)
    said = _CALL_BLOCK.sub(" ", text)
    said = _DANGLING.split(said)[0]
    if repair and not _CALL_BLOCK.search(text):
        for _, (start, end) in reversed(_bare_calls(said, names)):
            said = said[:start] + " " + said[end:]
        said = _EMPTY_FENCE.sub(" ", said)
    return re.sub(r"\s+\n", "\n", said).strip()


# Row A45's repair: what is left of a code fence the model wrapped a bare call in.
_EMPTY_FENCE = re.compile(r"```[A-Za-z]*\s*```")
_DECODER = json.JSONDecoder()


def _call_of(obj, names: set[str] | None) -> ParsedCall | None:
    """A call-shaped JSON object as a repaired call, or None: a ``name`` (one of ``names`` when given)
    and an ``arguments`` (or ``parameters``) object, or a JSON string holding one."""
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"].strip():
        return None
    name = obj["name"].strip()
    if names is not None and name not in names:
        return None
    key = "arguments" if "arguments" in obj else "parameters" if "parameters" in obj else None
    if key is None:
        return None
    arguments = obj[key]
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    return ParsedCall(name=name, arguments=arguments, raw="", repaired=True)


def _bare_calls(text: str, names: Sequence[str] | None) -> list[tuple[ParsedCall, tuple[int, int]]]:
    """Every call-shaped JSON object in ``text`` (`_call_of`), with where it stands, in order."""
    allowed = None if names is None else {str(n) for n in names}
    out: list[tuple[ParsedCall, tuple[int, int]]] = []
    at = 0
    while True:
        at = text.find("{", at)
        if at < 0:
            return out
        try:
            obj, end = _DECODER.raw_decode(text, at)
        except json.JSONDecodeError:
            at += 1
            continue
        call = _call_of(obj, allowed)
        if call is None:
            at += 1
            continue
        out.append((ParsedCall(name=call.name, arguments=call.arguments, raw=text[at:end], repaired=True), (at, end)))
        at = end


# ----- the tools themselves ---------------------------------------------------------------------

@dataclass(frozen=True)
class Tool:
    """One callable the model may reach, with the schema that describes it and the types it takes.

    ``params`` is ``name -> {"type": ..., "description": ...}`` in JSON-schema words and
    ``required`` names the ones without a default, which is all `ToolBox.run` needs to refuse a
    call with a missing argument, an unknown one or one of the wrong type **before** the callable
    is entered. The validation lives out here rather than inside each function because "the model
    passed a string where a number goes" is one failure with one message, and six copies of it is
    how two of them would come to say different things.
    """

    name: str
    description: str
    params: dict
    required: tuple[str, ...]
    call: Callable[..., str]

    def schema(self) -> dict:
        """This tool in the shape the chat template is handed (see the module docstring)."""
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": {"type": "object",
                                            "properties": {name: dict(spec) for name, spec in self.params.items()},
                                            "required": list(self.required)}}}


def check_arguments(tool: Tool, arguments: dict) -> dict:
    """``arguments`` as the tool's callable takes them, or a `ToolError` saying what is wrong.

    Integers arrive as integers or as digit strings, because a model that writes ``"k": "3"`` has
    said 3 and refusing it would be pedantry; anything else of the wrong type is refused, because
    guessing what ``"a few"`` means is inventing an argument.
    """
    if not isinstance(arguments, dict):
        raise ToolError(f"the arguments of {tool.name} must be an object, got {type(arguments).__name__}")
    unknown = [name for name in arguments if name not in tool.params]
    if unknown:
        raise ToolError(f"{tool.name} has no argument {unknown[0]!r}; it takes "
                        + (", ".join(tool.params) if tool.params else "no arguments"))
    missing = [name for name in tool.required if arguments.get(name) is None]
    if missing:
        raise ToolError(f"{tool.name} needs {missing[0]!r}")
    out: dict = {}
    for name, value in arguments.items():
        want = tool.params[name].get("type")
        if want == "integer":
            if isinstance(value, bool) or not isinstance(value, (int, str)):
                raise ToolError(f"{tool.name}'s {name!r} must be a whole number, got {value!r}")
            try:
                out[name] = int(str(value).strip())
            except ValueError:
                raise ToolError(f"{tool.name}'s {name!r} must be a whole number, got {value!r}") from None
        elif want == "string":
            if not isinstance(value, str):
                raise ToolError(f"{tool.name}'s {name!r} must be a string, got {value!r}")
            out[name] = value
        else:  # pragma: no cover - there is no third type, and a fourth must not pass silently
            raise ToolError(f"{tool.name}'s {name!r} has an unsupported type {want!r}")
    return out


class ToolBox:
    """The six tools over one `system.Mind`, their schemas, and the one way to run them.

    ``clock`` is injected so that `today` is deterministic under test and honest in a run: a date
    read from ``datetime.date.today`` by default, and whatever the caller passes otherwise. It is
    a callable and not a date so that a long conversation crossing midnight says what the day
    actually is.

    ``run`` is the only entry point and it never raises: an unknown name, an argument that does
    not fit and a tool that fails all come back as ``(message, record)``, because the message's
    destination is a ``<tool_response>`` in front of a language model and the record's is the
    transcript that row A17 is judged from. What the record holds is what *happened*: the name and
    the arguments the model sent, the text it was shown, and the error if there was one.
    """

    def __init__(self, mind, *, clock: Callable[[], dt.date] | None = None, k: int = DEFAULT_RECALL_K,
                 protocol: "ToolProtocol | None" = None, head=None) -> None:
        self.mind = mind
        self.clock = clock or dt.date.today
        self.k = int(k)
        if not 1 <= self.k <= MAX_RECALL_K:
            raise ValueError(f"k must be between 1 and {MAX_RECALL_K}, got {k}")
        if protocol is not None and not isinstance(protocol, ToolProtocol):
            raise TypeError(f"protocol is a ToolProtocol or None, got {type(protocol).__name__}")
        if head is not None and protocol is None:
            raise ValueError("a tool-necessity head is row A45's and runs in its loop: give a ToolProtocol with it")
        # Row A45, None (row A17's box, byte for byte) unless given. ``head`` is the tool-necessity head
        # (`bridge.ToolHead`, or anything with ``cut`` and ``score``), which `system.Mind.turn_detail` reads on
        # the whole message before routing (amended 2026-10-04). What it decides reaches the chat call through
        # two one-turn flags: ``prefill``, the call's opening for the turn's first chat generation
        # (`take_prefill`), and ``route_next``, the oracle's turn sent to the chat route whatever the router
        # said; ``inject`` is the oracle's gold call, taken once (`take_injection`). ``events`` is one record per
        # chat call the A45 loop ran -- an injected call, the prefill, each generation -- for a harness to read.
        self.protocol = protocol
        self.head = head
        self.inject: ParsedCall | None = None
        self.prefill = False
        self.route_next = False
        self.events: list[dict] = []
        self._detail: dict | None = None
        self.n_calls = 0
        self.n_errors = 0
        self.counts: dict[str, int] = {name: 0 for name in TOOL_NAMES}
        self.tools: dict[str, Tool] = {tool.name: tool for tool in self._build()}

    @property
    def fixes(self) -> bool:
        """Row A45's three fixes are on (`ToolProtocol.fixes`)."""
        return bool(self.protocol is not None and self.protocol.fixes)

    @property
    def v2(self) -> bool:
        """Row A45 v2's fixes are on (`ToolProtocol.v2`): no example values in the descriptions, and the loop's
        refusal of a repeated call and its last generation without tools after a spent budget."""
        return bool(self.protocol is not None and self.protocol.v2)

    @property
    def gated(self) -> bool:
        """Row A45 v2's gated offer (`ToolProtocol.gated`): `system.Mind.turn_detail` offers this box only on a
        message its gate (``head``) takes, and asks every other message as the tool-less `Mind` asks it."""
        return bool(self.protocol is not None and self.protocol.gated)

    # ----- the six -------------------------------------------------------------------------

    def _build(self) -> list[Tool]:
        if self.fixes:
            return self._build_v2() if self.v2 else self._build_fixed()
        return [
            Tool(name="recall",
                 description=("Look something up in the user's personal memory. Returns the entries that match, "
                              "newest last, each with the id it can be forgotten by. Use it before answering or "
                              "writing anything that depends on what the user has told you."),
                 params={"query": {"type": "string",
                                   "description": "what to look for, in words, e.g. 'the landlady's name'"},
                         "k": {"type": "integer", "description": f"how many entries to return (1 to {MAX_RECALL_K})"}},
                 required=("query",), call=self.recall),
            Tool(name="remember",
                 description=("Store one new thing the user has told you, in a single plain sentence. The write gate "
                              "decides whether it is worth keeping and its verdict comes back to you."),
                 params={"text": {"type": "string",
                                  "description": "the fact to store, as one sentence, e.g. 'The boiler was serviced "
                                                 "in March.'"}},
                 required=("text",), call=self.remember),
            Tool(name="forget",
                 description="Delete one entry from the memory by its id, which recall and explain print.",
                 params={"entry_id": {"type": "integer", "description": "the id of the entry to delete"}},
                 required=("entry_id",), call=self.forget),
            Tool(name="explain",
                 description=("Say where an answer would come from: the entries a question recalls, how close each "
                              "is and which round of recall found it. Use it when the user asks how you know "
                              "something."),
                 params={"question": {"type": "string", "description": "the question to explain"}},
                 required=("question",), call=self.explain),
            Tool(name="calculate",
                 description=("Work out one arithmetic expression exactly. Numbers, parentheses and + - * / // % ** "
                              "only, e.g. '148 + 92'. Use it for any sum, difference or count rather than doing it "
                              "in your head."),
                 params={"expression": {"type": "string", "description": "the expression, e.g. '(148 + 92) / 2'"}},
                 required=("expression",), call=self.calculate),
            Tool(name="today",
                 description="Today's date and the day of the week. Use it for anything that depends on the date.",
                 params={}, required=(), call=self.today),
        ]

    def _build_fixed(self) -> list[Tool]:
        """Row A45's six (`ToolProtocol.fixes`): the same tools in the same order, every entry named by its
        words and never by an id, and ``forget`` taking the words of what to delete (`forget_text`)."""
        return [
            Tool(name="recall",
                 description=("Look something up in the user's personal memory. Returns what the matching memories "
                              "say. Use it before answering or writing anything that depends on what the user has "
                              "told you."),
                 params={"query": {"type": "string",
                                   "description": "what to look for, in words, e.g. 'the landlady's name'"},
                         "k": {"type": "integer", "description": f"how many memories to return (1 to {MAX_RECALL_K})"}},
                 required=("query",), call=self.recall_fixed),
            Tool(name="remember",
                 description=("Store one new thing the user has told you, in a single plain sentence. The write gate "
                              "decides whether it is worth keeping and its verdict comes back to you."),
                 params={"text": {"type": "string",
                                  "description": "the fact to store, as one sentence, e.g. 'The boiler was serviced "
                                                 "in March.'"}},
                 required=("text",), call=self.remember_fixed),
            Tool(name="forget",
                 description=("Delete one memory, named by what it says. The memory that matches best is deleted; if "
                              "two match about equally, nothing is deleted and you are told which two."),
                 params={"text": {"type": "string",
                                  "description": "what to forget, in words, e.g. 'what I said about the hallway "
                                                 "light'"}},
                 required=("text",), call=self.forget_text),
            Tool(name="explain",
                 description=("Say where an answer would come from: the memories a question recalls, how close each "
                              "is and how it was found. Use it when the user asks how you know something."),
                 params={"question": {"type": "string", "description": "the question to explain"}},
                 required=("question",), call=self.explain_fixed),
            Tool(name="calculate",
                 description=("Work out one arithmetic expression exactly. Numbers, parentheses and + - * / // % ** "
                              "only, e.g. '148 + 92'. Use it for any sum, difference or count rather than doing it "
                              "in your head."),
                 params={"expression": {"type": "string", "description": "the expression, e.g. '(148 + 92) / 2'"}},
                 required=("expression",), call=self.calculate),
            Tool(name="today",
                 description="Today's date and the day of the week. Use it for anything that depends on the date.",
                 params={}, required=(), call=self.today),
        ]

    def _build_v2(self) -> list[Tool]:
        """Row A45 v2's six (`ToolProtocol.v2`): `_build_fixed`'s tools, names, arguments, order and calls, with
        every concrete example value taken out of the descriptions and each argument described by what it is.
        A45's guards found the examples copied into calls ("148 + 92" cited in 31 benchmark replies) and once
        stored ("The boiler was serviced in March."). Nothing else is reworded."""
        return [
            Tool(name="recall",
                 description=("Look something up in the user's personal memory. Returns what the matching memories "
                              "say. Use it before answering or writing anything that depends on what the user has "
                              "told you."),
                 params={"query": {"type": "string", "description": "what to look for, in words"},
                         "k": {"type": "integer", "description": f"how many memories to return (1 to {MAX_RECALL_K})"}},
                 required=("query",), call=self.recall_fixed),
            Tool(name="remember",
                 description=("Store one new thing the user has told you, in a single plain sentence. The write gate "
                              "decides whether it is worth keeping and its verdict comes back to you."),
                 params={"text": {"type": "string", "description": "the fact to store, as one plain sentence"}},
                 required=("text",), call=self.remember_fixed),
            Tool(name="forget",
                 description=("Delete one memory, named by what it says. The memory that matches best is deleted; if "
                              "two match about equally, nothing is deleted and you are told which two."),
                 params={"text": {"type": "string", "description": "what to forget, in words"}},
                 required=("text",), call=self.forget_text),
            Tool(name="explain",
                 description=("Say where an answer would come from: the memories a question recalls, how close each "
                              "is and how it was found. Use it when the user asks how you know something."),
                 params={"question": {"type": "string", "description": "the question to explain"}},
                 required=("question",), call=self.explain_fixed),
            Tool(name="calculate",
                 description=("Work out one arithmetic expression exactly. Numbers, parentheses and + - * / // % ** "
                              "only. Use it for any sum, difference or count rather than doing it in your head."),
                 params={"expression": {"type": "string", "description": "the arithmetic expression to work out"}},
                 required=("expression",), call=self.calculate),
            Tool(name="today",
                 description="Today's date and the day of the week. Use it for anything that depends on the date.",
                 params={}, required=(), call=self.today),
        ]

    def recall(self, query: str, k: int | None = None) -> str:
        """The reconstructions of what ``query`` recalls, each with its entry id.

        `Mind.explain` and not `Mind.recall` plus a private reconstruction: it is the public view
        of a store that keeps no text, it already returns the ids `forget` needs, and it does not
        **touch** the entries it reads. That last is a choice and the cheapest one to reverse --
        looking something up to answer with it is arguably retrieval use, which is a consolidation
        route -- but a tool call is also how a model browses, and counting a browse as a use would
        let a chatty turn consolidate a memory nobody asked about.
        """
        want = self.k if k is None else max(1, min(int(k), MAX_RECALL_K))
        rows = self.mind.explain(str(query), k=want)
        if not rows:
            return "The memory holds nothing about that."
        return "\n".join(f"#{r.entry_id}: {text}" for r, text, _ in rows)

    def remember(self, text: str) -> str:
        """Write one line through `Mind.tell` -- the ordinary path, so the gate applies -- and say
        what the gate did with it.

        This is the **only** way a chat turn reaches the memory (row A17: "no memory written by a
        task turn without a ``remember`` call"), and the verdict is returned rather than swallowed
        because a model that says "noted" over a rejection has told the user something untrue.
        """
        line = str(text).strip()
        if not line:
            raise ToolError("remember needs something to store")
        writes = self.mind.tell(line)
        if not writes:
            return "There was no sentence in that, so nothing was stored."
        said = []
        for w in writes:
            if w.action == "rejected":
                said.append("the write gate judged that not worth keeping, so it was not stored")
            elif w.action == "strengthened":
                said.append(f"already known as #{w.entry_id}; that memory was strengthened")
            elif w.action == "updated":
                said.append(f"that changed what #{w.entry_id} said and the memory now holds the new version")
            else:
                said.append(f"stored as #{w.entry_id}")
        return "; ".join(said).capitalize() + "."

    def forget(self, entry_id: int) -> str:
        """Delete one entry by the id `recall` and `explain` print."""
        eid = int(entry_id)
        return f"Entry #{eid} is gone." if self.mind.forget(eid) else f"There is no live entry #{eid}."

    def explain(self, question: str) -> str:
        """Where an answer would come from: each recalled entry, its store, its cosine and the
        round that found it -- `Mind.explain`'s three fields, in one line each."""
        rows = self.mind.explain(str(question))
        if not rows:
            return "Nothing in the memory reaches that question, so there is nothing you know about it."
        return "\n".join(f"#{r.entry_id} ({r.store}, cosine {r.sim:.2f}, {where}): {text}"
                         for r, text, where in rows)

    def calculate(self, expression: str) -> str:
        """One arithmetic expression, evaluated by `safe_eval` and never by ``eval``."""
        return render_number(safe_eval(expression))

    def today(self) -> str:
        """The date from the injected clock, with its weekday, so a turn about a birthday has
        something to count from."""
        day = self.clock()
        if not isinstance(day, dt.date):
            raise ToolError(f"the clock returned {type(day).__name__} and not a date")
        return f"{day.isoformat()} ({day.strftime('%A')})"

    # ----- row A45's fixes (`ToolProtocol.fixes`) ---------------------------------------------------

    def recall_fixed(self, query: str, k: int | None = None) -> str:
        """`recall` under the one id scheme: what each recalled memory says, one a line, and no id."""
        want = self.k if k is None else max(1, min(int(k), MAX_RECALL_K))
        rows = self.mind.explain(str(query), k=want)
        if not rows:
            return "The memory holds nothing about that."
        return "\n".join(f"- {text}" for _, text, _ in rows)

    def remember_fixed(self, text: str) -> str:
        """`remember` under the one id scheme: the gate's verdict in words and no id. The ids it wrote go
        to the record (``written``), never to the model."""
        line = str(text).strip()
        if not line:
            raise ToolError("remember needs something to store")
        writes = self.mind.tell(line)
        self._detail = {"written": [{"entry_id": int(w.entry_id), "action": str(w.action)} for w in writes
                                    if w.entry_id is not None and w.action != "rejected"],
                        "actions": [str(w.action) for w in writes]}
        if not writes:
            return "There was no sentence in that, so nothing was stored."
        said = []
        for w in writes:
            if w.action == "rejected":
                said.append("the write gate judged that not worth keeping, so it was not stored")
            elif w.action == "strengthened":
                said.append("that was already known, and the memory of it was strengthened")
            elif w.action == "updated":
                said.append("that changed an older memory, which now holds the new version")
            else:
                said.append("stored")
        return "; ".join(said).capitalize() + "."

    def explain_fixed(self, question: str) -> str:
        """`explain` under the one id scheme: each memory by its words, its store, cosine and round, and the
        round's own ids ("hop 2 via #3") in words."""
        rows = self.mind.explain(str(question))
        if not rows:
            return "Nothing in the memory reaches that question, so there is nothing you know about it."
        return "\n".join(f"- {text} ({r.store} memory, cosine {r.sim:.2f}, {_without_ids(where)})"
                         for r, text, where in rows)

    def resolve(self, text: str) -> dict:
        """What `forget_text` would delete for ``text``, deleting nothing (row A45's first fix).

        A one-round recall of the words (`system.Mind.explain`, which touches nothing), less every entry
        this same turn created (`created_this_turn`) -- the message itself, which a turn that tells and then
        forgets would otherwise find first -- and less anything under the recall floor (``Mind.min_sim``, the
        floor a question is asked against). An entry the turn only strengthened or changed in place stays a
        candidate: it is the user's own older memory, so "My locker code is 5582. Please forget it." said
        after the code was told deletes the entry that telling made (amended 2026-10-04). ``target`` is the
        best match, unless the second best is within `FORGET_MARGIN` of it, which is ``ambiguous`` and
        deletes nothing."""
        rows = self.mind.explain(str(text), k=FORGET_K, hops=1)
        floor = getattr(self.mind, "min_sim", None)
        mine = created_this_turn(getattr(self.mind, "last_turn", None) or {})
        cands = sorted(((float(r.sim), int(r.entry_id), str(said)) for r, said, _ in rows
                        if int(r.entry_id) not in mine and (floor is None or float(r.sim) >= float(floor))),
                       key=lambda c: (-c[0], c[1]))
        ambiguous = len(cands) > 1 and cands[0][0] - cands[1][0] < FORGET_MARGIN
        return {"candidates": [{"entry_id": e, "sim": s, "text": t} for s, e, t in cands],
                "excluded_this_turn": sorted(mine), "floor": None if floor is None else float(floor),
                "margin": FORGET_MARGIN, "ambiguous": ambiguous,
                "target": None if not cands or ambiguous else {"entry_id": cands[0][1], "sim": cands[0][0],
                                                               "text": cands[0][2]}}

    def forget_text(self, text: str) -> str:
        """Row A45's ``forget``: delete the one memory ``text`` resolves to (`resolve`), or refuse and say why
        -- nothing matches, or two match about equally, in which case both are named by their words so the
        user can say which. The resolution and the id it deleted go to the record, not to the model."""
        want = str(text).strip()
        if not want:
            raise ToolError("forget needs the words of what to delete")
        got = self.resolve(want)
        self._detail = {"resolved": got, "deleted": None}
        if not got["candidates"]:
            raise ToolError("nothing in the memory matches that closely enough, so nothing was deleted")
        if got["ambiguous"]:
            first, second = got["candidates"][0]["text"], got["candidates"][1]["text"]
            raise ToolError(f'two memories match that about equally, so nothing was deleted: "{first}" and '
                            f'"{second}". Say which one to forget.')
        target = got["target"]
        if not self.mind.forget(target["entry_id"]):
            raise ToolError("that memory could not be deleted")
        self._detail["deleted"] = target["entry_id"]
        return f'Deleted the memory that said: "{target["text"]}"'

    def take_injection(self) -> ParsedCall | None:
        """Row A45's oracle arm: the gold call set for this turn (``inject``), once, and cleared."""
        call, self.inject = self.inject, None
        return call

    def take_prefill(self) -> bool:
        """Row A45: whether the head fired on this turn, once, and cleared (the turn's first chat call reads it)."""
        fired, self.prefill = bool(self.prefill), False
        return fired

    # ----- running one call ------------------------------------------------------------------

    def schemas(self) -> list[dict]:
        """The six schemas, in the order the tools are defined, for `apply_chat_template`'s
        ``tools`` argument."""
        return [tool.schema() for tool in self.tools.values()]

    @property
    def names(self) -> list[str]:
        return list(self.tools)

    @property
    def info(self) -> dict:
        """What ran, for `Mind.stats`, ``/status`` and every artefact under them. ``n_calls`` is
        every call attempted and ``n_errors`` the ones that failed, so the two are read together
        and a box that refused everything does not look like a box that was never used. Row A45's
        protocol and head are named only on a box that has them, so an A17 box says what it said."""
        out = {"names": self.names, "n_calls": self.n_calls, "n_errors": self.n_errors,
               "counts": dict(self.counts)}
        if self.protocol is not None:
            out["protocol"] = self.protocol.info
            out["head"] = None if self.head is None else {"cut": float(self.head.cut),
                                                          "config": getattr(self.head, "config", None)}
        return out

    def run(self, name: str, arguments: dict | None = None) -> tuple[str, dict]:
        """``(what the model is shown, the record of what happened)``. Never raises.

        The record is the artefact's row and the rubric's evidence: ``name`` and ``arguments`` as
        the model sent them, ``result`` as the model was shown it, ``error`` when the call failed
        and ``ran`` True because this call did. A call the *loop* refused to run (the budget) is
        recorded by the loop with ``ran`` False, so the two can never be counted as one.
        """
        given = arguments if isinstance(arguments, dict) else {}
        record = {"name": str(name), "arguments": given, "result": None, "error": None, "ran": True}
        self.n_calls += 1
        # Row A45: what a tool found out beside its message (`forget_text`'s resolution, `remember_fixed`'s
        # ids), merged into the record on a box with a protocol only, so an A17 record is what it was.
        self._detail = None
        tool = self.tools.get(str(name))
        if tool is None:
            return self._failed(record, f"there is no tool called {str(name)!r}; the tools are "
                                        + ", ".join(self.names))
        try:
            kwargs = check_arguments(tool, given)
            result = str(tool.call(**kwargs))
        except ToolError as exc:
            return self._failed(record, str(exc))
        except Exception as exc:  # a fault, not a refusal: named, and never a traceback
            return self._failed(record, f"{tool.name} failed: {type(exc).__name__}: {exc}")
        self.counts[tool.name] = self.counts.get(tool.name, 0) + 1
        record["result"] = result
        self._with_detail(record)
        return result, record

    def _failed(self, record: dict, message: str) -> tuple[str, dict]:
        """One refusal, counted, with the message going to both places it is read."""
        self.n_errors += 1
        record["error"] = message
        record["result"] = message
        self._with_detail(record)
        return message, record

    def _with_detail(self, record: dict) -> None:
        if self.protocol is not None and self._detail:
            record.update(self._detail)
        self._detail = None


def call_key(name: str, arguments) -> str:
    """One call's identity for row A45 v2's repeat refusal: its name and its arguments exactly as the model sent
    them, keys sorted. ``{"k": 4}`` and ``{"k": "4"}`` are two calls; the same name and arguments twice are one."""
    return json.dumps({"name": str(name), "arguments": arguments if isinstance(arguments, dict) else {}},
                      sort_keys=True, ensure_ascii=False, default=str)


def schemas_sha256(schemas: Sequence[dict]) -> str:
    """sha256 of a box's schemas as the chat template is handed them (`ToolBox.schemas`), keys sorted. Row A45 v2's
    first gate reads the model's call margin with the tools offered, so its cut belongs to these exact schemas."""
    return hashlib.sha256(json.dumps(list(schemas), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def tool_counts(records: Sequence[dict]) -> dict:
    """How many calls each tool actually ran, over the records of a run.

    Over ``ran`` records only, and never over the prose: row A17 says a call the model did not
    make is never credited, so this counts what the loop parsed out of the model's own output and
    executed, and a call refused for the budget is in ``records`` with ``ran`` False and is not
    counted here.
    """
    counts = {name: 0 for name in TOOL_NAMES}
    for record in records or ():
        if not record.get("ran"):
            continue
        name = str(record.get("name"))
        counts[name] = counts.get(name, 0) + 1
    return counts


# ----- row A45: the protocol, and the grammar on the call body -----------------------------------

# The two system prompts a protocol may ask the chat route for: today's (`bridge.chat_system`, the memory
# framing and the recalled entries) and row A45's tool-centric arm (`bridge.tool_centric_system`: no memory
# framing and no entries, the memory reached through the tools alone).
PROMPT_TODAY = "today"
PROMPT_TOOL_CENTRIC = "tool-centric"
TOOL_PROMPTS = (PROMPT_TODAY, PROMPT_TOOL_CENTRIC)
# ``forget`` by text (`ToolBox.resolve`): the entries one recall round brings back, and how far apart the
# best two must be for the best to be the one meant. Fixed before any held-out data: a cosine gap under
# 0.05 is inside the spread one sentence's rewordings show, so the call asks instead of guessing; the
# features job reports each design forget row's gap.
FORGET_K = 4
FORGET_MARGIN = 0.05


def created_this_turn(turn: dict) -> set[int]:
    """The ids a turn's writes created, which ``forget`` leaves out (`ToolBox.resolve`), and no others: every
    ``stored`` write's, and an ``updated`` one's whose id the memory issued during the turn -- a change to a
    consolidated entry is written as a new entry, where a change in place keeps its id
    (`memory.LatentMemory.observe`). ``ids_from`` is the memory's id counter as the turn began, which
    `system.Mind.turn_detail` records with the fixes on; without it an update is read as made in place. A
    strengthened entry was never created by the turn that repeated it."""
    since = turn.get("ids_from")
    out = set()
    for w in turn.get("writes") or ():
        if not isinstance(w, dict) or w.get("entry_id") is None:
            continue
        eid = int(w["entry_id"])
        if w.get("action") == "stored" or (w.get("action") == "updated" and since is not None and eid >= int(since)):
            out.add(eid)
    return out


# The grammar's bound on a string argument, in characters (an escape counts once). ``calculate``'s
# expression keeps its own, `MAX_EXPRESSION_CHARS`; a whole number has at most this many digits.
MAX_ARGUMENT_CHARS = 200
MAX_INTEGER_DIGITS = 6


@dataclass(frozen=True)
class ToolProtocol:
    """Row A45's settings for one `ToolBox`. A box without one is row A17's box, byte for byte.

    ``fixes``: A17's three fixes (`ToolBox._build_fixed`, `parse_tool_calls` with ``repair``).
    ``grammar``: the call body held to the offered tools (`CallGrammar`), applied by the bridge.
    ``prompt``: `PROMPT_TODAY` (the chat route's own system message) or `PROMPT_TOOL_CENTRIC`.
    ``v2`` (row A45 v2): the descriptions without examples (`ToolBox._build_v2`), a repeated identical call refused,
    and one more generation without tools after a spent budget; on A45's fixed tools and today's prompt only.
    ``gated`` (row A45 v2): the box is offered only on a message its gate takes (`system.Mind.turn_detail`); with
    ``v2`` only, as registered.
    A box with a protocol may run on the thinking line, which the bridge refuses an A17 box."""

    fixes: bool = False
    grammar: bool = False
    prompt: str = PROMPT_TODAY
    v2: bool = False
    gated: bool = False

    def __post_init__(self) -> None:
        if self.prompt not in TOOL_PROMPTS:
            raise ValueError(f"a tool protocol's prompt is one of {TOOL_PROMPTS}, got {self.prompt!r}")
        if self.v2 and not (self.fixes and self.prompt == PROMPT_TODAY):
            raise ValueError("row A45 v2's fixes are made on A45's fixed tools under today's prompt: give fixes=True "
                             "and the default prompt with v2=True")
        if self.gated and not self.v2:
            raise ValueError("the gated offer is row A45 v2's and was registered with its fixes: give v2=True with "
                             "gated=True")

    @property
    def info(self) -> dict:
        # Row A45 v2's settings are named only on a protocol that has them, so a v1 record is what it was.
        return {"fixes": bool(self.fixes), "grammar": bool(self.grammar), "prompt": self.prompt,
                **({"v2": True} if self.v2 else {}), **({"gated": True} if self.gated else {})}


def _without_ids(where: str) -> str:
    """`system.Mind.explain`'s round label with its entry ids in words ("hop 2 via another memory")."""
    return re.sub(r"#\d+", "another memory", str(where))


_ESCAPES = frozenset('"\\/bfnrt')
_HEX = frozenset("0123456789abcdefABCDEF")
# The characters a structural position can start with: everything else is only ever inside a string.
_CANDIDATE_CHARS = tuple(chr(c) for c in range(0x20, 0x7F)) + ("\n", "\t")


class CallGrammar:
    """Row A45's grammar: the body of one call after ``<tool_call>``, as a character automaton.

    It accepts exactly the shape the chat template writes a call in (`call_messages`, the tokenizer's own
    ``tojson``): an optional newline, ``{"name": "<tool>", "arguments": {...}}``, an optional newline and
    `CALL_CLOSE`. The name is one of the offered tools; each argument is one of that tool's properties,
    once, its value a JSON string (at most `MAX_ARGUMENT_CHARS`, never empty) or a whole number by the
    schema's type; the object closes only once every required property is there. The separators are the
    template's own (``", "`` and ``": "``): the model was trained on them, and a fixed spelling keeps the
    automaton small. It knows nothing of thinking or prose: the bridge starts it only after the model has
    itself written ``<tool_call>`` outside a think block, and stops it at the close.

    States are tuples, so they can key a cache. Pure, and the standard library only."""

    OPEN = '{"name": "'
    ARGS = '", "arguments": {'
    COLON = '": '
    COMMA = ', "'

    def __init__(self, schemas: Sequence[dict], *, max_string: int = MAX_ARGUMENT_CHARS) -> None:
        self.tools: dict[str, dict] = {}
        for schema in schemas:
            fn = schema.get("function", schema)
            params = fn.get("parameters") or {}
            props = {}
            for prop, spec in (params.get("properties") or {}).items():
                kind = spec.get("type")
                if kind not in ("string", "integer"):
                    raise ValueError(f"the call grammar has no rule for {fn['name']}'s {prop!r} of type {kind!r}")
                cap = MAX_EXPRESSION_CHARS if (fn["name"], prop) == ("calculate", "expression") else int(max_string)
                props[prop] = (kind, cap)
            self.tools[str(fn["name"])] = {"props": props, "required": frozenset(params.get("required") or ())}
        if not self.tools:
            raise ValueError("a call grammar needs at least one tool")

    def start(self) -> tuple:
        return ("pre", 0)

    def feed(self, state, text: str):
        """``state`` after ``text``, or None when the text breaks the grammar."""
        for ch in str(text):
            state = self.step(state, ch)
            if state is None:
                return None
        return state

    @staticmethod
    def done(state) -> bool:
        """The body is complete and only the close tag may follow."""
        return state is not None and state[0] == "end"

    @staticmethod
    def closed(state) -> bool:
        """The close tag has been written: the call is over."""
        return state is not None and state[0] == "closed"

    @staticmethod
    def string_room(state) -> int | None:
        """Inside a string value and not in an escape: how many more characters it may take."""
        if state is not None and state[0] == "str" and state[6] == 0:
            return state[5] - state[4]
        return None

    def step(self, state, ch: str):
        phase = state[0]
        if phase == "lit":
            _, text, pos, then = state
            if ch != text[pos]:
                return None
            return then if pos + 1 == len(text) else ("lit", text, pos + 1, then)
        if phase == "pre":
            if ch == "\n" and state[1] == 0:
                return ("pre", 1)
            return ("lit", self.OPEN, 1, ("name", "")) if ch == "{" else None
        if phase == "name":
            prefix = state[1]
            if ch == '"':
                return ("lit", self.ARGS, 1, ("args0", prefix)) if prefix in self.tools else None
            grown = prefix + ch
            return ("name", grown) if any(n.startswith(grown) for n in self.tools) else None
        if phase == "args0":
            tool = self.tools[state[1]]
            if ch == "}":
                return ("bodyclose",) if not tool["required"] else None
            return ("key", state[1], (), "") if ch == '"' and tool["props"] else None
        if phase == "key":
            _, name, keys, prefix = state
            left = [p for p in self.tools[name]["props"] if p not in keys]
            if ch == '"':
                if prefix in left:
                    return ("lit", self.COLON, 1, ("val", name, tuple(sorted(keys + (prefix,))), prefix))
                return None
            grown = prefix + ch
            return ("key", name, keys, grown) if any(p.startswith(grown) for p in left) else None
        if phase == "val":
            _, name, keys, prop = state
            kind, cap = self.tools[name]["props"][prop]
            if kind == "string":
                return ("str", name, keys, prop, 0, cap, 0) if ch == '"' else None
            if ch == "-":
                return ("int", name, keys, 0, False)
            return ("int", name, keys, 1, ch == "0") if ch.isdigit() and ch.isascii() else None
        if phase == "str":
            _, name, keys, prop, n, cap, esc = state
            if esc == 0:
                if ch == '"':
                    return ("after", name, keys) if n >= 1 else None
                if ch == "\\":
                    # An escape is one character of the string, so it needs the room for one.
                    return ("str", name, keys, prop, n, cap, 1) if n + 1 <= cap else None
                if ord(ch) < 0x20 or n + 1 > cap:
                    return None
                return ("str", name, keys, prop, n + 1, cap, 0)
            if esc == 1:
                if ch in _ESCAPES:
                    return ("str", name, keys, prop, n + 1, cap, 0) if n + 1 <= cap else None
                return ("str", name, keys, prop, n, cap, 2) if ch == "u" else None
            if ch not in _HEX:
                return None
            if esc == 5:
                return ("str", name, keys, prop, n + 1, cap, 0) if n + 1 <= cap else None
            return ("str", name, keys, prop, n, cap, esc + 1)
        if phase == "int":
            _, name, keys, n, zero = state
            if ch.isdigit() and ch.isascii():
                if zero or n >= MAX_INTEGER_DIGITS:
                    return None
                return ("int", name, keys, n + 1, n == 0 and ch == "0")
            return self.step(("after", name, keys), ch) if n >= 1 and ch in ",}" else None
        if phase == "after":
            _, name, keys = state
            tool = self.tools[name]
            if ch == ",":
                return ("lit", self.COMMA, 1, ("key", name, keys, "")) if len(keys) < len(tool["props"]) else None
            if ch == "}":
                return ("bodyclose",) if tool["required"] <= set(keys) else None
            return None
        if phase == "bodyclose":
            return ("end", 0) if ch == "}" else None
        if phase == "end":
            if ch == "\n" and state[1] == 0:
                return ("end", 1)
            return ("lit", CALL_CLOSE, 1, ("closed",)) if ch == CALL_CLOSE[0] else None
        return None


def _plain(text: str) -> bool:
    """A token that can sit anywhere inside a JSON string: no quote, no backslash, no control character."""
    return bool(text) and '"' not in text and "\\" not in text and all(ord(c) >= 0x20 for c in text)


class TokenMasker:
    """Row A45: which token ids may come next under a `CallGrammar`, read off each token's text.

    ``texts`` is every id's decoded text (a byte that is only part of a character decodes to U+FFFD, which
    a string accepts like any character); ``specials`` are ids that are never text inside a body (the chat
    template's tags, ``<think>``, ...), apart from ``close_id``, `CALL_CLOSE`'s own id, which may follow a
    complete body. `allowed` answers ``(room, ids)``: every *plain* token (`_plain`) of at most ``room``
    characters (None: no plain token) and the ``ids`` beside them, so the caller can mask the vocabulary
    with two vector operations. Inside a string the plain tokens are the cheap answer and only the tokens
    holding a quote or a backslash are read through the automaton; anywhere else the candidates are the
    tokens starting with a character the automaton accepts there, each read through it whole."""

    def __init__(self, grammar: CallGrammar, texts: Sequence[str], *, specials=(), close_id: int | None = None):
        self.grammar = grammar
        self.texts = [str(t) for t in texts]
        skip = {int(i) for i in specials}
        self.close_id = None if close_id is None else int(close_id)
        self.plain = [i for i, t in enumerate(self.texts) if i not in skip and _plain(t)]
        self.marked = [i for i, t in enumerate(self.texts) if i not in skip and t and not _plain(t)]
        self.by_first: dict[str, list[int]] = {}
        for i, t in enumerate(self.texts):
            if i not in skip and t:
                self.by_first.setdefault(t[0], []).append(i)
        self._cache: dict = {}

    def allowed(self, state) -> tuple[int | None, list[int]]:
        if state in self._cache:
            return self._cache[state]
        room = CallGrammar.string_room(state)
        if room is not None:
            ids = [i for i in self.marked if self.grammar.feed(state, self.texts[i]) is not None]
        else:
            firsts = [c for c in _CANDIDATE_CHARS if self.grammar.step(state, c) is not None]
            ids = [i for c in firsts for i in self.by_first.get(c, ())
                   if self.grammar.feed(state, self.texts[i]) is not None]
            # The close tag's own token, once the body is whole and never inside a string, where its text
            # would end the block in the middle of an argument.
            if self.close_id is not None and CallGrammar.done(state):
                ids.append(self.close_id)
        out = (room, ids)
        if len(self._cache) < 4096:
            self._cache[state] = out
        return out


__all__ = ["CALL_CLOSE", "CALL_OPEN", "DEFAULT_RECALL_K", "MAX_EXPONENT", "MAX_EXPRESSION_CHARS",
           "MAX_EXPRESSION_DEPTH", "MAX_RECALL_K", "MAX_RESULT_BITS", "ParsedCall", "Tool",
           "ToolBox", "ToolError", "TOOL_NAMES", "check_arguments", "parse_tool_calls",
           "render_number", "safe_eval", "strip_tool_calls", "tool_counts",
           "CallGrammar", "FORGET_K", "FORGET_MARGIN", "MAX_ARGUMENT_CHARS", "MAX_INTEGER_DIGITS", "created_this_turn",
           "PROMPT_TODAY", "PROMPT_TOOL_CENTRIC", "TOOL_PROMPTS", "TokenMasker", "ToolProtocol", "call_key",
           "schemas_sha256"]
