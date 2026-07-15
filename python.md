# Python for Go/Node engineers

You know how to design systems. This is a map from things you already know in
Go and Node/TS to their Python equivalent, using real code from this repo
(`src/ai_gateway`, `src/tools`) as examples. Skim top to bottom once, then
use it as a reference while reading the codebase.

## 1. The interpreter, not the compiler

Python has no build step and (mostly) no compile-time type checking — `ruff`
lints and formats, but nothing stops you from running code with a type error
in it. Type hints (`def f(x: int) -> str`) are documentation + editor/LSP
hints, checked by tools like `mypy`/`pyright` if you run them, but **not
enforced at runtime** the way Go's compiler enforces types. This project
leans hard on **Pydantic** to get Go-struct-like runtime validation back —
see §4.

Run things with `uv run <cmd>` (this repo uses [uv](https://docs.astral.sh/uv/)
as the Go-modules/npm equivalent — `pyproject.toml` is `go.mod`/`package.json`,
`uv.lock` is `go.sum`/`package-lock.json`). `just test`, `just lint`, `just fmt`
wrap the common ones.

## 2. Modules and packages ≈ Go packages, not Node modules

- A `.py` file is a module. A directory with `__init__.py` is a package —
  directly analogous to a Go package, not a Node/CJS module (there's no
  per-file module boundary; anything at module scope is importable).
- `__init__.py` can re-export names, like a Go package's exported
  identifiers or a barrel `index.ts`. E.g. `src/tools/math/__init__.py`
  re-exports `RAW_TOOLS` and the tool functions so `tools/__init__.py` can
  build `TOOL_REGISTRY` without reaching into `math/tools.py` directly.
- Imports are absolute from a configured root (`src/` here, via
  `pyproject.toml`'s package config), like Go's module-path imports — not
  relative `../../` chains like unconfigured Node.
- **There is no `private` keyword.** Convention: a single leading underscore
  (`_binary_ops`, `_execute`) means "internal, don't import this from
  outside the module" — same intent as Go's lowercase-first-letter,
  enforced by nobody. Double leading underscore (`__x`) triggers name
  mangling in classes; you'll rarely need it.

## 3. Dynamic typing + type hints

```python
def add(a: int, b: int) -> int:
    return a + b
```

This reads like TypeScript, but the hints are erased at runtime — `add("x", "y")`
runs and raises `TypeError` inside `+`, not at the call site. Treat hints as a
contract you must not violate, verified by review/tests/pyright, not by the
runtime.

Modern syntax (3.12+, what this repo uses) drops `Optional`/`Union` imports:

```python
image_url: str | None = None      # like Go's *string / TS's string | undefined
def render_input(self, data: HintInput) -> str | list[dict]: ...   # union return
```

- `list[str]`, `dict[str, int]`, `tuple[int, int]` are the builtin generics —
  no `List`/`Dict` import needed anymore (only ever needed pre-3.9).
- `Any` (from `typing`) is Python's escape hatch, like TS's `any` or Go's
  `interface{}`/`any`. Used sparingly and intentionally in this repo, e.g.
  `_BINARY_OPS: dict[type[ast.operator], Any]` in
  `src/tools/math/tools.py` because the values are heterogeneous
  callables.
- Generics you define yourself look like Go generics or TS generics:
  `class BaseModule[InputT, OutputT]` (or the older `Generic[InputT, OutputT]`
  base-class form) — see `BaseModule` in `src/modules/base.py`,
  subclassed as `HintModule(BaseModule[HintInput, HintOutput])`.

## 4. Pydantic ≈ your Go structs + validation tags, in one

This is the single most important library to understand in this codebase.
Every boundary type (module I/O, API request/response bodies, settings,
graph state) is a `pydantic.BaseModel`, not a dict — see
`.claude/rules/style-and-tests.md`: "No dicts-as-contracts."

```python
class HintInput(BaseModel):
    question: str
    student_attempt: str | None = None
    image_url: str | None = None

class HintOutput(BaseModel):
    hints: list[str] = Field(min_length=1, max_length=3)
```

Map this to what you already know:

| Go/Node concept                          | Pydantic equivalent                              |
|-------------------------------------------|---------------------------------------------------|
| `struct` field                            | class attribute with a type annotation            |
| struct tag validation (`validate:"min=1"`)| `Field(min_length=1, ...)`                        |
| `json.Unmarshal` + validate                | `HintInput.model_validate(some_dict)` — raises `ValidationError` (like a Go validator returning `error`) on bad input |
| `json.Marshal`                             | `instance.model_dump()` (dict) / `.model_dump_json()` (str) |
| zod schema / class-validator DTO           | the `BaseModel` itself                            |
| Go's zero values for missing fields       | **no zero values** — a field with no default is *required*; `ValidationError` if omitted. `= None` is not automatic, you always write it explicitly. |

FastAPI request/response bodies are just `BaseModel`s in function
signatures — the framework validates and gives you a typed object, no manual
parsing, similar to how a typed Express/Fastify + zod middleware or a Go
handler with a decoded-and-validated struct works.

`pydantic-settings` extends this to env-based config
(`ai_gateway/settings.py`, `TutorSettings`) — think `envconfig` in Go or
`dotenv` + a validation layer in Node, but typed and validated the same way
as any other `BaseModel`.

## 5. Classes, `self`, and no interfaces

```python
class BaseModule(Generic[InputT, OutputT]):
    output_schema: type[OutputT]

    def render_input(self, data: InputT) -> str | list[dict]:
        raise NotImplementedError
```

- `self` is explicit — every instance method's first parameter, always
  written out (Python doesn't hide it like Go's receiver `func (m *Module)`
  or JS's implicit `this`). Get used to typing it; there's no way to forget
  it, the interpreter errors immediately if you do.
- No `interface` keyword. Structural typing exists via `typing.Protocol` —
  this is the closest thing to a Go interface: define the method shape, and
  anything with matching methods satisfies it, no explicit `implements`.
  See `storages/interface.py`'s `UserStore`/`ObjectStore` Protocols — same
  intent as a Go interface used for dependency injection.
- "Abstract base class" (`ABC` from `abc`, or just `raise NotImplementedError`
  in a base method as `BaseModule` does) is the nominal-typing alternative —
  closer to a TS abstract class than a Go interface, since subclasses
  explicitly `class HintModule(BaseModule[...])`.
- No constructors overloading; `__init__` is the one initializer (like a Go
  `New*` constructor function, but the language gives you this one for
  free). Dataclasses (`@dataclass`) and Pydantic models generate `__init__`
  for you from field declarations, like a Go struct literal.

## 6. Decorators ≈ Go doesn't have these; think Java annotations / higher-order functions

```python
@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression..."""
    ...
```

A decorator is a function that wraps another function/class and returns a
replacement — mechanically like `const wrapped = tool(calculate)` in JS, but
with syntax sugar. `@tool` (LangChain) turns a plain function into a
schema-carrying tool object the model can call; the **docstring becomes the
tool's selection prompt** — the model reads it to decide when to call the
tool, so docstrings on `@tool` functions are user-facing prompts, not just
dev comments (see `.claude/rules` "Adding a tool").

Other decorators you'll see: `@pytest.fixture`, `@app.get("/health")`
(FastAPI route registration — like an Express route decorator or a Go
router's `.Handle(...)`), `@dataclass`, `@lru_cache` (memoizes a function —
used on `get_gateway()`/`get_settings()` to make them process-wide
singletons, similar to a Go `sync.Once`-guarded getter).

## 7. `async`/`await` — same idea, different scheduler

Python's `asyncio` is single-threaded cooperative concurrency, much closer
to Node's event loop than to Go's goroutines/M:N scheduler. There's no
implicit concurrency — nothing runs in parallel unless you explicitly
`await asyncio.gather(...)` several coroutines, unlike Go where `go func(){}`
gives you real (M:N-scheduled) concurrency for free.

```python
async def chat(self, messages: list[BaseMessage], ...) -> AIMessage:
    ...
    response = await client.ainvoke(messages)
```

- `async def` declares a coroutine function — calling it doesn't run it, it
  returns a coroutine object you must `await` (or schedule), exactly like an
  un-awaited `Promise` in JS if you forget the `await`.
- This repo's tests: "Async tests are plain `async def`... no
  `@pytest.mark.asyncio` needed" (pytest-asyncio's auto mode is configured)
  — same ergonomics as a Jest/Vitest test returning a promise.
  `AsyncIterator[...]` return types (see `gateway.py`'s `stream(...)`) are
  Python's async generators — the `for await` equivalent is
  `async for chunk in gateway.stream(...)`.
- No colored-function debate to have here beyond what you already navigate
  in Node: sync and async functions are genuinely different call
  conventions, same as JS.

## 8. Error handling: exceptions, not `(value, error)` or `throw`-and-catch-only

Python uses exceptions like Java/JS `try`/`catch`, **not** Go's explicit
`(result, error)` return-tuple convention. There is no way to "return an
error" from a function without either raising or wrapping it in your own
return type (which some of this codebase does deliberately — see below).

```python
try:
    writer = get_stream_writer()
except (RuntimeError, KeyError):
    return
```

- `except (A, B):` catches multiple exception types in one clause — like a
  Go `errors.Is` chain condensed, or a JS `catch` with manual `instanceof`
  checks collapsed into the language.
- Custom exceptions subclass `Exception` (see `AllProvidersFailedError` in
  `ai_gateway/errors.py`) — like defining a custom `Error` subclass in
  JS/TS, or a sentinel error value in Go, except Python's version carries a
  full stack trace automatically and propagates until caught.
- This codebase deliberately avoids raising across certain boundaries where
  Go instincts will feel at home: tool functions "validate args, return
  error *strings* (never raise)" per `.claude/rules/architecture.md` — the
  tool layer treats errors like a Go function returning `(string, error)`
  flattened into one string, because the "caller" is an LLM that can't
  catch exceptions, only read text.
- `finally` and context managers (`with open(f) as fh: ...`, `async with`)
  are Python's `defer`. `with` guarantees cleanup the way Go's `defer
  file.Close()` does — but scoped to a block, not the enclosing function.

## 9. Naming conventions (this is `gofmt`/`prettier`'s job here too — `ruff` enforces some, not all)

| Thing              | Convention         | Example in this repo |
|--------------------|---------------------|------------------------|
| functions, variables | `snake_case`      | `render_input`, `default_hint_config` |
| classes             | `PascalCase`        | `HintModule`, `AIGateway` |
| constants           | `UPPER_SNAKE_CASE`  | `DEFAULT_HINT_PROMPT`, `TOOL_REGISTRY` |
| modules/packages    | `snake_case`, short | `ai_gateway`, `client_factory.py` |
| "private"           | leading `_`         | `_BINARY_OPS`, `_execute` |

No `camelCase` anywhere in idiomatic Python — if you catch yourself typing
it (muscle memory from Go/JS), that's the tell you're about to write
non-idiomatic code.

## 10. Things that will bite you coming from Go/Node

1. **Mutable default arguments are a trap.** `def f(items: list = []):` reuses
   the *same* list object across every call with no argument — nothing like
   this exists in Go/JS. Always default to `None` and create the container
   inside the function body.
2. **`==` vs `is`.** `==` calls `__eq__` (value equality, like JS `==`/Go
   `==` on comparable types); `is` is identity (pointer equality). Use `is
   None`, never `== None` — idiomatic and occasionally load-bearing (some
   types override `__eq__` in ways that break `==` against `None`).
3. **No block scoping.** `if`/`for`/`while` don't create a new scope — a
   variable assigned inside an `if` is visible after it, unlike Go/JS
   `{}` blocks or `let`. Only function/class/module bodies scope names.
4. **Truthiness is broad.** `0`, `""`, `[]`, `{}`, `None` are all falsy —
   closer to JS's coercion rules than Go, which has no implicit truthiness
   at all (Go requires an explicit `if len(x) == 0`).
5. **The GIL.** Only one thread executes Python bytecode at a time (per
   process) — `threading` doesn't give you Go-style CPU parallelism;
   `asyncio` (I/O concurrency) or `multiprocessing`/subprocess workers (CPU
   parallelism) are the real tools. This rarely matters for this codebase
   (I/O-bound LLM calls, single-threaded async server), but don't reach for
   `threading` expecting goroutine-like speedups.
6. **String formatting:** f-strings (`f"Question:\n{data.question}"`) are the
   idiom — like JS template literals, more ergonomic than Go's `fmt.Sprintf`.
7. **No `const`.** `UPPER_SNAKE_CASE` module-level names are a *convention*
   for "don't reassign this," not enforced — unlike TS `const` or Go's
   `const`, which the compiler checks.

## 11. Where to look next in this repo

- `src/modules/base.py` — a minimal generic base class + Pydantic
  I/O, the cleanest small example of §3–§5 together.
- `src/ai_gateway/settings.py` — `pydantic-settings`, enums instead of raw
  strings (`.claude/rules/style-and-tests.md`: "Enums over raw strings for
  anything with a fixed vocabulary").
- `src/tools/math/tools.py` — decorators (`@tool`), dict-dispatch
  instead of a `switch`/`match` (also note: Python *does* have
  `match`/`case`, 3.10+, structurally similar to a Go type switch).
- `src/ai_gateway/gateway.py` — async/await, exception handling, and
  dependency injection (`ChatCache | None`, `GatewayTracer | None`) all in
  one file, closest thing to "how this team writes Python."
