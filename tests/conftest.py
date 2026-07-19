"""Shared fixtures for API-level tests: an in-memory SQLite DB (no real
Postgres, no network — same rule the LLM-stubbing tests already follow) and
an httpx client wired to the ASGI app with that DB substituted in for
`storages.get_session`. Overriding `get_session` (rather than `get_user_store`/
`get_chat_thread_store` directly) exercises the same dependency chain the
real app uses — `storages.providers` still builds the Postgres-backed store,
just on top of a swapped-out session."""

import os
from contextlib import asynccontextmanager

# The settings that a server must never silently default (DB DSNs, the JWT
# signing secret, the object-store endpoint/credentials, CORS, the paging
# webhook) are declared REQUIRED — no default in code — so a missing one
# fails loudly at startup instead of quietly running misconfigured. The suite
# still has to run offline with no `.env`, so it supplies its own throwaway
# values here. Set before any project import, since settings objects are
# constructed lazily on first access. `setdefault`, so a real environment
# (or CI) still wins.
for _key, _value in {
    # >= 32 bytes: RFC 7518's HS256 floor, enforced by AuthSettings.
    "JWT_SECRET_KEY": "test-only-not-a-real-secret-0123456789",
    # CHECKPOINT_DATABASE_URL is intentionally unset: it defaults to this
    # DATABASE_URL with the driver suffix stripped (settings._psycopg_dsn_from).
    "DATABASE_URL": "postgresql+asyncpg://test:test@localhost:5432/test",
    "CORS_ALLOWED_ORIGINS": '["http://localhost:8000"]',
    "RUSTFS_ENDPOINT_URL": "http://localhost:9000",
    "RUSTFS_ACCESS_KEY": "test",
    "RUSTFS_SECRET_KEY": "test",
    # Empty = alerting off, the explicit "no webhook" value.
    "ALERT_WEBHOOK_URL": "",
}.items():
    os.environ.setdefault(_key, _value)

import httpx  # noqa: E402
import pytest  # noqa: E402
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402
from sqlmodel import SQLModel  # noqa: E402
from sqlmodel.ext.asyncio.session import AsyncSession  # noqa: E402

from api import app as app_module  # noqa: E402
from auth.settings import get_auth_settings  # noqa: E402
from storages import get_object_store, get_session  # noqa: E402


class FakeObjectStore:
    """In-memory stand-in for `storages.interface.ObjectStore` — no real
    RustFS/network in tests, same rule the LLM-stubbing tests already
    follow."""

    def __init__(self) -> None:
        self._blobs: dict[str, tuple[bytes, str]] = {}

    async def put(self, key: str, data: bytes, *, content_type: str) -> None:
        self._blobs[key] = (data, content_type)

    async def get(self, key: str) -> tuple[bytes, str]:
        return self._blobs[key]

    async def delete(self, key: str) -> None:
        self._blobs.pop(key, None)


@pytest.fixture(autouse=True)
def _disable_secure_cookies(monkeypatch):
    """The refresh-token cookie is marked `Secure` in production, which
    httpx's cookie jar (correctly) refuses to resend over the plain-http
    `base_url` the `client` fixture uses. Force it off for the test run only
    — `_env_file=None` semantics aren't available here since the app reads
    the cached global settings, so this monkeypatches the env var instead."""
    monkeypatch.setenv("SECURE_COOKIES", "false")
    get_auth_settings.cache_clear()
    yield
    get_auth_settings.cache_clear()


@pytest.fixture(autouse=True)
def _hermetic_observability_settings(monkeypatch):
    """Keep the suite offline. `observability.otel` now reads OTEL_* through
    `ObservabilitySettings`, whose `env_file=(".env", ".env.local")` would
    otherwise pick up a developer's real `.env` (`OTEL_TRACING_ENABLED=1`) and
    switch tracing on mid-test — triggering real trace-store connections. Force
    it to read only the process env (which `monkeypatch.setenv/delenv` in the
    tracing tests control), never the `.env`/`.env.local` files."""
    from observability import alerts as alerts_mod
    from observability import otel as otel_mod
    from observability import settings as obs_settings

    obs_settings.get_observability_settings.cache_clear()

    def _process_env_only() -> obs_settings.ObservabilitySettings:
        return obs_settings.ObservabilitySettings(_env_file=None)

    # Every module that imported the accessor by name needs its own binding
    # replaced — importing the name copies it into that module's namespace.
    monkeypatch.setattr(otel_mod, "get_observability_settings", _process_env_only)
    monkeypatch.setattr(alerts_mod, "get_observability_settings", _process_env_only)
    monkeypatch.setattr(obs_settings, "get_observability_settings", _process_env_only)


# Every env var that flips a provider/backend from "unconfigured" to
# "configured" (an API key, or a base-URL override that itself counts as
# credentials — e.g. OLLAMA_API_URL makes self-hosted Ollama credentialed).
# The suite MUST run with no keys and no network, but `Settings(_env_file=None)`
# only disables the dotenv *file* — a var a developer has exported (or that mise
# loaded from `.env`) still leaks in through `os.environ`, breaking the
# "disabled/unconfigured by default" assertions. Cleared per-test below.
_AMBIENT_CONFIG_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "HYPERBOLIC_API_KEY",
    "OPENROUTER_API_KEY",
    "ANYAPI_API_KEY",
    "ALIBABA_API_KEY",
    "GITHUB_MODEL_KEY",
    "OLLAMA_API_KEY",
    "OPENAI_API_URL",
    "OPENROUTER_API_URL",
    "ALIBABA_OPENAI_API_URL",
    "ANYAPI_API_URL",
    "GROQ_API_URL",
    "HYPERBOLIC_API_URL",
    "GITHUB_MODELS_API_URL",
    "OLLAMA_API_URL",
    "REDIS_URL",
)


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    """Strip ambient provider/backend config from the environment so the suite
    is hermetic to the developer's shell — `_env_file=None` alone doesn't cover
    an exported `REDIS_URL`/`OLLAMA_API_KEY` (etc.), which pydantic still reads
    from `os.environ`. A test that wants one set does so explicitly with
    `monkeypatch.setenv`/a `Settings(...)` kwarg, which overrides this."""
    for name in _AMBIENT_CONFIG_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_real_tool_routing_by_default(monkeypatch):
    """`tools.router.ToolRouter` now always runs full 2-layer
    routing (no per-task domain allowlist to short-circuit it) whenever a
    flow calls it with no raw-tool-name override — which, unstubbed, would
    hit the real `embed_text` (loads the actual sentence-transformers model)
    and real Postgres catalog stores for every test that doesn't otherwise
    exercise tool routing. `ToolCatalogStore.retrieve` early-returns `[]`
    when `embedding is None`, before ever touching a session/query, so
    stubbing `embed_text` to return `None` is enough to keep Layer 2 out of
    real I/O. Layer 1's domain candidates are no longer embedding-ranked
    (`ToolDomainCatalogStore.enabled_domain_ids` is a plain `SELECT`), so it
    needs its own stub — an empty candidate list, which makes routing
    deterministically degrade to "no domain found" (escalation-only)
    everywhere, no real I/O. `tests/test_tool_router.py` monkeypatches
    `embed_text` and `get_tool_domain_catalog_store` again with real stubs to
    exercise actual routing, which simply overrides this default within that
    test."""

    async def _no_embedding(_text: str):
        return None

    monkeypatch.setattr("tools.router.embed_text", _no_embedding)

    @asynccontextmanager
    async def _no_domain_candidates():
        class _Store:
            async def enabled_domain_ids(self, allowed_domain_ids):
                return []

        yield _Store()

    monkeypatch.setattr("tools.router.get_tool_domain_catalog_store", _no_domain_candidates)


@pytest.fixture
async def sqlite_engine():
    """In-memory SQLite engine with every table created — the storage-layer
    tests' stand-in for Postgres (no real DB, no network). `StaticPool` keeps
    a single connection so data written through one session is visible to the
    next, which the `PostgresEmbeddingCacheStore` tests (own session per call)
    rely on."""
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
def sqlite_session_factory(sqlite_engine):
    return async_sessionmaker(sqlite_engine, class_=AsyncSession, expire_on_commit=False)


@pytest.fixture
async def db_session_factory(sqlite_session_factory):
    async def _get_session():
        async with sqlite_session_factory() as session:
            yield session

    app_module.app.dependency_overrides[get_session] = _get_session
    yield sqlite_session_factory
    app_module.app.dependency_overrides.pop(get_session, None)


@pytest.fixture
def fake_object_store():
    store = FakeObjectStore()
    app_module.app.dependency_overrides[get_object_store] = lambda: store
    yield store
    app_module.app.dependency_overrides.pop(get_object_store, None)


@pytest.fixture
async def client(db_session_factory, fake_object_store):
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
async def auth_headers(client):
    """Registers and logs in a fresh test user, returns its Authorization header."""
    await client.post(
        "/auth/register", json={"email": "student@example.com", "password": "password123"}
    )
    response = await client.post(
        "/auth/login", json={"email": "student@example.com", "password": "password123"}
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def admin_headers(client, db_session_factory):
    """Registers a user, promotes it to ADMIN directly in the shared in-memory
    DB (registration always creates a USER), then logs in — the seed-only
    admin bootstrap has no HTTP promotion path, so tests set the role at the
    storage layer."""
    from sqlmodel import select

    from storages import User, UserType

    email = "admin@example.com"
    await client.post("/auth/register", json={"email": email, "password": "password123"})
    async with db_session_factory() as session:
        user = (await session.exec(select(User).where(User.email == email))).one()
        user.type = UserType.ADMIN
        session.add(user)
        await session.commit()
    response = await client.post("/auth/login", json={"email": email, "password": "password123"})
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def stub_ingest_dispatch(monkeypatch):
    """Capture `ingest-file` dispatches instead of enqueueing them on a real
    engine, and yield the captured inputs so a test can assert what was queued.

    Autouse for the same reason as `inline_chat_turn`: every `POST /documents`
    now dispatches to the orchestrator (`ingestion.tasks`), so without this a
    document test would try to reach a live Hatchet engine.

    Unlike chat, the task is *not* run inline — the ingestion pipeline is
    Docling plus a model call per chunk, which is exactly what the suite's
    no-network rule forbids. Tests that need the pipeline's behavior drive
    `ingestion.tasks._ingest_file` directly with stubbed stores.
    """
    from ingestion import tasks as ingestion_tasks

    dispatched: list = []

    class _Ref:
        workflow_run_id = "test-ingest-run"

    async def _dispatch(input, **kwargs):
        dispatched.append(input)
        return _Ref()

    monkeypatch.setattr(ingestion_tasks.ingest_file_task, "aio_run_no_wait", _dispatch)
    return dispatched


@pytest.fixture(autouse=True)
def inline_chat_turn(monkeypatch):
    """Run the chat task inline instead of enqueueing it on a real engine
    (ADR 0020), and replay what it streamed as the subscription.

    Autouse, and deliberately so: `POST /chat/stream` now dispatches to the
    orchestrator, so without this a chat test would try to reach a live
    Hatchet engine. Stubbing it here means no test can, whether or not it
    remembered to ask.

    The task is fully buffered before the "subscription" replays it, which
    is the one way this differs from production (where frames arrive as
    they're produced). The event *sequence* — what these tests actually
    assert — is identical either way.
    """
    from api import chat_task as chat_task_module

    # The task opens its own stores rather than receiving the route's
    # `Depends`-injected ones (it runs on the worker, with no request
    # scope), so the overrides the `client` fixture installs don't reach it.
    # Route the two it uses at the same test doubles.
    async def _object_store():
        override = app_module.app.dependency_overrides.get(get_object_store)
        return override() if override else await get_object_store()

    class _NoExperiments:
        """`assign_running_experiments` only ever calls `list_running`, and
        swallows store errors — but "swallowed" would mean a real Postgres
        connection attempt per chat test. Return nothing, hermetically."""

        async def list_running(self):
            return []

    @asynccontextmanager
    async def _experiment_store():
        yield _NoExperiments()

    monkeypatch.setattr(chat_task_module, "get_object_store", _object_store)
    monkeypatch.setattr(chat_task_module, "get_experiment_store", _experiment_store)

    frames: list[str] = []

    class _Ref:
        workflow_run_id = "test-run"

    async def _put(chunk: str) -> None:
        frames.append(chunk)

    async def _dispatch(input, **kwargs):
        frames.clear()
        await chat_task_module.run_chat_turn(input, _put)
        return _Ref()

    async def _subscribe(workflow_run_id: str):
        for frame in frames:
            yield frame

    monkeypatch.setattr(chat_task_module.chat_turn, "aio_run_no_wait", _dispatch)
    monkeypatch.setattr(chat_task_module.hatchet.runs, "subscribe_to_stream", _subscribe)
    return frames
