"""SQLModel/asyncpg-backed implementation of the `storages.interface`
contracts. Depends on an injected `AsyncSession` — never constructs its own
engine/session, so callers (and tests) control the session's lifetime and
backend (see `storages.providers.get_user_store`, `tests/conftest.py`) —
except `PostgresEmbeddingCacheStore` below, a deliberate exception for the
same reason `storages.providers.get_escalation_store` already is one:
called deep in a tool-execution path with no ambient request-scoped
session to inject.
"""

import logging
from datetime import date, datetime, timedelta
from typing import Any, Sequence

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from pkg.utils import cosine_similarity, naive_utcnow
from storages.postgres.models import (
    DEFAULT_PENDING_ESCALATION_LIMIT,
    AiTool,
    AiToolExemplar,
    AiToolDomain,
    AiToolDomainExemplar,
    ChatThreadOwner,
    DailyStat,
    JobCheckpoint,
    EscalationStatus,
    EvalCaseResult,
    EvalCaseRow,
    EvalCaseStatus,
    EvalRun,
    EvalSuite,
    ExampleOutputField,
    FewShotExample,
    RefreshToken,
    SemanticCacheEntry,
    SpanKind,
    SuiteCaseStatuses,
    SyncedCriterion,
    SyncedPrompt,
    SyncedPromptVersion,
    ToolEscalation,
    TraceScore,
    TraceSession,
    TraceSessionKind,
    TraceSpan,
    UploadedFile,
    User,
)
from storages.postgres.session import new_session_factory

logger = logging.getLogger(__name__)

# Escalation statuses that retire a cached answer: once an admin marks the
# escalation `DONE` (a real tool now covers it) or `SKIPPED` (the fallback
# answer isn't trustworthy enough to keep serving), its linked
# `SemanticCacheEntry` (`source_ref == ToolEscalation.id`) is excluded from
# `PostgresSemanticCacheStore.find_similar`. This is the one place the
# otherwise-generic semantic cache is coupled to `ToolEscalation`'s
# lifecycle — the reason `source_ref` exists (see `SemanticCacheEntry`).
_CACHE_RETIRING_STATUSES = (EscalationStatus.DONE, EscalationStatus.SKIPPED)


def _not_retired_by_escalation() -> Any:
    # Keep entries with no linked escalation (opaque/other `source_ref`, the
    # outer join's NULL side) and those whose escalation isn't in a
    # cache-retiring state; used with an OUTER JOIN onto `ToolEscalation`.
    return sa.or_(
        ToolEscalation.id.is_(None),
        ToolEscalation.status.notin_(_CACHE_RETIRING_STATUSES),
    )


class PostgresUserStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(self, user_id: int) -> User | None:
        return await self._session.get(User, user_id)

    async def get_by_ids(self, user_ids: Sequence[int]) -> Sequence[User]:
        if not user_ids:
            return []
        result = await self._session.exec(select(User).where(User.id.in_(user_ids)))
        return result.all()

    async def get_by_email(self, email: str) -> User | None:
        result = await self._session.exec(select(User).where(User.email == email))
        return result.first()

    async def create(self, *, email: str, password: str) -> User:
        user = User(email=email, password=password)
        self._session.add(user)
        await self._session.commit()
        await self._session.refresh(user)
        return user


class PostgresChatThreadStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_owner(self, thread_id: str) -> ChatThreadOwner | None:
        return await self._session.get(ChatThreadOwner, thread_id)

    async def create_owner(self, *, thread_id: str, user_id: int) -> ChatThreadOwner:
        owner = ChatThreadOwner(thread_id=thread_id, user_id=user_id)
        self._session.add(owner)
        await self._session.commit()
        return owner

    async def set_pinned(self, thread_id: str, pinned: bool) -> ChatThreadOwner | None:
        owner = await self._session.get(ChatThreadOwner, thread_id)
        if owner is None:
            return None
        owner.pinned_at = naive_utcnow() if pinned else None
        self._session.add(owner)
        await self._session.commit()
        await self._session.refresh(owner)
        return owner

    async def rename(self, thread_id: str, title: str) -> ChatThreadOwner | None:
        owner = await self._session.get(ChatThreadOwner, thread_id)
        if owner is None:
            return None
        owner.custom_title = title
        self._session.add(owner)
        await self._session.commit()
        await self._session.refresh(owner)
        return owner

    async def delete_owner(self, thread_id: str) -> bool:
        owner = await self._session.get(ChatThreadOwner, thread_id)
        if owner is None:
            return False
        await self._session.delete(owner)
        await self._session.commit()
        return True

    async def list_owners_for_user(
        self, user_id: int, *, limit: int, offset: int
    ) -> tuple[Sequence[ChatThreadOwner], bool]:
        # Pinned threads first (most-recently-pinned first), then
        # everything else newest-created first. Fetches one extra row to
        # answer `has_more` without a second COUNT(*) query.
        result = await self._session.exec(
            select(ChatThreadOwner)
            .where(ChatThreadOwner.user_id == user_id)
            .order_by(
                sa.nullslast(ChatThreadOwner.pinned_at.desc()), ChatThreadOwner.created_at.desc()
            )
            .limit(limit + 1)
            .offset(offset)
        )
        owners = result.all()
        return owners[:limit], len(owners) > limit

    async def count_created_between(
        self, *, created_after: datetime, created_before: datetime
    ) -> int:
        result = await self._session.exec(
            select(sa.func.count(ChatThreadOwner.thread_id)).where(
                ChatThreadOwner.created_at >= created_after,
                ChatThreadOwner.created_at < created_before,
            )
        )
        return result.one()


class PostgresRefreshTokenStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_jti(self, jti: str) -> RefreshToken | None:
        result = await self._session.exec(select(RefreshToken).where(RefreshToken.jti == jti))
        return result.first()

    async def create(self, *, user_id: int, jti: str, expires_at: datetime) -> RefreshToken:
        token = RefreshToken(user_id=user_id, jti=jti, expires_at=expires_at)
        self._session.add(token)
        await self._session.commit()
        await self._session.refresh(token)
        return token

    async def rotate(self, token: RefreshToken, *, jti: str, expires_at: datetime) -> RefreshToken:
        token.jti = jti
        token.expires_at = expires_at
        token.updated_at = naive_utcnow()
        self._session.add(token)
        await self._session.commit()
        await self._session.refresh(token)
        return token

    async def revoke(self, token: RefreshToken) -> None:
        token.revoked_at = naive_utcnow()
        self._session.add(token)
        await self._session.commit()


class PostgresUploadedFileStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self, *, user_id: int, object_key: str, content_type: str, size_bytes: int
    ) -> UploadedFile:
        uploaded = UploadedFile(
            user_id=user_id, object_key=object_key, content_type=content_type, size_bytes=size_bytes
        )
        self._session.add(uploaded)
        await self._session.commit()
        await self._session.refresh(uploaded)
        return uploaded

    async def get_by_key(self, object_key: str) -> UploadedFile | None:
        result = await self._session.exec(
            select(UploadedFile).where(UploadedFile.object_key == object_key)
        )
        return result.first()


class PostgresEscalationStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save(
        self,
        *,
        tool_domain: str,
        question: str,
        model_chain: list[str],
        thinking_budget_tokens: int,
        reply_schema: str,
        reply_payload: dict,
        thread_id: str | None,
        user_id: int | None,
        request_id: str | None,
    ) -> ToolEscalation:
        escalation = ToolEscalation(
            tool_domain=tool_domain,
            question=question,
            model_chain=model_chain,
            thinking_budget_tokens=thinking_budget_tokens,
            reply_schema=reply_schema,
            reply_payload=reply_payload,
            thread_id=thread_id,
            user_id=user_id,
            request_id=request_id,
        )
        self._session.add(escalation)
        await self._session.commit()
        await self._session.refresh(escalation)
        return escalation

    async def list_pending(
        self, *, tool_domain: str | None = None, limit: int = DEFAULT_PENDING_ESCALATION_LIMIT
    ) -> list[ToolEscalation]:
        stmt = select(ToolEscalation).where(ToolEscalation.promoted_at.is_(None))
        if tool_domain is not None:
            stmt = stmt.where(ToolEscalation.tool_domain == tool_domain)
        result = await self._session.exec(
            stmt.order_by(sa.desc(ToolEscalation.created_at)).limit(limit)
        )
        return list(result.all())

    async def list_all(
        self,
        *,
        status: EscalationStatus | None = None,
        source: str | None = None,
        tool_domain: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[ToolEscalation], bool, int]:
        # Admin listing (any status), newest first. Fetches one extra row to
        # answer `has_more` without a second COUNT(*), same pattern as
        # `PostgresChatThreadStore.list_owners_for_user`; `total` still needs
        # its own COUNT(*) since the +1 trick only bounds the current page.
        filters = []
        if status is not None:
            filters.append(ToolEscalation.status == status)
        if source is not None:
            filters.append(ToolEscalation.source == source)
        if tool_domain is not None:
            filters.append(ToolEscalation.tool_domain == tool_domain)

        count_stmt = select(sa.func.count()).select_from(ToolEscalation)
        for f in filters:
            count_stmt = count_stmt.where(f)
        total = (await self._session.exec(count_stmt)).one()

        stmt = select(ToolEscalation)
        for f in filters:
            stmt = stmt.where(f)
        result = await self._session.exec(
            stmt.order_by(sa.desc(ToolEscalation.created_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit, total

    async def get(self, escalation_id: str) -> ToolEscalation | None:
        return await self._session.get(ToolEscalation, escalation_id)

    async def update(
        self,
        escalation_id: str,
        *,
        name: str | None = None,
        status: EscalationStatus | None = None,
    ) -> ToolEscalation | None:
        # Partial update: only fields explicitly provided are changed. `name`
        # can't be cleared back to NULL through this path (None means
        # "leave as-is"), which is fine — an admin sets a label, never unsets.
        escalation = await self._session.get(ToolEscalation, escalation_id)
        if escalation is None:
            return None
        if name is not None:
            escalation.name = name
        if status is not None:
            escalation.status = status
        self._session.add(escalation)
        await self._session.commit()
        await self._session.refresh(escalation)
        return escalation

    async def mark_promoted(self, escalation_id: str) -> ToolEscalation | None:
        escalation = await self._session.get(ToolEscalation, escalation_id)
        if escalation is None:
            return None
        escalation.promoted_at = naive_utcnow()
        self._session.add(escalation)
        await self._session.commit()
        await self._session.refresh(escalation)
        return escalation

    async def delete(self, escalation_id: str) -> bool:
        escalation = await self._session.get(ToolEscalation, escalation_id)
        if escalation is None:
            return False
        await self._session.delete(escalation)
        await self._session.commit()
        return True


class PostgresSemanticCacheStore:
    """Embedding-similarity lookups/writes against `SemanticCacheEntry` —
    its own table, deliberately not `ToolEscalation` (see that model's
    docstring for why sharing one table conflated two different
    lifecycles). Takes an injected session like every other
    `Postgres*Store` here; `PostgresEmbeddingCacheStore` below is the
    self-session-opening wrapper `ai_gateway.cache.SemanticCache` actually
    talks to."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def find_similar(
        self, *, namespace: str, embedding: list[float], threshold: float, limit: int = 500
    ) -> dict[str, Any] | None:
        # Same pgvector-in-Postgres / brute-force-in-SQLite split
        # `PostgresEscalationStore.find_similar` used before this table
        # existed — see git history for the original rationale.
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        if dialect == "postgresql":
            return await self._find_similar_pgvector(
                namespace=namespace, embedding=embedding, threshold=threshold
            )
        return await self._find_similar_in_python(
            namespace=namespace, embedding=embedding, threshold=threshold, limit=limit
        )

    async def _find_similar_pgvector(
        self, *, namespace: str, embedding: list[float], threshold: float
    ) -> dict[str, Any] | None:
        distance = SemanticCacheEntry.embedding.cosine_distance(embedding)
        result = await self._session.exec(
            sa.select(SemanticCacheEntry, distance.label("distance"))
            .outerjoin(ToolEscalation, SemanticCacheEntry.source_ref == ToolEscalation.id)
            .where(
                SemanticCacheEntry.namespace == namespace,
                SemanticCacheEntry.embedding.is_not(None),
                _not_retired_by_escalation(),
            )
            .order_by(distance)
            .limit(1)
        )
        row = result.first()
        if row is None:
            return None
        best, best_distance = row
        if best_distance <= 1 - threshold:
            return {
                "payload": best.payload,
                "entry_id": best.id,
                "similarity": 1 - best_distance,
                "source_ref": best.source_ref,
                "question": best.question,
            }
        return None

    async def _find_similar_in_python(
        self, *, namespace: str, embedding: list[float], threshold: float, limit: int
    ) -> dict[str, Any] | None:
        result = await self._session.exec(
            select(SemanticCacheEntry)
            .outerjoin(ToolEscalation, SemanticCacheEntry.source_ref == ToolEscalation.id)
            .where(
                SemanticCacheEntry.namespace == namespace,
                _not_retired_by_escalation(),
            )
            .order_by(sa.desc(SemanticCacheEntry.created_at))
            .limit(limit)
        )
        best: SemanticCacheEntry | None = None
        best_score = 0.0
        for row in result.all():
            if row.embedding is None:
                continue
            score = cosine_similarity(embedding, row.embedding)
            if score > best_score:
                best_score, best = score, row
        if best is not None and best_score >= threshold:
            return {
                "payload": best.payload,
                "entry_id": best.id,
                "similarity": best_score,
                "source_ref": best.source_ref,
                "question": best.question,
            }
        return None

    async def save(
        self,
        *,
        namespace: str,
        embedding: list[float] | None,
        payload: dict[str, Any],
        source_ref: str | None = None,
        question: str | None = None,
    ) -> None:
        entry = SemanticCacheEntry(
            namespace=namespace,
            embedding=embedding,
            payload=payload,
            source_ref=source_ref,
            question=question,
        )
        self._session.add(entry)
        await self._session.commit()

    async def delete_by_ref(self, source_ref: str) -> None:
        result = await self._session.exec(
            select(SemanticCacheEntry).where(SemanticCacheEntry.source_ref == source_ref)
        )
        for row in result.all():
            await self._session.delete(row)
        await self._session.commit()

    async def list_entries(
        self, *, namespace: str | None, limit: int, offset: int
    ) -> tuple[Sequence[SemanticCacheEntry], bool, int]:
        # Admin browse (any namespace unless filtered), newest first. Same
        # fetch-one-extra `has_more` trick as `PostgresEscalationStore.list_all`;
        # `total` still needs its own COUNT(*).
        count_stmt = select(sa.func.count()).select_from(SemanticCacheEntry)
        if namespace is not None:
            count_stmt = count_stmt.where(SemanticCacheEntry.namespace == namespace)
        total = (await self._session.exec(count_stmt)).one()

        stmt = select(SemanticCacheEntry)
        if namespace is not None:
            stmt = stmt.where(SemanticCacheEntry.namespace == namespace)
        result = await self._session.exec(
            stmt.order_by(sa.desc(SemanticCacheEntry.created_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit, total

    async def get_entry(self, entry_id: str) -> SemanticCacheEntry | None:
        return await self._session.get(SemanticCacheEntry, entry_id)

    async def delete_entry(self, entry_id: str) -> bool:
        entry = await self._session.get(SemanticCacheEntry, entry_id)
        if entry is None:
            return False
        await self._session.delete(entry)
        await self._session.commit()
        return True

    async def clear_all(self, *, namespace: str | None) -> int:
        stmt = select(SemanticCacheEntry)
        if namespace is not None:
            stmt = stmt.where(SemanticCacheEntry.namespace == namespace)
        result = await self._session.exec(stmt)
        rows = result.all()
        for row in rows:
            await self._session.delete(row)
        await self._session.commit()
        return len(rows)


class PostgresEmbeddingCacheStore:
    """`storages.interface.EmbeddingCacheStore` backed by
    `PostgresSemanticCacheStore`. Opens its own session per call rather than
    taking one injected — called deep in a tool-execution path
    (`tools.escalation.agent`) with no ambient request-scoped session to
    inject, same reasoning as `storages.providers.get_escalation_store`.
    Best-effort: a lookup/save/invalidate failure degrades to a no-op,
    never an error surfaced to the caller."""

    async def find_similar(
        self, *, namespace: str, embedding: list[float] | None, threshold: float
    ) -> dict[str, Any] | None:
        try:
            async with new_session_factory()() as session:
                return await PostgresSemanticCacheStore(session).find_similar(
                    namespace=namespace, embedding=embedding, threshold=threshold
                )
        except Exception as exc:  # noqa: BLE001 — best-effort, caller just misses
            logger.warning("PostgresEmbeddingCacheStore: reuse lookup failed: %s", exc)
            return None

    async def save(
        self,
        *,
        namespace: str,
        embedding: list[float] | None,
        payload: dict[str, Any],
        source_ref: str | None = None,
        question: str | None = None,
    ) -> None:
        try:
            async with new_session_factory()() as session:
                await PostgresSemanticCacheStore(session).save(
                    namespace=namespace,
                    embedding=embedding,
                    payload=payload,
                    source_ref=source_ref,
                    question=question,
                )
        except Exception as exc:  # noqa: BLE001 — persistence is best-effort, never blocks the reply
            logger.warning("PostgresEmbeddingCacheStore: persistence failed: %s", exc)

    async def delete_by_ref(self, source_ref: str) -> None:
        try:
            async with new_session_factory()() as session:
                await PostgresSemanticCacheStore(session).delete_by_ref(source_ref)
        except Exception as exc:  # noqa: BLE001 — best-effort, never blocks the caller
            logger.warning("PostgresEmbeddingCacheStore: cache invalidation failed: %s", exc)

    async def list_entries(
        self, *, namespace: str | None, limit: int, offset: int
    ) -> tuple[Sequence[SemanticCacheEntry], bool, int]:
        # Not used by the runtime cache path (best-effort swallowing would
        # hide admin-facing errors) — `/admin` talks to a request-scoped
        # `PostgresSemanticCacheStore` directly (`storages.providers.
        # get_embedding_cache_store_dep`). Implemented here only to satisfy
        # `EmbeddingCacheStore` in full.
        async with new_session_factory()() as session:
            return await PostgresSemanticCacheStore(session).list_entries(
                namespace=namespace, limit=limit, offset=offset
            )

    async def get_entry(self, entry_id: str) -> SemanticCacheEntry | None:
        async with new_session_factory()() as session:
            return await PostgresSemanticCacheStore(session).get_entry(entry_id)

    async def delete_entry(self, entry_id: str) -> bool:
        async with new_session_factory()() as session:
            return await PostgresSemanticCacheStore(session).delete_entry(entry_id)

    async def clear_all(self, *, namespace: str | None) -> int:
        async with new_session_factory()() as session:
            return await PostgresSemanticCacheStore(session).clear_all(namespace=namespace)


class PostgresToolCatalogStore:
    """`storages.interface.ToolCatalogStore` over the `ai_tools` table. Takes
    an injected session like the other `Postgres*Store` classes here; the
    self-session-opening wrapper the tool-router/sync path talks to is
    `storages.providers.get_tool_catalog_store` (an async context manager,
    same reasoning as `get_escalation_store`)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def retrieve(
        self,
        *,
        domain_id: str,
        embedding: list[float] | None,
        limit: int,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[str]:
        # No query embedding (embedding model unavailable) → the router
        # can't rank, so it degrades to "no retrieval" and the caller falls
        # back, rather than returning an arbitrary unranked slice.
        # `metadata_filter` is accepted for the deferred ACL layer but not
        # yet applied — see `AiTool`/`ToolCatalogStore`.
        if embedding is None:
            return []
        # Same pgvector-in-Postgres / brute-force-in-SQLite split as
        # `PostgresSemanticCacheStore.find_similar`.
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        if dialect == "postgresql":
            return await self._retrieve_pgvector(
                domain_id=domain_id, embedding=embedding, limit=limit
            )
        return await self._retrieve_in_python(domain_id=domain_id, embedding=embedding, limit=limit)

    async def _retrieve_pgvector(
        self, *, domain_id: str, embedding: list[float], limit: int
    ) -> list[str]:
        # Rank each tool by the MIN cosine distance (= MAX similarity) across
        # its exemplars, so a tool wins on its single closest example query
        # rather than an averaged-out description vector. `sa.select` (not
        # sqlmodel's) since we project columns + an aggregate, not whole rows.
        dist = sa.func.min(AiToolExemplar.embedding.cosine_distance(embedding)).label("dist")
        result = await self._session.exec(
            sa.select(AiToolExemplar.tool_name, dist)
            .join(AiTool, AiTool.name == AiToolExemplar.tool_name)
            .where(
                AiToolExemplar.domain_id == domain_id,
                AiToolExemplar.embedding.is_not(None),
                AiTool.enabled.is_(True),
            )
            .group_by(AiToolExemplar.tool_name)
            .order_by(dist)
            .limit(limit)
        )
        return [row.tool_name for row in result.all()]

    async def _retrieve_in_python(
        self, *, domain_id: str, embedding: list[float], limit: int
    ) -> list[str]:
        enabled_result = await self._session.exec(
            select(AiTool.name).where(AiTool.enabled.is_(True))
        )
        enabled_names = set(enabled_result.all())
        result = await self._session.exec(
            select(AiToolExemplar).where(AiToolExemplar.domain_id == domain_id)
        )
        best: dict[str, float] = {}
        for row in result.all():
            if row.embedding is None or row.tool_name not in enabled_names:
                continue
            sim = cosine_similarity(embedding, row.embedding)
            if row.tool_name not in best or sim > best[row.tool_name]:
                best[row.tool_name] = sim
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        return [name for name, _ in ranked[:limit]]

    async def list_tools(
        self,
        *,
        domain_id: str | None = None,
        search: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[AiTool], bool, int]:
        # Same limit+1 pagination trick as `PostgresEscalationStore.list_all`.
        # `.ilike` is dialect-agnostic (compiles to `lower(...) LIKE lower(...)`
        # on SQLite).
        filters = []
        if domain_id is not None:
            filters.append(AiTool.domain_id == domain_id)
        if search is not None:
            pattern = f"%{search}%"
            filters.append(sa.or_(AiTool.name.ilike(pattern), AiTool.description.ilike(pattern)))

        count_stmt = select(sa.func.count()).select_from(AiTool)
        for f in filters:
            count_stmt = count_stmt.where(f)
        total = (await self._session.exec(count_stmt)).one()

        stmt = select(AiTool)
        for f in filters:
            stmt = stmt.where(f)
        result = await self._session.exec(
            stmt.order_by(sa.desc(AiTool.created_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit, total

    async def get_tool(self, name: str) -> AiTool | None:
        result = await self._session.exec(select(AiTool).where(AiTool.name == name))
        return result.first()

    async def set_enabled(self, name: str, enabled: bool) -> AiTool | None:
        row = await self.get_tool(name)
        if row is None:
            return None
        row.enabled = enabled
        row.updated_at = naive_utcnow()
        self._session.add(row)
        await self._session.commit()
        await self._session.refresh(row)
        return row

    async def exemplars_for_tool(self, tool_name: str) -> Sequence[AiToolExemplar]:
        result = await self._session.exec(
            select(AiToolExemplar).where(AiToolExemplar.tool_name == tool_name)
        )
        return list(result.all())

    async def get_content_hashes(self) -> dict[str, str]:
        result = await self._session.exec(select(AiTool))
        return {row.name: row.content_hash for row in result.all()}

    async def upsert(
        self,
        *,
        name: str,
        domain_id: str,
        description: str,
        schema_json: dict[str, Any],
        content_hash: str = "",
        tool_metadata: dict[str, Any] | None = None,
    ) -> None:
        result = await self._session.exec(select(AiTool).where(AiTool.name == name))
        row = result.first()
        if row is None:
            self._session.add(
                AiTool(
                    name=name,
                    domain_id=domain_id,
                    description=description,
                    tool_schema=schema_json,
                    content_hash=content_hash,
                    tool_metadata=tool_metadata or {},
                )
            )
        else:
            row.domain_id = domain_id
            row.description = description
            row.tool_schema = schema_json
            row.content_hash = content_hash
            if tool_metadata is not None:
                row.tool_metadata = tool_metadata
            row.updated_at = naive_utcnow()
            self._session.add(row)
        await self._session.commit()

    async def replace_exemplars(
        self, *, tool_name: str, domain_id: str, exemplars: Sequence[tuple[str, list[float] | None]]
    ) -> int:
        """Replace all `ai_tool_exemplars` rows for one tool with the given
        `(text, embedding)` pairs (a full rewrite per sync, so edited/removed
        exemplars don't linger). Returns how many got a non-`None` embedding."""
        existing = await self._session.exec(
            select(AiToolExemplar).where(AiToolExemplar.tool_name == tool_name)
        )
        for row in existing.all():
            await self._session.delete(row)
        embedded = 0
        for text, embedding in exemplars:
            if embedding is not None:
                embedded += 1
            self._session.add(
                AiToolExemplar(
                    tool_name=tool_name,
                    domain_id=domain_id,
                    exemplar_text=text,
                    embedding=embedding,
                )
            )
        await self._session.commit()
        return embedded

    async def prune(self, keep_names: Sequence[str]) -> int:
        keep = set(keep_names)
        result = await self._session.exec(select(AiTool))
        deleted = 0
        for row in result.all():
            if row.name not in keep:
                await self._session.delete(row)
                deleted += 1
        # Drop exemplars orphaned by a removed tool, so retrieval never ranks
        # a tool that no longer exists in the registry.
        exemplars = await self._session.exec(select(AiToolExemplar))
        orphaned = 0
        for row in exemplars.all():
            if row.tool_name not in keep:
                await self._session.delete(row)
                orphaned += 1
        if deleted or orphaned:
            await self._session.commit()
        return deleted


class PostgresToolDomainCatalogStore:
    """`storages.interface.ToolDomainCatalogStore` over the `ai_tool_domains`
    table. Takes an injected session like the other `Postgres*Store` classes
    here; the self-session-opening wrapper the tool-router/sync path talks
    to is `storages.providers.get_tool_domain_catalog_store` (an async
    context manager, same reasoning as `get_tool_catalog_store`)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def retrieve(
        self, *, allowed_domain_ids: list[str], embedding: list[float] | None, limit: int
    ) -> list[str]:
        # No query embedding (embedding model unavailable) → the router
        # can't rank, so it degrades to "no candidates" and the caller
        # treats the domain as not found, rather than returning an
        # arbitrary unranked slice.
        if embedding is None or not allowed_domain_ids:
            return []
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        if dialect == "postgresql":
            return await self._retrieve_pgvector(
                allowed_domain_ids=allowed_domain_ids, embedding=embedding, limit=limit
            )
        return await self._retrieve_in_python(
            allowed_domain_ids=allowed_domain_ids, embedding=embedding, limit=limit
        )

    async def _retrieve_pgvector(
        self, *, allowed_domain_ids: list[str], embedding: list[float], limit: int
    ) -> list[str]:
        dist = sa.func.min(AiToolDomainExemplar.embedding.cosine_distance(embedding)).label("dist")
        result = await self._session.exec(
            sa.select(AiToolDomainExemplar.domain_id, dist)
            .join(AiToolDomain, AiToolDomain.id == AiToolDomainExemplar.domain_id)
            .where(
                AiToolDomainExemplar.domain_id.in_(allowed_domain_ids),
                AiToolDomainExemplar.embedding.is_not(None),
                AiToolDomain.enabled.is_(True),
            )
            .group_by(AiToolDomainExemplar.domain_id)
            .order_by(dist)
            .limit(limit)
        )
        return [row.domain_id for row in result.all()]

    async def _retrieve_in_python(
        self, *, allowed_domain_ids: list[str], embedding: list[float], limit: int
    ) -> list[str]:
        enabled_result = await self._session.exec(
            select(AiToolDomain.id).where(AiToolDomain.enabled.is_(True))
        )
        allowed = set(allowed_domain_ids) & set(enabled_result.all())
        result = await self._session.exec(select(AiToolDomainExemplar))
        best: dict[str, float] = {}
        for row in result.all():
            if row.embedding is None or row.domain_id not in allowed:
                continue
            sim = cosine_similarity(embedding, row.embedding)
            if row.domain_id not in best or sim > best[row.domain_id]:
                best[row.domain_id] = sim
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        return [domain_id for domain_id, _ in ranked[:limit]]

    async def upsert(self, *, domain_id: str, description: str) -> None:
        result = await self._session.exec(select(AiToolDomain).where(AiToolDomain.id == domain_id))
        row = result.first()
        if row is None:
            self._session.add(AiToolDomain(id=domain_id, description=description))
        else:
            row.description = description
            row.updated_at = naive_utcnow()
            self._session.add(row)
        await self._session.commit()

    async def replace_exemplars(
        self, *, domain_id: str, exemplars: Sequence[tuple[str, list[float] | None]]
    ) -> int:
        """Replace all `ai_tool_domain_exemplars` rows for one domain with the
        given `(text, embedding)` pairs (full rewrite per sync). Returns how
        many got a non-`None` embedding."""
        existing = await self._session.exec(
            select(AiToolDomainExemplar).where(AiToolDomainExemplar.domain_id == domain_id)
        )
        for row in existing.all():
            await self._session.delete(row)
        embedded = 0
        for text, embedding in exemplars:
            if embedding is not None:
                embedded += 1
            self._session.add(
                AiToolDomainExemplar(domain_id=domain_id, exemplar_text=text, embedding=embedding)
            )
        await self._session.commit()
        return embedded

    async def list_domains(self) -> Sequence[AiToolDomain]:
        result = await self._session.exec(select(AiToolDomain).order_by(AiToolDomain.id))
        return list(result.all())

    async def get_domain(self, domain_id: str) -> AiToolDomain | None:
        result = await self._session.exec(select(AiToolDomain).where(AiToolDomain.id == domain_id))
        return result.first()

    async def set_enabled(self, domain_id: str, enabled: bool) -> AiToolDomain | None:
        row = await self.get_domain(domain_id)
        if row is None:
            return None
        row.enabled = enabled
        row.updated_at = naive_utcnow()
        self._session.add(row)
        await self._session.commit()
        await self._session.refresh(row)
        return row

    async def exemplars_for_domain(self, domain_id: str) -> Sequence[AiToolDomainExemplar]:
        result = await self._session.exec(
            select(AiToolDomainExemplar).where(AiToolDomainExemplar.domain_id == domain_id)
        )
        return list(result.all())

    async def get_catalog_hashes(self) -> dict[str, str]:
        result = await self._session.exec(select(AiToolDomain))
        return {row.id: row.catalog_hash for row in result.all()}

    async def set_catalog_hash(self, domain_id: str, content_hash: str) -> None:
        result = await self._session.exec(select(AiToolDomain).where(AiToolDomain.id == domain_id))
        row = result.first()
        if row is None:
            return
        row.catalog_hash = content_hash
        row.updated_at = naive_utcnow()
        self._session.add(row)
        await self._session.commit()

    async def prune(self, keep_domain_ids: Sequence[str]) -> int:
        keep = set(keep_domain_ids)
        result = await self._session.exec(select(AiToolDomain))
        deleted = 0
        for row in result.all():
            if row.id not in keep:
                await self._session.delete(row)
                deleted += 1
        exemplars = await self._session.exec(select(AiToolDomainExemplar))
        orphaned = 0
        for row in exemplars.all():
            if row.domain_id not in keep:
                await self._session.delete(row)
                orphaned += 1
        if deleted or orphaned:
            await self._session.commit()
        return deleted


def _grade_priority(row_grade: str | None, grade_in: list[str]) -> int:
    """Lower is better. The requested grade itself (last in `grade_in`,
    which the caller built ascending) ranks 0; each grade below it ranks
    one worse; a generic (NULL) row ranks worst of all — mirrors the
    `sa.case` built in `_retrieve_pgvector`."""
    if row_grade is None:
        return len(grade_in)
    return len(grade_in) - 1 - grade_in.index(row_grade)


class PostgresFewShotExampleStore:
    """`storages.interface.FewShotExampleStore` over the `few_shot_examples`
    table. Takes an injected session like the other `Postgres*Store` classes
    here; the self-session-opening wrapper the flow/sync path talks to is
    `storages.providers.get_few_shot_example_store` (an async context
    manager, same reasoning as `get_tool_catalog_store`)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def retrieve(
        self,
        *,
        output_field: ExampleOutputField,
        embedding: list[float] | None,
        limit: int,
        domain_id: str | None = None,
        grade_in: list[str] | None = None,
        school: str | None = None,
    ) -> list[dict[str, Any]]:
        # No query embedding (embedding model unavailable) → can't rank, so
        # degrade to "no examples" rather than an arbitrary unranked slice.
        if embedding is None:
            return []
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        if dialect == "postgresql":
            return await self._retrieve_pgvector(
                output_field=output_field,
                embedding=embedding,
                limit=limit,
                domain_id=domain_id,
                grade_in=grade_in,
                school=school,
            )
        return await self._retrieve_in_python(
            output_field=output_field,
            embedding=embedding,
            limit=limit,
            domain_id=domain_id,
            grade_in=grade_in,
            school=school,
        )

    async def _retrieve_pgvector(
        self,
        *,
        output_field: ExampleOutputField,
        embedding: list[float],
        limit: int,
        domain_id: str | None,
        grade_in: list[str] | None,
        school: str | None,
    ) -> list[dict[str, Any]]:
        column = getattr(FewShotExample, output_field.value)
        dist = FewShotExample.embedding.cosine_distance(embedding).label("dist")
        stmt = sa.select(FewShotExample.question, column, dist).where(
            column.is_not(None), FewShotExample.embedding.is_not(None)
        )
        if domain_id is not None:
            stmt = stmt.where(FewShotExample.domain_id == domain_id)
        # A NULL grade/school is a generic example, not "grade/school
        # unknown" — it matches every value for that dimension rather than
        # only being visible when the caller passes no filter at all.
        # `grade_in` is the already-expanded set of acceptable grade labels
        # (every grade at or below the one requested, ascending) — the
        # caller resolved the ordering, this layer just does a plain
        # membership check for the WHERE clause.
        if grade_in is not None:
            stmt = stmt.where(
                sa.or_(FewShotExample.grade.is_(None), FewShotExample.grade.in_(grade_in))
            )
        if school is not None:
            stmt = stmt.where(
                sa.or_(FewShotExample.school.is_(None), FewShotExample.school == school)
            )
        if grade_in is not None:
            # Primary sort key: how close a row's grade is to the one
            # requested — the requested grade itself (last in `grade_in`)
            # ranks 0 (best), each grade below it ranks one worse, and a
            # generic (NULL) row ranks worst of all, so a grade-10 student
            # sees the grade-10 example before a grade-8 or generic one for
            # the same question, not merely whichever embeds closest.
            # Cosine distance is only the tiebreaker.
            priority = sa.case(
                *[
                    (FewShotExample.grade == label, len(grade_in) - 1 - i)
                    for i, label in enumerate(grade_in)
                ],
                else_=len(grade_in),
            )
            stmt = stmt.order_by(priority, dist)
        else:
            stmt = stmt.order_by(dist)
        result = await self._session.exec(stmt.limit(limit))
        return [
            {"question": row.question, "output": getattr(row, output_field.value)}
            for row in result.all()
        ]

    async def _retrieve_in_python(
        self,
        *,
        output_field: ExampleOutputField,
        embedding: list[float],
        limit: int,
        domain_id: str | None,
        grade_in: list[str] | None,
        school: str | None,
    ) -> list[dict[str, Any]]:
        result = await self._session.exec(select(FewShotExample))
        scored: list[tuple[int, float, FewShotExample]] = []
        for row in result.all():
            output = getattr(row, output_field.value)
            if output is None or row.embedding is None:
                continue
            if domain_id is not None and row.domain_id != domain_id:
                continue
            # A NULL grade/school is generic and matches every requested
            # value for that dimension, same as the pgvector path.
            if grade_in is not None and row.grade is not None and row.grade not in grade_in:
                continue
            if school is not None and row.school is not None and row.school != school:
                continue
            priority = _grade_priority(row.grade, grade_in) if grade_in is not None else 0
            scored.append((priority, cosine_similarity(embedding, row.embedding), row))
        # Ascending priority (0 = requested grade itself), descending
        # similarity as the tiebreaker within the same priority.
        scored.sort(key=lambda item: (item[0], -item[1]))
        return [
            {"question": row.question, "output": getattr(row, output_field.value)}
            for _, _, row in scored[:limit]
        ]

    async def list_examples(
        self,
        *,
        has_hint: bool | None = None,
        has_solution: bool | None = None,
        search: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[FewShotExample], bool, int]:
        filters = []
        if has_hint is not None:
            filters.append(
                FewShotExample.hint_output.is_not(None)
                if has_hint
                else FewShotExample.hint_output.is_(None)
            )
        if has_solution is not None:
            filters.append(
                FewShotExample.solution_output.is_not(None)
                if has_solution
                else FewShotExample.solution_output.is_(None)
            )
        if search is not None:
            pattern = f"%{search}%"
            filters.append(
                sa.or_(FewShotExample.key.ilike(pattern), FewShotExample.question.ilike(pattern))
            )

        count_stmt = select(sa.func.count()).select_from(FewShotExample)
        for f in filters:
            count_stmt = count_stmt.where(f)
        total = (await self._session.exec(count_stmt)).one()

        stmt = select(FewShotExample)
        for f in filters:
            stmt = stmt.where(f)
        result = await self._session.exec(
            stmt.order_by(sa.desc(FewShotExample.created_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit, total

    async def get_example(self, key: str) -> FewShotExample | None:
        result = await self._session.exec(select(FewShotExample).where(FewShotExample.key == key))
        return result.first()

    async def get_content_hashes(self) -> dict[str, str]:
        result = await self._session.exec(select(FewShotExample))
        return {row.key: row.content_hash for row in result.all()}

    async def upsert(
        self,
        *,
        key: str,
        question: str,
        hint_output: dict[str, Any] | None,
        solution_output: dict[str, Any] | None,
        embedding: list[float] | None,
        content_hash: str = "",
        domain_id: str | None = None,
        grade: str | None = None,
        school: str | None = None,
    ) -> None:
        result = await self._session.exec(select(FewShotExample).where(FewShotExample.key == key))
        row = result.first()
        if row is None:
            self._session.add(
                FewShotExample(
                    key=key,
                    question=question,
                    hint_output=hint_output,
                    solution_output=solution_output,
                    embedding=embedding,
                    content_hash=content_hash,
                    domain_id=domain_id,
                    grade=grade,
                    school=school,
                )
            )
        else:
            row.question = question
            row.hint_output = hint_output
            row.solution_output = solution_output
            row.embedding = embedding
            row.content_hash = content_hash
            row.domain_id = domain_id
            row.grade = grade
            row.school = school
            row.updated_at = naive_utcnow()
            self._session.add(row)
        await self._session.commit()

    async def prune(self, keep_keys: Sequence[str]) -> int:
        keep = set(keep_keys)
        result = await self._session.exec(select(FewShotExample))
        deleted = 0
        for row in result.all():
            if row.key not in keep:
                await self._session.delete(row)
                deleted += 1
        if deleted:
            await self._session.commit()
        return deleted


class PostgresSessionStore:
    """`trace_sessions` persistence — see `storages.interface.SessionStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, session: TraceSession) -> TraceSession:
        self._session.add(session)
        await self._session.commit()
        await self._session.refresh(session)
        return session

    async def finish(
        self,
        session_id: str,
        *,
        ended_at: datetime,
        total_cost_usd: float | None,
        total_tokens: int | None,
        span_count: int,
    ) -> None:
        row = await self._session.get(TraceSession, session_id)
        if row is None:
            return
        row.ended_at = ended_at
        row.total_cost_usd = total_cost_usd
        row.total_tokens = total_tokens
        row.span_count = span_count
        self._session.add(row)
        await self._session.commit()

    async def list(
        self,
        *,
        kind: TraceSessionKind | None = None,
        user_id: int | None = None,
        thread_id: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[TraceSession], bool, int]:
        # Newest first; fetch one extra to answer `has_more` without a COUNT(*),
        # same pattern as `PostgresEscalationStore.list_all`; `total` still
        # needs its own COUNT(*).
        filters = []
        if kind is not None:
            filters.append(TraceSession.kind == kind)
        if user_id is not None:
            filters.append(TraceSession.user_id == user_id)
        if thread_id is not None:
            filters.append(TraceSession.thread_id == thread_id)

        count_stmt = select(sa.func.count()).select_from(TraceSession)
        for f in filters:
            count_stmt = count_stmt.where(f)
        total = (await self._session.exec(count_stmt)).one()

        stmt = select(TraceSession)
        for f in filters:
            stmt = stmt.where(f)
        result = await self._session.exec(
            stmt.order_by(sa.desc(TraceSession.started_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit, total

    async def get(self, session_id: str) -> TraceSession | None:
        return await self._session.get(TraceSession, session_id)

    async def stamp_archived(
        self,
        *,
        started_after: datetime,
        started_before: datetime,
        archive_key: str,
        archived_at: datetime,
    ) -> int:
        stmt = (
            sa.update(TraceSession)
            .where(
                TraceSession.started_at >= started_after,
                TraceSession.started_at < started_before,
            )
            .values(archived_at=archived_at, archive_key=archive_key)
        )
        result = await self._session.exec(stmt)
        await self._session.commit()
        return result.rowcount

    async def count_created_between(
        self, *, started_after: datetime, started_before: datetime
    ) -> int:
        result = await self._session.exec(
            select(sa.func.count(TraceSession.id)).where(
                TraceSession.started_at >= started_after,
                TraceSession.started_at < started_before,
            )
        )
        return result.one()


class PostgresJobCheckpointStore:
    """`job_checkpoints` persistence — see `storages.interface.JobCheckpointStore`.
    `claim_daily_run` tries the fresh-claim `INSERT` first (the common case:
    nobody has attempted `run_date` yet) — `JobCheckpoint`'s composite
    `(name, run_date)` primary key makes that insert the atomic claim, a
    concurrent racing insert failing with `IntegrityError` instead of
    silently succeeding twice. Only on that conflict does it fall through
    to the steal path: an `UPDATE ... WHERE completed_at IS NULL AND
    claimed_at < stale_cutoff` is itself atomic the same way (one row
    matches at most one committer), so a stale/orphaned claim can be
    re-claimed without a second unprotected read-then-write."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def claim_daily_run(self, name: str, run_date: date, *, stale_after: timedelta) -> bool:
        now = naive_utcnow()
        self._session.add(JobCheckpoint(name=name, run_date=run_date, claimed_at=now))
        try:
            await self._session.commit()
            return True
        except IntegrityError:
            await self._session.rollback()

        stmt = (
            sa.update(JobCheckpoint)
            .where(
                JobCheckpoint.name == name,
                JobCheckpoint.run_date == run_date,
                JobCheckpoint.completed_at.is_(None),
                JobCheckpoint.claimed_at < now - stale_after,
            )
            .values(claimed_at=now)
        )
        result = await self._session.exec(stmt)
        await self._session.commit()
        return result.rowcount > 0

    async def mark_completed(self, name: str, run_date: date) -> None:
        stmt = (
            sa.update(JobCheckpoint)
            .where(JobCheckpoint.name == name, JobCheckpoint.run_date == run_date)
            .values(completed_at=naive_utcnow())
        )
        await self._session.exec(stmt)
        await self._session.commit()


class PostgresTraceStore:
    """`trace_spans`/`trace_scores` persistence — see
    `storages.interface.TraceStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add_spans(self, spans: Sequence[TraceSpan]) -> None:
        if not spans:
            return
        self._session.add_all(list(spans))
        await self._session.commit()

    async def add_scores(self, scores: Sequence[TraceScore]) -> None:
        if not scores:
            return
        self._session.add_all(list(scores))
        await self._session.commit()

    async def spans_for_session(self, session_id: str) -> Sequence[TraceSpan]:
        result = await self._session.exec(
            select(TraceSpan)
            .where(TraceSpan.session_id == session_id)
            .order_by(TraceSpan.started_at)
        )
        return list(result.all())

    async def scores_for_session(self, session_id: str) -> Sequence[TraceScore]:
        result = await self._session.exec(
            select(TraceScore)
            .where(TraceScore.session_id == session_id)
            .order_by(TraceScore.created_at)
        )
        return list(result.all())

    async def list_spans(
        self,
        *,
        kind: SpanKind | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[TraceSpan], bool]:
        # Newest first; fetch one extra to answer `has_more` without a
        # COUNT(*), same pattern as `PostgresSessionStore.list`. Flat across
        # every session — the Langfuse "Tracing" table is an observation
        # list, not a trace list.
        stmt = select(TraceSpan)
        if kind is not None:
            stmt = stmt.where(TraceSpan.kind == kind)
        result = await self._session.exec(
            stmt.order_by(sa.desc(TraceSpan.started_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit

    async def thread_ids_for_sessions(self, session_ids: Sequence[str]) -> dict[str, str | None]:
        if not session_ids:
            return {}
        result = await self._session.exec(
            select(TraceSession.id, TraceSession.thread_id).where(TraceSession.id.in_(session_ids))
        )
        return dict(result.all())

    async def aggregate_for_sessions(self, session_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not session_ids:
            return {}
        tokens_expr = sa.func.coalesce(TraceSpan.input_tokens, 0) + sa.func.coalesce(
            TraceSpan.output_tokens, 0
        )
        result = await self._session.exec(
            select(
                TraceSpan.session_id,
                sa.func.count(TraceSpan.id),
                sa.func.sum(TraceSpan.cost_usd),
                sa.func.sum(
                    sa.case(
                        (
                            sa.or_(
                                TraceSpan.input_tokens.is_not(None),
                                TraceSpan.output_tokens.is_not(None),
                            ),
                            tokens_expr,
                        ),
                        else_=None,
                    )
                ),
            )
            .where(TraceSpan.session_id.in_(session_ids))
            .group_by(TraceSpan.session_id)
        )
        return {
            session_id: {
                "span_count": span_count,
                "total_cost_usd": total_cost,
                "total_tokens": total_tokens,
            }
            for session_id, span_count, total_cost, total_tokens in result.all()
        }

    async def aggregate_tokens_for_range(
        self, *, started_after: datetime, started_before: datetime
    ) -> dict[str, Any]:
        base = select(
            TraceSpan.model_id,
            TraceSpan.provider,
            sa.func.coalesce(sa.func.sum(TraceSpan.input_tokens), 0),
            sa.func.coalesce(sa.func.sum(TraceSpan.output_tokens), 0),
            sa.func.coalesce(sa.func.sum(TraceSpan.cost_usd), 0.0),
            sa.func.coalesce(sa.func.sum(sa.case((TraceSpan.outcome == "success", 1), else_=0)), 0),
            sa.func.coalesce(sa.func.sum(sa.case((TraceSpan.outcome != "success", 1), else_=0)), 0),
        ).where(
            TraceSpan.started_at >= started_after,
            TraceSpan.started_at < started_before,
            TraceSpan.model_id.is_not(None),
        )
        result = await self._session.exec(base.group_by(TraceSpan.model_id, TraceSpan.provider))
        rows = result.all()

        models = [
            {
                "id": model_id,
                "provider": provider,
                "model": model_id.split(":", 1)[1] if ":" in model_id else model_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "success_calls": success_calls,
                "error_calls": error_calls,
            }
            for model_id, provider, input_tokens, output_tokens, cost_usd, success_calls, error_calls in rows
        ]
        return {
            "total_input_tokens": sum(m["input_tokens"] for m in models),
            "total_output_tokens": sum(m["output_tokens"] for m in models),
            "total_cost_usd": sum(m["cost_usd"] for m in models),
            "models": models,
        }


class PostgresDailyStatStore:
    """`daily_stats` persistence — see `storages.interface.DailyStatStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert(self, stat: DailyStat) -> None:
        existing = await self._session.get(DailyStat, stat.date)
        if existing is None:
            self._session.add(stat)
        else:
            existing.total_input_tokens = stat.total_input_tokens
            existing.total_output_tokens = stat.total_output_tokens
            existing.total_cost_usd = stat.total_cost_usd
            existing.total_threads_created = stat.total_threads_created
            existing.total_sessions_created = stat.total_sessions_created
            existing.models = stat.models
            existing.updated_at = naive_utcnow()
            self._session.add(existing)
        await self._session.commit()

    async def get(self, day: str) -> DailyStat | None:
        return await self._session.get(DailyStat, day)

    async def list_range(self, start_day: str, end_day: str) -> Sequence[DailyStat]:
        result = await self._session.exec(
            select(DailyStat)
            .where(DailyStat.date >= start_day, DailyStat.date <= end_day)
            .order_by(DailyStat.date)
        )
        return result.all()


class PostgresPromptCatalogStore:
    """`prompts` catalog — see `storages.interface.PromptCatalogStore`.
    Mirrors `data/prompts/*.yaml` for a future admin dashboard; never read
    back into a live call (`prompts.loader` reads the files directly)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_content_hashes(self) -> dict[str, str]:
        result = await self._session.exec(select(SyncedPrompt))
        return {row.name: row.content_hash for row in result.all()}

    async def upsert_prompt(self, prompt: SyncedPrompt) -> None:
        result = await self._session.exec(
            select(SyncedPrompt).where(SyncedPrompt.name == prompt.name)
        )
        row = result.first()
        if row is None:
            self._session.add(prompt)
        else:
            if row.content_hash != prompt.content_hash:
                self._session.add(
                    SyncedPromptVersion(
                        prompt_name=row.name,
                        description=row.description,
                        prompt=row.prompt,
                        content_hash=row.content_hash,
                        synced_at=row.synced_at,
                    )
                )
            row.description = prompt.description
            row.prompt = prompt.prompt
            row.content_hash = prompt.content_hash
            row.synced_at = prompt.synced_at
            self._session.add(row)
        await self._session.commit()

    async def list_prompts(self) -> Sequence[SyncedPrompt]:
        result = await self._session.exec(select(SyncedPrompt).order_by(SyncedPrompt.name))
        return list(result.all())

    async def get_prompt(self, name: str) -> SyncedPrompt | None:
        result = await self._session.exec(select(SyncedPrompt).where(SyncedPrompt.name == name))
        return result.first()

    async def list_versions(self, name: str) -> Sequence[SyncedPromptVersion]:
        result = await self._session.exec(
            select(SyncedPromptVersion)
            .where(SyncedPromptVersion.prompt_name == name)
            .order_by(SyncedPromptVersion.archived_at.desc())
        )
        return list(result.all())

    async def prune(self, keep_names: Sequence[str]) -> int:
        keep = set(keep_names)
        result = await self._session.exec(select(SyncedPrompt))
        deleted = 0
        for row in result.all():
            if row.name not in keep:
                await self._session.delete(row)
                deleted += 1
        if deleted:
            await self._session.commit()
        return deleted


class PostgresCriteriaCatalogStore:
    """`criteria` catalog — see `storages.interface.CriteriaCatalogStore`.
    Mirrors `evals.runner.Criterion` for `/admin`'s case detail view; never
    read back into a live call (scoring reads `CODE_CRITERIA`/
    `JUDGE_RUBRICS` directly)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_content_hashes(self) -> dict[str, str]:
        result = await self._session.exec(select(SyncedCriterion))
        return {row.id: row.content_hash for row in result.all()}

    async def upsert_criterion(self, criterion: SyncedCriterion) -> None:
        result = await self._session.exec(
            select(SyncedCriterion).where(SyncedCriterion.id == criterion.id)
        )
        row = result.first()
        if row is None:
            self._session.add(criterion)
        else:
            row.case_type = criterion.case_type
            row.description = criterion.description
            row.threshold = criterion.threshold
            row.content_hash = criterion.content_hash
            row.synced_at = criterion.synced_at
            self._session.add(row)
        await self._session.commit()

    async def list_criteria(self) -> Sequence[SyncedCriterion]:
        result = await self._session.exec(select(SyncedCriterion).order_by(SyncedCriterion.id))
        return list(result.all())

    async def prune(self, keep_ids: Sequence[str]) -> int:
        keep = set(keep_ids)
        result = await self._session.exec(select(SyncedCriterion))
        deleted = 0
        for row in result.all():
            if row.id not in keep:
                await self._session.delete(row)
                deleted += 1
        if deleted:
            await self._session.commit()
        return deleted


class PostgresEvalCatalogStore:
    """`eval_suites`/`eval_cases` catalog — see
    `storages.interface.EvalCatalogStore`. `upsert_suite` replaces a suite's
    cases wholesale on a content change (the suite is small and source-owned,
    so a delete-then-insert is simpler and safe than a per-case diff)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_suite(self, suite: EvalSuite, cases: Sequence[EvalCaseRow]) -> None:
        existing = (
            await self._session.exec(select(EvalSuite).where(EvalSuite.name == suite.name))
        ).first()
        if existing is not None and existing.content_hash == suite.content_hash:
            return  # unchanged — skip the rewrite (incremental-sync contract)
        if existing is not None:
            old_cases = (
                await self._session.exec(
                    select(EvalCaseRow).where(EvalCaseRow.suite_id == existing.id)
                )
            ).all()
            for row in old_cases:
                await self._session.delete(row)
            existing.description = suite.description
            existing.content_hash = suite.content_hash
            existing.synced_at = suite.synced_at
            self._session.add(existing)
            suite_id = existing.id
        else:
            self._session.add(suite)
            suite_id = suite.id
        # Flush the suite row before the case rows: without a `relationship()`
        # between EvalSuite/EvalCaseRow, the ORM doesn't order same-flush
        # inserts by FK dependency, so an unflushed suite can insert after its
        # cases and trip the FK constraint.
        await self._session.flush()
        for case in cases:
            case.suite_id = suite_id
            self._session.add(case)
        await self._session.commit()

    async def create_suite(self, suite: EvalSuite, cases: Sequence[EvalCaseRow]) -> None:
        self._session.add(suite)
        await self._session.flush()  # FK dependency — see upsert_suite's comment
        for case in cases:
            case.suite_id = suite.id
            self._session.add(case)
        await self._session.commit()

    async def delete_suite(self, suite_id: str) -> bool:
        suite = await self._session.get(EvalSuite, suite_id)
        if suite is None:
            return False
        old_cases = (
            await self._session.exec(select(EvalCaseRow).where(EvalCaseRow.suite_id == suite_id))
        ).all()
        for row in old_cases:
            await self._session.delete(row)
        await self._session.delete(suite)
        await self._session.commit()
        return True

    async def list_suites(self) -> Sequence[EvalSuite]:
        result = await self._session.exec(select(EvalSuite).order_by(EvalSuite.name))
        return list(result.all())

    async def get_suite(self, suite_id: str) -> EvalSuite | None:
        return await self._session.get(EvalSuite, suite_id)

    async def cases_for_suite(self, suite_id: str) -> Sequence[EvalCaseRow]:
        result = await self._session.exec(
            select(EvalCaseRow)
            .where(EvalCaseRow.suite_id == suite_id)
            .order_by(EvalCaseRow.case_id)
        )
        return list(result.all())


class PostgresEvalRunStore:
    """`eval_runs`/`eval_case_results` persistence — see
    `storages.interface.EvalRunStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_run(self, run: EvalRun) -> EvalRun:
        self._session.add(run)
        await self._session.commit()
        await self._session.refresh(run)
        return run

    async def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        passed_count: int,
        total_count: int,
        criterion_means: dict[str, float],
        ended_at: datetime,
    ) -> None:
        run = await self._session.get(EvalRun, run_id)
        if run is None:
            return
        run.status = status
        run.passed_count = passed_count
        run.total_count = total_count
        run.criterion_means = criterion_means
        run.ended_at = ended_at
        self._session.add(run)
        await self._session.commit()

    async def add_result(self, result: EvalCaseResult) -> None:
        # Idempotent on (run_id, case_id) — a Celery case task redelivered
        # after a worker crash (task_acks_late) must overwrite the existing
        # row, not violate the unique constraint or duplicate it.
        existing = (
            await self._session.exec(
                select(EvalCaseResult).where(
                    EvalCaseResult.run_id == result.run_id,
                    EvalCaseResult.case_id == result.case_id,
                )
            )
        ).first()
        if existing is not None:
            for field in (
                "session_id",
                "passed",
                "scores",
                "provider",
                "model",
                "duration_ms",
                "notes",
            ):
                setattr(existing, field, getattr(result, field))
            self._session.add(existing)
        else:
            self._session.add(result)
        await self._session.commit()

    async def list_runs(
        self, *, suite_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[EvalRun], bool]:
        stmt = select(EvalRun)
        if suite_id is not None:
            stmt = stmt.where(EvalRun.suite_id == suite_id)
        result = await self._session.exec(
            stmt.order_by(sa.desc(EvalRun.started_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit

    async def get_run(self, run_id: str) -> EvalRun | None:
        return await self._session.get(EvalRun, run_id)

    async def list_runs_with_suite_name(
        self, *, suite_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[tuple[EvalRun, str | None]], bool, int]:
        count_stmt = select(sa.func.count()).select_from(EvalRun)
        if suite_id is not None:
            count_stmt = count_stmt.where(EvalRun.suite_id == suite_id)
        total = (await self._session.exec(count_stmt)).one()

        stmt = select(EvalRun, EvalSuite.name).join(
            EvalSuite, EvalRun.suite_id == EvalSuite.id, isouter=True
        )
        if suite_id is not None:
            stmt = stmt.where(EvalRun.suite_id == suite_id)
        result = await self._session.exec(
            stmt.order_by(sa.desc(EvalRun.started_at)).limit(limit + 1).offset(offset)
        )
        rows = list(result.all())
        return rows[:limit], len(rows) > limit, total

    async def get_run_with_suite_name(self, run_id: str) -> tuple[EvalRun, str | None] | None:
        result = await self._session.exec(
            select(EvalRun, EvalSuite.name)
            .join(EvalSuite, EvalRun.suite_id == EvalSuite.id, isouter=True)
            .where(EvalRun.id == run_id)
        )
        return result.first()

    async def results_for_run(self, run_id: str) -> Sequence[EvalCaseResult]:
        result = await self._session.exec(
            select(EvalCaseResult)
            .where(EvalCaseResult.run_id == run_id)
            .order_by(EvalCaseResult.case_id)
        )
        return list(result.all())

    async def case_statuses_for_suite(self, suite_id: str) -> SuiteCaseStatuses:
        # Walked in Python (not `DISTINCT ON`, which is Postgres-only) to stay
        # portable with the in-memory SQLite engine the test suite runs against.
        result = await self._session.exec(
            select(EvalCaseResult, EvalRun)
            .join(EvalRun, EvalCaseResult.run_id == EvalRun.id)
            .where(EvalRun.suite_id == suite_id)
            .order_by(sa.desc(EvalRun.started_at))
        )
        by_case_id: dict[str, EvalCaseStatus] = {}
        for case_result, run in result.all():
            # Skip pending placeholders (`passed=None`, written the instant a
            # case's session opens — see `evals.tasks._mark_case_running`):
            # `latest_result`/its run's `started_at` below must reflect the
            # case's last *completed* result, or the in-progress comparison
            # against `running_case_started_at`/`universal_running_since`
            # (both keyed on that same still-running run) collapses to
            # comparing a timestamp against itself.
            if case_result.passed is None:
                continue
            by_case_id.setdefault(
                case_result.case_id, EvalCaseStatus(latest_result=case_result, latest_run=run)
            )

        running = (
            await self._session.exec(
                select(EvalRun).where(EvalRun.suite_id == suite_id, EvalRun.status == "RUNNING")
            )
        ).all()
        # Keyed by started_at, not a flat bool/set — see SuiteCaseStatuses's
        # docstring for why: a case is only "in progress" if the covering
        # RUNNING run started after that case's own latest result.
        universal_running_since: datetime | None = None
        running_case_started_at: dict[str, datetime] = {}
        for run in running:
            if run.case_ids is None:
                if universal_running_since is None or run.started_at > universal_running_since:
                    universal_running_since = run.started_at
                continue
            for case_id in run.case_ids:
                existing = running_case_started_at.get(case_id)
                if existing is None or run.started_at > existing:
                    running_case_started_at[case_id] = run.started_at

        return SuiteCaseStatuses(
            by_case_id=by_case_id,
            universal_running_since=universal_running_since,
            running_case_started_at=running_case_started_at,
        )

    async def history_for_case(
        self, suite_id: str, case_id: str
    ) -> Sequence[tuple[EvalRun, EvalCaseResult | None]]:
        result = await self._session.exec(
            select(EvalRun, EvalCaseResult)
            .join(EvalCaseResult, EvalCaseResult.run_id == EvalRun.id)
            .where(EvalRun.suite_id == suite_id, EvalCaseResult.case_id == case_id)
            .order_by(sa.desc(EvalRun.started_at))
        )
        pairs: list[tuple[EvalRun, EvalCaseResult | None]] = list(result.all())

        # A run that's still RUNNING and hasn't scored this case yet has no
        # EvalCaseResult row at all, so the join above can't surface it —
        # without this, a just-triggered run is invisible until its first
        # case finishes. Add it as a pending (result=None) entry instead.
        scored_run_ids = {run.id for run, _ in pairs}
        running = (
            await self._session.exec(
                select(EvalRun).where(EvalRun.suite_id == suite_id, EvalRun.status == "RUNNING")
            )
        ).all()
        for run in running:
            if run.id in scored_run_ids:
                continue
            if run.case_ids is not None and case_id not in run.case_ids:
                continue
            pairs.append((run, None))

        pairs.sort(key=lambda pair: pair[0].started_at, reverse=True)
        return pairs
