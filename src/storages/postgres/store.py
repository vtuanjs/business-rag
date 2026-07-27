"""SQLModel/asyncpg-backed implementation of the `storages.interface`
contracts. Depends on an injected `AsyncSession` — never constructs its own
engine/session, so callers (and tests) control the session's lifetime and
backend (see `storages.providers.get_user_store`, `tests/conftest.py`) —
except `PostgresEmbeddingCacheStore` below, a deliberate exception:
called deep in a tool-execution path with no ambient request-scoped
session to inject.
"""

import logging
import re
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta
from typing import Any, Sequence

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from pkg.utils import cosine_similarity, naive_utcnow, uuid7
from storages.postgres.models import (
    AiTool,
    AiToolExemplar,
    AiToolDomain,
    AiToolDomainExemplar,
    ChatMessageFeedback,
    ChatThreadOwner,
    Chunk,
    ChunkArtifact,
    ChunkEntity,
    DailyStat,
    Document,
    DocumentAcl,
    DocumentAclPrincipalType,
    DocumentFile,
    DriftReport,
    Entity,
    EntityAlias,
    EntityRelation,
    Experiment,
    ExperimentAssignment,
    ExperimentStatus,
    FeedbackRating,
    Figure,
    FineTuneJob,
    FineTuneJobStatus,
    IngestionJob,
    IngestionJobState,
    LlmUsage,
    JobCheckpoint,
    EvalCaseResult,
    EvalCaseRow,
    EvalCaseStatus,
    EvalRun,
    EvalSuite,
    RefreshToken,
    TrainingExample,
    TrainingExampleStatus,
    RetrievalEvalCaseResult,
    RetrievalEvalCaseRow,
    RetrievalEvalRun,
    RetrievalEvalSuite,
    SemanticCacheEntry,
    SuiteCaseStatuses,
    SyncedCriterion,
    SyncedPrompt,
    SyncedPromptVersion,
    TraceScore,
    TraceSession,
    TraceSessionKind,
    UploadedFile,
    User,
)
from storages.postgres.session import new_session_factory

logger = logging.getLogger(__name__)

# Score floor (`EntityStore.graph_search`) for a chunk reached only through a
# hop-expanded neighbour entity rather than a directly query-matched seed —
# below any real seed similarity (which is 1 - cosine_distance ∈ [0, 2]) so a
# directly-matched chunk always outranks a purely-expanded one, but positive so
# expanded chunks still rank among themselves and enter RRF fusion.
_GRAPH_EXPANSION_FLOOR = 0.0

# Fuzzy cross-document bridge (`EntityStore._fuzzy_alias_entity_ids`): how many
# nearest entities to consider per frontier node before the similarity
# threshold filters them. Small — a handful of variants of one entity, not a
# broad neighbourhood.
_FUZZY_ALIAS_PER_ENTITY = 5

# `EntityStore.search_entities`: splits a raw search query into `tsquery`
# tokens. Strips everything but letters/digits/underscore so user input can
# never contain a tsquery operator (`&`, `|`, `:`, `(`...) — a malformed
# tsquery raises a Postgres syntax error, not a security issue (bound
# parameter, not raw SQL), but there's no reason to let free-form input hit
# that error path at all.
_TSQUERY_TOKEN_SPLIT = re.compile(r"[^\w]+", re.UNICODE)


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


class PostgresChatFeedbackStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_feedback(
        self,
        *,
        thread_id: str,
        message_index: int,
        rating: FeedbackRating,
        comment: str | None,
        created_by: int,
    ) -> ChatMessageFeedback:
        result = await self._session.exec(
            select(ChatMessageFeedback).where(
                ChatMessageFeedback.thread_id == thread_id,
                ChatMessageFeedback.message_index == message_index,
                ChatMessageFeedback.created_by == created_by,
            )
        )
        existing = result.first()
        if existing is not None:
            existing.rating = rating
            existing.comment = comment
            existing.updated_at = naive_utcnow()
            self._session.add(existing)
            await self._session.commit()
            await self._session.refresh(existing)
            return existing
        feedback = ChatMessageFeedback(
            thread_id=thread_id,
            message_index=message_index,
            rating=rating,
            comment=comment,
            created_by=created_by,
        )
        self._session.add(feedback)
        await self._session.commit()
        await self._session.refresh(feedback)
        return feedback

    async def list_recent(
        self, *, created_after: datetime | None = None, limit: int
    ) -> Sequence[ChatMessageFeedback]:
        stmt = select(ChatMessageFeedback)
        if created_after is not None:
            stmt = stmt.where(ChatMessageFeedback.created_at >= created_after)
        result = await self._session.exec(
            stmt.order_by(sa.desc(ChatMessageFeedback.created_at)).limit(limit)
        )
        return result.all()

    async def counts_by_rating(
        self, *, created_after: datetime, created_before: datetime
    ) -> dict[str, int]:
        result = await self._session.exec(
            select(ChatMessageFeedback.rating, sa.func.count(ChatMessageFeedback.id))
            .where(
                ChatMessageFeedback.created_at >= created_after,
                ChatMessageFeedback.created_at < created_before,
            )
            .group_by(ChatMessageFeedback.rating)
        )
        counts = {FeedbackRating.UP.value: 0, FeedbackRating.DOWN.value: 0}
        for rating, count in result.all():
            counts[str(rating)] = int(count)
        return counts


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

    async def delete_by_key(self, object_key: str) -> None:
        uploaded = await self.get_by_key(object_key)
        if uploaded is None:
            return
        await self._session.delete(uploaded)
        await self._session.commit()


class PostgresSemanticCacheStore:
    """Embedding-similarity lookups/writes against `SemanticCacheEntry`.
    Takes an injected session like every other `Postgres*Store` here;
    `PostgresEmbeddingCacheStore` below is the self-session-opening wrapper
    `ai_gateway.cache.SemanticCache` actually talks to."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def find_similar(
        self, *, namespace: str, embedding: list[float], threshold: float, limit: int = 500
    ) -> dict[str, Any] | None:
        # Same pgvector-in-Postgres / brute-force-in-SQLite split used
        # throughout this file.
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
            .where(
                SemanticCacheEntry.namespace == namespace,
                SemanticCacheEntry.embedding.is_not(None),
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
            .where(SemanticCacheEntry.namespace == namespace)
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
    taking one injected — called deep in a tool-execution path with no
    ambient request-scoped session to inject. Best-effort: a lookup/save/invalidate failure degrades to a no-op,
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
    `storages.providers.get_tool_catalog_store` (an async context manager)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def retrieve(
        self,
        *,
        domain_id: str,
        embedding: list[float] | None,
        limit: int,
    ) -> list[str]:
        # No query embedding (embedding model unavailable) → the router
        # can't rank, so it degrades to "no retrieval" and the caller falls
        # back, rather than returning an arbitrary unranked slice.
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

    async def enabled_domain_ids(self, allowed_domain_ids: Sequence[str]) -> list[str]:
        result = await self._session.exec(
            select(AiToolDomain.id)
            .where(AiToolDomain.id.in_(list(allowed_domain_ids)), AiToolDomain.enabled.is_(True))
            .order_by(AiToolDomain.id)
        )
        return list(result.all())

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


def _principal_filter(
    principal_ids: Sequence[tuple[str, str]] | None,
) -> Any:
    """Builds the ACL predicate for `ChunkStore.dense_search`/`sparse_search`:
    `None` returns `None` (caller skips the join/filter entirely — an
    internal/unscoped call); any list, including `[]`, fails closed via an
    `EXISTS` against `document_acl` — a document with zero matching ACL rows
    is excluded even when the caller passed a non-empty principal list that
    just didn't match anything."""
    if principal_ids is None:
        return None
    ors = [
        sa.and_(DocumentAcl.principal_type == ptype, DocumentAcl.principal_id == pid)
        for ptype, pid in principal_ids
    ]
    exists = (
        sa.select(DocumentAcl.id)
        .where(DocumentAcl.document_id == Document.id, sa.or_(*ors) if ors else sa.false())
        .exists()
    )
    return exists


def _not_superseded_filter() -> Any:
    """Excludes chunks whose `DocumentFile` has been superseded — the
    retrieval half of `DocumentFile.superseded_by_id`. Correlated `EXISTS`
    rather than a join (mirroring `_principal_filter`) so it composes with
    whatever joins the caller already has and can't duplicate rows.

    Unlike the ACL filter this fails *open*: a chunk with a NULL
    `document_file_id` (ingested before the multi-file split) matches no
    `document_files` row, so `NOT EXISTS` keeps it. That's deliberate — a
    legacy chunk was never superseded by anything, and silently dropping
    every pre-split chunk from retrieval would be a far worse failure than
    retrieving one that nobody has marked stale."""
    superseded = (
        sa.select(DocumentFile.id)
        .where(
            DocumentFile.id == Chunk.document_file_id,
            DocumentFile.superseded_by_id.is_not(None),
        )
        .exists()
    )
    return ~superseded


class PostgresDocumentStore:
    """`storages.interface.DocumentStore` over the `documents` table."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, document: Document) -> Document:
        # A `Document` is a container now — it has no per-file identity to
        # dedup on (`source_uri` lives on `DocumentFile`), so container
        # creation is a plain insert, one per upload request.
        self._session.add(document)
        await self._session.commit()
        await self._session.refresh(document)
        return document

    async def get(self, document_id: str) -> Document | None:
        return await self._session.get(Document, document_id)

    async def list_documents(
        self, *, collection_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[Document], bool, int]:
        filters = []
        if collection_id is not None:
            filters.append(Document.collection_id == collection_id)

        count_stmt = select(sa.func.count()).select_from(Document)
        for f in filters:
            count_stmt = count_stmt.where(f)
        total = (await self._session.exec(count_stmt)).one()

        stmt = select(Document)
        for f in filters:
            stmt = stmt.where(f)
        result = await self._session.exec(
            stmt.order_by(sa.desc(Document.created_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit, total

    async def set_status(
        self, document_id: str, *, status: str, page_count: int | None = None
    ) -> Document | None:
        document = await self._session.get(Document, document_id)
        if document is None:
            return None
        document.status = status
        if page_count is not None:
            document.page_count = page_count
        document.updated_at = naive_utcnow()
        self._session.add(document)
        await self._session.commit()
        await self._session.refresh(document)
        return document

    async def rename(self, document_id: str, title: str) -> Document | None:
        document = await self._session.get(Document, document_id)
        if document is None:
            return None
        document.title = title
        document.updated_at = naive_utcnow()
        self._session.add(document)
        await self._session.commit()
        await self._session.refresh(document)
        return document

    async def delete(self, document_id: str) -> bool:
        document = await self._session.get(Document, document_id)
        if document is None:
            return False
        # No DB-level cascade (`ondelete=`) on these FKs — delete every child
        # row explicitly, in FK-dependency order, as bulk statements so the
        # ordering is this execution order (the ORM unit-of-work has no
        # `relationship()` between these tables to infer it from, and would
        # otherwise emit a parent delete first and trip the constraint — same
        # reasoning as `PostgresDocumentFileStore.delete_with_children`).
        # `chunk_entities` references both chunks and entities, so it goes
        # first; `entity_relations` references entities; every child
        # references `documents`, and chunks/figures/jobs also reference
        # `document_files`, so `document_files` is deleted last of the children.
        for model in (
            ChunkEntity,
            EntityRelation,
            Entity,
            Chunk,
            Figure,
            IngestionJob,
            DocumentAcl,
            DocumentFile,
        ):
            await self._session.exec(sa.delete(model).where(model.document_id == document_id))
        await self._session.delete(document)
        await self._session.commit()
        return True

    async def grant_acl(
        self, document_id: str, *, principal_type: DocumentAclPrincipalType, principal_id: str
    ) -> DocumentAcl:
        acl = DocumentAcl(
            id=uuid7(),
            document_id=document_id,
            principal_type=principal_type,
            principal_id=principal_id,
        )
        self._session.add(acl)
        await self._session.commit()
        await self._session.refresh(acl)
        return acl

    async def revoke_acl(self, acl_id: str) -> bool:
        acl = await self._session.get(DocumentAcl, acl_id)
        if acl is None:
            return False
        await self._session.delete(acl)
        await self._session.commit()
        return True

    async def list_acl(self, document_id: str) -> Sequence[DocumentAcl]:
        result = await self._session.exec(
            select(DocumentAcl).where(DocumentAcl.document_id == document_id)
        )
        return result.all()


class PostgresDocumentFileStore:
    """`storages.interface.DocumentFileStore` over the `document_files`
    table — the per-file (sub-document) ingestion unit within a `Document`
    container."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, document_file: DocumentFile) -> DocumentFile:
        self._session.add(document_file)
        await self._session.commit()
        await self._session.refresh(document_file)
        return document_file

    async def get(self, document_file_id: str) -> DocumentFile | None:
        return await self._session.get(DocumentFile, document_file_id)

    async def get_by_source_uri(self, source_uri: str) -> DocumentFile | None:
        result = await self._session.exec(
            select(DocumentFile).where(DocumentFile.source_uri == source_uri)
        )
        return result.first()

    async def list_for_document(self, document_id: str) -> Sequence[DocumentFile]:
        result = await self._session.exec(
            select(DocumentFile)
            .where(DocumentFile.document_id == document_id)
            .order_by(DocumentFile.created_at)
        )
        return result.all()

    async def rename(self, document_file_id: str, title: str) -> DocumentFile | None:
        document_file = await self._session.get(DocumentFile, document_file_id)
        if document_file is None:
            return None
        document_file.title = title
        document_file.updated_at = naive_utcnow()
        self._session.add(document_file)
        await self._session.commit()
        await self._session.refresh(document_file)
        return document_file

    async def set_valid_from(
        self, document_file_id: str, valid_from: date | None
    ) -> DocumentFile | None:
        """Sets the file's as-of date. Takes effect on retrieval only once the
        file is re-ingested — the date is embedded into each chunk's
        `context_header`, so the caller is expected to trigger a re-sync
        (`ingestion.sync` will not skip it: `_content_hash` covers this
        field)."""
        document_file = await self._session.get(DocumentFile, document_file_id)
        if document_file is None:
            return None
        document_file.valid_from = valid_from
        document_file.updated_at = naive_utcnow()
        self._session.add(document_file)
        await self._session.commit()
        await self._session.refresh(document_file)
        return document_file

    async def mark_superseded(
        self, document_file_id: str, *, superseded_by_id: str
    ) -> DocumentFile | None:
        """Points a file at its replacement, excluding it from retrieval
        (`_not_superseded_filter`) while retaining its rows. Rejects marking a
        file as superseded by itself, which would silently remove it from
        retrieval with no replacement — the FK can't express that."""
        if document_file_id == superseded_by_id:
            raise ValueError("a document file cannot supersede itself")
        document_file = await self._session.get(DocumentFile, document_file_id)
        if document_file is None:
            return None
        document_file.superseded_by_id = superseded_by_id
        document_file.updated_at = naive_utcnow()
        self._session.add(document_file)
        await self._session.commit()
        await self._session.refresh(document_file)
        return document_file

    async def set_status(
        self,
        document_file_id: str,
        *,
        status: str,
        content_hash: str | None = None,
        page_count: int | None = None,
    ) -> DocumentFile | None:
        document_file = await self._session.get(DocumentFile, document_file_id)
        if document_file is None:
            return None
        document_file.status = status
        if content_hash is not None:
            document_file.content_hash = content_hash
        if page_count is not None:
            document_file.page_count = page_count
        document_file.updated_at = naive_utcnow()
        self._session.add(document_file)
        await self._session.commit()
        await self._session.refresh(document_file)
        return document_file

    async def delete_with_children(self, document_file_id: str) -> bool:
        """Delete one file's derived rows (chunks/figures/entities/relations/
        ingestion jobs, keyed on `document_file_id`) and then the file row —
        leaving sibling files in the same container untouched. No DB-level
        cascade, so each child is deleted explicitly, in FK-dependency order:
        `chunk_entities` (referencing both chunks and entities) first, then
        entity relations (referencing entities) before entities, and every
        child (all referencing `document_files`) before the file row itself.
        Emitted as bulk DELETE statements rather than per-row ORM deletes so
        the ordering is the execution order here — the ORM unit-of-work has no
        `relationship()` between these tables to infer it from, and would
        otherwise emit the parent delete first and trip the FK constraint."""
        document_file = await self._session.get(DocumentFile, document_file_id)
        if document_file is None:
            return False
        for model in (ChunkEntity, EntityRelation, Entity, Chunk, Figure, IngestionJob):
            await self._session.exec(
                sa.delete(model).where(model.document_file_id == document_file_id)
            )
        await self._session.delete(document_file)
        await self._session.commit()
        return True


class PostgresChunkStore:
    """`storages.interface.ChunkStore` over the `chunks` table."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def replace_for_document(self, document_id: str, chunks: Sequence[Chunk]) -> None:
        existing = await self._session.exec(select(Chunk).where(Chunk.document_id == document_id))
        for row in existing.all():
            await self._session.delete(row)
        for chunk in chunks:
            self._session.add(chunk)
        await self._session.commit()

    async def replace_for_document_file(
        self, document_file_id: str, chunks: Sequence[Chunk]
    ) -> None:
        # Scoped to one file so ingesting a sibling file never wipes this
        # file's chunks — the multi-file equivalent of `replace_for_document`.
        existing = await self._session.exec(
            select(Chunk).where(Chunk.document_file_id == document_file_id)
        )
        for row in existing.all():
            await self._session.delete(row)
        for chunk in chunks:
            self._session.add(chunk)
        await self._session.commit()

    async def list_for_document(
        self,
        document_id: str,
        *,
        document_file_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[Sequence[Chunk], int]:
        where = [Chunk.document_id == document_id]
        if document_file_id is not None:
            where.append(Chunk.document_file_id == document_file_id)
        total = await self._session.scalar(
            sa.select(sa.func.count()).select_from(Chunk).where(*where)
        )
        result = await self._session.exec(
            select(Chunk)
            .where(*where)
            .order_by(Chunk.document_file_id, Chunk.ordinal)
            .offset(offset)
            .limit(limit)
        )
        return result.all(), int(total or 0)

    async def dense_search(
        self,
        *,
        embedding: list[float] | None,
        limit: int,
        collection_id: str | None = None,
        principal_ids: Sequence[tuple[str, str]] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if embedding is None:
            return []
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        if dialect == "postgresql":
            return await self._dense_search_pgvector(
                embedding=embedding,
                limit=limit,
                collection_id=collection_id,
                principal_ids=principal_ids,
                document_ids=document_ids,
            )
        return await self._dense_search_in_python(
            embedding=embedding,
            limit=limit,
            collection_id=collection_id,
            principal_ids=principal_ids,
            document_ids=document_ids,
        )

    async def _dense_search_pgvector(
        self,
        *,
        embedding: list[float],
        limit: int,
        collection_id: str | None,
        principal_ids: Sequence[tuple[str, str]] | None,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        dist = Chunk.embedding.cosine_distance(embedding).label("dist")
        stmt = (
            sa.select(Chunk, dist)
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.embedding.is_not(None), _not_superseded_filter())
        )
        if collection_id is not None:
            stmt = stmt.where(Document.collection_id == collection_id)
        if document_ids is not None:
            stmt = stmt.where(Chunk.document_id.in_(document_ids))
        acl_filter = _principal_filter(principal_ids)
        if acl_filter is not None:
            stmt = stmt.where(acl_filter)
        result = await self._session.exec(stmt.order_by(dist).limit(limit))
        return [(row[0], row[1]) for row in result.all()]

    async def _dense_search_in_python(
        self,
        *,
        embedding: list[float],
        limit: int,
        collection_id: str | None,
        principal_ids: Sequence[tuple[str, str]] | None,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        stmt = (
            sa.select(Chunk, Document)
            .join(Document, Document.id == Chunk.document_id)
            .where(_not_superseded_filter())
        )
        if collection_id is not None:
            stmt = stmt.where(Document.collection_id == collection_id)
        if document_ids is not None:
            stmt = stmt.where(Chunk.document_id.in_(document_ids))
        result = await self._session.exec(stmt)
        allowed_doc_ids: set[str] | None = None
        if principal_ids is not None:
            acl_result = await self._session.exec(select(DocumentAcl))
            allowed_doc_ids = {
                row.document_id
                for row in acl_result.all()
                if (row.principal_type, row.principal_id) in set(principal_ids)
            }
        scored: list[tuple[Chunk, float]] = []
        for chunk, document in result.all():
            if chunk.embedding is None:
                continue
            if allowed_doc_ids is not None and document.id not in allowed_doc_ids:
                continue
            scored.append((chunk, cosine_similarity(embedding, chunk.embedding)))
        # Sorted by distance (lower = closer), matching the pgvector path's
        # ordering — similarity is converted to a "distance" via 1-sim.
        scored.sort(key=lambda item: 1 - item[1])
        return [(chunk, 1 - sim) for chunk, sim in scored[:limit]]

    async def sparse_search(
        self,
        *,
        query: str,
        limit: int,
        collection_id: str | None = None,
        principal_ids: Sequence[tuple[str, str]] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        if dialect != "postgresql":
            raise NotImplementedError("sparse_search requires Postgres full-text search")
        tsquery = sa.func.websearch_to_tsquery("english", query)
        rank = sa.func.ts_rank(sa.column("tsv"), tsquery).label("rank")
        stmt = (
            sa.select(Chunk, rank)
            .join(Document, Document.id == Chunk.document_id)
            .where(sa.column("tsv").op("@@")(tsquery), _not_superseded_filter())
        )
        if collection_id is not None:
            stmt = stmt.where(Document.collection_id == collection_id)
        if document_ids is not None:
            stmt = stmt.where(Chunk.document_id.in_(document_ids))
        acl_filter = _principal_filter(principal_ids)
        if acl_filter is not None:
            stmt = stmt.where(acl_filter)
        result = await self._session.exec(stmt.order_by(sa.desc(rank)).limit(limit))
        return [(row[0], row[1]) for row in result.all()]


class PostgresChunkArtifactStore:
    """`storages.interface.ChunkArtifactStore` over the `chunk_artifacts`
    table — ingestion's content-addressed LLM-output cache (ADR 0023)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_many(self, cache_keys: Sequence[str]) -> dict[str, dict]:
        if not cache_keys:
            return {}
        result = await self._session.exec(
            select(ChunkArtifact).where(ChunkArtifact.cache_key.in_(list(cache_keys)))  # type: ignore[attr-defined]
        )
        return {row.cache_key: row.payload for row in result.all()}

    async def put_many(self, artifacts: Sequence[ChunkArtifact]) -> None:
        if not artifacts:
            return
        # Savepoint per row rather than one transaction for the batch: a
        # concurrent run that already wrote this exact key is the expected
        # race (two files can share chunk text), and one loser must not
        # discard the rest of the batch — nor poison the caller's session,
        # which the ingest pipeline goes on using to write chunks.
        for artifact in artifacts:
            try:
                async with self._session.begin_nested():
                    self._session.add(artifact)
            except IntegrityError:
                logger.debug(
                    "chunk artifact %s already cached by a concurrent run", artifact.cache_key
                )
        await self._session.commit()


class PostgresFigureStore:
    """`storages.interface.FigureStore` over the `figures` table."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def replace_for_document(self, document_id: str, figures: Sequence[Figure]) -> None:
        existing = await self._session.exec(select(Figure).where(Figure.document_id == document_id))
        for row in existing.all():
            await self._session.delete(row)
        for figure in figures:
            self._session.add(figure)
        await self._session.commit()

    async def replace_for_document_file(
        self, document_file_id: str, figures: Sequence[Figure]
    ) -> None:
        existing = await self._session.exec(
            select(Figure).where(Figure.document_file_id == document_file_id)
        )
        for row in existing.all():
            await self._session.delete(row)
        for figure in figures:
            self._session.add(figure)
        await self._session.commit()

    async def get_by_key(self, object_key: str) -> Figure | None:
        result = await self._session.exec(select(Figure).where(Figure.object_key == object_key))
        return result.first()

    async def list_for_document(self, document_id: str) -> Sequence[Figure]:
        result = await self._session.exec(select(Figure).where(Figure.document_id == document_id))
        return result.all()

    async def list_for_document_file(self, document_file_id: str) -> Sequence[Figure]:
        result = await self._session.exec(
            select(Figure).where(Figure.document_file_id == document_file_id)
        )
        return result.all()


class PostgresEntityStore:
    """`storages.interface.EntityStore` over the `entities`/
    `entity_relations` tables."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def _replace(
        self,
        *,
        scope_column: str,
        scope_value: str,
        entities: Sequence[Entity],
        relations: Sequence[EntityRelation],
        chunk_entities: Sequence[ChunkEntity],
    ) -> None:
        """Shared body for the document- and file-scoped replaces. Deletes the
        existing graph and re-inserts it, both in FK-dependency order and with
        an explicit flush between the entity inserts and the rows that
        reference them — for the same reason `delete_with_children` uses bulk
        deletes: there's no ORM `relationship()` here to order the flush, so
        the ordering has to be made explicit."""
        for model in (ChunkEntity, EntityRelation, Entity):
            await self._session.exec(
                sa.delete(model).where(getattr(model, scope_column) == scope_value)
            )
        for entity in entities:
            self._session.add(entity)
        await self._session.flush()  # entities exist before rows that FK to them
        for relation in relations:
            self._session.add(relation)
        for chunk_entity in chunk_entities:
            self._session.add(chunk_entity)
        await self._session.commit()

    async def replace_for_document(
        self,
        document_id: str,
        entities: Sequence[Entity],
        relations: Sequence[EntityRelation],
        chunk_entities: Sequence[ChunkEntity] = (),
    ) -> None:
        await self._replace(
            scope_column="document_id",
            scope_value=document_id,
            entities=entities,
            relations=relations,
            chunk_entities=chunk_entities,
        )

    async def replace_for_document_file(
        self,
        document_file_id: str,
        entities: Sequence[Entity],
        relations: Sequence[EntityRelation],
        chunk_entities: Sequence[ChunkEntity] = (),
    ) -> None:
        await self._replace(
            scope_column="document_file_id",
            scope_value=document_file_id,
            entities=entities,
            relations=relations,
            chunk_entities=chunk_entities,
        )

    async def get_graph_for_document(
        self, document_id: str
    ) -> tuple[Sequence[Entity], Sequence[EntityRelation]]:
        entities = await self._session.exec(select(Entity).where(Entity.document_id == document_id))
        relations = await self._session.exec(
            select(EntityRelation).where(EntityRelation.document_id == document_id)
        )
        return entities.all(), relations.all()

    async def graph_search(
        self,
        *,
        embedding: list[float] | None,
        entity_limit: int = 10,
        hops: int = 1,
        chunk_limit: int = 20,
        cross_document: bool = True,
        fuzzy: bool = False,
        fuzzy_threshold: float = 0.85,
        collection_id: str | None = None,
        principal_ids: Sequence[tuple[str, str]] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if embedding is None:
            return []
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        if dialect == "postgresql":
            seed_ids, seed_scores = await self._seed_entities_pgvector(
                embedding=embedding,
                entity_limit=entity_limit,
                collection_id=collection_id,
                principal_ids=principal_ids,
                document_ids=document_ids,
            )
        else:
            seed_ids, seed_scores = await self._seed_entities_in_python(
                embedding=embedding,
                entity_limit=entity_limit,
                collection_id=collection_id,
                principal_ids=principal_ids,
                document_ids=document_ids,
            )
        if not seed_ids:
            return []
        entity_ids = await self._expand_hops(
            seed_ids,
            hops=hops,
            cross_document=cross_document,
            fuzzy=fuzzy,
            fuzzy_threshold=fuzzy_threshold,
        )
        return await self._chunks_for_entities(
            entity_ids=entity_ids,
            seed_scores=seed_scores,
            chunk_limit=chunk_limit,
            principal_ids=principal_ids,
            document_ids=document_ids,
        )

    async def _seed_entities_pgvector(
        self,
        *,
        embedding: list[float],
        entity_limit: int,
        collection_id: str | None,
        principal_ids: Sequence[tuple[str, str]] | None,
        document_ids: Sequence[str] | None = None,
    ) -> tuple[list[str], dict[str, float]]:
        dist = Entity.embedding.cosine_distance(embedding).label("dist")
        stmt = (
            sa.select(Entity.id, dist)
            .join(Document, Document.id == Entity.document_id)
            .where(Entity.embedding.is_not(None))
        )
        if collection_id is not None:
            stmt = stmt.where(Document.collection_id == collection_id)
        if document_ids is not None:
            stmt = stmt.where(Entity.document_id.in_(document_ids))
        acl_filter = _principal_filter(principal_ids)
        if acl_filter is not None:
            stmt = stmt.where(acl_filter)
        result = await self._session.exec(stmt.order_by(dist).limit(entity_limit))
        rows = result.all()
        # similarity = 1 - cosine_distance, used to seed the fused chunk score.
        return [row[0] for row in rows], {row[0]: 1 - row[1] for row in rows}

    async def _seed_entities_in_python(
        self,
        *,
        embedding: list[float],
        entity_limit: int,
        collection_id: str | None,
        principal_ids: Sequence[tuple[str, str]] | None,
        document_ids: Sequence[str] | None = None,
    ) -> tuple[list[str], dict[str, float]]:
        stmt = sa.select(Entity, Document).join(Document, Document.id == Entity.document_id)
        if collection_id is not None:
            stmt = stmt.where(Document.collection_id == collection_id)
        if document_ids is not None:
            stmt = stmt.where(Entity.document_id.in_(document_ids))
        result = await self._session.exec(stmt)
        allowed_doc_ids = await self._allowed_document_ids(principal_ids)
        scored: list[tuple[str, float]] = []
        for entity, document in result.all():
            if entity.embedding is None:
                continue
            if allowed_doc_ids is not None and document.id not in allowed_doc_ids:
                continue
            scored.append((entity.id, cosine_similarity(embedding, entity.embedding)))
        scored.sort(key=lambda item: item[1], reverse=True)
        top = scored[:entity_limit]
        return [eid for eid, _ in top], dict(top)

    async def _allowed_document_ids(
        self, principal_ids: Sequence[tuple[str, str]] | None
    ) -> set[str] | None:
        if principal_ids is None:
            return None
        acl_result = await self._session.exec(select(DocumentAcl))
        wanted = set(principal_ids)
        return {
            row.document_id
            for row in acl_result.all()
            if (row.principal_type, row.principal_id) in wanted
        }

    async def _superseded_file_ids(self) -> set[str]:
        """The `document_files` rows that have been replaced. Resolved as a
        set rather than a `_not_superseded_filter()` predicate on the final
        chunk select because `_chunks_for_entities` truncates to `chunk_limit`
        *before* fetching chunks — filtering afterwards would let superseded
        chunks consume slots and silently shrink the graph channel's
        contribution."""
        result = await self._session.exec(
            select(DocumentFile.id).where(DocumentFile.superseded_by_id.is_not(None))
        )
        return set(result.all())

    async def _expand_hops(
        self,
        seed_ids: list[str],
        *,
        hops: int,
        cross_document: bool = True,
        fuzzy: bool = False,
        fuzzy_threshold: float = 0.85,
    ) -> set[str]:
        """BFS expansion (one frontier per hop) over `entity_relations` (either
        direction), returning the seed set unioned with every entity reachable
        within `hops` edges.

        `entity_relations` only ever connect entities *within one document*
        (`ingestion.entities.build_entity_rows`), so a within-document graph is
        an island. `cross_document` bridges those islands (ADR 0017): the same
        real-world entity extracted into two documents is two rows with no edge
        between them, so at each hop we also treat entities sharing a
        normalized `(name, type)` across documents as connected. That lets a
        chain like `Payments team (doc A) → Alice (doc A) ≡ Alice (doc B) → Bob
        (doc B)` traverse a fact that lives split across two uploads. `fuzzy`
        widens that bridge to embedding-similar entities (spelling/format
        variants the exact match misses)."""

        async def _bridge(ids: set[str]) -> set[str]:
            bridged = await self._alias_entity_ids(ids)
            if fuzzy:
                bridged |= await self._fuzzy_alias_entity_ids(ids, threshold=fuzzy_threshold)
            return bridged

        reached = set(seed_ids)
        frontier = set(seed_ids)
        if cross_document:
            aliases = await _bridge(frontier)
            frontier |= aliases
            reached |= aliases
        for _ in range(max(hops, 0)):
            if not frontier:
                break
            result = await self._session.exec(
                select(EntityRelation).where(
                    sa.or_(
                        EntityRelation.source_entity_id.in_(frontier),
                        EntityRelation.target_entity_id.in_(frontier),
                    )
                )
            )
            neighbours: set[str] = set()
            for relation in result.all():
                neighbours.add(relation.source_entity_id)
                neighbours.add(relation.target_entity_id)
            if cross_document:
                neighbours |= await _bridge(neighbours)
            frontier = neighbours - reached
            reached |= neighbours
        return reached

    async def _alias_entity_ids(self, entity_ids: set[str]) -> set[str]:
        """Entities in *any* document sharing a normalized `(name, type)` with
        one of `entity_ids` — the exact cross-document "same entity" bridge
        (case-insensitive), deterministic and interpretable. Narrowed by
        `lower(name)` in SQL, then pair-filtered in Python so a name shared
        across two *types* doesn't cross-match. `_fuzzy_alias_entity_ids`
        widens this to embedding-similar variants when fuzzy is on."""
        if not entity_ids:
            return set()
        seeds = (
            await self._session.exec(
                select(Entity.id, Entity.name, Entity.type).where(Entity.id.in_(entity_ids))
            )
        ).all()
        keys = {(name.strip().lower(), etype.strip().lower()) for _id, name, etype in seeds}
        names = {name.strip().lower() for _id, name, _etype in seeds}
        if not names:
            return set()
        candidates = (
            await self._session.exec(
                select(Entity.id, Entity.name, Entity.type).where(
                    sa.func.lower(Entity.name).in_(names)
                )
            )
        ).all()
        return {
            eid
            for eid, name, etype in candidates
            if (name.strip().lower(), etype.strip().lower()) in keys
        }

    async def _fuzzy_alias_entity_ids(self, entity_ids: set[str], *, threshold: float) -> set[str]:
        """Embedding-similar entities across documents — the fuzzy bridge that
        catches spelling/format variants exact `(name, type)` matching misses
        (ADR 0017 follow-up). For each frontier entity that has an embedding,
        takes the `_FUZZY_ALIAS_PER_ENTITY` nearest entities within `threshold`
        cosine similarity. Opt-in (`graph_retrieval_fuzzy`) because it costs a
        nearest-entity scan per frontier node and can over-merge."""
        if not entity_ids:
            return set()
        seeds = (
            await self._session.exec(
                select(Entity.id, Entity.embedding).where(Entity.id.in_(entity_ids))
            )
        ).all()
        seed_embeddings = [emb for _id, emb in seeds if emb is not None]
        if not seed_embeddings:
            return set()
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        matched: set[str] = set()
        if dialect == "postgresql":
            for emb in seed_embeddings:
                dist = Entity.embedding.cosine_distance(emb).label("dist")
                rows = (
                    await self._session.exec(
                        sa.select(Entity.id, dist)
                        .where(Entity.embedding.is_not(None))
                        .order_by(dist)
                        .limit(_FUZZY_ALIAS_PER_ENTITY)
                    )
                ).all()
                matched |= {eid for eid, d in rows if (1 - d) >= threshold}
            return matched
        # SQLite fallback: one scan of embedded entities, compared in Python.
        candidates = (
            await self._session.exec(
                select(Entity.id, Entity.embedding).where(Entity.embedding.is_not(None))
            )
        ).all()
        embedded = [(eid, cand) for eid, cand in candidates if cand is not None]
        for emb in seed_embeddings:
            scored = sorted(
                ((eid, cosine_similarity(emb, cand)) for eid, cand in embedded),
                key=lambda item: item[1],
                reverse=True,
            )[:_FUZZY_ALIAS_PER_ENTITY]
            matched |= {eid for eid, sim in scored if sim >= threshold}
        return matched

    async def _chunks_for_entities(
        self,
        *,
        entity_ids: set[str],
        seed_scores: dict[str, float],
        chunk_limit: int,
        principal_ids: Sequence[tuple[str, str]] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Resolves the expanded entity set to its source chunks via
        `chunk_entities`. A chunk's score is the best score among the entities
        linking to it — a seed entity's embedding similarity, or a small fixed
        floor for a chunk reached only through a hop-expanded (non-seed)
        entity, so directly-matched chunks outrank purely-expanded ones.

        ACL is re-applied here on `ChunkEntity.document_id` (not just at the
        seed step): cross-document expansion can reach an entity in a document
        the caller can't see, and its chunks must not leak. `principal_ids`
        `None` means an unscoped/internal call — no filter. `document_ids` is
        re-checked the same way, for the same reason — a cross-document hop
        can otherwise reach a document outside the caller's filter.

        Superseded files are dropped here too, so the graph channel can't
        resurrect a stale chunk that `dense`/`sparse` already exclude — a hop
        can reach an entity extracted from a replaced file. A link with a
        NULL `document_file_id` (pre-multi-file) is kept, matching
        `_not_superseded_filter`'s fail-open."""
        if not entity_ids:
            return []
        allowed_doc_ids = await self._allowed_document_ids(principal_ids)
        document_id_filter = set(document_ids) if document_ids is not None else None
        superseded_file_ids = await self._superseded_file_ids()
        result = await self._session.exec(
            select(ChunkEntity).where(ChunkEntity.entity_id.in_(entity_ids))
        )
        best_by_chunk: dict[str, float] = {}
        for link in result.all():
            if allowed_doc_ids is not None and link.document_id not in allowed_doc_ids:
                continue
            if document_id_filter is not None and link.document_id not in document_id_filter:
                continue
            if link.document_file_id is not None and link.document_file_id in superseded_file_ids:
                continue
            score = seed_scores.get(link.entity_id, _GRAPH_EXPANSION_FLOOR)
            if score > best_by_chunk.get(link.chunk_id, -1.0):
                best_by_chunk[link.chunk_id] = score
        if not best_by_chunk:
            return []
        ranked = sorted(best_by_chunk.items(), key=lambda kv: kv[1], reverse=True)[:chunk_limit]
        chunk_ids = [cid for cid, _ in ranked]
        chunk_rows = (await self._session.exec(select(Chunk).where(Chunk.id.in_(chunk_ids)))).all()
        by_id = {chunk.id: chunk for chunk in chunk_rows}
        return [(by_id[cid], score) for cid, score in ranked if cid in by_id]

    async def update_entity_description(
        self, entity_id: str, description: str | None
    ) -> Entity | None:
        entity = await self._session.get(Entity, entity_id)
        if entity is None:
            return None
        entity.description = description
        self._session.add(entity)
        await self._session.commit()
        await self._session.refresh(entity)
        return entity

    async def list_aliases(self) -> Sequence[EntityAlias]:
        result = await self._session.exec(
            select(EntityAlias).order_by(EntityAlias.created_at.desc())
        )
        return result.all()

    async def create_alias(
        self, *, alias_name: str, alias_type: str, canonical_name: str, canonical_type: str
    ) -> EntityAlias:
        alias = EntityAlias(
            alias_name=alias_name,
            alias_type=alias_type,
            canonical_name=canonical_name,
            canonical_type=canonical_type,
        )
        self._session.add(alias)
        await self._session.commit()
        await self._session.refresh(alias)
        return alias

    async def delete_alias(self, alias_id: str) -> None:
        await self._session.exec(sa.delete(EntityAlias).where(EntityAlias.id == alias_id))
        await self._session.commit()

    async def alias_map(
        self, pairs: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], tuple[str, str]]:
        keys = {(name.strip().lower(), etype.strip().lower()) for name, etype in pairs}
        if not keys:
            return {}
        names = {name for name, _etype in keys}
        rows = (
            await self._session.exec(
                select(EntityAlias).where(sa.func.lower(EntityAlias.alias_name).in_(names))
            )
        ).all()
        result: dict[tuple[str, str], tuple[str, str]] = {}
        for row in rows:
            key = (row.alias_name.strip().lower(), row.alias_type.strip().lower())
            if key in keys:
                result[key] = (row.canonical_name, row.canonical_type)
        return result

    async def rename_entities(
        self, *, alias_name: str, alias_type: str, canonical_name: str, canonical_type: str
    ) -> Sequence[Entity]:
        stmt = select(Entity).where(
            sa.func.lower(Entity.name) == alias_name.strip().lower(),
            sa.func.lower(Entity.type) == alias_type.strip().lower(),
        )
        rows = (await self._session.exec(stmt)).all()
        for row in rows:
            row.name = canonical_name
            row.type = canonical_type
            self._session.add(row)
        await self._session.commit()
        for row in rows:
            await self._session.refresh(row)
        return rows

    async def save_entities(self, entities: Sequence[Entity]) -> None:
        for entity in entities:
            self._session.add(entity)
        await self._session.commit()

    async def search_entities(self, query: str, *, limit: int = 20) -> Sequence[Entity]:
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        if dialect != "postgresql":
            raise NotImplementedError("search_entities requires Postgres full-text search")
        tokens = [t for t in _TSQUERY_TOKEN_SPLIT.split(query.strip()) if t]
        if not tokens:
            return []
        # Prefix-match (`:*`) each token — entity names are short, so "start
        # typing a name" is the expected search shape, same reasoning as the
        # migration's docstring.
        tsquery = sa.func.to_tsquery("simple", " & ".join(f"{token}:*" for token in tokens))
        rank = sa.func.ts_rank(sa.column("tsv"), tsquery)
        stmt = (
            select(Entity)
            .where(sa.column("tsv").op("@@")(tsquery))
            .order_by(rank.desc())
            .limit(limit)
        )
        result = await self._session.exec(stmt)
        return result.all()

    async def merge_duplicate_entities(
        self,
        name: str,
        type: str,
        *,
        combine_description: Callable[[str, str], Awaitable[str]] | None = None,
    ) -> int:
        stmt = select(Entity).where(
            sa.func.lower(Entity.name) == name.strip().lower(),
            sa.func.lower(Entity.type) == type.strip().lower(),
        )
        rows = (await self._session.exec(stmt)).all()
        by_document: dict[str, list[Entity]] = {}
        for row in rows:
            by_document.setdefault(row.document_id, []).append(row)

        removed = 0
        for group in by_document.values():
            if len(group) < 2:
                continue
            group.sort(key=lambda e: e.created_at)
            canonical, duplicates = group[0], group[1:]
            duplicate_ids = [d.id for d in duplicates]

            if canonical.description is None:
                for dup in duplicates:
                    if dup.description is not None:
                        canonical.description = dup.description
                        self._session.add(canonical)
                        break
            elif combine_description is not None:
                for dup in duplicates:
                    if dup.description and dup.description != canonical.description:
                        try:
                            canonical.description = await combine_description(
                                canonical.description, dup.description
                            )
                        except Exception:  # noqa: BLE001 — best-effort, keep the survivor's own description
                            pass
                        self._session.add(canonical)
                        break

            existing_chunk_ids = {
                link.chunk_id
                for link in (
                    await self._session.exec(
                        select(ChunkEntity).where(ChunkEntity.entity_id == canonical.id)
                    )
                ).all()
            }
            dup_links = (
                await self._session.exec(
                    select(ChunkEntity).where(ChunkEntity.entity_id.in_(duplicate_ids))
                )
            ).all()
            for link in dup_links:
                if link.chunk_id in existing_chunk_ids:
                    await self._session.delete(link)
                else:
                    link.entity_id = canonical.id
                    self._session.add(link)
                    existing_chunk_ids.add(link.chunk_id)

            await self._session.exec(
                sa.update(EntityRelation)
                .where(EntityRelation.source_entity_id.in_(duplicate_ids))
                .values(source_entity_id=canonical.id)
            )
            await self._session.exec(
                sa.update(EntityRelation)
                .where(EntityRelation.target_entity_id.in_(duplicate_ids))
                .values(target_entity_id=canonical.id)
            )
            for dup in duplicates:
                await self._session.delete(dup)
            removed += len(duplicates)

        await self._session.commit()
        return removed


class PostgresIngestionJobStore:
    """`storages.interface.IngestionJobStore` over the `ingestion_jobs`
    table."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, job: IngestionJob) -> IngestionJob:
        self._session.add(job)
        await self._session.commit()
        await self._session.refresh(job)
        return job

    async def finish(
        self, job_id: str, *, state: str, error: str | None = None
    ) -> IngestionJob | None:
        job = await self._session.get(IngestionJob, job_id)
        if job is None:
            return None
        job.state = state
        job.error = error
        job.finished_at = naive_utcnow()
        self._session.add(job)
        await self._session.commit()
        await self._session.refresh(job)
        return job

    async def get(self, job_id: str) -> IngestionJob | None:
        return await self._session.get(IngestionJob, job_id)

    async def set_trace_session_id(self, job_id: str, trace_session_id: str) -> None:
        job = await self._session.get(IngestionJob, job_id)
        if job is None:
            return
        job.trace_session_id = trace_session_id
        self._session.add(job)
        await self._session.commit()

    async def get_latest_for_document(self, document_id: str) -> IngestionJob | None:
        result = await self._session.exec(
            select(IngestionJob)
            .where(IngestionJob.document_id == document_id)
            .order_by(sa.desc(IngestionJob.started_at))
            .limit(1)
        )
        return result.first()

    async def list_stale_running(
        self, *, started_before: datetime, limit: int
    ) -> Sequence[IngestionJob]:
        result = await self._session.exec(
            select(IngestionJob)
            .where(IngestionJob.state == IngestionJobState.RUNNING)
            .where(IngestionJob.started_at < started_before)
            .order_by(sa.asc(IngestionJob.started_at))
            .limit(limit)
        )
        return result.all()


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
    """`llm_usage`/`trace_scores` persistence — see
    `storages.interface.TraceStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add_usage(self, rows: Sequence[LlmUsage]) -> None:
        if not rows:
            return
        self._session.add_all(list(rows))
        await self._session.commit()

    async def add_scores(self, scores: Sequence[TraceScore]) -> None:
        if not scores:
            return
        self._session.add_all(list(scores))
        await self._session.commit()

    async def scores_for_session(self, session_id: str) -> Sequence[TraceScore]:
        result = await self._session.exec(
            select(TraceScore)
            .where(TraceScore.session_id == session_id)
            .order_by(TraceScore.created_at)
        )
        return list(result.all())

    async def aggregate_for_sessions(self, session_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not session_ids:
            return {}
        tokens_expr = sa.func.coalesce(LlmUsage.input_tokens, 0) + sa.func.coalesce(
            LlmUsage.output_tokens, 0
        )
        result = await self._session.exec(
            select(
                LlmUsage.session_id,
                sa.func.count(LlmUsage.id),
                sa.func.sum(LlmUsage.cost_usd),
                sa.func.sum(
                    sa.case(
                        (
                            sa.or_(
                                LlmUsage.input_tokens.is_not(None),
                                LlmUsage.output_tokens.is_not(None),
                            ),
                            tokens_expr,
                        ),
                        else_=None,
                    )
                ),
            )
            .where(LlmUsage.session_id.in_(session_ids))
            .group_by(LlmUsage.session_id)
        )
        return {
            session_id: {
                "call_count": call_count,
                "total_cost_usd": total_cost,
                "total_tokens": total_tokens,
            }
            for session_id, call_count, total_cost, total_tokens in result.all()
        }

    async def session_ids_for_score(
        self, *, name: str, value: str, started_after: datetime | None = None, limit: int = 5000
    ) -> list[str]:
        stmt = select(TraceScore.session_id).where(
            TraceScore.name == name, TraceScore.value_str == value
        )
        if started_after is not None:
            stmt = stmt.where(TraceScore.created_at >= started_after)
        result = await self._session.exec(stmt.distinct().limit(limit))
        return list(result.all())

    async def aggregate_scores_for_sessions(
        self, session_ids: Sequence[str]
    ) -> dict[str, dict[str, float]]:
        if not session_ids:
            return {}
        result = await self._session.exec(
            select(
                TraceScore.name,
                sa.func.count(TraceScore.id),
                sa.func.avg(TraceScore.value_num),
            )
            .where(
                TraceScore.session_id.in_(session_ids),
                TraceScore.value_num.is_not(None),
            )
            .group_by(TraceScore.name)
        )
        return {
            name: {"count": int(count), "mean": float(mean)} for name, count, mean in result.all()
        }

    async def aggregate_scores_for_range(
        self, *, started_after: datetime, started_before: datetime
    ) -> dict[str, dict[str, float]]:
        result = await self._session.exec(
            select(
                TraceScore.name,
                sa.func.count(TraceScore.id),
                sa.func.avg(TraceScore.value_num),
            )
            .where(
                TraceScore.created_at >= started_after,
                TraceScore.created_at < started_before,
                TraceScore.value_num.is_not(None),
            )
            .group_by(TraceScore.name)
        )
        return {
            name: {"count": int(count), "mean": float(mean)} for name, count, mean in result.all()
        }

    async def latency_stats_for_range(
        self, *, started_after: datetime, started_before: datetime
    ) -> dict[str, float]:
        # p95 is computed in Python from the raw durations rather than in SQL:
        # SQLite (the test engine) has no percentile function, so a portable
        # store keeps the percentile out of the query. Volumes here are one
        # window of model-attempt spans, well within a single fetch.
        result = await self._session.exec(
            select(LlmUsage.duration_ms, LlmUsage.outcome).where(
                LlmUsage.started_at >= started_after,
                LlmUsage.started_at < started_before,
            )
        )
        return self._latency_stats(result.all())

    @staticmethod
    def _latency_stats(rows: Sequence[tuple[float | None, str | None]]) -> dict[str, float]:
        if not rows:
            return {"count": 0, "error_rate": 0.0, "avg_duration_ms": 0.0, "p95_duration_ms": 0.0}
        durations = sorted(d for d, _ in rows if d is not None)
        errors = sum(1 for _, outcome in rows if outcome is not None and outcome != "success")
        p95 = 0.0
        if durations:
            idx = min(len(durations) - 1, int(round(0.95 * (len(durations) - 1))))
            p95 = float(durations[idx])
        return {
            "count": len(rows),
            "error_rate": errors / len(rows),
            "avg_duration_ms": (sum(durations) / len(durations)) if durations else 0.0,
            "p95_duration_ms": p95,
        }

    async def latency_stats_for_sessions(self, session_ids: Sequence[str]) -> dict[str, float]:
        if not session_ids:
            return {"count": 0, "error_rate": 0.0, "avg_duration_ms": 0.0, "p95_duration_ms": 0.0}
        result = await self._session.exec(
            select(LlmUsage.duration_ms, LlmUsage.outcome).where(
                LlmUsage.session_id.in_(session_ids),
            )
        )
        return self._latency_stats(result.all())

    async def aggregate_tokens_for_range(
        self, *, started_after: datetime, started_before: datetime
    ) -> dict[str, Any]:
        base = select(
            LlmUsage.model_id,
            LlmUsage.provider,
            sa.func.coalesce(sa.func.sum(LlmUsage.input_tokens), 0),
            sa.func.coalesce(sa.func.sum(LlmUsage.output_tokens), 0),
            sa.func.coalesce(sa.func.sum(LlmUsage.cost_usd), 0.0),
            sa.func.coalesce(sa.func.sum(sa.case((LlmUsage.outcome == "success", 1), else_=0)), 0),
            sa.func.coalesce(sa.func.sum(sa.case((LlmUsage.outcome != "success", 1), else_=0)), 0),
        ).where(
            LlmUsage.started_at >= started_after,
            LlmUsage.started_at < started_before,
            LlmUsage.model_id.is_not(None),
        )
        result = await self._session.exec(base.group_by(LlmUsage.model_id, LlmUsage.provider))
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
        # Idempotent on (run_id, case_id) — a case task reassigned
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


class PostgresRetrievalEvalCatalogStore:
    """`retrieval_eval_suites`/`retrieval_eval_cases` catalog — see
    `storages.interface.RetrievalEvalCatalogStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_suite(
        self, suite: RetrievalEvalSuite, cases: Sequence[RetrievalEvalCaseRow]
    ) -> None:
        self._session.add(suite)
        # Flush the suite row before the case rows: no `relationship()` between
        # the two, so the ORM won't order same-flush inserts by FK dependency.
        await self._session.flush()
        for case in cases:
            case.suite_id = suite.id
            self._session.add(case)
        await self._session.commit()

    async def delete_suite(self, suite_id: str) -> bool:
        suite = await self._session.get(RetrievalEvalSuite, suite_id)
        if suite is None:
            return False
        old_cases = (
            await self._session.exec(
                select(RetrievalEvalCaseRow).where(RetrievalEvalCaseRow.suite_id == suite_id)
            )
        ).all()
        for row in old_cases:
            await self._session.delete(row)
        await self._session.delete(suite)
        await self._session.commit()
        return True

    async def list_suites(self) -> Sequence[RetrievalEvalSuite]:
        result = await self._session.exec(
            select(RetrievalEvalSuite).order_by(RetrievalEvalSuite.name)
        )
        return list(result.all())

    async def get_suite(self, suite_id: str) -> RetrievalEvalSuite | None:
        return await self._session.get(RetrievalEvalSuite, suite_id)

    async def cases_for_suite(self, suite_id: str) -> Sequence[RetrievalEvalCaseRow]:
        result = await self._session.exec(
            select(RetrievalEvalCaseRow)
            .where(RetrievalEvalCaseRow.suite_id == suite_id)
            .order_by(RetrievalEvalCaseRow.case_id)
        )
        return list(result.all())


class PostgresRetrievalEvalRunStore:
    """`retrieval_eval_runs`/`retrieval_eval_case_results` persistence — see
    `storages.interface.RetrievalEvalRunStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_run(self, run: RetrievalEvalRun) -> RetrievalEvalRun:
        self._session.add(run)
        await self._session.commit()
        await self._session.refresh(run)
        return run

    async def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        aggregate: dict[str, float],
        scored_count: int,
        skipped_count: int,
        total_count: int,
        ended_at: datetime,
    ) -> None:
        run = await self._session.get(RetrievalEvalRun, run_id)
        if run is None:
            return
        run.status = status
        run.aggregate = aggregate
        run.scored_count = scored_count
        run.skipped_count = skipped_count
        run.total_count = total_count
        run.ended_at = ended_at
        self._session.add(run)
        await self._session.commit()

    async def add_result(self, result: RetrievalEvalCaseResult) -> None:
        # Idempotent on (run_id, case_id) — a redelivered run task must overwrite
        # the existing row, not violate the unique constraint or duplicate it.
        existing = (
            await self._session.exec(
                select(RetrievalEvalCaseResult).where(
                    RetrievalEvalCaseResult.run_id == result.run_id,
                    RetrievalEvalCaseResult.case_id == result.case_id,
                )
            )
        ).first()
        if existing is not None:
            for field in ("query", "retrieved", "metrics", "session_id", "notes"):
                setattr(existing, field, getattr(result, field))
            self._session.add(existing)
        else:
            self._session.add(result)
        await self._session.commit()

    async def list_runs(
        self, *, suite_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[RetrievalEvalRun], bool]:
        stmt = select(RetrievalEvalRun)
        if suite_id is not None:
            stmt = stmt.where(RetrievalEvalRun.suite_id == suite_id)
        result = await self._session.exec(
            stmt.order_by(sa.desc(RetrievalEvalRun.started_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit

    async def get_run(self, run_id: str) -> RetrievalEvalRun | None:
        return await self._session.get(RetrievalEvalRun, run_id)

    async def list_runs_with_suite_name(
        self, *, suite_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[tuple[RetrievalEvalRun, str | None]], bool, int]:
        count_stmt = select(sa.func.count()).select_from(RetrievalEvalRun)
        if suite_id is not None:
            count_stmt = count_stmt.where(RetrievalEvalRun.suite_id == suite_id)
        total = (await self._session.exec(count_stmt)).one()

        stmt = select(RetrievalEvalRun, RetrievalEvalSuite.name).join(
            RetrievalEvalSuite, RetrievalEvalRun.suite_id == RetrievalEvalSuite.id, isouter=True
        )
        if suite_id is not None:
            stmt = stmt.where(RetrievalEvalRun.suite_id == suite_id)
        result = await self._session.exec(
            stmt.order_by(sa.desc(RetrievalEvalRun.started_at)).limit(limit + 1).offset(offset)
        )
        rows = list(result.all())
        return rows[:limit], len(rows) > limit, total

    async def get_run_with_suite_name(
        self, run_id: str
    ) -> tuple[RetrievalEvalRun, str | None] | None:
        result = await self._session.exec(
            select(RetrievalEvalRun, RetrievalEvalSuite.name)
            .join(
                RetrievalEvalSuite,
                RetrievalEvalRun.suite_id == RetrievalEvalSuite.id,
                isouter=True,
            )
            .where(RetrievalEvalRun.id == run_id)
        )
        return result.first()

    async def results_for_run(self, run_id: str) -> Sequence[RetrievalEvalCaseResult]:
        result = await self._session.exec(
            select(RetrievalEvalCaseResult)
            .where(RetrievalEvalCaseResult.run_id == run_id)
            .order_by(RetrievalEvalCaseResult.case_id)
        )
        return list(result.all())

    async def stale_running_runs(self, older_than: datetime) -> Sequence[RetrievalEvalRun]:
        result = await self._session.exec(
            select(RetrievalEvalRun).where(
                RetrievalEvalRun.status == "RUNNING",
                RetrievalEvalRun.started_at < older_than,
            )
        )
        return list(result.all())


class PostgresExperimentStore:
    """`experiments`/`experiment_assignments` persistence — see
    `storages.interface.ExperimentStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, experiment: Experiment) -> Experiment:
        self._session.add(experiment)
        await self._session.commit()
        await self._session.refresh(experiment)
        return experiment

    async def get(self, experiment_id: str) -> Experiment | None:
        return await self._session.get(Experiment, experiment_id)

    async def get_by_name(self, name: str) -> Experiment | None:
        result = await self._session.exec(select(Experiment).where(Experiment.name == name))
        return result.first()

    async def list_experiments(
        self, *, status: ExperimentStatus | None = None, limit: int, offset: int
    ) -> tuple[Sequence[Experiment], bool, int]:
        count_stmt = select(sa.func.count()).select_from(Experiment)
        stmt = select(Experiment)
        if status is not None:
            count_stmt = count_stmt.where(Experiment.status == status)
            stmt = stmt.where(Experiment.status == status)
        total = (await self._session.exec(count_stmt)).one()
        result = await self._session.exec(
            stmt.order_by(sa.desc(Experiment.created_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit, total

    async def list_running(self) -> Sequence[Experiment]:
        result = await self._session.exec(
            select(Experiment)
            .where(Experiment.status == ExperimentStatus.RUNNING)
            .order_by(Experiment.created_at)
        )
        return result.all()

    async def set_status(
        self, experiment_id: str, status: ExperimentStatus, *, decided: bool = False
    ) -> Experiment | None:
        experiment = await self._session.get(Experiment, experiment_id)
        if experiment is None:
            return None
        experiment.status = status
        experiment.updated_at = naive_utcnow()
        if decided:
            experiment.decided_at = naive_utcnow()
        self._session.add(experiment)
        await self._session.commit()
        await self._session.refresh(experiment)
        return experiment

    async def record_assignment(
        self, *, experiment_id: str, unit_id: str, variant_key: str, session_id: str | None
    ) -> ExperimentAssignment:
        result = await self._session.exec(
            select(ExperimentAssignment).where(
                ExperimentAssignment.experiment_id == experiment_id,
                ExperimentAssignment.unit_id == unit_id,
            )
        )
        existing = result.first()
        if existing is not None:
            # Backfill the session id the first time an already-bucketed unit
            # produces one, but never re-bucket — the assignment is sticky.
            if existing.session_id is None and session_id is not None:
                existing.session_id = session_id
                self._session.add(existing)
                await self._session.commit()
                await self._session.refresh(existing)
            return existing
        assignment = ExperimentAssignment(
            experiment_id=experiment_id,
            unit_id=unit_id,
            variant_key=variant_key,
            session_id=session_id,
        )
        self._session.add(assignment)
        try:
            await self._session.commit()
        except IntegrityError:
            # A concurrent request for the same unit won the unique-constraint
            # race; roll back and return the row it wrote.
            await self._session.rollback()
            result = await self._session.exec(
                select(ExperimentAssignment).where(
                    ExperimentAssignment.experiment_id == experiment_id,
                    ExperimentAssignment.unit_id == unit_id,
                )
            )
            return result.one()
        await self._session.refresh(assignment)
        return assignment

    async def assignment_counts(self, experiment_id: str) -> dict[str, int]:
        result = await self._session.exec(
            select(ExperimentAssignment.variant_key, sa.func.count(ExperimentAssignment.id))
            .where(ExperimentAssignment.experiment_id == experiment_id)
            .group_by(ExperimentAssignment.variant_key)
        )
        return {variant_key: int(count) for variant_key, count in result.all()}

    async def session_ids_by_variant(self, experiment_id: str) -> dict[str, list[str]]:
        result = await self._session.exec(
            select(ExperimentAssignment.variant_key, ExperimentAssignment.session_id).where(
                ExperimentAssignment.experiment_id == experiment_id,
                ExperimentAssignment.session_id.is_not(None),
            )
        )
        by_variant: dict[str, list[str]] = {}
        for variant_key, session_id in result.all():
            by_variant.setdefault(variant_key, []).append(session_id)
        return by_variant


class PostgresTrainingExampleStore:
    """`training_examples` persistence — see
    `storages.interface.TrainingExampleStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert(self, example: TrainingExample) -> TrainingExample:
        result = await self._session.exec(
            select(TrainingExample).where(TrainingExample.dedupe_key == example.dedupe_key)
        )
        existing = result.first()
        if existing is not None:
            # Refresh the snapshot/metadata, but never clobber a human review
            # decision (APPROVED/REJECTED) by re-harvesting.
            existing.prompt = example.prompt
            existing.completion = example.completion
            existing.rating = example.rating
            existing.session_id = example.session_id
            existing.tags = example.tags
            existing.meta = example.meta
            existing.updated_at = naive_utcnow()
            self._session.add(existing)
            await self._session.commit()
            await self._session.refresh(existing)
            return existing
        self._session.add(example)
        try:
            await self._session.commit()
        except IntegrityError:
            await self._session.rollback()
            result = await self._session.exec(
                select(TrainingExample).where(TrainingExample.dedupe_key == example.dedupe_key)
            )
            return result.one()
        await self._session.refresh(example)
        return example

    async def get(self, example_id: str) -> TrainingExample | None:
        return await self._session.get(TrainingExample, example_id)

    async def list_examples(
        self,
        *,
        status: TrainingExampleStatus | None = None,
        source: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[TrainingExample], bool, int]:
        filters = []
        if status is not None:
            filters.append(TrainingExample.status == status)
        if source is not None:
            filters.append(TrainingExample.source == source)
        count_stmt = select(sa.func.count()).select_from(TrainingExample)
        stmt = select(TrainingExample)
        for f in filters:
            count_stmt = count_stmt.where(f)
            stmt = stmt.where(f)
        total = (await self._session.exec(count_stmt)).one()
        result = await self._session.exec(
            stmt.order_by(sa.desc(TrainingExample.created_at)).limit(limit + 1).offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit, total

    async def set_status(
        self, example_id: str, status: TrainingExampleStatus, *, reviewed_by: int | None = None
    ) -> TrainingExample | None:
        example = await self._session.get(TrainingExample, example_id)
        if example is None:
            return None
        example.status = status
        example.reviewed_by = reviewed_by
        example.updated_at = naive_utcnow()
        self._session.add(example)
        await self._session.commit()
        await self._session.refresh(example)
        return example

    async def approved_for_export(self) -> Sequence[TrainingExample]:
        result = await self._session.exec(
            select(TrainingExample)
            .where(TrainingExample.status == TrainingExampleStatus.APPROVED)
            .order_by(TrainingExample.created_at)
        )
        return result.all()

    async def mark_exported(self, example_ids: Sequence[str]) -> None:
        if not example_ids:
            return
        await self._session.exec(
            sa.update(TrainingExample)
            .where(TrainingExample.id.in_(example_ids))
            .values(status=TrainingExampleStatus.EXPORTED, updated_at=naive_utcnow())
        )
        await self._session.commit()

    async def counts_by_status(self) -> dict[str, int]:
        result = await self._session.exec(
            select(TrainingExample.status, sa.func.count(TrainingExample.id)).group_by(
                TrainingExample.status
            )
        )
        return {str(status): int(count) for status, count in result.all()}


class PostgresFineTuneJobStore:
    """`finetune_jobs` persistence — see `storages.interface.FineTuneJobStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, job: FineTuneJob) -> FineTuneJob:
        self._session.add(job)
        await self._session.commit()
        await self._session.refresh(job)
        return job

    async def get(self, job_id: str) -> FineTuneJob | None:
        return await self._session.get(FineTuneJob, job_id)

    async def update(
        self,
        job_id: str,
        *,
        status: FineTuneJobStatus | None = None,
        dataset_size: int | None = None,
        training_file_key: str | None = None,
        result_model_id: str | None = None,
        metrics: dict | None = None,
        error: str | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
    ) -> FineTuneJob | None:
        job = await self._session.get(FineTuneJob, job_id)
        if job is None:
            return None
        if status is not None:
            job.status = status
        if dataset_size is not None:
            job.dataset_size = dataset_size
        if training_file_key is not None:
            job.training_file_key = training_file_key
        if result_model_id is not None:
            job.result_model_id = result_model_id
        if metrics is not None:
            job.metrics = metrics
        if error is not None:
            job.error = error
        if started_at is not None:
            job.started_at = started_at
        if ended_at is not None:
            job.ended_at = ended_at
        job.updated_at = naive_utcnow()
        self._session.add(job)
        await self._session.commit()
        await self._session.refresh(job)
        return job

    async def list_jobs(
        self, *, limit: int, offset: int
    ) -> tuple[Sequence[FineTuneJob], bool, int]:
        total = (await self._session.exec(select(sa.func.count()).select_from(FineTuneJob))).one()
        result = await self._session.exec(
            select(FineTuneJob)
            .order_by(sa.desc(FineTuneJob.created_at))
            .limit(limit + 1)
            .offset(offset)
        )
        rows = result.all()
        return rows[:limit], len(rows) > limit, total


class PostgresDriftReportStore:
    """`drift_reports` persistence — see `storages.interface.DriftReportStore`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert(self, report: DriftReport) -> None:
        existing = await self._session.get(DriftReport, report.date)
        if existing is None:
            self._session.add(report)
        else:
            existing.recent_window_days = report.recent_window_days
            existing.baseline_window_days = report.baseline_window_days
            existing.metrics = report.metrics
            existing.any_breach = report.any_breach
            existing.updated_at = naive_utcnow()
            self._session.add(existing)
        await self._session.commit()

    async def get(self, day: str) -> DriftReport | None:
        return await self._session.get(DriftReport, day)

    async def list_recent(self, *, limit: int) -> Sequence[DriftReport]:
        result = await self._session.exec(
            select(DriftReport).order_by(sa.desc(DriftReport.date)).limit(limit)
        )
        return result.all()
