"""Rolls a `Document` container's status up from its `DocumentFile`s. A
container is only as done as its least-done file: any FAILED file makes the
whole document FAILED (loud, so a partial ingestion is visible), else any
still-in-flight file keeps it PROCESSING/PENDING, and only an all-READY set
(non-empty) reads as READY. An empty container (no files yet) is PENDING."""

from collections.abc import Iterable

from storages.postgres.models import DocumentStatus


def aggregate_document_status(file_statuses: Iterable[str]) -> DocumentStatus:
    statuses = {DocumentStatus(s) for s in file_statuses}
    if not statuses:
        return DocumentStatus.PENDING
    if DocumentStatus.FAILED in statuses:
        return DocumentStatus.FAILED
    if DocumentStatus.PROCESSING in statuses:
        return DocumentStatus.PROCESSING
    if DocumentStatus.PENDING in statuses:
        return DocumentStatus.PENDING
    return DocumentStatus.READY
