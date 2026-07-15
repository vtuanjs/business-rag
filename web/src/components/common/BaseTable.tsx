import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Flex, Pagination, Table } from "antd";
import type { TableProps } from "antd";
import type { ColumnType, ColumnsType } from "antd/es/table";

// A column with no explicit `width` still needs *some* share of the summed
// scroll width below — this is only a sizing fallback, not a rendered
// minimum, so it doesn't need to match any particular column's real content.
const FALLBACK_COLUMN_WIDTH = 150;

const MIN_COLUMN_WIDTH = 60;

// AntD's `fixed` table layout (required below so `ellipsis` truncates
// reliably — see the comment on `tableLayout`) only lays out correctly when
// `scroll.x` is a concrete pixel number; pairing it with the "max-content"
// keyword silently drops every column but one. Summing each column's own
// `width` gives exactly the number that makes the two agree, with no needed
// input from the caller.
function computeScrollX<T>(columns: ColumnsType<T> | undefined): number | undefined {
  if (!columns || columns.length === 0) return undefined;
  return columns.reduce((sum: number, col) => {
    const width = "width" in col ? col.width : undefined;
    return sum + (typeof width === "number" ? width : FALLBACK_COLUMN_WIDTH);
  }, 0);
}

// Stable per-column identity for the resize-width map — column objects are
// frequently re-created (inline literals) on every parent render, so we key
// off `key`/`dataIndex`/position rather than object identity.
function columnKey<T>(col: ColumnType<T>, index: number): string {
  if (col.key != null) return String(col.key);
  if ("dataIndex" in col && col.dataIndex != null) return String(col.dataIndex);
  return `col-${index}`;
}

function loadStoredJson<T>(key: string | undefined, isValid: (value: unknown) => value is T): T | null {
  if (!key || typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return isValid(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((entry) => typeof entry === "string");
}

function isWidthMap(value: unknown): value is Record<string, number> {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value) &&
    Object.values(value).every((entry) => typeof entry === "number")
  );
}

// Order and widths are stored under separate keys derived from the caller's
// `storageKey` — they can change independently (a resize doesn't touch
// order and vice versa), and keeping them separate avoids one write
// clobbering the other if a future caller only wants one persisted.
function orderStorageKey(storageKey: string | undefined) {
  return storageKey ? `${storageKey}:order` : undefined;
}
function widthsStorageKey(storageKey: string | undefined) {
  return storageKey ? `${storageKey}:widths` : undefined;
}

interface ResizableTitleProps extends React.HTMLAttributes<HTMLTableCellElement> {
  width?: number;
  onResize?: (width: number) => void;
  columnKey?: string;
  reorderable?: boolean;
  onColumnReorder?: (sourceKey: string, targetKey: string) => void;
}

// Drag handle grafted onto the header `<th>` so any BaseTable column can be
// resized by dragging its right edge. AntD's Table has no built-in column
// resizing, and every column already carries a fixed pixel `width` (required
// for `tableLayout="fixed"`'s `ellipsis` truncation, see computeScrollX) —
// this just makes that width mutable from the header instead of only from
// props. When `reorderable` is set, the whole header cell is additionally a
// native HTML5 drag source/target — dropping one header onto another moves
// the dragged column to that position (see BaseTable's `order` state).
function ResizableTitle({
  width,
  onResize,
  columnKey,
  reorderable,
  onColumnReorder,
  style,
  children,
  ...restProps
}: ResizableTitleProps) {
  const thRef = useRef<HTMLTableCellElement>(null);
  const startXRef = useRef(0);
  const startWidthRef = useRef(0);
  const [resizing, setResizing] = useState(false);

  const handleMouseMove = useCallback(
    (e: MouseEvent) => {
      const delta = e.clientX - startXRef.current;
      onResize?.(Math.max(MIN_COLUMN_WIDTH, startWidthRef.current + delta));
    },
    [onResize],
  );

  const handleMouseUp = useCallback(() => {
    setResizing(false);
    document.removeEventListener("mousemove", handleMouseMove);
    document.removeEventListener("mouseup", handleMouseUp);
  }, [handleMouseMove]);

  const handleMouseDown = useCallback(
    (e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();
      startXRef.current = e.clientX;
      startWidthRef.current = thRef.current?.offsetWidth ?? width ?? FALLBACK_COLUMN_WIDTH;
      setResizing(true);
      document.addEventListener("mousemove", handleMouseMove);
      document.addEventListener("mouseup", handleMouseUp);
    },
    [handleMouseMove, handleMouseUp, width],
  );

  const dragProps = reorderable
    ? {
        draggable: true,
        onDragStart: (e: React.DragEvent<HTMLTableCellElement>) => {
          e.dataTransfer.setData("text/plain", columnKey ?? "");
          e.dataTransfer.effectAllowed = "move";
        },
        onDragOver: (e: React.DragEvent<HTMLTableCellElement>) => e.preventDefault(),
        onDrop: (e: React.DragEvent<HTMLTableCellElement>) => {
          e.preventDefault();
          const sourceKey = e.dataTransfer.getData("text/plain");
          if (sourceKey && columnKey && sourceKey !== columnKey) {
            onColumnReorder?.(sourceKey, columnKey);
          }
        },
      }
    : undefined;

  if (width === undefined || !onResize) {
    return (
      <th style={{ ...style, cursor: reorderable ? "move" : style?.cursor }} {...dragProps} {...restProps}>
        {children}
      </th>
    );
  }

  return (
    <th
      ref={thRef}
      style={{ ...style, position: "relative", cursor: reorderable ? "move" : style?.cursor }}
      {...dragProps}
      {...restProps}
    >
      {children}
      <span
        onMouseDown={handleMouseDown}
        style={{
          position: "absolute",
          right: -4,
          top: 0,
          bottom: 0,
          width: 8,
          cursor: "col-resize",
          userSelect: "none",
          touchAction: "none",
          zIndex: 1,
          background: resizing ? "rgba(5, 145, 255, 0.3)" : undefined,
        }}
      />
    </th>
  );
}

// Cursor pagination for endpoints that only return `{items, has_more}` with
// no total count (most admin list endpoints in ai_tutor.api.admin). AntD's
// <Pagination> needs *some* total to render page numbers, so we feed it a
// lower-bound estimate that's always consistent with `hasMore`: exactly
// `offset + items.length` on the last page, or one page further than the
// current one otherwise — enough to keep Next enabled and the page count
// accurate as the user pages forward, without ever claiming a page exists
// past what the backend has confirmed. When the endpoint does return an
// exact `total` (e.g. `/admin/tools`), pass it and skip the estimate/"of
// many" entirely.
export interface BaseTablePaging {
  offset: number;
  pageSize: number;
  hasMore: boolean;
  itemCount: number;
  onPageChange: (page: number) => void;
  total?: number;
}

interface BaseTableProps<T extends object> extends Omit<TableProps<T>, "pagination"> {
  // Server-side cursor pagination: `dataSource` is just the current page.
  paging?: BaseTablePaging;
  // Client-side pagination: `dataSource` already holds the full list (e.g.
  // fully fetched then filtered/grouped in the browser), so AntD can compute
  // an exact total itself. Mutually exclusive with `paging`.
  pageSize?: number;
  // Opt-in drag-to-reorder: dragging a header onto another moves it there.
  reorderableColumns?: boolean;
  // When set, column order (if `reorderableColumns`) and resized widths are
  // persisted to `localStorage` (under `${storageKey}:order`/`:widths`) and
  // restored on mount — must be unique per table/view (e.g.
  // "admin-spans-columns"), since it's a plain global key.
  storageKey?: string;
}

// Shared AntD Table wrapper for admin list views. Default (neither prop
// passed) renders a plain, unpaginated table. New list views should default
// to `paging` if the backend endpoint is offset/limit + has_more (mirror the
// _logic/use*.ts hooks already doing this — useEscalations/useSpans),
// or `pageSize` if the view fetches/derives its full dataset
// client-side (mirror useThreadSessions).
export default function BaseTable<T extends object>({
  paging,
  pageSize,
  loading,
  scroll,
  reorderableColumns,
  storageKey,
  ...tableProps
}: BaseTableProps<T>) {
  const currentPage = paging ? Math.floor(paging.offset / paging.pageSize) + 1 : undefined;
  const estimatedTotal = paging
    ? (paging.total ??
      (paging.hasMore ? paging.offset + paging.pageSize + 1 : paging.offset + paging.itemCount))
    : undefined;

  // Per-column resized widths, keyed by columnKey — seeded lazily from each
  // column's own `width` (see ResizableTitle) rather than up front, so a
  // caller changing `columns` doesn't require resetting this state. Restored
  // from `localStorage` if `storageKey` is set.
  const [widths, setWidths] = useState<Record<string, number>>(
    () => loadStoredJson(widthsStorageKey(storageKey), isWidthMap) ?? {},
  );

  useEffect(() => {
    const key = widthsStorageKey(storageKey);
    if (!key || typeof window === "undefined") return;
    try {
      window.localStorage.setItem(key, JSON.stringify(widths));
    } catch {
      // localStorage unavailable/full — resizing still works for the session.
    }
  }, [storageKey, widths]);

  // Display order of columns, by key — `null` means "caller's order",
  // recomputed lazily on first drag (or restored from `localStorage` if
  // `storageKey` is set). Keys are derived from the caller's *original*
  // column array (not post-reorder position) so they stay stable across
  // re-renders regardless of how the array is currently arranged.
  const [order, setOrder] = useState<string[] | null>(
    () => loadStoredJson(orderStorageKey(storageKey), isStringArray),
  );

  useEffect(() => {
    const key = orderStorageKey(storageKey);
    if (!key || order == null || typeof window === "undefined") return;
    try {
      window.localStorage.setItem(key, JSON.stringify(order));
    } catch {
      // localStorage unavailable/full — reordering still works for the session.
    }
  }, [storageKey, order]);

  const keyedColumns = useMemo(
    () =>
      (tableProps.columns ?? []).map((col, index) => ({
        key: columnKey(col as ColumnType<T>, index),
        col,
      })),
    [tableProps.columns],
  );

  const orderedKeyedColumns = useMemo(() => {
    if (!order) return keyedColumns;
    const byKey = new Map(keyedColumns.map((entry) => [entry.key, entry]));
    const ordered = order.map((key) => byKey.get(key)).filter((entry) => entry != null);
    const known = new Set(order);
    const extra = keyedColumns.filter((entry) => !known.has(entry.key));
    return [...ordered, ...extra];
  }, [keyedColumns, order]);

  const handleColumnReorder = useCallback(
    (sourceKey: string, targetKey: string) => {
      setOrder((prev) => {
        const current = prev ?? keyedColumns.map((entry) => entry.key);
        const next = current.filter((key) => key !== sourceKey);
        const targetIndex = next.indexOf(targetKey);
        next.splice(targetIndex, 0, sourceKey);
        return next;
      });
    },
    [keyedColumns],
  );

  const resizableColumns = useMemo<ColumnsType<T> | undefined>(() => {
    return orderedKeyedColumns.map(({ key, col }) => {
      const width = widths[key] ?? (typeof col.width === "number" ? col.width : FALLBACK_COLUMN_WIDTH);
      return {
        ...col,
        width,
        onHeaderCell: () => ({
          width,
          onResize: (newWidth: number) => setWidths((prev) => ({ ...prev, [key]: newWidth })),
          columnKey: key,
          reorderable: reorderableColumns,
          onColumnReorder: handleColumnReorder,
        }),
      } as ColumnType<T>;
    });
  }, [orderedKeyedColumns, widths, reorderableColumns, handleColumnReorder]);

  return (
    <Flex vertical gap={8}>
      <Table<T>
        {...tableProps}
        columns={resizableColumns}
        components={{
          header: { cell: ResizableTitle },
        }}
        // Without an explicit `scroll.x`, AntD lets a wide table overflow its
        // container and the whole page (sidebar, header, Refresh button)
        // scrolls horizontally with it — summing the columns' own widths
        // makes the Table's own body the scroll container instead, so
        // everything outside it stays put. A caller-supplied `scroll` wins.
        scroll={scroll ?? { x: computeScrollX(resizableColumns) }}
        // AntD's default `table-layout: auto` sizes each column to fit its
        // content BEFORE `ellipsis`'s CSS truncation applies — an unbreakable
        // long string (base64, a URL, a token) just widens the column instead
        // of being clipped, so a column's `width` was only ever a hint. Fixed
        // layout makes `width` authoritative, so `ellipsis` columns actually
        // truncate regardless of content shape. (Needs a numeric `scroll.x`,
        // not "max-content", to lay out correctly — see computeScrollX.)
        tableLayout="fixed"
        loading={loading}
        pagination={
          paging
            ? false
            : pageSize
              ? {
                  pageSize,
                  showSizeChanger: false,
                  showTotal: (total, range) => `${range[0]}-${range[1]} of ${total}`,
                }
              : false
        }
      />
      {paging && (
        <Flex justify="flex-end">
          <Pagination
            size="small"
            disabled={!!loading}
            current={currentPage}
            pageSize={paging.pageSize}
            total={estimatedTotal}
            showSizeChanger={false}
            showTotal={(_, range) =>
              paging.total == null && paging.hasMore
                ? `${range[0]}-${range[1]} of many`
                : `${range[0]}-${range[1]} of ${estimatedTotal}`
            }
            onChange={(page) => paging.onPageChange(page)}
          />
        </Flex>
      )}
    </Flex>
  );
}
