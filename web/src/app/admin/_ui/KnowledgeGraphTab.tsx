import { useEffect, useMemo, useRef, useState } from "react";
import { MenuFoldOutlined, MenuUnfoldOutlined } from "@ant-design/icons";
import {
  Alert,
  Button,
  Divider,
  Empty,
  Flex,
  Input,
  Radio,
  Select,
  Spin,
  Typography,
  message,
} from "antd";
import ForceGraph2D, { type ForceGraphMethods, type NodeObject } from "react-force-graph-2d";
import {
  mergeEntityInto,
  searchEntities,
  updateEntityDescription,
  useKnowledgeGraph,
  useReadyDocuments,
} from "../_logic/useKnowledgeGraph";
import type { EntityResponse, GraphEdge, GraphNode } from "../../../lib/types";

// How long to wait after the last keystroke in the merge-source search box
// before hitting `GET /admin/entities/search` — avoids firing a request per
// keystroke while still feeling responsive.
const MERGE_SEARCH_DEBOUNCE_MS = 300;

// A merge-source candidate, whichever source it came from — a node already
// in the loaded document's graph (can be panned/highlighted on the canvas)
// or a corpus-wide search result (may live in a different document). Picking
// one renames *it* onto the currently focused entity (the canonical spelling
// stays the node the admin has open).
interface MergeCandidate {
  id: string;
  label: string;
  type: string;
  description: string | null;
  documentId: string | null;
}

// Below this zoom level, node labels are hidden (unless the node is hovered
// or search-selected) — a document-scoped graph can have hundreds of
// entities, and drawing every label at once makes the canvas unreadable.
// Labels fade back in as the user zooms toward a legible cluster.
const LABEL_ZOOM_THRESHOLD = 1.4;
const BASE_NODE_RADIUS = 4;
const MAX_NODE_RADIUS = 11;

function computeDegrees(nodes: GraphNode[], edges: GraphEdge[]): Map<string, number> {
  const degrees = new Map<string, number>(nodes.map((n) => [n.id, 0]));
  for (const edge of edges) {
    degrees.set(edge.source, (degrees.get(edge.source) ?? 0) + 1);
    degrees.set(edge.target, (degrees.get(edge.target) ?? 0) + 1);
  }
  return degrees;
}

// Dark-mode categorical slots (this admin UI runs antd's dark algorithm
// unconditionally, see main.tsx) — the dataviz skill's full validated 8-hue
// palette. A node-link graph is scatter-like, so strictly only the first 4
// clear the all-pairs CVD/normal-vision floor; slots 5-8 land in the 6-8 CVD
// floor band, which the skill permits only with secondary encoding — every
// node here already carries a direct text label, satisfying that condition.
// A 9th+ distinct entity type folds into the neutral "Other" bucket below.
const TYPE_COLORS = [
  "#3987e5",
  "#008300",
  "#d55181",
  "#c98500",
  "#199e70",
  "#d95926",
  "#9085e9",
  "#e66767",
];
const OTHER_COLOR = "#8c8c8c";
const MAX_COLORED_TYPES = TYPE_COLORS.length;

const TEXT_PRIMARY = "#ffffff";
const LINK_COLOR = "rgba(195, 194, 183, 0.35)";
// Ring/label color for the currently chosen merge source — distinct from
// the plain white hover/focus ring so "this is what's about to be merged
// away" reads as a different kind of highlight, not just "selected".
const MERGE_SOURCE_COLOR = "#ffc53d";

function useElementSize<T extends HTMLElement>() {
  const ref = useRef<T | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => {
      setSize({ width: entry.contentRect.width, height: entry.contentRect.height });
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return { ref, size };
}

function countByType(nodes: GraphNode[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const node of nodes) {
    counts.set(node.type, (counts.get(node.type) ?? 0) + 1);
  }
  return counts;
}

// Colors go to the most frequent types first, not first-appearance order —
// otherwise a type mentioned once early on could take a color slot from a
// type with 100+ occurrences.
function buildColorScale(typeCounts: Map<string, number>): Map<string, string> {
  const byCountDesc = Array.from(typeCounts.entries()).sort(([, a], [, b]) => b - a);
  const scale = new Map<string, string>();
  byCountDesc.forEach(([type], i) => {
    scale.set(type, i < MAX_COLORED_TYPES ? TYPE_COLORS[i] : OTHER_COLOR);
  });
  return scale;
}

export default function KnowledgeGraphTab() {
  const { documents, loading: documentsLoading } = useReadyDocuments();
  const [documentId, setDocumentId] = useState<string | null>(null);
  const { graph, loading: graphLoading, error, reload } = useKnowledgeGraph(documentId);
  const { ref: containerRef, size } = useElementSize<HTMLDivElement>();
  const fgRef = useRef<ForceGraphMethods | undefined>(undefined);
  const [selectedType, setSelectedType] = useState<string | null>(null);
  const [legendCollapsed, setLegendCollapsed] = useState(false);
  const [hoverNodeId, setHoverNodeId] = useState<string | null>(null);
  const [focusedNodeId, setFocusedNodeId] = useState<string | null>(null);
  const [descriptionDraft, setDescriptionDraft] = useState("");
  const [mergeSourceId, setMergeSourceId] = useState<string | null>(null);
  // Which way the merge runs: "from" renames the picked entity onto the
  // focused one (focused stays canonical); "into" renames the focused entity
  // onto the picked one (picked becomes canonical).
  const [mergeDirection, setMergeDirection] = useState<"from" | "into">("from");
  const [savingDescription, setSavingDescription] = useState(false);
  const [merging, setMerging] = useState(false);
  const [mergeSearchTerm, setMergeSearchTerm] = useState("");
  const [remoteMergeResults, setRemoteMergeResults] = useState<EntityResponse[]>([]);
  const [searchingRemote, setSearchingRemote] = useState(false);

  const typeCounts = useMemo(() => countByType(graph?.nodes ?? []), [graph]);
  const degrees = useMemo(
    () => computeDegrees(graph?.nodes ?? [], graph?.edges ?? []),
    [graph]
  );
  const maxDegree = useMemo(() => Math.max(1, ...degrees.values()), [degrees]);
  const neighborIds = useMemo(() => {
    const activeId = hoverNodeId ?? focusedNodeId;
    if (!activeId || !graph) return null;
    const neighbors = new Set<string>([activeId]);
    for (const edge of graph.edges) {
      if (edge.source === activeId) neighbors.add(edge.target);
      if (edge.target === activeId) neighbors.add(edge.source);
    }
    return neighbors;
  }, [hoverNodeId, focusedNodeId, graph]);
  const colorScale = useMemo(() => buildColorScale(typeCounts), [typeCounts]);
  const legendTypes = useMemo(
    () =>
      Array.from(colorScale.entries()).sort(
        ([a], [b]) => (typeCounts.get(b) ?? 0) - (typeCounts.get(a) ?? 0)
      ),
    [colorScale, typeCounts]
  );

  const graphData = useMemo(
    () => ({
      nodes: (graph?.nodes ?? []).map((n) => ({ ...n })),
      links: (graph?.edges ?? []).map((e) => ({ ...e })),
    }),
    [graph]
  );

  useEffect(() => {
    // Re-heat the simulation whenever a new document's graph loads.
    fgRef.current?.d3ReheatSimulation?.();
    setSelectedType(null);
    setFocusedNodeId(null);
  }, [documentId, graph]);

  function handleLegendClick(type: string) {
    const next = selectedType === type ? null : type;
    setSelectedType(next);
    const filterFn = next ? (node: NodeObject) => (node as unknown as GraphNode).type === next : undefined;
    fgRef.current?.zoomToFit(600, 60, filterFn);
  }

  function centerOnNode(nodeId: string) {
    const node = graphData.nodes.find((n) => n.id === nodeId) as (GraphNode & NodeObject) | undefined;
    if (node && node.x !== undefined && node.y !== undefined) {
      fgRef.current?.centerAt(node.x, node.y, 600);
      fgRef.current?.zoom(4, 600);
    }
  }

  function handleSearchSelect(nodeId: string) {
    setFocusedNodeId(nodeId);
    centerOnNode(nodeId);
  }

  const focusedNode = graph?.nodes.find((n) => n.id === focusedNodeId) ?? null;

  // Local graph nodes come first (so they win the id-dedupe against a
  // remote search result for the same entity) and can be panned/highlighted
  // on the canvas; remote results extend the picker to entities outside the
  // document currently open. `filterOption={false}` on the Select hands us
  // all filtering responsibility, so the local nodes must be narrowed by
  // the search term too — otherwise every document's full node list (which
  // can run into the hundreds) shows unfiltered on every keystroke and the
  // remote matches just get buried after it, reading as "search is broken".
  const mergeCandidates = useMemo<MergeCandidate[]>(() => {
    const term = mergeSearchTerm.trim().toLowerCase();
    const seen = new Set<string>();
    const candidates: MergeCandidate[] = [];
    for (const n of graph?.nodes ?? []) {
      if (n.id === focusedNodeId || seen.has(n.id)) continue;
      if (term && !n.label.toLowerCase().includes(term)) continue;
      seen.add(n.id);
      candidates.push({
        id: n.id,
        label: n.label,
        type: n.type,
        description: n.description,
        documentId: documentId,
      });
    }
    for (const e of remoteMergeResults) {
      if (e.id === focusedNodeId || seen.has(e.id)) continue;
      seen.add(e.id);
      candidates.push({
        id: e.id,
        label: e.name,
        type: e.type,
        description: e.description,
        documentId: e.document_id,
      });
    }
    return candidates;
  }, [graph, remoteMergeResults, focusedNodeId, documentId, mergeSearchTerm]);

  const mergeSourceNode = mergeCandidates.find((c) => c.id === mergeSourceId) ?? null;

  useEffect(() => {
    setDescriptionDraft(focusedNode?.description ?? "");
    setMergeSourceId(null);
    setMergeDirection("from");
    setMergeSearchTerm("");
    setRemoteMergeResults([]);
  }, [focusedNode]);

  // Debounced corpus-wide search as the admin types — a short/empty term
  // just shows the local graph's own nodes (already in `mergeCandidates`),
  // so there's nothing to fetch until there's a real query to narrow by.
  useEffect(() => {
    if (mergeSearchTerm.trim().length < 2) {
      setRemoteMergeResults([]);
      return;
    }
    let cancelled = false;
    setSearchingRemote(true);
    const timer = setTimeout(() => {
      searchEntities(mergeSearchTerm)
        .then((results) => {
          if (!cancelled) setRemoteMergeResults(results);
        })
        .catch(() => {
          if (!cancelled) setRemoteMergeResults([]);
        })
        .finally(() => {
          if (!cancelled) setSearchingRemote(false);
        });
    }, MERGE_SEARCH_DEBOUNCE_MS);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [mergeSearchTerm]);

  function handleMergeSourceChange(nodeId: string | null) {
    setMergeSourceId(nodeId);
    if (nodeId) centerOnNode(nodeId);
  }

  async function handleSaveDescription() {
    if (!focusedNode) return;
    setSavingDescription(true);
    try {
      await updateEntityDescription(focusedNode.id, descriptionDraft);
      message.success("Description updated");
      reload();
    } catch (err) {
      message.error(String((err as Error).message || err));
    } finally {
      setSavingDescription(false);
    }
  }

  async function handleMerge() {
    if (!focusedNode || !mergeSourceNode) return;
    const picked = mergeSourceNode;
    // "from": the picked entity is the alias, the focused one stays
    // canonical. "into": the focused entity is the alias, the picked one
    // becomes canonical instead.
    const [alias, canonical] =
      mergeDirection === "from" ? [picked, focusedNode] : [focusedNode, picked];
    setMerging(true);
    try {
      const result = await mergeEntityInto(
        { name: alias.label, type: alias.type },
        { name: canonical.label, type: canonical.type }
      );
      message.success(
        `Merged "${alias.label}" into "${canonical.label}" (${result.entities_renamed} renamed ` +
          `across the corpus, ${result.entities_merged} duplicate node(s) removed)`
      );
      setFocusedNodeId(null);
      reload();
    } catch (err) {
      message.error(String((err as Error).message || err));
    } finally {
      setMerging(false);
    }
  }

  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Knowledge graph
      </Typography.Title>
      <Typography.Paragraph type="secondary" style={{ marginBottom: 0 }}>
        Entities and relations extracted from a document at ingestion time (one node per entity, one
        edge per relation). Document-scoped — the same entity mentioned in two documents shows up as
        two separate nodes.
      </Typography.Paragraph>

      {error && <Alert type="error" message={error} showIcon />}

      <Flex gap={16} align="stretch">
        <div
          ref={containerRef}
          style={{
            flex: 1,
            minWidth: 0,
            height: 720,
            border: "1px solid rgba(255,255,255,0.12)",
            borderRadius: 8,
            overflow: "hidden",
            position: "relative",
          }}
        >
          {graphLoading && (
            <Flex align="center" justify="center" style={{ position: "absolute", inset: 0, zIndex: 1 }}>
              <Spin />
            </Flex>
          )}
          {!graphLoading && documentId !== null && graphData.nodes.length === 0 && (
            <Flex align="center" justify="center" style={{ height: "100%" }}>
              <Empty description="No entities extracted for this document" />
            </Flex>
          )}
          {!graphLoading && documentId === null && (
            <Flex align="center" justify="center" style={{ height: "100%" }}>
              <Empty description="Choose a document to view its knowledge graph" />
            </Flex>
          )}
          {size.width > 0 && graphData.nodes.length > 0 && (
            <ForceGraph2D
              ref={fgRef}
              width={size.width}
              height={size.height}
              graphData={graphData}
              backgroundColor="transparent"
              nodeLabel={(node) => {
                const n = node as unknown as GraphNode;
                return n.description ? `${n.label}: ${n.description}` : n.label;
              }}
              nodeColor={(node) => colorScale.get((node as unknown as GraphNode).type) ?? OTHER_COLOR}
              onNodeHover={(node) => setHoverNodeId(node ? (node as unknown as GraphNode).id : null)}
              onNodeClick={(node) => handleSearchSelect((node as unknown as GraphNode).id)}
              onBackgroundClick={() => setFocusedNodeId(null)}
              nodeCanvasObject={(node, ctx, globalScale) => {
                const n = node as unknown as GraphNode & NodeObject;
                const typeMatch = selectedType === null || n.type === selectedType;
                const isNeighbor = neighborIds === null || neighborIds.has(n.id);
                const isMergeSource = n.id === mergeSourceId;
                const isActive = n.id === hoverNodeId || n.id === focusedNodeId || isMergeSource;
                // The merge target is never dimmed — it needs to stay legible
                // even when it isn't a neighbor of the focused (source) node,
                // so the user can compare source vs. destination at a glance.
                const dimmed = (!typeMatch || !isNeighbor) && !isMergeSource;

                const degree = degrees.get(n.id) ?? 0;
                const radius =
                  BASE_NODE_RADIUS + (MAX_NODE_RADIUS - BASE_NODE_RADIUS) * Math.sqrt(degree / maxDegree);

                ctx.globalAlpha = dimmed ? 0.15 : 1;
                ctx.beginPath();
                ctx.arc(n.x ?? 0, n.y ?? 0, radius, 0, 2 * Math.PI);
                ctx.fillStyle = colorScale.get(n.type) ?? OTHER_COLOR;
                ctx.fill();
                if (isMergeSource) {
                  ctx.lineWidth = 2.5 / globalScale;
                  ctx.strokeStyle = MERGE_SOURCE_COLOR;
                  ctx.stroke();
                } else if (isActive) {
                  ctx.lineWidth = 1.5 / globalScale;
                  ctx.strokeStyle = TEXT_PRIMARY;
                  ctx.stroke();
                }

                // Labels only render once zoomed in enough to have room, or for
                // whichever node is currently hovered/searched — otherwise a
                // dense graph draws hundreds of overlapping labels at once.
                const showLabel = isActive || (!dimmed && globalScale >= LABEL_ZOOM_THRESHOLD);
                if (!showLabel) {
                  ctx.globalAlpha = 1;
                  return;
                }

                const fontSize = 11 / globalScale;
                ctx.font = `${isActive ? "600 " : ""}${fontSize}px sans-serif`;
                ctx.textAlign = "center";
                ctx.textBaseline = "top";
                ctx.fillStyle = isMergeSource ? MERGE_SOURCE_COLOR : TEXT_PRIMARY;
                ctx.fillText(n.label, n.x ?? 0, (n.y ?? 0) + radius + 2);
                ctx.globalAlpha = 1;
              }}
              nodePointerAreaPaint={(node, color, ctx) => {
                const n = node as unknown as NodeObject;
                ctx.fillStyle = color;
                ctx.beginPath();
                ctx.arc(n.x ?? 0, n.y ?? 0, 7, 0, 2 * Math.PI);
                ctx.fill();
              }}
              linkLabel={(link) => (link as unknown as { relation: string }).relation}
              linkColor={(link) => {
                if (neighborIds === null) return LINK_COLOR;
                const l = link as unknown as { source: NodeObject | string; target: NodeObject | string };
                const sourceId = typeof l.source === "string" ? l.source : (l.source as GraphNode).id;
                const targetId = typeof l.target === "string" ? l.target : (l.target as GraphNode).id;
                const connected = neighborIds.has(sourceId) && neighborIds.has(targetId);
                return connected ? "rgba(255,255,255,0.75)" : LINK_COLOR;
              }}
              linkWidth={(link) => {
                if (neighborIds === null) return 1;
                const l = link as unknown as { source: NodeObject | string; target: NodeObject | string };
                const sourceId = typeof l.source === "string" ? l.source : (l.source as GraphNode).id;
                const targetId = typeof l.target === "string" ? l.target : (l.target as GraphNode).id;
                return neighborIds.has(sourceId) && neighborIds.has(targetId) ? 2 : 1;
              }}
              linkDirectionalArrowLength={4}
              linkDirectionalArrowRelPos={1}
            />
          )}
        </div>

        <div
          style={{
            width: legendCollapsed ? 40 : 220,
            flexShrink: 0,
            transition: "width 0.2s ease",
            border: "1px solid rgba(255,255,255,0.12)",
            borderRadius: 8,
            position: "relative",
            overflow: "hidden",
          }}
        >
          <Button
            type="text"
            size="small"
            icon={legendCollapsed ? <MenuUnfoldOutlined /> : <MenuFoldOutlined />}
            onClick={() => setLegendCollapsed((c) => !c)}
            style={{ position: "absolute", top: 4, right: 4, zIndex: 1 }}
          />
          {!legendCollapsed && (
            <Flex vertical gap={10} style={{ padding: "40px 12px 12px", height: 720, overflowY: "auto" }}>
              <Select
                style={{ width: "100%" }}
                placeholder="Choose a document"
                loading={documentsLoading}
                value={documentId ?? undefined}
                onChange={(value) => setDocumentId(value)}
                options={documents.map((doc) => ({
                  value: doc.id,
                  label: doc.title || doc.source_uri,
                }))}
                notFoundContent={documentsLoading ? <Spin size="small" /> : "No ready documents yet"}
              />
              {graphData.nodes.length > 0 && (
                <Select
                  style={{ width: "100%" }}
                  placeholder="Find an entity"
                  showSearch
                  allowClear
                  value={focusedNodeId ?? undefined}
                  onChange={(value) => (value ? handleSearchSelect(value) : setFocusedNodeId(null))}
                  onClear={() => setFocusedNodeId(null)}
                  filterOption={(input, option) =>
                    (option?.label as string).toLowerCase().includes(input.toLowerCase())
                  }
                  options={(graph?.nodes ?? []).map((n) => ({
                    value: n.id,
                    label: `${n.label} (${n.type})`,
                  }))}
                />
              )}
              {focusedNode && (
                <>
                  <Divider style={{ margin: "4px 0" }} />
                  <Flex vertical gap={8}>
                    <Typography.Text strong ellipsis>
                      {focusedNode.label}
                    </Typography.Text>
                    <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                      {focusedNode.type}
                    </Typography.Text>
                    <Input.TextArea
                      placeholder="Description"
                      autoSize={{ minRows: 2, maxRows: 4 }}
                      value={descriptionDraft}
                      onChange={(e) => setDescriptionDraft(e.target.value)}
                    />
                    <Button
                      size="small"
                      loading={savingDescription}
                      onClick={handleSaveDescription}
                      disabled={descriptionDraft === (focusedNode.description ?? "")}
                    >
                      Save description
                    </Button>
                    <Typography.Text type="secondary" style={{ fontSize: 11 }}>
                      Immediate, but re-ingesting this document overwrites it again.
                    </Typography.Text>
                    <Divider style={{ margin: "4px 0" }} />
                    <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                      Merge with another entity (same real-world thing, different spelling):
                    </Typography.Text>
                    <Radio.Group
                      size="small"
                      optionType="button"
                      value={mergeDirection}
                      onChange={(e) => setMergeDirection(e.target.value)}
                      options={[
                        { label: "Merge from", value: "from" },
                        { label: "Merge into", value: "into" },
                      ]}
                    />
                    <Typography.Text type="secondary" style={{ fontSize: 11 }}>
                      {mergeDirection === "from"
                        ? `The entity you pick below is renamed into "${focusedNode.label}" (stays canonical).`
                        : `"${focusedNode.label}" is renamed into the entity you pick below (it becomes canonical).`}
                    </Typography.Text>
                    <Select
                      style={{ width: "100%" }}
                      placeholder="Search entities (this document + the rest of the corpus)"
                      showSearch
                      allowClear
                      value={mergeSourceId ?? undefined}
                      onChange={(value) => handleMergeSourceChange(value ?? null)}
                      onSearch={setMergeSearchTerm}
                      filterOption={false}
                      notFoundContent={searchingRemote ? <Spin size="small" /> : "No matches"}
                      options={mergeCandidates.map((c) => ({
                        value: c.id,
                        label:
                          c.documentId !== null && c.documentId !== documentId
                            ? `${c.label} (${c.type}) — other document`
                            : `${c.label} (${c.type})`,
                      }))}
                    />
                    {mergeSourceNode && (
                      <Flex
                        vertical
                        gap={2}
                        style={{
                          padding: 8,
                          borderRadius: 6,
                          border: `1px solid ${MERGE_SOURCE_COLOR}`,
                          background: "rgba(255, 197, 61, 0.08)",
                        }}
                      >
                        <Typography.Text style={{ fontSize: 12 }} ellipsis>
                          <span style={{ color: MERGE_SOURCE_COLOR }}>●</span> {mergeSourceNode.label}
                        </Typography.Text>
                        <Typography.Text type="secondary" style={{ fontSize: 11 }}>
                          {mergeSourceNode.type}
                          {mergeSourceNode.description ? ` — ${mergeSourceNode.description}` : ""}
                          {mergeSourceNode.documentId !== null &&
                          mergeSourceNode.documentId !== documentId
                            ? " (from another document)"
                            : ""}
                        </Typography.Text>
                      </Flex>
                    )}
                    <Button
                      size="small"
                      type="primary"
                      loading={merging}
                      disabled={!mergeSourceId}
                      onClick={handleMerge}
                    >
                      Merge
                    </Button>
                    <Typography.Text type="secondary" style={{ fontSize: 11 }}>
                      Renames every matching entity across every document now, and every future
                      ingestion converges on the canonical spelling.
                    </Typography.Text>
                  </Flex>
                </>
              )}
              {legendTypes.map(([type, color]) => (
                <Flex
                  key={type}
                  align="center"
                  gap={6}
                  onClick={() => handleLegendClick(type)}
                  style={{
                    cursor: "pointer",
                    opacity: selectedType && selectedType !== type ? 0.45 : 1,
                  }}
                >
                  <span
                    style={{
                      width: 10,
                      height: 10,
                      borderRadius: "50%",
                      background: color,
                      display: "inline-block",
                      flexShrink: 0,
                    }}
                  />
                  <Typography.Text
                    type="secondary"
                    style={{ fontSize: 12, fontWeight: selectedType === type ? 600 : 400 }}
                  >
                    {type} ({typeCounts.get(type) ?? 0})
                  </Typography.Text>
                </Flex>
              ))}
            </Flex>
          )}
        </div>
      </Flex>
      {legendTypes.length > 0 && (
        <Typography.Text type="secondary" style={{ fontSize: 12 }}>
          Labels appear as you zoom in, or hover/search for a node to reveal it and its connections.
          Hover a node for its description; hover an edge for its relation. Arrow points from source to
          target.
        </Typography.Text>
      )}
    </Flex>
  );
}
