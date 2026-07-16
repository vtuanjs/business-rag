import { useEffect, useMemo, useRef, useState } from "react";
import { Alert, Empty, Flex, Select, Spin, Typography } from "antd";
import ForceGraph2D, { type ForceGraphMethods, type NodeObject } from "react-force-graph-2d";
import { useKnowledgeGraph, useReadyDocuments } from "../_logic/useKnowledgeGraph";
import type { GraphNode } from "../../../lib/types";

// Dark-mode categorical slots (this admin UI runs antd's dark algorithm
// unconditionally, see main.tsx) — first 4 of the dataviz skill's validated
// 8-slot palette (the only span that clears the all-pairs CVD/normal-vision
// floors, required for a scatter-like node-link graph). A 5th+ distinct
// entity type folds into the neutral "Other" bucket below, direct-labeled
// per the palette's relief requirement for this slot span.
const TYPE_COLORS = ["#3987e5", "#008300", "#d55181", "#c98500"];
const OTHER_COLOR = "#8c8c8c";
const MAX_COLORED_TYPES = TYPE_COLORS.length;

const TEXT_PRIMARY = "#ffffff";
const LINK_COLOR = "rgba(195, 194, 183, 0.35)";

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

function buildColorScale(nodes: GraphNode[]): Map<string, string> {
  const seen: string[] = [];
  for (const node of nodes) {
    if (!seen.includes(node.type)) seen.push(node.type);
  }
  const scale = new Map<string, string>();
  seen.forEach((type, i) => {
    scale.set(type, i < MAX_COLORED_TYPES ? TYPE_COLORS[i] : OTHER_COLOR);
  });
  return scale;
}

export default function KnowledgeGraphTab() {
  const { documents, loading: documentsLoading } = useReadyDocuments();
  const [documentId, setDocumentId] = useState<string | null>(null);
  const { graph, loading: graphLoading, error } = useKnowledgeGraph(documentId);
  const { ref: containerRef, size } = useElementSize<HTMLDivElement>();
  const fgRef = useRef<ForceGraphMethods | undefined>(undefined);

  const colorScale = useMemo(() => buildColorScale(graph?.nodes ?? []), [graph]);
  const legendTypes = useMemo(() => Array.from(colorScale.entries()), [colorScale]);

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
  }, [documentId, graph]);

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

      <Select
        style={{ maxWidth: 420 }}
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

      {error && <Alert type="error" message={error} showIcon />}

      {legendTypes.length > 0 && (
        <Flex gap={16} wrap="wrap">
          {legendTypes.map(([type, color]) => (
            <Flex key={type} align="center" gap={6}>
              <span
                style={{
                  width: 10,
                  height: 10,
                  borderRadius: "50%",
                  background: color,
                  display: "inline-block",
                }}
              />
              <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                {type}
              </Typography.Text>
            </Flex>
          ))}
        </Flex>
      )}

      <div
        ref={containerRef}
        style={{
          height: 600,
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
            nodeCanvasObject={(node, ctx, globalScale) => {
              const n = node as unknown as GraphNode & NodeObject;
              const radius = 5;
              ctx.beginPath();
              ctx.arc(n.x ?? 0, n.y ?? 0, radius, 0, 2 * Math.PI);
              ctx.fillStyle = colorScale.get(n.type) ?? OTHER_COLOR;
              ctx.fill();

              const fontSize = 11 / globalScale;
              ctx.font = `${fontSize}px sans-serif`;
              ctx.textAlign = "center";
              ctx.textBaseline = "top";
              ctx.fillStyle = TEXT_PRIMARY;
              ctx.fillText(n.label, n.x ?? 0, (n.y ?? 0) + radius + 2);
            }}
            nodePointerAreaPaint={(node, color, ctx) => {
              const n = node as unknown as NodeObject;
              ctx.fillStyle = color;
              ctx.beginPath();
              ctx.arc(n.x ?? 0, n.y ?? 0, 7, 0, 2 * Math.PI);
              ctx.fill();
            }}
            linkLabel={(link) => (link as unknown as { relation: string }).relation}
            linkColor={() => LINK_COLOR}
            linkDirectionalArrowLength={4}
            linkDirectionalArrowRelPos={1}
          />
        )}
      </div>
      {legendTypes.length > 0 && (
        <Typography.Text type="secondary" style={{ fontSize: 12 }}>
          Hover a node for its description; hover an edge for its relation. Arrow points from source to
          target.
        </Typography.Text>
      )}
    </Flex>
  );
}
