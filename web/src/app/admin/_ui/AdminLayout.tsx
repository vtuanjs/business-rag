import {
  ApartmentOutlined,
  ApiOutlined,
  CheckSquareOutlined,
  ClockCircleOutlined,
  ClusterOutlined,
  CloudUploadOutlined,
  DashboardOutlined,
  DatabaseOutlined,
  ExperimentOutlined,
  FileTextOutlined,
  LogoutOutlined,
  NodeIndexOutlined,
  RadarChartOutlined,
  RollbackOutlined,
  ShareAltOutlined,
  ToolOutlined,
  UnorderedListOutlined,
} from "@ant-design/icons";
import { useEffect, useState } from "react";
import { Button, Flex, Layout, Menu, Typography } from "antd";
import type { MenuProps } from "antd";
import { Outlet, useLocation, useNavigate } from "react-router-dom";
import { logout } from "../../../lib/auth";

const { Sider, Content } = Layout;

// Sidebar nav grouped the way Langfuse groups theirs (Observability /
// Evaluation) — the admin dashboard's stated visual reference. Each section is
// a collapsible SubMenu (rather than a flat group divider) since several
// sections now hold many items; the active section is derived from the URL
// rather than local state so a reload/deep link lands on the right item.
const NAV_ITEMS: MenuProps["items"] = [
  { key: "/admin/dashboard", icon: <DashboardOutlined />, label: "Dashboard" },
  {
    key: "observability",
    label: "Observability",
    children: [
      { key: "/admin/thread", icon: <ClockCircleOutlined />, label: "Thread" },
      { key: "/admin/spans", icon: <NodeIndexOutlined />, label: "Spans" },
    ],
  },
  {
    key: "knowledge-base",
    label: "Knowledge base",
    children: [
      { key: "/admin/documents", icon: <CloudUploadOutlined />, label: "Documents" },
      { key: "/admin/knowledge-graph", icon: <ShareAltOutlined />, label: "Knowledge graph" },
    ],
  },
  {
    key: "prompt-management",
    label: "Prompt management",
    children: [{ key: "/admin/prompts", icon: <FileTextOutlined />, label: "Prompts" }],
  },
  {
    key: "tools",
    label: "Tools",
    children: [
      { key: "/admin/tool-domains", icon: <ApartmentOutlined />, label: "Tool domains" },
      { key: "/admin/tools", icon: <ToolOutlined />, label: "Tools" },
    ],
  },
  {
    key: "evaluation",
    label: "Evaluation",
    children: [
      { key: "/admin/datasets", icon: <DatabaseOutlined />, label: "Dataset" },
      { key: "/admin/criteria", icon: <CheckSquareOutlined />, label: "Criteria" },
      { key: "/admin/evaluate", icon: <ExperimentOutlined />, label: "Evaluations" },
      { key: "/admin/evals/runs", icon: <UnorderedListOutlined />, label: "Run" },
      { key: "/admin/retrieval-evals", icon: <RadarChartOutlined />, label: "Retrieval eval" },
      {
        key: "/admin/retrieval-evals/runs",
        icon: <UnorderedListOutlined />,
        label: "Retrieval runs",
      },
    ],
  },
  {
    key: "ai-gateway",
    label: "AI Gateway",
    children: [
      { key: "/admin/ai-gateway/circuit-breakers", icon: <ApiOutlined />, label: "Circuit Breakers" },
      { key: "/admin/ai-gateway/kv-cache", icon: <DatabaseOutlined />, label: "KV Cache" },
      { key: "/admin/ai-gateway/semantic-cache", icon: <ClusterOutlined />, label: "Semantic Cache" },
    ],
  },
];

function leafKeys(items: MenuProps["items"]): string[] {
  return (items ?? []).flatMap((item) => {
    if (!item || !("key" in item)) return [];
    if ("children" in item && item.children) return leafKeys(item.children as MenuProps["items"]);
    return [item.key as string];
  });
}

function selectedKeyFor(pathname: string): string {
  const match = leafKeys(NAV_ITEMS).find((key) => pathname === key || pathname.startsWith(`${key}/`));
  return match ?? "/admin/dashboard";
}

function openKeyFor(pathname: string): string[] {
  const key = selectedKeyFor(pathname);
  const parent = (NAV_ITEMS ?? []).find(
    (item) =>
      item &&
      "children" in item &&
      item.children?.some((child) => child && "key" in child && child.key === key),
  );
  return parent ? [parent.key as string] : [];
}

export default function AdminLayout() {
  const navigate = useNavigate();
  const location = useLocation();
  const [openKeys, setOpenKeys] = useState<string[]>(() => openKeyFor(location.pathname));

  useEffect(() => {
    setOpenKeys((keys) => Array.from(new Set([...keys, ...openKeyFor(location.pathname)])));
  }, [location.pathname]);

  return (
    <Layout style={{ minHeight: "100vh" }}>
      <Sider
        width={240}
        theme="dark"
        style={{ position: "sticky", top: 0, insetInlineStart: 0, height: "100vh", overflow: "auto" }}
      >
        <div className="app-sidebar-wrap">
          <Flex vertical justify="space-between" style={{ minHeight: "100%" }}>
            <Flex vertical gap={12} className="app-sidebar-top">
              <div style={{ padding: "20px 20px 8px" }}>
                <Typography.Title level={4} style={{ margin: 0, color: "inherit" }}>
                  Study Buddy
                </Typography.Title>
                <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                  Admin
                </Typography.Text>
              </div>

              <Menu
                theme="dark"
                mode="inline"
                items={NAV_ITEMS}
                selectedKeys={[selectedKeyFor(location.pathname)]}
                openKeys={openKeys}
                onOpenChange={(keys) => setOpenKeys(keys)}
                onClick={({ key }) => navigate(key)}
                style={{ borderInlineEnd: "none" }}
              />
            </Flex>

            <Flex vertical align="center" gap={8} className="app-sidebar-footer" style={{ padding: 16 }}>
              <Button
                type="text"
                icon={<RollbackOutlined />}
                onClick={() => navigate("/")}
                block
                style={{ color: "inherit" }}
              >
                Back to chat
              </Button>
              <Button type="text" icon={<LogoutOutlined />} onClick={logout} block style={{ color: "inherit" }}>
                Sign out
              </Button>
            </Flex>
          </Flex>
        </div>
      </Sider>

      <Layout>
        <Content style={{ padding: 24, overflow: "auto" }}>
          <Outlet />
        </Content>
      </Layout>
    </Layout>
  );
}
