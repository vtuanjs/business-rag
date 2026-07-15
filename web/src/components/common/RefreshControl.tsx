import { useEffect, useState } from "react";
import { ReloadOutlined, DownOutlined, CheckOutlined, PauseOutlined } from "@ant-design/icons";
import { Button, Dropdown, Space } from "antd";
import type { MenuProps } from "antd";

type IntervalOption = { label: string; seconds: number };

const INTERVAL_OPTIONS: IntervalOption[] = [
  { label: "5 seconds", seconds: 5 },
  { label: "10 seconds", seconds: 10 },
  { label: "30 seconds", seconds: 30 },
  { label: "1 minute", seconds: 60 },
  { label: "5 minutes", seconds: 300 },
];

// Groups a Refresh button with a caret that opens an auto-refresh menu — one
// component so every admin tab wires the same interaction instead of each
// re-implementing its own polling timer.
export default function RefreshControl({
  onRefresh,
  loading,
  disabled,
}: {
  onRefresh: () => void | Promise<void>;
  loading?: boolean;
  disabled?: boolean;
}) {
  // null = auto-refresh off; otherwise the selected interval in seconds.
  const [intervalSeconds, setIntervalSeconds] = useState<number | null>(null);
  // Seconds left until the next tick — ticks every 1s so the button can show
  // a live countdown rather than just a static interval label.
  const [remaining, setRemaining] = useState<number | null>(null);

  useEffect(() => {
    if (intervalSeconds === null || disabled) {
      setRemaining(null);
      return;
    }
    setRemaining(intervalSeconds);
    const timer = setInterval(() => {
      setRemaining((prev) => {
        if (prev === null || prev <= 1) {
          onRefresh();
          return intervalSeconds;
        }
        return prev - 1;
      });
    }, 1000);
    return () => clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [intervalSeconds, disabled]);

  const items: MenuProps["items"] = [
    {
      key: "off",
      label: "Off",
      icon: intervalSeconds === null ? <CheckOutlined /> : undefined,
    },
    { type: "divider" },
    ...INTERVAL_OPTIONS.map((opt) => ({
      key: String(opt.seconds),
      label: opt.label,
      icon: intervalSeconds === opt.seconds ? <CheckOutlined /> : undefined,
    })),
  ];

  const autoRefreshing = intervalSeconds !== null;

  return (
    <Space.Compact>
      <Button
        icon={autoRefreshing ? <PauseOutlined /> : <ReloadOutlined />}
        onClick={autoRefreshing ? () => setIntervalSeconds(null) : onRefresh}
        loading={!autoRefreshing && loading}
        disabled={disabled}
        danger={autoRefreshing}
        type={autoRefreshing ? "primary" : "default"}
      >
        {autoRefreshing ? `Stop (${remaining}s)` : "Refresh"}
      </Button>
      <Dropdown
        trigger={["click"]}
        disabled={disabled}
        menu={{
          items,
          onClick: ({ key }) => setIntervalSeconds(key === "off" ? null : Number(key)),
        }}
      >
        <Button icon={<DownOutlined />} disabled={disabled} />
      </Dropdown>
    </Space.Compact>
  );
}
