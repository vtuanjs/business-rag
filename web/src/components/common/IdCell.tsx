import { Typography } from "antd";

// Full, monospace id with a copy icon — ids (ULIDs/UUIDs/slugs) must stay
// fully legible, so truncation always keeps the full value one tap away via
// the tooltip + copy icon. `copyable` forces Typography's JS-measured
// ellipsis (rather than pure CSS text-overflow), which re-measures off this
// element's own rendered width — without an explicit `width: 100%` that box
// shrinks to fit whatever short, already-truncated text it last rendered, so
// on a later resize the observer keeps reporting that stale, too-small width
// and the text never grows back even though the column did. `width: 100%`
// pins it to the actual (resizable) column width every time.
export default function IdCell({ value }: { value: string }) {
  return (
    <Typography.Text
      code
      copyable={{ text: value }}
      ellipsis={{ tooltip: value }}
      style={{ width: "100%", display: "block" }}
    >
      {value}
    </Typography.Text>
  );
}
