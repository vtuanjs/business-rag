import { useRef } from "react";
import { Button, Flex, Typography } from "antd";
import { PaperClipOutlined } from "@ant-design/icons";
import { useImageDropZone } from "../../hooks/useImageDropZone";
import type { ImageAttachment } from "../../hooks/useImageAttachment";

// Shared attach-an-image control for the hints/solution forms — file picker,
// drag-and-drop, and thumbnail preview, backed by the `useImageAttachment`
// hook so upload happens immediately rather than blocking form submit.
export default function ImageAttachmentField({ image }: { image: ImageAttachment }) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const { isDragging, dropHandlers } = useImageDropZone(image);

  return (
    <Flex
      vertical
      gap={4}
      className={`image-attachment-field${isDragging ? " drag-active" : ""}`}
      style={{ marginBottom: 16 }}
      {...dropHandlers}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,image/gif"
        style={{ display: "none" }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) image.attach(file);
          e.target.value = "";
        }}
      />
      <Button icon={<PaperClipOutlined />} onClick={() => fileInputRef.current?.click()}>
        {isDragging ? "Drop image to attach" : "Attach a photo of the question (or drag & drop)"}
      </Button>
      {image.previewUrl && (
        <div className="chat-image-preview">
          <img src={image.previewUrl} alt="attached" />
          <Button size="small" onClick={image.clear}>
            Remove
          </Button>
          {image.uploading && <Typography.Text type="secondary">Uploading…</Typography.Text>}
        </div>
      )}
      {image.error && <Typography.Text type="danger">{image.error}</Typography.Text>}
    </Flex>
  );
}
