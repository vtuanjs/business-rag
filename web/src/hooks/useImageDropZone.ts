import { useState, type DragEvent } from "react";
import type { ImageAttachment } from "./useImageAttachment";

interface DropHandlers {
  onDragEnter: (e: DragEvent<HTMLElement>) => void;
  onDragOver: (e: DragEvent<HTMLElement>) => void;
  onDragLeave: (e: DragEvent<HTMLElement>) => void;
  onDrop: (e: DragEvent<HTMLElement>) => void;
}

// Drag-and-drop handlers for a container that accepts an image drop,
// backed by the same `useImageAttachment` hook paste/file-picker already
// use. Spread `dropHandlers` onto the container and use `isDragging` for
// visual feedback (a highlighted border while a file is dragged over it).
export function useImageDropZone(image: ImageAttachment): {
  isDragging: boolean;
  dropHandlers: DropHandlers;
} {
  const [isDragging, setIsDragging] = useState(false);

  function hasFiles(e: DragEvent<HTMLElement>): boolean {
    return [...(e.dataTransfer?.types || [])].includes("Files");
  }

  const dropHandlers: DropHandlers = {
    onDragEnter(e) {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setIsDragging(true);
    },
    onDragOver(e) {
      if (!hasFiles(e)) return;
      e.preventDefault();
    },
    onDragLeave(e) {
      if (e.currentTarget.contains(e.relatedTarget as Node)) return;
      setIsDragging(false);
    },
    onDrop(e) {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setIsDragging(false);
      const file = [...e.dataTransfer.files].find((f) => f.type.startsWith("image/"));
      if (file) image.attach(file);
    },
  };

  return { isDragging, dropHandlers };
}
