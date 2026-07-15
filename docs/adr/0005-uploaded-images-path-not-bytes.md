# 0005 — Uploaded images stored as paths, not bytes

## Context

Chat threads are checkpointed to Postgres. Images attach to messages. Naively persisting image bytes into checkpointed message history bloats the checkpointer table linearly with every image ever sent in a thread, and re-sends every past image to the model on every later turn.

## Decision

RustFS (S3-compatible) stores the bytes; Postgres (`UploadedFile`) stores who uploaded which key. `POST /files` returns a **relative path** (`/files/<key>`), never bytes or a full URL.

- **Chat (checkpointed):** the persisted message stores only the path, as a markdown image link (`![attached image](/files/<key>)`). The API layer (`service.py`) hydrates the actual bytes into a base64 block on `TutorContext.chat_image_block` (**never** checkpointed) and `chat_reply` attaches it to the newest message for that **one** gateway call. Older images in history stay as literal markdown text — not re-sent to the model on later turns (it already answered about them once).
- **Hints/solution (one-shot, never checkpointed):** hydrate directly into a `data:` URI on `TutorState.question_image_url` — no persist/hydrate split needed.

## Consequences

- `GET /files/{key}` 404s (not 403s) a key the caller didn't upload — same existence-hiding as thread routes.
- The web UI can't put a Bearer header on a plain `<img src>`, so `Markdown.tsx` fetches `/files/*` through the authenticated client and swaps in a blob URL.
- Vision-capable model selection is triggered by the presence of the image block (see `MODEL_CAPABILITIES`; vision is assumed *unsupported* unless declared).
