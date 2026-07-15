# 2-layer Tool Routing — giải thích bằng ví dụ

> Cập nhật: **không còn allowlist theo task nữa.** Trước đây mỗi task
> (chat/hint/solution) phải liệt kê domain nào được dùng trong
> `TutorSettings.task_tools` (7 dòng `DomainToolName.MATH`, `TEXT`, ...).
> Vì Layer 1a đã tự tìm domain bằng vector rồi, danh sách đó chỉ gây "loạn"
> khi số domain tăng lên (100 domain thì phải liệt kê 100 dòng). Giờ mọi
> task luôn tìm kiếm trên **toàn bộ** catalog `ai_tool_domains` — không giới
> hạn. `task_tools` chỉ còn là 1 "cửa thoát" hẹp: nếu bạn set nó thành 1
> danh sách raw tool name cụ thể, request đó **bỏ qua routing hoàn toàn**
> và bind đúng những tool đó (dùng cho test offline, hoặc khi muốn ép cứng
> tool mà không cần tốn 1 round trip routing).

## 0. Vấn đề cần giải quyết

Có ~7 domain (`math`, `text`, `measurement`, `quant`, `datetime`, `physics`,
`chemistry`), mỗi domain ~7-10 raw tool. Router cần đoán đúng domain trước
khi bind raw tool cho LLM chính, để prompt không phải mang theo schema của
tất cả tool.

```
Router (Layer 1a: vector, KHÔNG giới hạn domain nào) --> ứng viên
                                                            │
                                                            ▼
                                (Layer 1b: LLM xác nhận trong số ứng viên) --> domain đã chốt
                                                                                    │
                                                                                    ▼
                                                          Layer 2 (vector trong domain đó) --> raw tools
                                                                                    │
                                                                                    ▼
                                                          LLM chính bind thẳng raw tools + escalation
```

## 1. Sơ đồ tổng quan

```mermaid
flowchart TD
    Q["User query: 'căn bậc hai của 144 là bao nhiêu?'"] --> B{task_tools có raw tool name\nnào được set cho task này không?}
    B -- "có (override tường minh)" --> R0["resolve_tools(raw_tool_names) + escalation\n— BỎ QUA routing hoàn toàn"]
    B -- "không (mặc định — mọi task)" --> C["LAYER 1a: embed(query) rồi\nquery SQL bảng ai_tool_domains\n(KHÔNG lọc theo domain nào cả)\nORDER BY cosine similarity\nLIMIT domain_retrieval_limit"]

    C --> D{Có ứng viên nào không?}
    D -- "không (catalog rỗng/lỗi DB/embedding)" --> NOTFOUND["'Domain not found':\nbind CHỈ escalation_tools_agent\n+ tiêm CATEGORY_NOT_SUPPORTED_NOTICE\nvào context của model"]
    D -- "có, vd ['math', 'physics']" --> E["LAYER 1b: RouterModule (LLM, structured output)\nchỉ chọn trong số ỨNG VIÊN đã thu hẹp"]

    E --> F{"domain_id hợp lệ?\n+ confidence >= threshold?"}
    F -- "null / hallucinate / confidence thấp / lỗi gateway" --> NOTFOUND
    F -- "OK, vd domain = MATH" --> G["LAYER 2: embed(query) lại, rồi\nquery SQL bảng ai_tools\nWHERE domain_id='math'\nORDER BY cosine similarity\nLIMIT tool_retrieval_limit"]

    G --> H{Trả về tên tool nào không?}
    H -- "không (lỗi DB/embedding, catalog rỗng)" --> ESCONLY["'Layer 2 miss':\nbind CHỈ escalation_tools_agent\n(không notice — escalation tự là tín hiệu)"]
    H -- "có, vd ['calculate', 'solve_equation']" --> I[resolve_tools + escalation]

    NOTFOUND --> Z["LLM chính bind trực tiếp, gọi tool ngay\n— KHÔNG có sub-agent nào ở bất kỳ nhánh nào"]
    ESCONLY --> Z
    I --> Z
    R0 --> Z

    style C fill:#245,stroke:#08f
    style E fill:#245,stroke:#08f
    style G fill:#245,stroke:#08f
    style Z fill:#353,stroke:#0a0
    style NOTFOUND fill:#543,stroke:#a80
    style ESCONLY fill:#543,stroke:#a80
    style R0 fill:#345,stroke:#06a
```

Điểm khác biệt lớn nhất so với trước: **bước "task này được cấp domain
nào?" đã biến mất.** Chỉ còn 1 câu hỏi duy nhất ở đầu: "request này có bị
ép cứng raw tool name không?" — nếu không, luôn tìm trên toàn bộ catalog.

## 2. Đi từng bước với ví dụ cụ thể

Câu hỏi: **"1 người đi 60km trong 2 giờ, vận tốc trung bình là bao nhiêu?"**
Task: `chat` — với cấu hình mặc định (`task_tools` rỗng), nên **không có
override nào cả**.

### Bước 1 — Có override raw tool name không?

```python
# ToolRouter.select_tools(*, query, raw_tool_names=None)
if raw_tool_names:  # task_tools[CHAT] mặc định là [] -> falsy
    return ToolSelection(tools=[*resolve_tools(raw_tool_names), escalation])
# -> rơi xuống, luôn routing full-catalog
```

Override này chỉ dùng khi bạn tự set (vd trong test, hoặc
`TASK_TOOLS='{"chat": ["calculate"]}'`) — không phải hành vi mặc định.

### Bước 2 — Layer 1a: vector search trên TOÀN BỘ `ai_tool_domains`

```python
embedding = await embed_text("1 người đi 60km trong 2 giờ...")
# SELECT domain_id FROM ai_tool_domains
# ORDER BY embedding <=> :query_embedding
# LIMIT domain_retrieval_limit   -- mặc định 3, KHÔNG có WHERE domain_id IN (...)
```

Kết quả: `["math", "measurement"]` (ví dụ) — ứng viên, chưa phải quyết định
cuối. Catalog rỗng/chưa sync/lỗi DB/embedding → trả về `[]` → nhảy thẳng
tới nhánh "domain not found" (bước 4a), không gọi `RouterModule`.

### Bước 3 — Layer 1b: `RouterModule` xác nhận (structured output)

```json
{"reasoning": "Đây là bài toán vận tốc...", "domain_id": "math", "confidence": 0.9}
```

`confidence >= router_confidence_threshold` (mặc định 0.6) và `domain_id`
nằm trong ứng viên đã gửi → domain được xác nhận. Nếu không → nhánh "domain
not found".

### Bước 4a — "Domain not found" → escalation + notice

```python
return ToolSelection(tools=[escalation_tools_agent], notice=CATEGORY_NOT_SUPPORTED_NOTICE)
```

`notice` được tiêm làm 1 `SystemMessage` vào context của model — model tự
quyết định dùng escalation hay trả lời trực tiếp.

### Bước 4b — Domain xác nhận → Layer 2

```python
# SELECT name FROM ai_tools WHERE domain_id = 'math'
# ORDER BY embedding <=> :query_embedding LIMIT tool_retrieval_limit
```

Có tool → `[calculate, solve_equation, escalation]`. Không có tool (catalog
rỗng/lỗi) → chỉ `[escalation]`, không notice.

## 3. Vì sao cần đồng bộ 2 catalog (`just sync-tools`)

```mermaid
flowchart LR
    CodeG["Code: TOOL_DOMAIN_DESCRIPTIONS\n(taxonomy — mô tả từng ToolDomain)"] -- "just sync-tools" --> SyncG["embed(description)\nupsert vào ai_tool_domains"]
    CodeT["Code: RAW_TOOLS_BY_DOMAIN\n(các @tool trong tools.py)"] -- "just sync-tools" --> SyncT["embed(name+description)\nupsert vào ai_tools"]
    SyncG --> DBG[("Postgres: ai_tool_domains\n(domain_id, description, embedding)")]
    SyncT --> DBT[("Postgres: ai_tools\n(name, domain_id, description, embedding)")]
    DBG -- "Layer 1a (không giới hạn)" --> RouterA["ToolRouter._retrieve_domain_candidates()"]
    DBT -- "Layer 2" --> RouterB["ToolRouter._retrieve()"]
    RouterA --> RouterModule["RouterModule xác nhận (Layer 1b)"]
    RouterModule --> RouterB
    RouterB -- "tên tool" --> Registry["TOOL_REGISTRY\n(map tên -> callable Python)"]
    Registry --> LLM["LLM chính gọi tool thật"]
```

Thêm domain mới giờ **không cần sửa `task_tools` của bất kỳ task nào** —
chỉ cần: (1) thêm package + `ToolDomain` + `_CATALOG_DOMAINS` entry trong
code, (2) chạy `just sync-tools`. Domain đó lập tức được mọi task (chat,
hint, solution) tự động có thể route tới.

## 4. Bảng tóm tắt kết quả ở mọi nhánh

| Điều kiện | Kết quả bind cho LLM chính | Notice? |
|---|---|---|
| `task_tools` của task này có set raw tool name (override) | Đúng raw tool đó + escalation, **bỏ qua routing** | Không |
| Layer 1a: catalog rỗng/chưa sync/lỗi DB/embedding | Chỉ `escalation_tools_agent` | **Có** — "category not supported" |
| Layer 1b: `domain_id = null` / id lạ / confidence thấp / lỗi gateway | Chỉ `escalation_tools_agent` | **Có** |
| Layer 1b xác nhận 1 domain, Layer 2 trả về tên tool | Raw tools đã thu hẹp + escalation | Không |
| Layer 1b xác nhận 1 domain, nhưng Layer 2 rỗng/lỗi | Chỉ `escalation_tools_agent` | Không |

`escalation_tools_agent` **luôn có mặt** trong mọi hàng trên. Không còn khái
niệm "domain nào task này được cấp" nữa — mọi task luôn tìm trên toàn bộ
`ToolDomain` taxonomy, trừ khi override tường minh bằng raw tool name.

## 5. Test suite: vì sao cần 1 fixture autouse

`tests/conftest.py` có 1 fixture `autouse=True` stub `embed_text` trả về
`None` mặc định cho **mọi** test — nếu không, test nào không set override
raw tool name sẽ kích hoạt Layer 1a/1b/2 thật, load model
sentence-transformers thật và mở kết nối Postgres thật (vi phạm nguyên tắc
test offline của dự án). Cả `ToolDomainCatalogStore.retrieve` lẫn
`ToolCatalogStore.retrieve` đều return `[]` ngay khi `embedding is None`,
trước khi chạm tới session/query — nên chỉ cần stub đúng 1 hàm này là đủ để
mọi test rơi vào nhánh "domain not found" (escalation-only) một cách xác
định, không cần I/O thật. Test nào muốn kiểm tra routing thật
(`tests/test_tool_router.py`) tự monkeypatch `embed_text` lại với vector
thật, đè lên fixture mặc định.
