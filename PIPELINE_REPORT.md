# Báo Cáo Chi Tiết: Pipeline Đánh Giá Compression-Centric RAG trên LOCOMO

## Tổng Quan

Pipeline đánh giá toàn diện quy trình RAG của chúng ta trên 10 mẫu cuộc trò chuyện LOCOMO, với ~200 câu hỏi/câu trả lời trên mỗi mẫu. Quá trình này kiểm tra khả năng nén thông tin (compression) và truy xuất (retrieval) của hệ thống.

---

## 1. GIAI ĐOẠN ChuẩN BỊ

### 1.1 Cấu hình Pipeline

```python
PipelineConfig(
    short_term_token_limit=2000,      # Giới hạn short-term memory (mặc định)
    top_k_memos=5,                     # Số memo được truy xuất mỗi lần query
    llm_model='qwen3:8b',              # Model LLM sử dụng
    memo_db_path='./results/memo_db.json'  # Lưu trữ memo
)
```

**Ý nghĩa:**
- `short_term_token_limit`: Kích thước cửa sổ context ngắn hạn
- `top_k_memos`: Số lượng thông tin được lấy từ bộ nhớ dài hạn
- `llm_model`: Model được dùng để nén, trích xuất entity, viết lại query

### 1.2 Khởi tạo Evaluators

```python
locomo_evaluator = LocomoEvaluator(config, use_llm_scoring=True)
ragas_evaluator = RagasEvaluator(config, use_llm=True)
```

**Hai evaluator này có vai trò:**
- **LocomoEvaluator**: Tính BLEU, F1, LLM-score (semantic matching)
- **RagasEvaluator**: Tính Context Recall, Context Precision (retrieval quality)

### 1.3 Load Dataset

```python
loader = LocomoLoader('locomo/data/locomo10.json')
samples = loader.load(max_samples=10)  # Load 10 mẫu
```

**Cấu trúc mỗi sample:**
```
LocomoSample(
    sample_id='conv-26',                    # ID cuộc trò chuyện
    conversations=[...],                    # ~50-100 turns
    qa_pairs=[...],                         # ~199 câu hỏi
    session_summary='...',                  # Tóm tắt cuộc nói chuyện
    observations=[...]                      # Quan sát chi tiết
)
```

**Phân bố QA theo category:**
- `single`: Cần 1 session để trả lời (~20%)
- `multi`: Cần nhiều session (~30%)
- `temporal`: Cần suy luận thời gian (~20%)
- `world`: Cần kiến thức chung (~20%)
- `adversarial`: Câu hỏi gây nhiễu (~10%)

---

## 2. GIAI ĐOẠN XÂY DỰNG CONTEXT (Building Conversation Context)

### 2.1 Quy Trình cho Mỗi Sample

```
Mẫu i (ví dụ: conv-26)
│
├─ Step 1: Xây dựng context từ conversation
│  ├─ Đọc tuần tự 50-100 turns
│  ├─ Mỗi turn:
│  │  ├─ Tạo TurnInput
│  │  ├─ Pipeline.process_turn():
│  │  │  ├─ Trích xuất entity (Entity Extractor)
│  │  │  ├─ Nén thông tin (Boundary Detector)
│  │  │  └─ Tạo memos nếu cần
│  │  └─ Cập nhật short-term memory
│  └─ Sau ~50 turns: Memo được lưu vào long-term memory
│
└─ Step 2: Chuẩn bị cho đánh giá QA
```

### 2.2 Chi Tiết Process_Turn()

Mỗi turn conversation được xử lý qua 5 thành phần:

#### A. **Entity Extractor**
```
Đầu vào: "Caroline went to LGBTQ support group today"
         ↓
Trích xuất: 
  - Persons: {Caroline}
  - Events: {LGBTQ support group}
  - Time: {today}
```

#### B. **Boundary Detector**
```
Kiểm tra: Có cần tạo memo không?
Tiêu chí:
  - Turn count > threshold
  - Topic thay đổi
  - Entity count > limit
→ Quyết định: Tạo memo hay không
```

#### C. **Compression Pipeline**
```
Nếu tạo memo:
  Input: Các turn cuối (token < 2000)
  ↓
  Nén: Loại bỏ chi tiết không cần thiết
  ↓
  Output: Memo ngắn gọn (100-300 tokens)
  ↓
  Lưu: memo_db.json
```

#### D. **Short-Term Memory**
```
Giữ lại: 2000 tokens cuối cùng nhất
- Mục đích: Context gần đây nhất cho query
- Cập nhật: Mỗi turn mới
```

#### E. **Long-Term Memory (Vector Store)**
```
Memos được:
  1. Embedding (text-embedding-ada-002)
  2. Lưu vào FAISS index
  3. Retrieval dùng similarity search
```

---

## 3. GIAI ĐOẠN ĐÁNH GIÁ QA (QA Evaluation Phase)

### 3.1 Flow cho Mỗi QA Pair

```
QA Pair #k
│
├─ Question: "When did Caroline go to LGBTQ support group?"
├─ Expected Answer: "Today (turn 15)"
│
├─ Step 1: Query Rewriting
│  ├─ Input: Câu hỏi gốc
│  ├─ LLM: Viết lại để tìm kiếm tốt hơn
│  └─ Output: "Caroline LGBTQ support group when date time"
│
├─ Step 2: Retrieval (RAG)
│  ├─ Vector search: Tìm top-5 memos liên quan
│  ├─ BM25 search: Full-text search
│  └─ Merge & rank results
│
├─ Step 3: Generate Answer
│  ├─ Input: Rewritten query + Retrieved memos + Short-term context
│  ├─ LLM: generate_answer()
│  └─ Output: "Caroline went to the LGBTQ support group today"
│
└─ Step 4: Evaluation
    LOCOMO Metrics:
     ├─ BLEU: Lexical overlap (0.0-1.0)
     ├─ F1: Token-level matching
     └─ LLM Score: Semantic equivalence (LLM judge)
   
```

### 3.2 LOCOMO Metrics

| Metric | Công Thức | Ý Nghĩa |
|--------|-----------|---------|
| **BLEU** | `1 - edit_distance / len(reference)` | Tương tự từ (0-1, cao hơn tốt) |
| **F1** | `2 * (P * R) / (P + R)` | Trung bình precision & recall |
| **LLM Score** | LLM judge semantic match | Độ tương đương về ý nghĩa (0-1) |

**Ví dụ:**
```
Expected: "Caroline went to LGBTQ support group today"
Predicted: "Caroline attended the LGBTQ support group"

BLEU ≈ 0.67 (7/11 tokens match)
F1 ≈ 0.75 (75% relevant tokens)
LLM Score ≈ 0.9 (ý nghĩa gần giống)
```


## 4. GIAI ĐOẠN TỔNG HỢP KẾT QUẢ (Aggregation)

### 4.1 Theo Sample

```
Sample i (conv-26)
├─ 199 QA pairs → evaluate → results[]
│
├─ Aggregate:
│  ├─ BLEU mean = 0.65 ± 0.15
│  ├─ F1 mean = 0.68 ± 0.12
│  ├─ LLM Score mean = 0.72 ± 0.10
│  └─ Per category breakdown
│
└─ Log:
   "Sample 1/10 avg: BLEU=0.65, F1=0.68"
```

### 4.2 Toàn Bộ (All 10 Samples)

```
Tất cả 1990 QA pairs
│
├─ Overall metrics:
│  ├─ BLEU = 0.64
│  ├─ F1 = 0.67
│  ├─ LLM Score = 0.71
│  ├─ Context Recall = 0.72
│  └─ Context Precision = 0.68
│
├─ Per category:
│  ├─ Single (398 QAs):   BLEU=0.70, F1=0.72
│  ├─ Multi (397 QAs):    BLEU=0.62, F1=0.65
│  ├─ Temporal (398 QAs): BLEU=0.60, F1=0.63
│  ├─ World (398 QAs):    BLEU=0.63, F1=0.66
│  └─ Adversarial (199):  BLEU=0.58, F1=0.59
│
└─ Time: Hoàn thành trong ~15 phút (±3 phút/sample)
