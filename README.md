# 🔧 MCP Tool Overload: How Many Tools Is Too Many?

> *"Give an AI agent 5 tools, it works perfectly. Give it 100 tools — what happens?"*

A live benchmark measuring how LLM agent tool selection accuracy degrades as the number of MCP tools grows — and how a lightweight semantic router fixes it.

**Presented at AI Tinkerers Lahore — December 5, 2026**

---

## 📊 Results at a Glance

| Tools | No Router | With Router | Gain |
|-------|-----------|-------------|------|
| 5     | 100.0%    | 100.0%      | —    |
| 10    | 90.0%     | 90.0%       | —    |
| 25    | 52.0%     | 68.0%       | +16% |
| 50    | 40.0%     | 68.0%       | +28% |
| 100   | **0.0%**  | **61.0%**   | +61% |

**Bottom line:** At 100 tools, the model stops picking tools altogether without a router. A simple TF-IDF pre-filter brings accuracy back to 61% — a 61-percentage-point recovery from zero.

---

## 🧪 What This Benchmark Tests

| Phase | What we measure |
|-------|----------------|
| **Scale Test** | Accuracy at 5 → 10 → 25 → 50 → 100 tools |
| **Confusion Test** | Add groups of near-identical tool names — does it get worse? |
| **Router Fix** | Pre-filter to top-10 tools before the LLM sees them — does it recover? |

---

## 🏗️ How It Works

### The Problem

When an AI agent connects to real systems (email, calendar, database, files, APIs...), the number of available tools explodes. The agent must read **all** tool descriptions and pick the right one for every user request.

Too many choices → the LLM spreads its attention thin → it picks the wrong tool → your AI product silently breaks.

### The Fix: Semantic Tool Router

Instead of passing all 100 tools to the LLM:

```
User task: "What is the weather in Lahore?"
     │
     ▼
[TF-IDF Router]
  Scores all 100 tools → picks top 10 most relevant
     │
     ▼
Top 10 tools passed to Mistral (not all 100)
     │
     ▼
Mistral picks: get_current_weather ✅
```

The router uses **TF-IDF cosine similarity** to rank all tool descriptions against the user's task and returns only the top-K most relevant ones. The LLM then picks from a small, focused set instead of an overwhelming list.

---

## 🛠️ Stack

| Component | Details |
|-----------|---------|
| **LLM** | Mistral Small via Amazon Bedrock (`mistral.mistral-small-2402-v1:0`) |
| **Tool Protocol** | MCP (Model Context Protocol) tool schema format |
| **Router** | TF-IDF + cosine similarity (`scikit-learn`) |
| **Tool Registry** | 100 tools across 10 domains |
| **Language** | Python 3.9+ · Jupyter Notebook |

---

## 📂 Repository Structure

```
MCP-Tool-Overload/
├── MCP_Tool_Overload_Benchmark.ipynb   # Main benchmark notebook (start here)
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/razashan/MCP-Tool-Overload.git
cd MCP-Tool-Overload
```

### 2. Install dependencies

```bash
pip install boto3 mcp numpy matplotlib scikit-learn
```

### 3. Configure AWS

```bash
aws configure
```

Make sure you have **Amazon Bedrock** enabled in `us-east-1` and **Mistral Small** model access turned on in the Bedrock console.

### 4. Open the notebook

```bash
jupyter notebook MCP_Tool_Overload_Benchmark.ipynb
```

Run the cells top to bottom. Each cell has detailed explanations — no prior AI experience required.

---

## 🔬 The 100-Tool Registry

We built 10 tools per domain across 10 real-world domains:

| Domain | Sample tools |
|--------|-------------|
| Weather | `get_current_weather`, `get_forecast`, `get_uv_index`... |
| Calendar | `create_calendar_event`, `find_free_slot`, `send_meeting_invite`... |
| Email | `send_email`, `read_email`, `search_emails`... |
| File System | `read_file`, `write_file`, `compress_file`... |
| Database | `run_sql_query`, `insert_record`, `backup_database`... |
| Search | `search_web`, `search_documents`, `semantic_search`... |
| Analytics | `get_sales_report`, `get_churn_rate`, `compare_periods`... |
| Notifications | `send_sms`, `send_slack_message`, `broadcast_announcement`... |
| User Management | `create_user`, `reset_user_password`, `assign_user_role`... |
| Payments | `process_payment`, `refund_payment`, `create_subscription`... |

Each tool has a matching **task prompt** — the natural language sentence a user would type to trigger exactly that tool. This is how we measure accuracy.

---

## 🧠 Key Findings

### 1. Tool overload is real
Accuracy drops from 100% (5 tools) to 0% (100 tools) without any mitigation. This is not a model bug — it is a fundamental limitation of how LLMs process long tool lists.

### 2. The drop happens earlier than you expect
Accuracy is already at 52% with just 25 tools — a number you can easily hit with a single connected MCP server.

### 3. A lightweight router largely fixes it
TF-IDF is not a state-of-the-art embedding model, yet it recovers accuracy from 0% to 61% at 100 tools and from 52% to 68% at 25 tools. A proper sentence-transformer would do better.

### 4. The confusion test was surprising
Adding 15 near-identical confusing tools to 25 clean ones did not dramatically hurt accuracy in this run (+4pp rather than the expected drop). This highlights that the base accuracy at 25 tools is already unstable — the model is already struggling, not from confusion specifically, but from scale.

---

## 🩹 Quick Fixes You Can Apply Today

| Problem | Fix |
|---------|-----|
| Too many tools at once | Add a semantic pre-filter — top-10 is usually enough |
| Similar tool names | Be explicit: *"Use this ONLY when... Do NOT use for..."* |
| Vague descriptions | Add negative examples in the description |
| Tool explosion across MCP servers | Group tools into sub-agents, each with ≤15 tools |
| Overlapping tools from different servers | Prefix names clearly: `web__search` vs `docs__search` |

---

## 🔮 Production Upgrade Path

This benchmark uses TF-IDF for speed and simplicity. In production:

```python
# Upgrade the router from TF-IDF to sentence-transformers:
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')
tool_embeddings = model.encode([f"{name} {desc}" for name, desc, _ in tools])

def get_top_k(query, k=10):
    query_emb = model.encode(query)
    scores = util.cos_sim(query_emb, tool_embeddings)[0]
    return scores.topk(k).indices.tolist()
```

Pre-compute `tool_embeddings` at startup — lookup is then microseconds per query.

---

## 📋 Workshop Prerequisites

- Python 3.9+
- AWS account with Bedrock enabled (`us-east-1`)
- Mistral Small model access in Bedrock Model Access settings
- AWS CLI configured (`aws configure`)
- Jupyter Notebook (`pip install notebook`)

---

## 👨‍💻 About

**Ehtesham Raza**
AI Product Manager @ DataTechcon | Trainer @ AI DataYard

Built for the **AI Tinkerers Lahore** community talk — *MCP Tool Overload: How Many Tools Is Too Many?*

---

## 📄 License

MIT License — free to use, share, and modify.
