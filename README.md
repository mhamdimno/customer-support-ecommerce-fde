# Ridha — AI Customer Support for Nakhla Retail

*An independent FDE portfolio project. **Nakhla Retail** (نخلة) is a **fictional Saudi online store**;
every customer, order, refund and policy here is **synthetic**. Nothing is a real client, a production
system, or a real deployment.*

> **Status — read first.** This is a self-initiated **portfolio / demonstration** project showing how a
> Forward Deployed Engineer would build an AI customer-support capability for a Saudi retailer: a
> multi-agent workflow over the company's own data, with a **human approval gate** for anything that
> touches money. It is **not** production software and it moves **no real money**.

---

## Architecture at a glance

```mermaid
flowchart TB
    UI["🖥️ Support console (FastAPI + Jinja)<br/>chat · approval gate · agent trace"]
    subgraph GRAPH["Ridha · LangGraph agent workflow"]
        GUARD["guard<br/>deterministic rules + NeMo input rails"]
        SUP["supervisor<br/>classify → route"]
        ORD["order agent<br/>PostgreSQL lookup"]
        POL["policy agent<br/>Qdrant RAG"]
        REF["refund agent<br/>eligibility + interrupt()"]
        ANS["answer agent<br/>DeepSeek V4.1 Flash"]
    end
    PG[("🐘 PostgreSQL<br/>orders · events · messages<br/>memory facts · checkpoints")]
    QD[("🧭 Qdrant<br/>company-policy · customer-memory")]
    LLM["🧠 DeepSeek V4.1 Flash<br/>via TokenHarbor (OpenAI-compatible)"]
    HITL["👤 Human reviewer<br/>approve / reject"]

    UI --> GUARD --> SUP
    SUP --> ORD --> ANS
    SUP --> POL --> ANS
    SUP --> REF --> HITL
    HITL --> REF --> ANS
    ORD --- PG
    REF --- PG
    GUARD --- LLM
    POL --- QD
    ANS --- LLM

    classDef brain fill:#fff7ed,stroke:#f59e0b,color:#7c2d12;
    classDef det fill:#ecfdf5,stroke:#10b981,color:#064e3b;
    classDef gate fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    class ANS,GUARD brain;
    class ORD,POL det;
    class REF,HITL gate;
```

**Reading it:** 🧠 the LLM only *reads* and *drafts*; ⚙️ order lookups and policy retrieval are
deterministic; 🔒 a **human approves every refund** before the order record is updated, and every write
is audited in PostgreSQL.

---

## The Saudi context

| Element | Value |
|---|---|
| Retailer | **Nakhla Retail** (نخلة) — fictional |
| Support platform | **Ridha** (رضا — "satisfaction / approval") |
| Branches / fulfilment | Riyadh, Jeddah, Dammam |
| Currency | **SAR** (Saudi Riyal), prices include **15% VAT** (ZATCA) |
| Consumer rules | 14-day returns, 7-day damaged-item reporting |
| Privacy | modelled on **Saudi PDPL** (auth required before exposing order data) |

## The agents

| Agent | Responsibility |
|---|---|
| **guard** | deterministic rules (+ best-effort NeMo rails): blocks prompt-injection and secret exfiltration |
| **supervisor** | extracts customer facts, classifies the request, routes to the right agent |
| **order** | reads the order and delivery status from PostgreSQL |
| **policy** | retrieves store policy with **Qdrant** semantic search (keyword fallback) |
| **refund** | records a refund request and **pauses for human approval** (`interrupt`) |
| **answer** | composes the reply with **DeepSeek V4.1 Flash** grounded in the retrieved context |

## Stack

- **Orchestration:** LangGraph (stateful graph, interrupt-based HITL, PostgreSQL checkpointer)
- **LLM:** DeepSeek V4.1 Flash via **TokenHarbor** (OpenAI-compatible) — pluggable (`bedrock` / `openai` / `openai_compatible` / `none`)
- **Vector store:** **Qdrant** with local **FastEmbed** embeddings (no cloud needed for RAG)
- **Transactional store:** PostgreSQL (orders, events, messages, memory facts, refund requests)
- **API + UI:** FastAPI + Jinja templates
- **Guardrails:** deterministic rules + NeMo Guardrails (best-effort)
- **Observability:** optional GlassFlow Rius

## Run it (local)

```bash
cp .env.example .env          # set OPENAI_API_KEY (TokenHarbor) etc.
docker compose up -d          # PostgreSQL (Qdrant already running at :6333)
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open http://127.0.0.1:8000.

## Demo script

1. `Where is my order ORD-1002?` → order agent answers from PostgreSQL.
2. `Can I return a damaged item?` → policy agent answers from Qdrant retrieval.
3. `My name is Nouf and I prefer SMS notifications` → then `What do you know about me?` → memory.
4. `I want a refund for ORD-1010` → **human approval gate** → approve → audited update in PostgreSQL.

## Scope & disclaimer

See [`docs/`](docs/). All people, orders and policies are fictional; all data is synthetic. No real
payment provider is integrated and no financial record is written without human approval.
