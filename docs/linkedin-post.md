# LinkedIn post — Ridha (Nakhla Retail AI Support)

Copy/paste and attach the social image + architecture diagram.

---

**Arabic-first AI support for a Saudi retailer — an end-to-end FDE build 🇸🇦**

I built **Ridha**, an AI customer-support console for **Nakhla Retail** (a fictional Saudi online store),
as an independent Forward Deployed Engineering case study.

The point wasn't "a chatbot". It was shipping a working slice inside a real operational constraint:
**an AI that never moves money on its own.**

How it works:
🧠 A **multi-agent workflow** (LangGraph): supervisor routes each message to an *order*, *policy*, or
*refund* agent, then an answer agent drafts the reply with **DeepSeek V4.1 Flash** (via TokenHarbor).
📚 Policy questions are answered with **RAG over Qdrant** and local embeddings — no cloud needed for retrieval.
🐘 Orders, events and facts live in **PostgreSQL**; every step is auditable.
🔒 **Refunds hit a human approval gate** (`interrupt`): nothing is written until a reviewer approves —
and the write is logged.
🛡️ Deterministic guardrails block prompt-injection and secret exfiltration before the model runs.

Everything is Saudi-contextualised: **SAR**, 15% VAT (ZATCA), returns under consumer-protection rules,
privacy modelled on **PDPL**, and Riyadh/Jeddah/Dammam fulfilment.

Stack: LangGraph · FastAPI · PostgreSQL · Qdrant · DeepSeek (TokenHarbor) · NeMo Guardrails.

It's synthetic data, and that's deliberate — the interesting engineering is the **HITL gate, the retrieval,
and the audit trail**, not the dataset.

Repo + case study in the comments. 👇

#ForwardDeployedEngineer #AI #LangGraph #RAG #SaudiArabia #GenAI #SolutionsEngineering

---
