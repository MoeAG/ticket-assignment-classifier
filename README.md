# 🎫 AI-Powered Support Ticket Assignment System

> **Portfolio project** — An end-to-end ML system that classifies support tickets and assigns them to the right teams using a fine-tuned transformer model, REST API, and active learning from human feedback.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Overview

This project automates **support ticket classification and assignment**: unassigned tickets are classified into **Code**, **DB**, or **Business** using a fine-tuned **XLM-RoBERTa** model, then routed to the appropriate team (with round-robin for DB). Low-confidence predictions are queued for human review; corrections and confirmations are logged and can be used to **retrain the model** for continuous improvement.

**Highlights for recruiters:**

- **Full stack**: FastAPI backend, Pydantic schemas, CORS-ready for a frontend
- **ML in production**: Load model at startup, batch inference, configurable confidence threshold
- **Active learning**: Low-confidence tickets → Excel; user corrections → logged and used for retraining
- **Integrations**: External ticketing/support API (auth, fetch tickets, change assignee)
- **Operational**: Excel-based reporting, model reload endpoint, retraining pipeline from corrections

---

## ✨ Features

| Feature | Description |
|--------|-------------|
| **Text classification** | Fine-tuned XLM-RoBERTa for 3 labels (Code / DB / Business) with ~94% accuracy |
| **REST API** | FastAPI with typed request/response models, CORS, and structured error handling |
| **Batch prediction & assignment** | Classify and assign tickets in one call; low-confidence saved for review |
| **Low-confidence handling** | Tickets below threshold written to Excel; reviewable via API |
| **Corrections & confirmations** | User corrections and confirmations logged to Excel and applied to assignment |
| **Retraining pipeline** | Script to retrain from base data + correction logs; saves versioned models |
| **Round-robin assignment** | DB team uses configurable round-robin; Code/Business use fixed assignees |
| **Configurable** | All credentials, paths, and thresholds via environment variables |

---

## 🛠 Tech Stack

| Layer | Technologies |
|-------|--------------|
| **API** | FastAPI, Uvicorn, Pydantic |
| **ML** | PyTorch, Hugging Face Transformers (XLM-RoBERTa) |
| **Data** | Pandas, OpenPyXL (Excel), external Support API |
| **Config** | python-dotenv, certifi (SSL) |
| **Training** | Transformers Trainer, scikit-learn, (optional) Weights & Biases |

---

## 🏗 Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  Support API    │────▶│  FastAPI Backend  │────▶│  XLM-RoBERTa Model  │
│  (tickets)      │     │  (app.py)         │     │  (assign_utils)      │
└─────────────────┘     └────────┬──────────┘     └──────────┬──────────┘
                                 │                           │
                    ┌────────────┼────────────┐              │
                    ▼            ▼            ▼              ▼
             ┌──────────┐ ┌──────────┐ ┌──────────┐   ┌──────────────┐
             │ Assign   │ │ Low-conf │ │ Corrections/ │   │ Round-robin  │
             │ (API)    │ │ (Excel)  │ │ Confirmations│   │ DB team      │
             └──────────┘ └──────────┘ └──────┬─────┘   └──────────────┘
                                              │
                                              ▼
                                       ┌──────────────┐
                                       │ retrain.py   │
                                       │ (new model)  │
                                       └──────────────┘
```

**Flow:**

1. **Ingest** — Fetch unassigned tickets from the support API.
2. **Classify** — Run title + description through XLM-RoBERTa; get label + confidence.
3. **Route** — High confidence → assign via API (Code/Business fixed; DB round-robin). Low confidence → append to Excel.
4. **Human in the loop** — Operators review low-confidence list; submit corrections or confirm; both are logged to Excel and can trigger assignment.
5. **Retrain** — Periodically run `retrain.py` using base dataset + correction/confirmation logs to produce a new model and update symlinks.

---

## 📡 API Summary

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/tickets` | Fetch unassigned tickets from support API, run prediction, return high-confidence only |
| `POST` | `/assign_tickets` | Batch: classify tickets, assign high-confidence, save low-confidence to Excel |
| `POST` | `/tickets/assign_all` | Bulk assign a list of tickets (e.g. from frontend) |
| `GET` | `/low_confidence_tickets` | Return tickets currently in the low-confidence Excel file |
| `POST` | `/submit_correction` | Log a user correction and assign ticket with the new label |
| `POST` | `/confirm_ticket` | Confirm a ticket (any confidence), log, and assign |
| `POST` | `/reload_model` | Reload model and tokenizer from disk |

Request/response bodies use Pydantic models (see `app.py`).

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- (Optional) CUDA for GPU inference

### 1. Clone and install

```bash
git clone https://github.com/MoeAG/ticket-assignment-classifier
cd ticket-assignment-classifier
python -m venv .venv
# Windows: .venv\Scripts\activate
# Unix:    source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Environment variables

Copy the example env and fill in your values (see [Configuration](#-configuration)):

```bash
cp .env.example .env
# Edit .env with your support API credentials and paths
```

### 3. Model

Place a trained XLM-RoBERTa **model** and **tokenizer** in `models/current_model` and `models/current_tokenizer`, or set `MODEL_PATH` and `TOKENIZER_PATH` in `.env`.  
To train from scratch, use `AIModelRoBERTa.py` (requires `tickets_cleaned.xlsx` with labels).  
To retrain from corrections, use `retrain.py` (see [Retraining](#-retraining)).

### 4. Run the API

```bash
python main.py
# API: http://127.0.0.1:8001
# Docs: http://127.0.0.1:8001/docs
```

---

## ⚙️ Configuration

| Variable | Description | Example |
|----------|-------------|---------|
| `MODEL_PATH` | Path to model directory | `models/current_model` |
| `TOKENIZER_PATH` | Path to tokenizer directory | `models/current_tokenizer` |
| `ESK_USERNAME` / `ESK_PASSWORD` | Support API credentials | — |
| `CODE_ASSIGNEE` | Assignee for Code tickets | `dev@example.com` |
| `DB_TEAM_ROUND_ROBIN` | JSON array of DB assignees | `["a@x.com","b@x.com"]` |
| `BUSINESS_ASSIGNEE` | Assignee for Business tickets | `biz@example.com` |
| `LOW_CONFIDENCE_THRESHOLD` | Confidence below which tickets go to Excel | `0.70` |
| `LOW_CONF_TICKETS_FILE` | Excel file for low-confidence queue | `low_confidence_tickets.xlsx` |
| `CORRECTIONS_FILE` | Excel file for corrections | `ticket_corrections.xlsx` |
| `CONFIRMATIONS_FILE` | Excel file for confirmations | `ticket_confirmations.xlsx` |

See `.env.example` for a full template.

---

## 📂 Project Structure

```
TicketsBack/
├── app.py              # FastAPI app, routes, Pydantic schemas
├── main.py             # Uvicorn entry (host/port)
├── assign_utils.py     # Model load, prediction, support API, Excel logging
├── AIModelRoBERTa.py   # Initial training (XLM-RoBERTa fine-tuning)
├── retrain.py          # Retrain from base data + corrections
├── requirements.txt
├── .env.example
├── models/
│   ├── current_model/      # Symlink or dir for active model
│   ├── current_tokenizer/
│   └── ticket_model_<ts>/  # Versioned outputs from retrain.py
├── docs/
│   └── ARCHITECTURE.md
└── README.md           # This file
```

---

## 🔄 Retraining

- **Initial training:** Use `AIModelRoBERTa.py` with a labeled Excel file (e.g. `tickets_cleaned.xlsx`) to produce `current_model` and `current_tokenizer`.
- **Retrain from corrections:** Run `retrain.py`. It merges base data with `ticket_corrections.xlsx` (and optionally confirmation data), trains a new model under `models/ticket_model_<timestamp>`, and updates `current_model` / `current_tokenizer`.  
  After that, call `POST /reload_model` so the API uses the new weights.

---

## 📊 Impact (summary)

- **Accuracy:** ~94% on held-out ticket data.
- **Automation:** Removes manual triage for high-confidence tickets.
- **Scalability:** Same pattern applies to other domains (HR, finance, etc.) with different labels and APIs.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**Mohammad Alaghbar** — [GitHub](https://github.com/MoeAG)

Built as a portfolio project to demonstrate production-style ML APIs, active learning, and integration with external systems. Feel free to open an issue or reach out for questions.
