# Architecture

This document describes the design and data flow of the AI-powered ticket assignment system.

## High-level flow

1. **Ticket source** — Unassigned tickets are fetched from an external support/ticketing API (REST).
2. **Classification** — Title and description are preprocessed (HTML stripped, language tagged), then passed to a fine-tuned XLM-RoBERTa sequence classification model. Output: label (Code / DB / Business) and confidence score.
3. **Routing** — High-confidence predictions trigger assignment via the same API (Code and Business use fixed assignees; DB uses round-robin). Low-confidence predictions are written to an Excel file for human review.
4. **Human feedback** — Operators can submit corrections (wrong label) or confirm (correct label). Both are logged to Excel and can trigger assignment. Corrections are used later for retraining.
5. **Retraining** — A separate script merges the original training set with correction/confirmation data and fine-tunes a new model. New model is versioned; the API can reload without restart.

## Components

| Component | Role |
|-----------|------|
| `app.py` | FastAPI application: routes, Pydantic schemas, CORS, error handling. Loads model at startup. |
| `assign_utils.py` | Model loading, text preprocessing, batch prediction, support API client (auth, fetch, assign), Excel read/write for low-confidence, corrections, confirmations. |
| `AIModelRoBERTa.py` | Initial training: fine-tunes XLM-RoBERTa on labeled ticket data (e.g. from Excel). |
| `retrain.py` | Retraining: base dataset + corrections (and optionally confirmations) → new timestamped model; updates `current_model` / `current_tokenizer`. |

## Data and state

- **No application database.** State is file-based:
  - **Excel:** low-confidence queue, corrections log, confirmations log.
  - **Models:** Hugging Face format in `models/` (current + optional versioned copies).
- **Support API** is the source of truth for ticket list and assignee updates.

## Configuration

All config is via environment variables (see `.env.example`): model paths, API credentials, assignees, confidence threshold, and Excel file paths. This keeps the app deployable across environments without code changes.

## Security notes for deployment

- Never commit `.env` or real credentials.
- In production, use secrets management and restrict CORS origins.
- Support API credentials are only used server-side; the frontend never sees them.
