import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import assign_utils
import certifi
os.environ['SSL_CERT_FILE'] = certifi.where()
# Load model on startup
model, tokenizer = assign_utils.load_model()

app = FastAPI(title="Ticket Assignment API")

# CORS middleware

origins = [
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # allow your frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# -----------------------------
# Schemas
# -----------------------------
class Ticket(BaseModel):
    ticket_id: int
    title: str
    description: str

class AssignResponse(BaseModel):
    ticket_id: int
    predicted_label: str
    confidence: float
    assigned_to: str

class Correction(BaseModel):
    ticket_id: int
    old_label: str
    new_label: str
    user: str
    title:str
    description:str
class ConfirmTicketRequest(BaseModel):
    ticket_id: int
    user: str
    predicted_label: str
    title: str = ""           # optional for logging
    description: str = ""     # optional for logging

class AssignedTicket(BaseModel):
    ticket_id: int
    predicted_label: str
    confidence: float
    assigned_to: str

class AssignAllRequest(BaseModel):
    tickets: List[AssignedTicket]
# -----------------------------
# Endpoints
# -----------------------------
@app.post("/assign_tickets", response_model=List[AssignResponse])
def assign_tickets(tickets: List[Ticket]):
    global model, tokenizer
    results = []
    try:
        esk_token = assign_utils.get_esk_token()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ESK token error: {e}")

    titles = [t.title for t in tickets]
    descs = [t.description for t in tickets]
    preds = assign_utils.predict_labels_batch(titles, descs, model=model, tokenizer=tokenizer)

    for t, pred in zip(tickets, preds):
        if pred["confidence"] < assign_utils.CONFIDENCE_THRESHOLD:
            assign_utils.save_low_confidence_ticket(
                ticket_id=t.ticket_id,
                title=t.title,
                desc=t.description,
                predicted_label=pred["label"],
                confidence=pred["confidence"]
            )
        else:
            try:
                assigned_to, _, _ = assign_utils.assign_ticket(esk_token, t.ticket_id, pred["label"])
                results.append(AssignResponse(
                    ticket_id=t.ticket_id,
                    predicted_label=pred["label"],
                    confidence=pred["confidence"],
                    assigned_to=assigned_to
                ))
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Assignment failed: {e}")

    return results

@app.get("/low_confidence_tickets")
def get_low_confidence():
    if os.path.exists(assign_utils.LOW_CONFIDENCE_FILE):
        df = pd.read_excel(assign_utils.LOW_CONFIDENCE_FILE)
        return [
            {
                "ticket_id": row.get("TicketID"),
                "title": row.get("Title") or "",
                "description": row.get("Description") or "",
                "predicted_label": row.get("PredictedLabel") or "Unknown",
                "confidence": float(row.get("Confidence") or 0),
                "assigned_to": ""
            }
            for _, row in df.iterrows()
        ]
    return []

@app.post("/submit_correction")
def submit_correction(correction: Correction):
    title_clean = assign_utils.clean_html(correction.title)
    description_clean = assign_utils.clean_html(correction.description)
    assign_utils.log_correction(
        correction.ticket_id,
        correction.old_label,
        correction.new_label,
        correction.user,
        title_clean,
        description_clean
    )
    try:
        esk_token = assign_utils.get_esk_token()
        assigned_to, _, _ = assign_utils.assign_ticket(
            esk_token, correction.ticket_id, correction.new_label
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Assignment failed: {e}")

    return {"status": "success", "ticket_id": correction.ticket_id, "assigned_to": assigned_to}

@app.get("/tickets")
def get_predicted_tickets():
    global model, tokenizer
    try:
        esk_token = assign_utils.get_esk_token()
        unassigned = assign_utils.fetch_unassigned_tickets(esk_token)
        if not unassigned:
            return []

        titles = [t.get("TicketTitle", "") for t in unassigned]
        descs = [t.get("TicketDesc", "") for t in unassigned]
        ids = [t.get("ID") for t in unassigned]
        preds = assign_utils.predict_labels_batch(titles, descs, ids, model=model, tokenizer=tokenizer)

        return [
            {
                "ticket_id": pred["ticket_id"],
                "predicted_label": pred["label"],
                "confidence": pred["confidence"],
                "assigned_to": "",
                "title": t.get("TicketTitle", ""),
                "description": t.get("TicketDesc", "")
            }
            for t, pred in zip(unassigned, preds)
            if pred["confidence"] > assign_utils.CONFIDENCE_THRESHOLD
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

@app.post("/reload_model")
def reload_model():
    global model, tokenizer
    try:
        model, tokenizer = assign_utils.load_model()
        return {"status": "success", "message": "Model reloaded"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reload failed: {e}")
@app.post("/confirm_ticket")
def confirm_ticket(request: ConfirmTicketRequest):
    """
    Confirm a single ticket (high or low confidence), log it, and assign it.
    """
    try:
        esk_token = assign_utils.get_esk_token()

        # Clean HTML / sanitize
        title_clean = assign_utils.clean_html(request.title)
        description_clean = assign_utils.clean_html(request.description)

        # Log confirmation
        assign_utils.log_confirmation(
            ticket_id=request.ticket_id,
            user=request.user,
            predicted_label=request.predicted_label,
            title_clean=title_clean,
            description_clean=description_clean
        )

        # Assign the ticket using the predicted label sent from frontend
        assigned_to, _, _ = assign_utils.assign_ticket(
            esk_token, request.ticket_id, request.predicted_label
        )

        return {
            "status": "success",
            "ticket_id": request.ticket_id,
            "assigned_to": assigned_to,
            "message": "Ticket confirmed and assigned"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to confirm ticket: {e}")


@app.post("/tickets/assign_all")
def assign_all_tickets(request: AssignAllRequest):
    """
    Assign all tickets sent from the frontend (high-confidence tickets only).
    """
    try:
        esk_token = assign_utils.get_esk_token()
        assigned_results = []

        for t in request.tickets:
            assigned_to, _, _ = assign_utils.assign_ticket(
                esk_token, t.ticket_id, t.predicted_label
            )
            assigned_results.append({
                "ticket_id": t.ticket_id,
                "predicted_label": t.predicted_label,
                "confidence": t.confidence,
                "assigned_to": assigned_to
            })

        return {"assigned_count": len(assigned_results), "details": assigned_results}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Bulk assignment failed: {e}")