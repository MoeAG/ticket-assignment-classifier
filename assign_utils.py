import os
import time
import json
import requests
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, XLMRobertaForSequenceClassification
from bs4 import BeautifulSoup
from langdetect import detect
import pandas as pd

# -----------------------------
# Config / Env
# -----------------------------
MODEL_PATH = os.getenv("MODEL_PATH", "models/current_model")
TOKENIZER_PATH = os.getenv("TOKENIZER_PATH", "models/current_tokenizer")

ESK_USERNAME = os.getenv("ESK_USERNAME", "M.ALAGHBAR")
ESK_PASSWORD = os.getenv("ESK_PASSWORD", "M.Alaghbar")

CODE_ASSIGNEE = os.getenv("CODE_ASSIGNEE", "M.ALAGHBAR")
DB_TEAM_ROUND_ROBIN = json.loads(os.getenv(
    "DB_TEAM_ROUND_ROBIN",
    '["M.JERIES","B.ALMARI@ESKADENIA.COM","M.JUMAA@ESKADENIA.COM"]'
))
BUSINESS_ASSIGNEE = os.getenv("BUSINESS_ASSIGNEE", "F.HAMAMI")

LABEL_TO_TEAM = {"LABEL_0": "Code", "LABEL_1": "DB", "LABEL_2": "Business"}

BASE_CORE = "https://support.eskadenia.com/EnterpriseAPIGateway/api"
BASE_ESK = "https://support.eskadenia.com/EskaSupport/api"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Active Learning Config
CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", 0.70))
LOW_CONFIDENCE_FILE = os.getenv("LOW_CONF_TICKETS_FILE", "low_confidence_tickets.xlsx")
CORRECTIONS_FILE = os.getenv("CORRECTIONS_FILE", "ticket_corrections.xlsx")
CONFIRMATIONS_FILE = os.getenv("CONFIRMATIONS_FILE", "ticket_confirmations.xlsx")
DEFAULT_ASSIGNED_TO = "Z.ALLAHHAM"
DEFAULT_PAGE_NUMBER = 1
DEFAULT_PAGE_SIZE = 50

# -----------------------------
# Model Loader
# -----------------------------
def load_model(model_path=MODEL_PATH, tokenizer_path=TOKENIZER_PATH, device=device):
    """Load the latest model + tokenizer from disk"""
    print(f"🔄 Loading model from {model_path}, tokenizer from {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = XLMRobertaForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()
    return model, tokenizer

# -----------------------------
# Helper classes
# -----------------------------
class DBAssigner:
    def __init__(self, team_cycle):
        self.team = team_cycle[:] if team_cycle else []
        self.idx = 0

    def next(self):
        if not self.team:
            return "M.JERIES"
        v = self.team[self.idx]
        self.idx = (self.idx + 1) % len(self.team)
        return v

db_assigner = DBAssigner(DB_TEAM_ROUND_ROBIN)

# -----------------------------
# Preprocessing
# -----------------------------
def clean_html(text):
    if not text:
        return ""
    soup = BeautifulSoup(str(text), "html.parser")
    return " ".join(soup.get_text(separator=" ").split()).strip().lower()

def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"

def prepare_text(title, desc):
    combined = f"{title} {desc}"
    lang = detect_language(combined)
    return f"[LANG:{lang}] [TITLE] {clean_html(title)} [DESCRIPTION] {clean_html(desc)}"

# -----------------------------
# Prediction
# -----------------------------
def predict_labels_batch(titles, descs, ticket_ids=None, model=None, tokenizer=None):
    if not titles:
        return []

    texts = [prepare_text(t, d) for t, d in zip(titles, descs)]
    enc = tokenizer(texts, truncation=True, padding=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask=attention_mask).logits
        probs = F.softmax(logits, dim=1)
        conf_vals, pred_ids = torch.max(probs, dim=1)

    results = []
    for i, (conf, pred) in enumerate(zip(conf_vals.cpu().tolist(), pred_ids.cpu().tolist())):
        raw_label = f"LABEL_{pred}"
        team = LABEL_TO_TEAM.get(raw_label, raw_label)

        ticket_id = ticket_ids[i] if ticket_ids else None
        if conf < CONFIDENCE_THRESHOLD:
            save_low_confidence_ticket(
                ticket_id=ticket_id,
                title=titles[i],
                desc=descs[i],
                predicted_label=team,
                confidence=conf
            )

        results.append({
            "ticket_id": ticket_id,
            "label": team,
            "confidence": float(conf),
            "raw_label": raw_label
        })

    return results

def predict_label(title, desc, ticket_id=None, model=None, tokenizer=None):
    texts = [prepare_text(title, desc)]
    enc = tokenizer(texts, truncation=True, padding=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask=attention_mask).logits
        probs = F.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)

    raw_label = f"LABEL_{pred.item()}"
    team = LABEL_TO_TEAM.get(raw_label, raw_label)

    if conf.item() < CONFIDENCE_THRESHOLD:
        save_low_confidence_ticket(
            ticket_id=ticket_id,
            title=title,
            desc=desc,
            predicted_label=team,
            confidence=float(conf)
        )

    return team, float(conf), raw_label

# -----------------------------
# File-based Active Learning
# -----------------------------
def save_low_confidence_ticket(ticket_id, title, desc, predicted_label, confidence):
    df_new = pd.DataFrame([{
        "TicketID": ticket_id,
        "Title": title,
        "Description": desc,
        "PredictedLabel": predicted_label,
        "Confidence": confidence,
        "Timestamp": pd.Timestamp.now()
    }])

    if os.path.exists(LOW_CONFIDENCE_FILE):
        try:
            df_existing = pd.read_excel(LOW_CONFIDENCE_FILE)
            if ticket_id in df_existing["TicketID"].values:
                idx = df_existing.index[df_existing["TicketID"] == ticket_id][0]
                df_existing.at[idx, "Title"] = title
                df_existing.at[idx, "Description"] = desc
                df_existing.at[idx, "PredictedLabel"] = predicted_label
                df_existing.at[idx, "Confidence"] = confidence
                df_existing.at[idx, "Timestamp"] = pd.Timestamp.now()
                df_existing.to_excel(LOW_CONFIDENCE_FILE, index=False)
                print(f"Updated low-confidence ticket {ticket_id}")
                return
            else:
                df = pd.concat([df_existing, df_new], ignore_index=True)
        except Exception:
            df = df_new
    else:
        df = df_new

    df.to_excel(LOW_CONFIDENCE_FILE, index=False)
    print(f"Saved low-confidence ticket {ticket_id}")
# -----------------------------
# ESK Token & API helpers
# -----------------------------
def _safe_json(resp: requests.Response):
    try:
        return resp.json()
    except Exception:
        return {"__raw__": resp.text, "__status__": resp.status_code}


def get_esk_token(username=ESK_USERNAME, password=ESK_PASSWORD, company_id=1, branch_id=1, language_id=1):
    core_resp = requests.post(
        f"{BASE_CORE}/Authentication/coreAuthenticate",
        json={"username": username, "password": password}, timeout=30
    )
    core_data = _safe_json(core_resp)
    if core_resp.status_code != 200 or "DATA" not in core_data or "Token" not in core_data["DATA"]:
        raise RuntimeError(f"Core auth failed: {core_resp.status_code} {core_data}")
    core_token = core_data["DATA"]["Token"]

    esk_resp = requests.post(
        f"{BASE_ESK}/Authentication/Token",
        json={
            "username": username,
            "password": password,
            "CompanyId": company_id,
            "BranchId": branch_id,
            "LanguageId": language_id,
            "CoreToken": core_token
        },
        timeout=30
    )
    esk_data = _safe_json(esk_resp)
    if esk_resp.status_code != 200 or "token" not in esk_data:
        raise RuntimeError(f"ESK token failed: {esk_resp.status_code} {esk_data}")
    return esk_data["token"]


def assign_ticket(esk_token, incident_id, label):
    if label == "Code":
        assigned_to = CODE_ASSIGNEE
    elif label == "DB":
        assigned_to = db_assigner.next()
    else:
        assigned_to = BUSINESS_ASSIGNEE

    headers = {"Authorization": f"Bearer {esk_token}"}
    params = {
        "IncidentId": incident_id,
        "AssignedTeamId": 17,
        "AssignedTo": assigned_to,
        "subAssingee": "",
        "ModifiedBy": CODE_ASSIGNEE
    }
    resp = requests.put(f"{BASE_ESK}/IncidentEdit/ChangeAssignee", headers=headers, params=params, timeout=60)
    return assigned_to, resp.status_code, resp.text


def get_ticket_logs(esk_token, incident_id, username=CODE_ASSIGNEE):
    headers = {"Authorization": f"Bearer {esk_token}"}
    resp = requests.get(
        f"{BASE_ESK}/IncidentLogs/GetLogsByIncidentId",
        params={"IncidentId": incident_id, "Username": username, "HasAttachments": False},
        headers=headers,
        timeout=60
    )
    return _safe_json(resp).get("Data", [])


def fetch_unassigned_tickets(esk_token, assigned_to=DEFAULT_ASSIGNED_TO, page_number=DEFAULT_PAGE_NUMBER,
                             page_size=DEFAULT_PAGE_SIZE):
    headers = {"Authorization": f"Bearer {esk_token}", "Content-Type": "application/json"}
    payload = {
        "ClassificationID": [161],
        "SortBy": None,
        "BusUnitID": None,
        "AssignedTo": assigned_to,
        "IncidentNo": None,
        "tags": None,
        "ToDate": None,
        "FromDate": None,
        "CustomPeriod": "-1",
        "DateFilter": "-1",
        "SortAs": "DESC",
        "BusinessSectorId": None,
        "TeamId": None,
        "PriorityId": None,
        "ImpactId": None,
        "UrgencyId": None,
        "LocationId": None,
        "AreaId": None,
        "AccountID": None,
        "CategoryId": [14, 80, 78, 79, 76, 28],
        "SubClassificationID": None,
        "StatusId": [5],  # open/unassigned
        "CreatedBy": None,
        "QueryName": "Medical",
        "WatchList": False,
        "AssignedToMe": False,
        "Type": 1,
        "OnInit": False,
        "PageNumber": page_number,
        "PageSize": page_size,
        "SortDirection": "DESC",
        "OrderBy": "CreationDateForSort"
    }
    resp = requests.post(f"{BASE_ESK}/IncidentQuery/IncidentQuerySearch", json=payload, headers=headers, timeout=60)
    data = _safe_json(resp)

    if data is None:
        print("⚠️ fetch_unassigned_tickets: API returned None")
    else:
        print(f"ℹ️ fetch_unassigned_tickets: keys = {list(data.keys())}")

    return data.get("Data", {}).get("lstIncidents", [])


def log_correction(ticket_id, old_label, new_label, user, title_clean, description_clean):
    df_new = pd.DataFrame([{
        "TicketID": ticket_id,
        "OldLabel": old_label,
        "NewLabel": new_label,
        "User": user,
        "Timestamp": pd.Timestamp.now(),
        "Title_clean": title_clean,
        "Description_clean": description_clean
    }])

    file_path = CORRECTIONS_FILE
    max_retries = 5
    for attempt in range(max_retries):
        try:
            if os.path.exists(file_path):
                df_existing = pd.read_excel(file_path)
                df = pd.concat([df_existing, df_new], ignore_index=True)
            else:
                df = df_new

            df.to_excel(file_path, index=False)
            print(f"Saved correction for ticket {ticket_id}")
            break
        except PermissionError:
            print(f"Permission denied writing to {file_path}, retrying {attempt + 1}/{max_retries}...")
            time.sleep(0.5)
    else:
        backup_file = file_path.replace(".xlsx", f"_backup_{int(time.time())}.xlsx")
        df_new.to_excel(backup_file, index=False)
        print(f"Saved correction for ticket {ticket_id} to backup {backup_file} (file locked)")
def load_model(model_path: str = MODEL_PATH, tokenizer_path: str = TOKENIZER_PATH):
    """
    Load the latest model and tokenizer from disk.
    Uses symlinks (current_model / current_tokenizer) by default.
    """
    print(f"🔄 Loading model from {model_path} and tokenizer from {tokenizer_path}...")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = XLMRobertaForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()

    return model, tokenizer

def assign_all_high_confidence_tickets(model, tokenizer):
    """
    Fetch all unassigned tickets, predict labels, and assign
    only high-confidence tickets.
    Returns a list of assigned tickets.
    """
    esk_token = get_esk_token()
    unassigned = fetch_unassigned_tickets(esk_token)
    if not unassigned:
        return []

    titles = [t.get("TicketTitle", "") for t in unassigned]
    descs = [t.get("TicketDesc", "") for t in unassigned]
    ids = [t.get("ID") for t in unassigned]

    preds = predict_labels_batch(titles, descs, ids, model=model, tokenizer=tokenizer)

    results = []
    for t, pred in zip(unassigned, preds):
        if pred["confidence"] >= CONFIDENCE_THRESHOLD:
            try:
                assigned_to, _, _ = assign_ticket(esk_token, t.get("ID"), pred["label"])
                results.append({"ticket_id": t.get("ID"), "assigned_to": assigned_to})
            except Exception as e:
                print(f"Failed to assign ticket {t.get('ID')}: {e}")
                continue

    return results
def log_confirmation(ticket_id: int, user: str, predicted_label:str,title_clean: str = "", description_clean: str = ""):
    """
    Log that a predicted label was confirmed (no reassignment) to an Excel file.
    """
    df_new = pd.DataFrame([{
        "TicketID": ticket_id,
        "User": user,
        "predicted_label":predicted_label,
        "Timestamp": pd.Timestamp.now(),
        "Title_clean": title_clean,
        "Description_clean": description_clean
    }])

    file_path = CONFIRMATIONS_FILE
    max_retries = 5
    for attempt in range(max_retries):
        try:
            if os.path.exists(file_path):
                df_existing = pd.read_excel(file_path)
                df = pd.concat([df_existing, df_new], ignore_index=True)
            else:
                df = df_new

            df.to_excel(file_path, index=False)
            print(f"Saved confirmation for ticket {ticket_id}")
            break
        except PermissionError:
            print(f"Permission denied writing to {file_path}, retrying {attempt + 1}/{max_retries}...")
            time.sleep(0.5)
    else:
        # If still fails, write backup
        backup_file = file_path.replace(".xlsx", f"_backup_{int(time.time())}.xlsx")
        df_new.to_excel(backup_file, index=False)
        print(f"Saved confirmation for ticket {ticket_id} to backup {backup_file} (file locked)")