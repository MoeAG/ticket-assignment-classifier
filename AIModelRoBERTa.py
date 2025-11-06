import os
import random
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, XLMRobertaForSequenceClassification,  get_scheduler
from bs4 import BeautifulSoup
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tqdm.auto import tqdm
from langdetect import detect
import wandb
import matplotlib.pyplot as plt
import seaborn as sns
from torch.optim import AdamW
from transformers import AutoTokenizer, XLMRobertaForSequenceClassification, get_scheduler

import wandb
wandb.login(key="fbfbf5f7026b3c1a5e8ae8c9f137740633524048")
# -----------------------------
# 0️⃣ Seed & Logging
# -----------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# -----------------------------
# 1️⃣ WandB Setup
# -----------------------------
wandb.init(project="ticket_assignment_classifier", config={
    "epochs": 5,
    "batch_size": 16,
    "lr": 2e-5,
    "max_len": 256,
    "model_name": "xlm-roberta-base",
    "plot_confusion": True
})
config = wandb.config

# -----------------------------
# 2️⃣ Load Data
# -----------------------------
file_path = "tickets_cleaned.xlsx"
df = pd.read_excel(file_path)
logger.info(f"Loaded dataset with {len(df)} rows")

# -----------------------------
# 3️⃣ Preprocessing with Language Detection
# -----------------------------
def clean_html(text):
    if pd.isna(text):
        return ""
    text = BeautifulSoup(str(text), "html.parser").get_text(separator=" ")
    return " ".join(text.split()).strip().lower()

def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"

def prepare_text_with_lang(title, desc):
    combined = f"{title} {desc}"
    lang = detect_language(combined)
    return f"[LANG:{lang}] [TITLE] {clean_html(title)} [DESCRIPTION] {clean_html(desc)}"

df["text"] = df.apply(lambda x: prepare_text_with_lang(x["TicketTitle_clean"], x["TicketDesc_clean"]), axis=1)
df["language"] = df["text"].apply(lambda x: x.split(" ")[0].replace("[LANG:", "").replace("]", ""))
logger.info(f"Language distribution:\n{df['language'].value_counts()}")
logger.info("Preprocessing complete")

# -----------------------------
# 4️⃣ Label Encoding
# -----------------------------
label_map = {
    "Mohammad Jumaa": "DB",
    "Majd Jeries": "DB",
    "Mohammad Alaghbar": "Code",
    "Farah Al Ali": "Code",
    "Balqis Almari": "DB",
    "Asem Jamaleddin Hussein Hajjir": "Code",
    "Areen Badran": "Code",
    "Yousef Zakaria Faiq Bedwn": "Code",
    "Mousa Hussen": "Code",
    "Mohammad Abushareeha": "Code",
    "K.BDAIR": "Code",
    "Hamzeh Bdair": "Code",
    "Abd Alrahman Abu Mhemid": "Code",
    "Y.ALTOORY": "DB",
    "F.HAMAMI": "Business"
}

df["label"] = df["AssignedTo"].map(label_map)
df = df.dropna(subset=["label"])
label2id = {"Code": 0, "DB": 1, "Business": 2}
id2label = {v: k for k, v in label2id.items()}
df["label_id"] = df["label"].map(label2id)
logger.info(f"Label distribution:\n{df['label'].value_counts()}")

# -----------------------------
# 5️⃣ Train/Test Split
# -----------------------------
train_df, val_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["label_id"]
)
logger.info(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

# -----------------------------
# 6️⃣ Dataset Class
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(config.model_name)

class TicketDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=config.max_len):
        self.encodings = tokenizer(
            texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

train_dataset = TicketDataset(train_df["text"].tolist(), train_df["label_id"].tolist(), tokenizer)
val_dataset = TicketDataset(val_df["text"].tolist(), val_df["label_id"].tolist(), tokenizer)
train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config.batch_size)

# -----------------------------
# 7️⃣ Model & Weighted Loss
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(df["label_id"]),
    y=df["label_id"]
)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

class WeightedXLMR(nn.Module):
    def __init__(self, num_labels, class_weights):
        super().__init__()
        self.model = XLMRobertaForSequenceClassification.from_pretrained(
            config.model_name, num_labels=num_labels
        )
        self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        loss = self.loss_fn(logits, labels) if labels is not None else None
        return loss, logits

model = WeightedXLMR(num_labels=len(label2id), class_weights=class_weights).to(device)

optimizer = AdamW(model.parameters(), lr=config.lr)
num_training_steps = len(train_loader) * config.epochs
scheduler = get_scheduler("linear", optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)
scaler = torch.cuda.amp.GradScaler()  # Mixed precision

# -----------------------------
# 8️⃣ Training Loop with Early Stopping, WandB, Metrics, Confusion & Misclassified Tickets
# -----------------------------
best_val_f1 = 0
patience, patience_counter = 2, 0

for epoch in range(config.epochs):
    model.train()
    train_loss = 0
    all_preds, all_labels = [], []
    logger.info(f"Epoch {epoch+1}/{config.epochs} - Training")

    for batch in tqdm(train_loader, desc="Training"):
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.cuda.amp.autocast():
            loss, logits = model(input_ids, attention_mask, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        train_loss += loss.item()
        all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_train_loss = train_loss / len(train_loader)
    train_acc = accuracy_score(all_labels, all_preds)
    train_f1 = f1_score(all_labels, all_preds, average="weighted")

    # Validation
    model.eval()
    val_loss = 0
    val_preds, val_labels = [], []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            loss, logits = model(input_ids, attention_mask, labels)
            val_loss += loss.item()
            val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    avg_val_loss = val_loss / len(val_loader)
    val_acc = accuracy_score(val_labels, val_preds)
    val_f1 = f1_score(val_labels, val_preds, average="weighted")

    # -----------------------------
    # Confusion Matrix
    # -----------------------------
    if config.plot_confusion:
        cm = confusion_matrix(val_labels, val_preds)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=list(label2id.keys()),
                    yticklabels=list(label2id.keys()), cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title(f"Confusion Matrix - Epoch {epoch+1}")
        plt.savefig(f"confusion_matrix_epoch_{epoch+1}.png")
        plt.close()

    # Per-language metrics
    val_eval_df = val_df.copy()
    val_eval_df["preds"] = val_preds
    for lang in val_eval_df["language"].unique():
        lang_df = val_eval_df[val_eval_df["language"] == lang]
        if len(lang_df) == 0: continue
        lang_acc = accuracy_score(lang_df["label_id"], lang_df["preds"])
        lang_f1 = f1_score(lang_df["label_id"], lang_df["preds"], average="weighted")
        logger.info(f"Language: {lang} | Acc: {lang_acc:.4f} | F1: {lang_f1:.4f}")

    # Misclassified tickets
    misclassified = val_eval_df[val_eval_df["label_id"] != val_eval_df["preds"]]
    logger.info("Top 5 Misclassified Tickets:")
    for i, row in misclassified.head(5).iterrows():
        logger.info(f"{row['TicketTitle_clean']} | True: {row['label']} | Pred: {id2label[row['preds']]}")

    # WandB Logging
    wandb.log({
        "epoch": epoch+1,
        "train_loss": avg_train_loss,
        "train_acc": train_acc,
        "train_f1": train_f1,
        "val_loss": avg_val_loss,
        "val_acc": val_acc,
        "val_f1": val_f1
    })

    logger.info(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Train F1: {train_f1:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
    logger.info("\n" + classification_report(val_labels, val_preds, target_names=list(label2id.keys())))

    # Early stopping & save best model
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        patience_counter = 0
        model_save_path = "current_model"
        tokenizer_save_path = "current_tokenizer"
        os.makedirs(model_save_path, exist_ok=True)
        os.makedirs(tokenizer_save_path, exist_ok=True)
        model.model.save_pretrained(model_save_path)
        tokenizer.save_pretrained(tokenizer_save_path)
        logger.info(f"Best model saved with F1={best_val_f1:.4f}")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            logger.info("Early stopping triggered.")
            break

# -----------------------------
# 9️⃣ Inference Functions
# -----------------------------
def predict_ticket(title, desc):
    text = prepare_text_with_lang(title, desc)
    enc = tokenizer(text, padding="max_length", truncation=True, max_length=config.max_len, return_tensors="pt")
    model.eval()
    with torch.no_grad():
        logits = model.model(**{k:v.to(device) for k,v in enc.items()}).logits
    label_id = torch.argmax(logits, dim=1).item()
    return id2label[label_id]

def predict_tickets_batch(titles, descs):
    texts = [prepare_text_with_lang(t, d) for t, d in zip(titles, descs)]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=config.max_len, return_tensors="pt")
    model.eval()
    with torch.no_grad():
        logits = model.model(**{k:v.to(device) for k,v in enc.items()}).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
    return [id2label[p] for p in preds], probs

logger.info("✅ Training complete and inference wrapper ready")
