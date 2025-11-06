import os
import pandas as pd
import torch
from pathlib import Path
from datetime import datetime
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, XLMRobertaForSequenceClassification, Trainer, TrainingArguments
from assign_utils import prepare_text, CORRECTIONS_FILE, MODEL_PATH, TOKENIZER_PATH

# -----------------------------
# Label mappings
# -----------------------------
label2id = {"Code": 0, "DB": 1, "Business": 2}
id2label = {v: k for k, v in label2id.items()}

# AssignedTo -> label mapping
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

# -----------------------------
# 1️⃣ Load base tickets
# -----------------------------
df_base = pd.read_excel("tickets_cleaned.xlsx")
df_base["label"] = df_base["AssignedTo"].map(label_map)
df_base = df_base.dropna(subset=["label"])
df_base["label_id"] = df_base["label"].map(label2id)

# -----------------------------
# 2️⃣ Load corrections
# -----------------------------
if os.path.exists(CORRECTIONS_FILE):
    corr_df = pd.read_excel(CORRECTIONS_FILE)
    corr_df.rename(columns={"NewLabel": "label"}, inplace=True)

    # Use cleaned title/description
    corr_df["text"] = corr_df.apply(
        lambda x: prepare_text(x["Title_clean"], x["Description_clean"]),
        axis=1
    )
    corr_df["label_id"] = corr_df["label"].map(label2id)

    # Append corrections
    df_base = pd.concat([df_base, corr_df[["text", "label_id"]]], ignore_index=True)

# -----------------------------
# 3️⃣ Train/validation split
# -----------------------------
train_df, val_df = train_test_split(
    df_base,
    test_size=0.2,
    stratify=df_base["label_id"],
    random_state=42
)

# -----------------------------
# 4️⃣ Dataset class
# -----------------------------
class TicketDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=256):
        # For old tickets: use df["text"] if exists, else prepare_text
        texts = df["text"].tolist() if "text" in df.columns else [
            prepare_text(r.get("Title_clean", ""), r.get("Description_clean", "")) for _, r in df.iterrows()
        ]
        self.enc = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt"
        )
        self.labels = torch.tensor(df["label_id"].tolist(), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()}
        item["labels"] = self.labels[idx]
        return item

# -----------------------------
# 5️⃣ Load tokenizer and model
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
model = XLMRobertaForSequenceClassification.from_pretrained(
    MODEL_PATH,
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id
)

train_dataset = TicketDataset(train_df, tokenizer)
val_dataset = TicketDataset(val_df, tokenizer)

# -----------------------------
# 6️⃣ Training setup
# -----------------------------
training_args = TrainingArguments(
    output_dir="models/retrain_output",
    overwrite_output_dir=True,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    logging_dir="./logs",
    logging_steps=50
)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted")
    }

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# -----------------------------
# 7️⃣ Train
# -----------------------------
trainer.train()

# -----------------------------
# 8️⃣ Save new model with timestamp
# -----------------------------
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
NEW_MODEL_PATH = Path(f"models/ticket_model_{timestamp}")
NEW_TOKENIZER_PATH = Path(f"models/ticket_tokenizer_{timestamp}")

model.save_pretrained(NEW_MODEL_PATH)
tokenizer.save_pretrained(NEW_TOKENIZER_PATH)

print(f"✅ Saved new model at: {NEW_MODEL_PATH}")
print(f"✅ Saved new tokenizer at: {NEW_TOKENIZER_PATH}")

# -----------------------------
# 9️⃣ Update symlinks atomically
# -----------------------------
current_model = Path("models/current_model")
current_tokenizer = Path("models/current_tokenizer")

for link, target in [(current_model, NEW_MODEL_PATH), (current_tokenizer, NEW_TOKENIZER_PATH)]:
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(target.resolve())

print(f"🔗 Updated symlinks: {current_model} → {NEW_MODEL_PATH}")
print(f"🔗 Updated symlinks: {current_tokenizer} → {NEW_TOKENIZER_PATH}")

print("🎉 Retraining complete. System now uses the latest model.")
