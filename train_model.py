
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

DATA_PATH = "train_clean.csv"
ARTIFACT_DIR = "artifacts"

os.makedirs(ARTIFACT_DIR, exist_ok=True)

print("TensorFlow:", tf.__version__)
print("GPU devices:", tf.config.list_physical_devices("GPU"))

df = pd.read_csv(DATA_PATH)

required = ["clean_text"] + LABELS
missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["clean_text"] = df["clean_text"].fillna("").astype(str).str.strip()
df = df[df["clean_text"] != ""].copy()

for label in LABELS:
    df[label] = pd.to_numeric(df[label], errors="coerce").fillna(0)

# Start with a manageable sample; increase after confirming the pipeline.
MAX_ROWS = 30000
if len(df) > MAX_ROWS:
    df = df.sample(n=MAX_ROWS, random_state=SEED)

X = df["clean_text"].to_numpy()
y = df[LABELS].to_numpy(dtype=np.float32)

print("Dataset shape:", df.shape)
print("Label positives:\n", df[LABELS].sum())

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)

MAX_WORDS = 50000
MAX_LEN = 150

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>",
)
tokenizer.fit_on_texts(X_train)

X_train_seq = pad_sequences(
    tokenizer.texts_to_sequences(X_train),
    maxlen=MAX_LEN,
    padding="post",
    truncating="post",
)
X_val_seq = pad_sequences(
    tokenizer.texts_to_sequences(X_val),
    maxlen=MAX_LEN,
    padding="post",
    truncating="post",
)

model = Sequential([
    Embedding(MAX_WORDS, 128, mask_zero=True),
    SpatialDropout1D(0.2),
    Bidirectional(LSTM(64, return_sequences=False)),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(len(LABELS), activation="sigmoid"),
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        tf.keras.metrics.AUC(name="auc", multi_label=True, num_labels=6),
    ],
)

model.summary()

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True,
)

history = model.fit(
    X_train_seq,
    y_train,
    validation_data=(X_val_seq, y_val),
    epochs=5,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1,
)

probabilities = model.predict(X_val_seq, batch_size=128)
predictions = (probabilities >= 0.5).astype(int)

print("\nClassification report:")
print(classification_report(
    y_val,
    predictions,
    target_names=LABELS,
    zero_division=0,
))

print("\nROC-AUC per label:")
for i, label in enumerate(LABELS):
    if len(np.unique(y_val[:, i])) == 2:
        score = roc_auc_score(y_val[:, i], probabilities[:, i])
        print(f"{label}: {score:.4f}")
    else:
        print(f"{label}: undefined (only one class in validation set)")

model.save(os.path.join(ARTIFACT_DIR, "bilstm_model.keras"))

with open(os.path.join(ARTIFACT_DIR, "tokenizer.json"), "w", encoding="utf-8") as f:
    f.write(tokenizer.to_json())

with open(os.path.join(ARTIFACT_DIR, "config.json"), "w", encoding="utf-8") as f:
    json.dump({
        "labels": LABELS,
        "max_words": MAX_WORDS,
        "max_len": MAX_LEN,
        "threshold": 0.5,
    }, f, indent=2)

print("\nTraining and validation complete.")
print("Saved model and tokenizer in:", ARTIFACT_DIR)
