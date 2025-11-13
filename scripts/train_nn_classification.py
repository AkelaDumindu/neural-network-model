import torch, pandas as pd, numpy as np, joblib, os
from torch import nn, optim
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
# --- NEW IMPORT ---
from sklearn.feature_extraction.text import TfidfVectorizer

# --- 1. Robust Path Configuration ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
DATA_PATH = os.path.join(project_root, "data", "combined_dataset.csv")
MODELS_DIR = os.path.join(project_root, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# --- Define Artifact Names (to avoid conflicts) ---
NN_MODEL_PATH = os.path.join(MODELS_DIR, "nn_classifier.pt")
SBERT_MODEL_PATH = os.path.join(MODELS_DIR, "sbert_model")
NN_ENCODER_PATH = os.path.join(MODELS_DIR, "nn_label_encoder.joblib")
NN_TFIDF_PATH = os.path.join(MODELS_DIR, "nn_tfidf_vectorizer.joblib")

# --- 2. Define Model (Class should be at top level to be importable) ---
class MLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, out_dim)
        )
    def forward(self, x): return self.net(x)

# --- 3. Main Training Function ---
def main():
    # --- Load Data ---
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "assignee"])
    df['text'] = df['text'].astype(str)

    # --- Filter Out Rare Classes (Consistent with other models) ---
    assignee_counts = df["assignee"].value_counts()
    valid_assignees = assignee_counts[assignee_counts >= 2].index
    df = df[df["assignee"].isin(valid_assignees)]
    print(f"Data filtered. Training on {df.shape[0]} valid records.")
    
    texts, labels = df["text"].tolist(), df["assignee"].tolist()

    # --- Encode Labels ---
    print("Encoding labels...")
    le = LabelEncoder()
    y_encoded = le.fit_transform(labels)
    joblib.dump(le, NN_ENCODER_PATH)

    # --- NEW: Encode Text with SBERT and TF-IDF ---
    print("Encoding text with SentenceTransformer (this may take a while)...")
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
    X_embeddings_sbert = sbert.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    
    print("Encoding text with TF-IDF...")
    tfidf_features = 5000
    tfidf = TfidfVectorizer(max_features=tfidf_features, stop_words="english")
    X_embeddings_tfidf = tfidf.fit_transform(texts).toarray()
    
    print("Combining SBERT and TF-IDF vectors...")
    X_hybrid = np.concatenate([X_embeddings_sbert, X_embeddings_tfidf], axis=1)
    
    # --- Convert to Tensors ---
    X = torch.tensor(X_hybrid, dtype=torch.float32)
    y = torch.tensor(y_encoded)
    
    print(f"Hybrid vector shape: {X.shape}")

    # --- Create Train/Validation Split ---
    print("Creating train/validation split...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Create DataLoaders for Mini-Batch Training ---
    BATCH_SIZE = 32
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Using batch size: {BATCH_SIZE}")

    # --- Initialize Model ---
    model = MLP(X.shape[1], len(le.classes_)) # in_dim is now 5384
    opt = optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(opt, mode='min', factor=0.1, patience=2)

    # --- Training Loop with Mini-Batches and Validation ---
    print("Training the model...")
    EPOCHS = 50
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            opt.zero_grad()
            out = model(batch_X)
            loss = loss_fn(out, batch_y)
            loss.backward(); opt.step()
            train_loss += loss.item() * batch_X.size(0)
        
        # --- Validation Loop ---
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                out = model(batch_X)
                loss = loss_fn(out, batch_y)
                val_loss += loss.item() * batch_X.size(0)
                
                _, predicted = torch.max(out.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

        avg_train_loss = train_loss / len(train_loader.dataset)
        avg_val_loss = val_loss / len(val_loader.dataset)
        val_accuracy = 100 * correct / total
        
        print(f"Epoch {epoch+1}/{EPOCHS}: Train Loss={avg_train_loss:.4f} | Val Loss={avg_val_loss:.4f} | Val Acc={val_accuracy:.2f}%")
        
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_val_loss:
            print(f"   New best model found! Saving model to {NN_MODEL_PATH}")
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), NN_MODEL_PATH)

    # --- Save SBERT and TF-IDF Models ---
    print("Saving helper models (SBERT and TF-IDF)...")
    sbert.save(SBERT_MODEL_PATH)
    joblib.dump(tfidf, NN_TFIDF_PATH)
    print(f"✅ Training complete. Best model saved to {NN_MODEL_PATH}")

if __name__ == "__main__":
    main()