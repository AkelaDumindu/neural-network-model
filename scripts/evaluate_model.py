import numpy as np, pandas as pd, torch, joblib, os
from sentence_transformers import SentenceTransformer
from train_nn_classification import MLP

# --- 1. Robust Path Configuration ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
DATA_PATH = os.path.join(project_root, "data", "combined_dataset.csv")
MODELS_DIR = os.path.join(project_root, "models")

# --- 2. Helper Functions ---
def apk(actual, predicted, k=5):
    if len(predicted)>k: predicted=predicted[:k]
    score,num_hits=0.0,0.0
    for i,p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits+=1.0; score+=num_hits/(i+1.0)
    return score/min(len(actual),k) if actual else 0.0

def mapk(actuals,predicteds,k=5):
    return np.mean([apk(a,p,k) for a,p in zip(actuals,predicteds)])

# --- 3. Load Data and Models (Using Correct Paths) ---
print(f"Loading data from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH).dropna(subset=["text", "assignee"])
df['text'] = df['text'].astype(str)

# --- THIS IS THE FIX: Filter data just like in training ---
print("Filtering data to match training set...")
assignee_counts = df["assignee"].value_counts()
valid_assignees = assignee_counts[assignee_counts >= 2].index
df = df[df["assignee"].isin(valid_assignees)]
print(f"Data filtered. Evaluating on {df.shape[0]} valid records.")
# --- End of Fix ---

print("Loading models and encoder...")
le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
sbert = SentenceTransformer(os.path.join(MODELS_DIR, "sbert_model"))

# Check for model architecture mismatch
sbert_dim = sbert.get_sentence_embedding_dimension()
model = MLP(sbert_dim, len(le.classes_)) # Use 384 for 'all-MiniLM-L6-v2'

model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "nn_classifier.pt")))
model.eval()
print("All models loaded successfully.")

# --- 4. Run Evaluation ---
print("Encoding text for evaluation...")
X = torch.tensor(sbert.encode(df["text"].tolist(), convert_to_numpy=True, show_progress_bar=True), dtype=torch.float32)

# This line will now work because 'df' only contains assignees the encoder has seen
y_true = le.transform(df["assignee"]) 

print("Generating predictions...")
probs = model(X).detach().numpy()
top5 = np.argsort(probs, axis=1)[:, -5:][:, ::-1]
top5_labels = [le.inverse_transform(row) for row in top5]
actual_labels = [[a] for a in df["assignee"]]

map_score = mapk(actual_labels, top5_labels)
print("--- Evaluation Complete ---")
print(f"MAP@5: {map_score:.4f}")