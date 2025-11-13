import torch, joblib, numpy as np
from sentence_transformers import SentenceTransformer
from train_nn_classification import MLP

sbert = SentenceTransformer("../models/sbert_model")
le = joblib.load("../models/label_encoder.joblib")
model = MLP(384, len(le.classes_))
model.load_state_dict(torch.load("../models/nn_classifier.pt"))
model.eval()

while True:
    text = input("\nEnter issue title/description: ").strip()
    if not text: break
    X = torch.tensor(sbert.encode([text], convert_to_numpy=True), dtype=torch.float32)
    probs = model(X).detach().numpy()[0]
    top_idx = np.argsort(probs)[::-1][:5]
    for i, idx in enumerate(top_idx):
        print(f"{i+1}. {le.inverse_transform([idx])[0]} ({probs[idx]:.2f})")