import torch, json, numpy as np, random
from torch import nn, optim
from sentence_transformers import SentenceTransformer

sbert = SentenceTransformer("all-MiniLM-L6-v2")
dev_feats = np.load("../data/dev_features.npy")
dev_map = json.load(open("../data/dev_to_idx.json"))

# Load issues
import pandas as pd
df = pd.read_csv("../data/combined_dataset.csv").dropna(subset=["text", "assignee"])
texts = df["text"].tolist(); assignees = df["assignee"].tolist()

X = torch.tensor(sbert.encode(texts, convert_to_numpy=True), dtype=torch.float32)
dev_feats_t = torch.tensor(dev_feats, dtype=torch.float32)
login_to_idx = {k: int(v) for k, v in dev_map.items()}

pairs, labels = [], []
for i, text_emb in enumerate(X):
    if assignees[i] not in login_to_idx: continue
    pos = dev_feats_t[login_to_idx[assignees[i]]]
    neg_idx = random.choice(range(len(dev_feats)))
    neg = dev_feats_t[neg_idx]
    pairs += [(text_emb, pos), (text_emb, neg)]
    labels += [1, 0]

issue_emb = torch.stack([p[0] for p in pairs])
dev_emb = torch.stack([p[1] for p in pairs])
y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

class PairNet(nn.Module):
    def __init__(self, issue_dim, dev_dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(issue_dim + dev_dim, 512),
                                nn.ReLU(),
                                nn.Linear(512, 1),
                                nn.Sigmoid())
    def forward(self, x, y):
        return self.fc(torch.cat([x, y], dim=1))

model = PairNet(384, dev_feats.shape[1])
opt = optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.BCELoss()

for epoch in range(10):
    opt.zero_grad()
    preds = model(issue_emb, dev_emb)
    loss = loss_fn(preds, y)
    loss.backward(); opt.step()
    print(f"Epoch {epoch+1}: Loss={loss.item():.4f}")

torch.save(model.state_dict(), "../models/pairwise_nn.pt")
print("✅ Saved Pairwise NN model")