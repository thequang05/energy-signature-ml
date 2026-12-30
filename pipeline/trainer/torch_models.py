"""PyTorch architectures and training settings from GloElecLoad notebook 08."""
import torch
from torch import nn

from models import HYBRID, PLAIN, RECIPES

# Avoid conflicts between CPU thread pools when fitting after K-means.
torch.set_num_threads(1)

HORIZON = 24
N_STEP = 34
N_Q = 32
SEED = 42
EMBED_SIZE = 10

class Head(nn.Module):
    def __init__(self, input_size, hidden):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, HORIZON),
        )

    def forward(self, features):
        return self.layers(features)


class LSTMFCNN(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.embed = nn.Linear(N_STEP, EMBED_SIZE)
        self.lstm = nn.LSTM(EMBED_SIZE, hidden, batch_first=True)
        self.fcnn = nn.Sequential(
            nn.Linear(N_Q, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.head = Head(2 * hidden, hidden)

    def forward(self, sequence, q):
        _, (hidden, _) = self.lstm(self.embed(sequence))
        q_features = self.fcnn(q)
        return self.head(torch.cat([hidden[-1], q_features], dim=1))


class LSTMWithoutFCNN(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.embed = nn.Linear(N_STEP, EMBED_SIZE)
        self.lstm = nn.LSTM(EMBED_SIZE, hidden, batch_first=True)
        self.head = Head(hidden, hidden)

    def forward(self, sequence):
        _, (hidden, _) = self.lstm(self.embed(sequence))
        return self.head(hidden[-1])


def build(hybrid):
    hidden = RECIPES[HYBRID if hybrid else PLAIN]["hidden"]
    return LSTMFCNN(hidden) if hybrid else LSTMWithoutFCNN(hidden)


def load_torch(directory, hybrid):
    model = build(hybrid)
    model.load_state_dict(torch.load(directory / f"{type(model).__name__}.pt",
                                     map_location="cpu", weights_only=True))
    return model.eval()


def train_torch(seq, q, targets, n, directory, hybrid):
    p = RECIPES[HYBRID if hybrid else PLAIN]
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    model = build(hybrid)
    optimizer = torch.optim.Adam(model.parameters(), lr=p["learning_rate"])
    rng = torch.Generator().manual_seed(SEED)
    inputs = [torch.from_numpy(seq)]
    if hybrid:
        inputs.append(torch.from_numpy(q))
    y = torch.from_numpy(targets)
    best, chosen = float("inf"), 0
    for epoch in range(1, p["max_epochs"] + 1):
        model.train()
        for batch in torch.randperm(n, generator=rng).split(p["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(*(x[batch] for x in inputs)) - y[batch]).abs().sum(dim=1).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            mae = (model(*(x[n:] for x in inputs)) - y[n:]).abs().mean().item()
        if mae < best:
            best, chosen = mae, epoch
            weights = {key: v.detach().clone() for key, v in model.state_dict().items()}
        if epoch - chosen >= p["patience"]:
            break
    if not chosen:
        raise ValueError("No finite validation score")
    model.load_state_dict(weights)
    torch.save(weights, directory / f"{type(model).__name__}.pt")
    with torch.no_grad():
        return model(*(x[n:] for x in inputs)).numpy(), chosen
