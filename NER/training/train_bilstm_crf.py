"""Train a bidirectional LSTM with a linear-chain CRF on labeled sequences."""
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader


def read_sequences(path):
    """Read whitespace-separated token and label columns, with blank sequence boundaries."""
    rows = []
    tokens, tags = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            if tokens:
                rows.append((tokens, tags))
                tokens, tags = [], []
        elif len(fields) < 2:
            raise ValueError(f"Missing label on line {number}")
        else:
            tokens.append(fields[0])
            tags.append(fields[-1])
    if tokens:
        rows.append((tokens, tags))
    if not rows:
        raise ValueError("No labeled sequences found")
    return rows


class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size, num_tags, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.project = nn.Linear(2 * hidden_dim, num_tags)
        self.start = nn.Parameter(torch.zeros(num_tags))
        self.end = nn.Parameter(torch.zeros(num_tags))
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))

    def nll(self, emissions, tags, mask):
        # transitions[i, j] scores the transition from label i to label j.
        alpha = self.start + emissions[:, 0]
        gold = alpha.gather(1, tags[:, :1]).squeeze(1)
        for i in range(1, tags.size(1)):
            scores = alpha.unsqueeze(2) + self.transitions
            updated = scores.logsumexp(dim=1) + emissions[:, i]
            alpha = torch.where(mask[:, i, None], updated, alpha)
            step = self.transitions[tags[:, i-1], tags[:, i]]
            step = step + emissions[:, i].gather(1, tags[:, i:i+1]).squeeze(1)
            gold = gold + step * mask[:, i]
        last = tags.gather(1, mask.sum(1, keepdim=True) - 1).squeeze(1)
        return ((alpha + self.end).logsumexp(1) - gold - self.end[last]).mean()

    def forward(self, tokens, tags):
        mask = tokens.ne(0)
        packed = pack_padded_sequence(self.embedding(tokens), mask.sum(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        features, _ = pad_packed_sequence(encoded, batch_first=True)
        return self.nll(self.project(features), tags, mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--embedding-dim", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128, help="Units per direction")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    torch.manual_seed(args.seed)
    rows = read_sequences(args.train)
    labels = sorted({tag for _, tags in rows for tag in tags})
    ids = {tag: i for i, tag in enumerate(labels)}
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    # Reserve 0 for padding and 1 for unseen tokens.
    vocab = {word: i for i, word in enumerate(
        sorted({w for words, _ in rows for w in words}), start=2)}
    model = BiLSTMCRF(len(vocab)+2, len(labels), args.embedding_dim, args.hidden_dim)

    def collate(batch):
        tokens = [torch.tensor([vocab[w] for w in words]) for words, _ in batch]
        tags = [torch.tensor([ids[t] for t in seq]) for _, seq in batch]
        return pad_sequence(tokens, batch_first=True), pad_sequence(tags, batch_first=True)

    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        total = 0.0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(*(x.to(args.device) for x in batch))
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1}: mean batch loss {total / len(loader):.5f}")

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "labels": labels,
                "vocab": vocab, "padding_id": 0, "unknown_id": 1,
                "embedding_dim": args.embedding_dim, "hidden_dim": args.hidden_dim},
               args.output / "bilstm_crf.pt")


if __name__ == "__main__":
    main()

