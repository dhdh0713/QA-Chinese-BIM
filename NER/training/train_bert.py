"""Fine-tune BERT for token classification using first-subword supervision."""
from transformers import BertForTokenClassification, BertTokenizerFast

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--model", required=True, help="BERT model ID or local directory")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    torch.manual_seed(args.seed)
    rows = read_sequences(args.train)
    labels = sorted({tag for _, tags in rows for tag in tags})
    ids = {tag: i for i, tag in enumerate(labels)}
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    tokenizer = BertTokenizerFast.from_pretrained(args.model)
    model = BertForTokenClassification.from_pretrained(
        args.model, id2label=dict(enumerate(labels)), label2id=ids
    )

    def collate(batch):
        words, tags = zip(*batch)
        encoded = tokenizer(list(words), is_split_into_words=True,
                            padding=True, return_tensors="pt")
        if encoded.input_ids.size(1) > model.config.max_position_embeddings:
            raise ValueError("Split long sequences at entity boundaries before training")
        targets = []
        for i, seq in enumerate(tags):
            alignment = encoded.word_ids(i)
            if set(alignment) - {None} != set(range(len(seq))):
                raise ValueError("Tokenizer dropped one or more input tokens")
            targets.append([
                ids[seq[j]] if j is not None and (k == 0 or j != alignment[k-1]) else -100
                for k, j in enumerate(alignment)
            ])
        encoded["labels"] = torch.tensor(targets)
        return encoded

    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        total = 0.0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch.to(args.device)).loss
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1}: mean batch loss {total / len(loader):.5f}")

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()

