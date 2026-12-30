from torch.utils.data import DataLoader
from transformers import DataCollatorForTokenClassification
from .ner_processor import read_bio, features


def batches(path, tokenizer, labels, limit, size):
    indexes = {name: i for i, name in enumerate(labels)}
    rows = [features(chars, tokenizer, limit, [indexes[t] for t in tags])[0]
            for chars, tags in read_bio(path, labels)]
    return DataLoader(rows, batch_size=size, shuffle=True,
                      collate_fn=DataCollatorForTokenClassification(tokenizer))
