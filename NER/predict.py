import argparse
import torch
from transformers import BertForTokenClassification, BertTokenizerFast
from preprocessing.ner_processor import features
from utils.runtime import ROOT, settings


def predict(text, path, limit):
    tok = BertTokenizerFast.from_pretrained(path)
    net = BertForTokenClassification.from_pretrained(path).eval()
    chars = list(''.join(text.split()))
    row, ids = features(chars, tok, limit)
    with torch.inference_mode():
        logits = net(**{k: torch.tensor([v]) for k, v in row.items()}).logits
    entities = []
    for j, i in enumerate(ids):
        if i is None or i == ids[j-1]:
            continue
        tag = net.config.id2label[int(logits[0, j].argmax())]
        if tag == 'O':
            continue
        if tag.startswith('I-') and entities and entities[-1][1:] == [i, tag[2:]]:
            entities[-1][1] += 1
        else:
            entities.append([i, i+1, tag[2:]])
    return [(''.join(chars[a:b]), label) for a,b,label in entities]


if __name__ == '__main__':
    cfg = settings('predict')
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=ROOT / cfg['checkpoint'])
    parser.add_argument('--text', default=cfg['text'])
    args = parser.parse_args()
    print(predict(args.text, args.checkpoint, cfg['max_length']))
