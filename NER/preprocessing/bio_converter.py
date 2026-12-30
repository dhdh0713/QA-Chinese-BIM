"""Convert character BIO into JSON spans with exclusive end offsets."""
import sys
import json
from pathlib import Path
from ner_processor import read_bio

if __name__ == '__main__':
    labels = (Path(__file__).resolve().parents[1] / 'data/labels.txt').read_text(encoding='utf-8-sig').split()
    for chars, tags in read_bio(sys.argv[1], labels):
        spans = []
        for pos, tag in enumerate(tags):
            if tag.startswith('B-'):
                spans.append(dict(start=pos, end=pos+1, label=tag[2:]))
            elif tag.startswith('I-'):
                spans[-1]['end'] = pos+1
        print(json.dumps(dict(text=''.join(chars), entities=spans), ensure_ascii=False))
