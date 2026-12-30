from pathlib import Path
import re


def read_bio(path, labels):
    data = Path(path).read_text(encoding='utf-8-sig').strip()
    if not data:
        raise ValueError('Empty BIO input')
    for block in re.split(r'\n\s*\n', data):
        chars, tags = [], []
        for line in block.splitlines():
            char, tag = line.split()
            if len(char) != 1 or tag not in labels:
                raise ValueError(line)
            if tag.startswith('I-') and (not tags or tags[-1][2:] != tag[2:]):
                raise ValueError('Orphan BIO tag: ' + line)
            chars.append(char)
            tags.append(tag)
        yield chars, tags


def features(chars, tokenizer, limit, tags=None):
    # Each Chinese character is a separate input unit. Ignore special tokens
    # and all but the first WordPiece when constructing training targets.
    enc = tokenizer(chars, is_split_into_words=True, return_tensors='pt')
    ids = enc.word_ids()
    if len(ids) > limit or set(ids) - {None} != set(range(len(chars))):
        raise ValueError('Split long sequences at entity boundaries or check for empty tokens')
    row = {key: val[0].tolist() for key, val in enc.items()}
    if tags is not None:
        row['labels'] = [tags[i] if i is not None and i != ids[j-1] else -100
                         for j, i in enumerate(ids)]
    return row, ids
