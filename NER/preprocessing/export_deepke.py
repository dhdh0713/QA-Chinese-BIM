"""Export annotated sequences as character-level BIO for the DeepKE standard NER layout."""
import argparse
from pathlib import Path
from ner_processor import read_bio

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination', type=Path)
    target = parser.parse_args().destination
    source = Path(__file__).resolve().parents[1] / 'data'
    labels = (source / 'labels.txt').read_text(encoding='utf-8-sig').split()
    target.mkdir(parents=True, exist_ok=False)
    for part in ('train', 'valid'):
        with (target / (part + '.txt')).open('w', encoding='utf8') as out:
            for chars, tags in read_bio(source / (part + '.txt'), labels):
                for char, tag in zip(chars, tags):
                    print(char, tag, file=out)
                print(file=out)
    (target / 'labels.txt').write_text('\n'.join(labels) + '\n', encoding='utf8')
