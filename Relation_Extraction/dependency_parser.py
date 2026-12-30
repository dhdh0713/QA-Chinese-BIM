"""Chinese word segmentation, POS tagging and dependency parsing with LTP."""
import argparse
from ltp import LTP

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='LTP/base')
    parser.add_argument('--text', default='施工单位应提交质量检查报告。')
    args = parser.parse_args()
    parser_model = LTP(args.model)
    parsed = parser_model.pipeline([args.text], tasks=['cws', 'pos', 'dep'])
    tree = parsed.dep[0]
    for i, (word, pos, head, rel) in enumerate(zip(
            parsed.cws[0], parsed.pos[0], tree['head'], tree['label']), 1):
        print(i, word, pos, head, rel, sep='\t')
