import argparse
import torch
from transformers import get_linear_schedule_with_warmup
from models.bert_ner import load_bert
from utils.runtime import ROOT, settings
from preprocessing.data_loader import batches


def main():
    cfg = settings('train')
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=cfg['model'])
    parser.add_argument('--output', default=ROOT / cfg['checkpoint'])
    parser.add_argument('--epochs', type=int, default=cfg['epochs'])
    parser.add_argument('--batch-size', type=int, default=cfg['batch_size'])
    parser.add_argument('--max-steps', type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.max_steps < 0:
        parser.error('Check training limits')
    labels = (ROOT / 'data/labels.txt').read_text(encoding='utf-8-sig').split()
    tokenizer, model = load_bert(args.model, labels)
    loader = batches(ROOT / cfg['train_data'], tokenizer, labels,
                     cfg['max_length'], args.batch_size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
                            weight_decay=cfg['weight_decay'], eps=cfg['adam_epsilon'])
    steps = len(loader) * args.epochs
    if args.max_steps:
        steps = min(steps, args.max_steps)
    sched = get_linear_schedule_with_warmup(opt, int(steps * cfg['warmup_ratio']), steps)
    step = 0
    for epoch in range(args.epochs):
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            loss = model(**batch.to(device)).loss
            if not torch.isfinite(loss):
                raise ArithmeticError('Non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            print(f'epoch={epoch+1} step={step}/{steps} loss={loss.item():.4f}')
            if step == steps:
                model.save_pretrained(args.output)
                tokenizer.save_pretrained(args.output)
                return


if __name__ == '__main__':
    main()
