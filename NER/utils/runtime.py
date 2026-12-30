import random
from pathlib import Path
import yaml
import torch

ROOT = Path(__file__).resolve().parents[1]


def settings(task):
    cfg = {}
    for name in ('config', task):
        cfg.update(yaml.safe_load((ROOT / 'config' / (name + '.yaml')).read_text(encoding='utf8')))
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    return cfg
