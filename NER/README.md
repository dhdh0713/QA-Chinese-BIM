# BIM 实体识别

## 训练

在仓库根目录下运行以下命令，微调 Chinese BERT。

```bash
python NER/run_bert.py
```

训练完成后，模型与分词器保存在 `NER/outputs/bim-ner`。

## 预测

```bash
python NER/predict.py --text "施工单位应提交质量检查报告。"
```

默认加载训练输出目录中的模型。使用 `--checkpoint` 可指定其他模型目录。

## 参数

| 参数 | 默认值 |
| --- | --- |
| 基础模型 | `google-bert/bert-base-chinese` |
| 最大序列长度 | 128 tokens |
| 优化器 | AdamW |
| 学习率 | 2e-5 |
| 批量大小 | 64 |
| 训练轮数 | 50 |
| 权重衰减 | 0.01 |
| 预热比例 | 0.1 |
| Adam ε | 1e-8 |
| 随机种子 | 42 |
