# 中文 BIM 规范知识图谱与问答系统

本项目将 BIM 规范条文组织为可检索的实体和关系，结合原文证据回答工程问题。

## 知识框架

1. **实体抽取**　对中文 BERT 进行监督微调，识别模型信息、工程过程、参与方、技术工具、标准规范和项目约束六类实体。
2. **关系抽取**　结合 LTP 依存分析和语言规则定位关系两端，保留“应”“宜”“可”等规范情态。
3. **知识图谱**　将实体和关系映射到 OWL 本体，利用定义域和值域表达类型约束。
4. **检索问答**　结合实体邻域与规范原文组织上下文，依据条文中的条件、适用范围和要求生成回答。

```mermaid
graph LR
    A[工程项目相关方] -->|应选用| B[具有相应功能的 BIM 软件]
    A -.->|类型| C[ROLE]
    B -.->|类型| D[TOOL]
    C -->|use| D
```

图中关系取自《建筑信息模型施工应用标准》3.1.6，选用软件时需考虑 BIM 应用目标和范围。OWL 文件定义本体结构，图中实例用于说明类型映射。

## 资源目录

| 模块 | 内容 |
| --- | --- |
| [Dataset](Dataset) | 规范原文与问答数据 |
| [NER](NER) | 基于模型训练的实体抽取 |
| [Relation Extraction](Relation_Extraction) | 基于LTP和规则的关系抽取 |
| [Knowledge Graph](Knowledge_Graph/BIM.owl) | 本体约束及图谱示例 |
| [RAG](RAG) | 提示词及参数配置 |
| [requirements.txt](requirements.txt) | 依赖包 |

## 运行

在仓库根目录使用 Python 3.9 执行以下命令。

```bash
python -m pip install -r requirements.txt
python NER/run_bert.py
python NER/predict.py --text "施工单位应提交质量检查报告。"
python Relation_Extraction/dependency_parser.py --text "施工单位应提交质量检查报告。"
```

训练入口使用 [Chinese BERT](https://huggingface.co/google-bert/bert-base-chinese)，预测入口读取 `NER/outputs/bim-ner`。依存分析采用哈工大社会计算与信息检索研究中心研制的[语言技术平台 LTP](https://github.com/HIT-SCIR/ltp) 和 [LTP/base](https://huggingface.co/LTP/base)。
