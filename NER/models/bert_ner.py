from transformers import BertForTokenClassification, BertTokenizerFast


def load_bert(source, labels):
    tokenizer = BertTokenizerFast.from_pretrained(source)
    model = BertForTokenClassification.from_pretrained(
        source, id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)})
    return tokenizer, model
