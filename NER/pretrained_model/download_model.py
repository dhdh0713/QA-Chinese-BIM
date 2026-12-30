from transformers import BertModel, BertTokenizerFast

if __name__ == '__main__':
    model_id = 'google-bert/bert-base-chinese'
    BertTokenizerFast.from_pretrained(model_id).save_pretrained('base')
    BertModel.from_pretrained(model_id).save_pretrained('base')
