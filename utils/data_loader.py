import torch
from torch.utils.data import DataLoader as TorchDataLoader
from torch.nn.utils.rnn import pad_sequence
from torchtext.datasets import Multi30k
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator


class DataLoader:
  def __init__(self, ext, tokenize_en=None, tokenize_de=None, init_token='<sos>', eos_token='<eos>'):
    self.ext = ext
    self.tokenize_en = tokenize_en or get_tokenizer('spacy', language='en_core_web_sm')
    self.tokenize_de = tokenize_de or get_tokenizer('spacy', language='de_core_news_sm')
    self.init_token = init_token
    self.eos_token = eos_token
    print("Dataset initializing start")

    # Load dataset
    self.train_data, self.valid_data, self.test_data = Multi30k(language_pair=self.ext)
    print("Dataset loading done")

    # Build vocabularies
    self.src_vocab = self.build_vocab(lambda x: self.tokenize_fn(x, src=True))
    self.tgt_vocab = self.build_vocab(lambda x: self.tokenize_fn(x, src=False))
    print("Vocabulary building done")

  def tokenize_fn(self, text, src=True):
    """Tokenize one sentence"""
    if src:
        return [self.init_token] + self.tokenize_de(text.lower()) + [self.eos_token] \
            if self.ext == ('.de', '.en') else \
            [self.init_token] + self.tokenize_en(text.lower()) + [self.eos_token]
    else:
        return [self.init_token] + self.tokenize_en(text.lower()) + [self.eos_token] \
            if self.ext == ('.de', '.en') else \
            [self.init_token] + self.tokenize_de(text.lower()) + [self.eos_token]

  def build_vocab(self, tokenizer):
    """Build vocabulary using torchtext.vocab API"""
    def yield_tokens(data_iter):
        for src, tgt in data_iter:
            yield tokenizer(src)
            yield tokenizer(tgt)

    vocab = build_vocab_from_iterator(
        yield_tokens(self.train_data),
        min_freq=2,
        specials=['<unk>', self.init_token, self.eos_token, '<pad>']
    )
    vocab.set_default_index(vocab['<unk>'])
    return vocab

  def collate_fn(self, batch):
    """Collate function for DataLoader"""
    src_batch, tgt_batch = [], []
    for src, tgt in batch:
        src_tensor = torch.tensor(self.src_vocab(self.tokenize_fn(src, src=True)), dtype=torch.long)
        tgt_tensor = torch.tensor(self.tgt_vocab(self.tokenize_fn(tgt, src=False)), dtype=torch.long)
        src_batch.append(src_tensor)
        tgt_batch.append(tgt_tensor)

    src_batch = pad_sequence(src_batch, padding_value=self.src_vocab['<pad>'], batch_first=True)
    tgt_batch = pad_sequence(tgt_batch, padding_value=self.tgt_vocab['<pad>'], batch_first=True)
    return src_batch, tgt_batch

  def make_iter(self, batch_size, device):
    """Create PyTorch DataLoaders (train, valid, test)"""
    train_iter = TorchDataLoader(self.train_data, batch_size=batch_size,
                                  shuffle=True, collate_fn=self.collate_fn)
    valid_iter = TorchDataLoader(self.valid_data, batch_size=batch_size,
                                  shuffle=False, collate_fn=self.collate_fn)
    test_iter = TorchDataLoader(self.test_data, batch_size=batch_size,
                                shuffle=False, collate_fn=self.collate_fn)
    print("Dataset initializing done")
    return train_iter, valid_iter, test_iter