import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
  def __init__(self, d_model, max_len, device):
    super(PositionalEncoding, self).__init__()
    # same size with input matrix (for adding with input matrix)
    self.encoding = torch.zeros(max_len, d_model, device=device)
    self.encoding.requires_grad = False # don't need computer gradient
    pos = torch.arange(0, max_len, device=device)
    # 1D -> 2D unsqueeze to represent word's position
    pos = pos.float().unsqueeze(dim=1)

    # 'i' means index of d_model (e.g. embedding size = 50, 'i'=[0, 50])
    # step 2 means i multiplied with two (same with 2 * i)
    _2i = torch.arange(0, d_model, step=2, device=device).float()

    # compute positional encoding to consider positional information of words
    self.encoding[:, 0::2] = torch.sin(pos / (10000 ** (_2i / d_model)))
    self.encoding[:, 1::2] = torch.cos(pos / (10000 ** (_2i / d_model)))

  def forward(self, x):
    # [max_len=512, d_model=512]
    batch_size, seq_len = x.size()
    return self.encoding[:seq_len, :]
  
class TokenEmbedding(nn.Embedding):
  def __int__(self, vocab_size, d_model):
    super(TokenEmbedding, self).__init__(vocab_size, d_model, padding_idx=1)

class TransformerEmbedding(nn.Module):
  def __init__(self, vocab_size, d_model, max_len, drop_prob, device):
    super(TransformerEmbedding, self).__init__()
    self.tok_emb = TokenEmbedding(vocab_size, d_model)
    self.pos_emb = PositionalEncoding(d_model, max_len, device)
    self.drop_out = nn.Dropout(p=drop_prob)

  def forward(self, x):
    tok_emb = self.tok_emb(x)
    pos_emb = self.pos_emb(x)
    return self.drop_out(tok_emb + pos_emb)