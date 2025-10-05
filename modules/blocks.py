import torch.nn as nn
from modules.layers.layer_norm import LayerNorm
from modules.layers.multi_head_attn import MultiHeadAttention
from modules.layers.position_wise_feed_forward import PositionwiseFeedForward

class EncoderLayer(nn.Module):
  def __init__(self, d_model, ffn_hiden, n_head, drop_prob):
    super(EncoderLayer, self).__init__()
    self.attn = MultiHeadAttention(d_model=d_model, n_head=n_head)
    self.norm1 = LayerNorm(d_model=d_model)
    self.dropout1 = nn.Dropout(p=drop_prob)
    self.ffn = PositionwiseFeedForward(d_model=d_model, hidden=ffn_hiden, drop_prob=drop_prob)
    self.norm2 = LayerNorm(d_model=d_model)
    self.dropout2 = nn.Dropout(p=drop_prob)

  def forward(self, x, src_mask):
    # compute self attention
    _x = x
    x = self.attn(q=x, k=x, v=x, mask=src_mask)

    # add & norm
    x = self.dropout1(x)
    x = self.norm1(x + _x)

    # positionwise feed forward network
    _x = x
    x = self.ffn(x)

    # add & norm
    x = self.dropout2(x)
    x = self.norm2(x + _x)
    return x
  
class DecoderLayer(nn.Module):
  def __init__(self, d_model, ffn_hidden, n_head, drop_prob):
    super(DecoderLayer, self).__init__()
    self.self_attn = MultiHeadAttention(d_model=d_model, n_head=n_head)
    self.norm1 = LayerNorm(d_model=d_model)
    self.dropout1 = nn.Dropout(p=drop_prob)
    self.enc_dec_attn = MultiHeadAttention(d_model=d_model, n_head=n_head)
    self.norm2 = LayerNorm(d_model=d_model)
    self.dropout2 = nn.Dropout(p=drop_prob)
    self.ffn = PositionwiseFeedForward(d_model=d_model, hidden=ffn_hidden, drop_prob=drop_prob)
    self.norm3 = LayerNorm(d_model=d_model)
    self.dropout3 = nn.Dropout(p=drop_prob)

  def forward(self, dec, enc, trg_mask, src_mask):
    # compute self attention
    _x = dec
    x = self.self_attn(q=dec, k=dec, v=dec, mask=trg_mask)

    # add & norm
    x = self.dropout1(x)
    x = self.norm1(x + _x)
    if enc is not None:
      # compute encoder - decoder attention
      _x = x
      x = self.enc_dec_attn(q=x, k=enc, v=enc, mask=src_mask)

      # add & norm
      x = self.dropout2(x)
      x = self.norm2(x + _x)
    
    # positionwise feed forward network
    _x = x
    x = self.ffn(x)

    # add & norm
    x = self.dropout3(x)
    x = self.norm3(x + _x)
    return x