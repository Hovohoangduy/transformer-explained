import math
import os
import time
import torch.nn as nn
from data import *
from modules.model import Tranformers
from utils.bleu import idx_to_word, get_bleu
from utils.epoch_timer import epoch_time

def count_parameters(model):
  return sum(p.numel() for p in model.parameters() if p.requires_grad)

def initialize_weights(m):
  if hasattr(m, 'weight') and m.weight.dim() > 1:
    nn.init.kaiming_uniform(m.weight.data)

def tensor_to_sentence(tensor_idx, vocab, sos='<sos>', eos='<eos>', pad='<pad>'):
  itos = vocab.get_itos()
  tokens = []
  for idx in tensor_idx.tolist():
    tok = itos[idx]
    if tok == eos:
      break
    if tok not in (sos, pad):
      tokens.append(tok)
  return " ".join(tokens)

model = Tranformers(src_pad_idx=src_pad_idx,
                    trg_pad_idx=trg_pad_idx,
                    trg_sos_idx=trg_sos_idx,
                    d_model=d_model,
                    enc_voc_size=enc_voc_size,
                    dec_voc_size=dec_voc_size,
                    max_len=max_len,
                    ffn_hidden=ffn_hidden,
                    n_head=n_heads,
                    n_layers=n_layers,
                    drop_prob=drop_prob,
                    device=device).to(device)
print(f"The model has {count_parameters(model):,} trainable parameters")
model.apply(initialize_weights)
optimizer = torch.optim.Adam(params=model.parameters(),
                             lr=init_lr,
                             weight_decay=weight_decay,
                             eps=adam_eps)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer,
                                                       verbose=True,
                                                       factor=factor,
                                                       patience=patience)
criterion = nn.CrossEntropyLoss(ignore_index=trg_pad_idx)

def train(model, iterator, optimizer, criterion, clip):
  model.train()
  epoch_loss = 0
  batch_count = 0
  for i, batch in enumerate(iterator):
    src, trg = batch
    src = src.to(device)
    trg = trg.to(device)
    optimizer.zero_grad()
    out = model(src, trg[:, :-1])
    out_reshape = out.contiguous().view(-1, out.shape[-1])
    trg_y = trg[:, 1:].contiguous().view(-1)
    loss = criterion(out_reshape, trg_y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()
    epoch_loss += loss.item()
    batch_count += 1
    print(f'step: {i}, loss: {loss.item():.4f}')
  if batch_count == 0:
    batch_count = 1
  return epoch_loss / batch_count

def evaluate(model, iterator, criterion):
  model.eval()
  epoch_loss = 0
  batch_count = 0
  batch_bleu = []
  with torch.no_grad():
    for i, batch in enumerate(iterator):
      src, trg = batch
      src = src.to(device)
      trg = trg.to(device)

      out = model(src, trg[:, :-1])
      out_reshape = out.contiguous().view(-1, out.shape[-1])
      trg_y = trg[:, 1:].contiguous().view(-1)

      loss = criterion(out_reshape, trg_y)
      epoch_loss += loss.item()
      batch_count += 1

      pred_idx = out.argmax(dim=-1)

      B = trg.size(0)
      total_bleu = []
      for j in range(B):
        trg_sent = tensor_to_sentence(trg[j], loader.tgt_vocab)
        pred_sent = tensor_to_sentence(pred_idx[j], loader.tgt_vocab)
        bleu = get_bleu(hypothesis=pred_sent.split(), reference=trg_sent.split())
        total_bleu.append(bleu)

      if total_bleu:
        batch_bleu.append(sum(total_bleu) / len(total_bleu))
  if batch_count == 0:
    batch_count = 1
  bleu_avg = (sum(batch_bleu) / len(batch_bleu)) if batch_bleu else 0.0
  return (epoch_loss / batch_count), bleu_avg

def run(total_epoch, best_loss):
  train_losses, test_losses, bleus = [], [], []
  for step in range(total_epoch):
    start_time = time.time()
    train_loss = train(model, train_iter, optimizer, criterion, clip)
    val_loss, bleu = evaluate(model, val_iter, criterion)
    end_time = time.time()

    if step > warnup:
      scheduler.step(val_loss)
    train_losses.append(train_loss)
    test_losses.append(val_loss)
    bleus.append(bleu)
    epoch_mins, epoch_secs = epoch_time(start_time, end_time)

    if val_loss < best_loss:
      best_loss = val_loss
      os.makedirs("save", exist_ok=True)
      torch.save(model.state_dict(), 'save/model-{0}.pt'.format(val_loss))
    os.makedirs("result", exist_ok=True)
    f = open('result/train_loss.txt', 'w')
    f.write(str(train_losses))
    f.close()

    f = open('result/bleu.txt', 'w')
    f.write(str(bleus))
    f.close()

    f = open('result/test_loss.txt', 'w')
    f.write(str(test_losses))
    f.close()

    print(f'Epoch: {step + 1} | Time: {epoch_mins}m {epoch_secs}s')
    print(f'\tTrain Loss: {train_loss:.3f} | Train PPL: {math.exp(train_loss):7.3f}')
    print(f'\tVal Loss: {val_loss:.3f} | Val PPL: {math.exp(val_loss):7.3f}')
    print(f'\tBLEU Score: {bleu:.3f}')

if __name__=="__main__":
  run(total_epoch=epoch, best_loss=inf)