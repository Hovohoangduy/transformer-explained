from config import *
from utils.data_loader import DataLoader
from utils.tokenizer import Tokenizer

tokenizer = Tokenizer()
loader = DataLoader(ext=('en', 'de'),
                    tokenize_en=tokenizer.tokenize_en,
                    tokenize_de=tokenizer.tokenize_de,
                    init_token='<sos>',
                    eos_token='<eos>')

train_iter, val_iter, test_iter = loader.make_iter(batch_size=batch_size, device=device)

src_pad_idx = loader.src_vocab['<pad>']
trg_pad_idx = loader.tgt_vocab['<pad>']
trg_sos_idx = loader.tgt_vocab['<sos>']

enc_voc_size = len(loader.src_vocab)
dec_voc_size = len(loader.tgt_vocab)