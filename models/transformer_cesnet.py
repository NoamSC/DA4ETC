"""Second backbone for the IMC '27 robustness check: a Transformer encoder over packet tokens.

Transformer_CESNET = Multimodal_CESNET with its PPI branch (1D-CNN + GeM pooling) replaced by a Transformer encoder over the
30 packet tokens (IPT, DIR, SIZE per packet; padded packets masked). Everything else is inherited unchanged: the flow-stats MLP
(BatchNorm), the shared MLP (BatchNorm) that gives the embedding, the linear classifier, and the DANN gradient-reversal domain
head. So forward() returns the same dict {'class_preds', 'features', 'domain_preds'} and every label-free method script runs on it
(AdaBN / TENT / CoTTA adapt the BatchNorm layers: packet-token stem, flow-stats MLP, shared MLP, pooled-token norm).

Packet branch: Linear(3 -> d) + BatchNorm over d (token stem), learned positions, a [CLS] token, N pre-norm encoder layers
(LayerNorm inside, GELU), the [CLS] output -> BatchNorm1d(d) + dropout -> concatenated with the flow-stats MLP output.

make_backbone(name, **kw) builds 'mm' (Multimodal_CESNET) or 'transformer'; name None -> env ETC_BACKBONE (default 'mm'), so
scripts that build the model in several places switch with one variable and every default stays byte-identical.
"""
import os

import torch
from torch import nn

from models.multimodal_cesnet import Multimodal_CESNET

BACKBONES = ('mm', 'transformer')


class PacketTransformer(nn.Module):
    """(B, C, T) normalized PPI -> (B, d) pooled [CLS] embedding. Padded packets (all channels exactly 0 after clip+mask
    normalization) are masked out of attention."""

    def __init__(self, in_ch=3, seq_len=30, d_model=128, nhead=4, num_layers=4, dim_ff=256, dropout=0.1, out_dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_ch, d_model)
        self.stem_bn = nn.BatchNorm1d(d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len + 1, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, activation='gelu', batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.out_ln = nn.LayerNorm(d_model)
        self.out = nn.Sequential(nn.BatchNorm1d(d_model), nn.Dropout(out_dropout))

    def forward(self, ppi):
        pad = ppi.abs().sum(dim=1) == 0                                  # (B, T)
        h = self.proj(ppi.transpose(1, 2))                               # (B, T, d)
        h = self.stem_bn(h.transpose(1, 2)).transpose(1, 2)
        h = torch.cat([self.cls.expand(h.size(0), -1, -1), h], dim=1) + self.pos
        mask = torch.cat([torch.zeros_like(pad[:, :1]), pad], dim=1)
        z = self.encoder(h, src_key_padding_mask=mask)
        return self.out(self.out_ln(z[:, 0]))


class Transformer_CESNET(Multimodal_CESNET):
    def __init__(self, num_classes, flowstats_input_size, ppi_input_channels, d_model=128, nhead=4, num_layers=4,
                 dim_ff=256, tf_dropout=0.1, **kw):
        for k in ('cnn_ppi_channels1', 'cnn_ppi_channels2', 'cnn_ppi_channels3', 'cnn_ppi_num_blocks', 'cnn_ppi_use_pooling',
                  'cnn_ppi_depthwise'):
            kw.pop(k, None)
        # parent builds the shared MLP with input d_model + flow-stats size; its tiny CNN is replaced below
        super().__init__(num_classes, flowstats_input_size, ppi_input_channels, cnn_ppi_channels1=8, cnn_ppi_channels2=8,
                         cnn_ppi_channels3=d_model, cnn_ppi_num_blocks=0, cnn_ppi_use_pooling=True, **kw)
        self.cnn_ppi = PacketTransformer(ppi_input_channels, 30, d_model, nhead, num_layers, dim_ff, tf_dropout,
                                         kw.get('cnn_ppi_dropout_rate', 0.1))
        self.cnn_global_pooling = nn.Identity()


def make_backbone(name=None, **kw):
    name = name or os.environ.get('ETC_BACKBONE', 'mm')
    if name == 'mm':
        return Multimodal_CESNET(**kw)
    if name == 'transformer':
        return Transformer_CESNET(**kw)
    raise ValueError(f'unknown backbone {name!r}; choose from {BACKBONES}')
