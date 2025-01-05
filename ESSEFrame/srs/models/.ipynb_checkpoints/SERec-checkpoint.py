import torch as th
from torch import nn
import dgl

from srs.layers.seframe import SEFrame
from srs.layers.serec import SERecLayer
from srs.utils.data.collate import CollateFnGNN
from srs.utils.Dict import Dict
from srs.utils.prepare_batch import prepare_batch_factory_recursive
from srs.utils.data.transform import seq_to_weighted_graph

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class SERec(SEFrame):
    def __init__(
        self,
        num_users,
        num_items,
        embedding_dim,
        knowledge_graph,
        num_layers,
        relu=False,
        batch_norm=True,
        feat_drop=0.0,
        **kwargs
    ):
        super().__init__(
            num_users,
            num_items,
            embedding_dim,
            knowledge_graph,
            num_layers,
            batch_norm=batch_norm,
            feat_drop=feat_drop,
        )
        self.fc_i = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.fc_u = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.PSE_layer = SERecLayer(
            embedding_dim,
            num_steps=1,
            batch_norm=batch_norm,
            feat_drop=feat_drop,
            relu=relu,
        )
        input_dim = 3 * embedding_dim
        self.batch_norm = nn.BatchNorm1d(input_dim) if batch_norm else None
        self.fc_sr = nn.Linear(input_dim, embedding_dim, bias=False)
    # collate.py:return (inputs, new_seqs,extra_inputs), labels
    def forward(self, inputs, seqs,extra_inputs=None):
        KG_embeddings = super().forward(extra_inputs)

        uid, g= inputs
        # print("_________seqs_________")
        # print(new_seqs)
        # print("_________seqs_________")
        iid = g.ndata['iid']  # (num_nodes,)
        # 拿到user和item的特征
        feat_i = KG_embeddings['item'][iid]
        feat_u = KG_embeddings['user'][uid]

        feature_dim=128
        num_ids=len(feat_i)
        #print(seqs.shape)#torch.Size([128, 42])
        #print(feat_u.shape)#torch.Size([128, 128])
        #print(feat_i.shape)#torch.Size([684, 128])

        new_feat_i = torch.zeros((num_ids + 1, feature_dim))
        new_feat_i[1:] = feat_i

        #batch_size = 128
        #seq_length = len(seqs[0])
        #sequence = torch.randint(-1, num_ids, (batch_size, seq_length))
        #sequence[seqs == -1] = -1  # 确保填充部分为 -1
        adjusted_sequence = seqs + 1 
        #print("new_feat_i 的设备：", new_feat_i.device)
        #print("adjusted_sequence 的设备：", adjusted_sequence.device)

        new_feat_i = new_feat_i.to(device)
        feature_sequences = new_feat_i[adjusted_sequence]
        #print("__________sequnce:__________")
        #print(feature_sequences.shape)
        #print("__________sequnce:__________")


        feat = self.fc_i(feat_i) + dgl.broadcast_nodes(g, self.fc_u(feat_u))
        feat_i = self.PSE_layer(g, feat, feat_u , feature_sequences)
        sr = th.cat([feat_i, feat_u], dim=1)
        if self.batch_norm is not None:
            sr = self.batch_norm(sr)
        logits = self.fc_sr(sr) @ self.item_embedding(self.item_indices).t()
        return logits


seq_to_graph_fns = [seq_to_weighted_graph]

config = Dict({
    'Model': SERec,
    'seq_to_graph_fns': seq_to_graph_fns,
    'CollateFn': CollateFnGNN,
    'prepare_batch_factory': prepare_batch_factory_recursive,
})
