import torch as th
from torch import nn
import dgl
import EE
from ESSEFrame.srs.layers.ESSEFrame import ESSEFrame
from srs.layers.essr import ESSRLayer
from srs.utils.data.collate import CollateFnGNN
from srs.utils.Dict import Dict
from srs.utils.prepare_batch import prepare_batch_factory_recursive
from srs.utils.data.transform import seq_to_weighted_graph
import dgl
import dgl.ops as F
import torch
import all_utils
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LSTMFeatureAggregator(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_layers):
        super(LSTMFeatureAggregator, self).__init__()
        self.lstm = nn.LSTM(input_size=embedding_dim,
                            hidden_size=hidden_dim,
                            num_layers=num_layers,
                            batch_first=False)  # batch_first=False because we use (seq_len, batch_size, input_size)
        self.hidden_dim = hidden_dim

    def forward(self, x):
        # LSTM的输出包括output和(h_n, c_n)，其中h_n是每一层的最后隐藏状态
        lstm_out, (h_n, c_n) = self.lstm(x)
        final_hidden_state = h_n[-1]  # shape: (batch_size, hidden_size)
        return final_hidden_state

class GlobalPopularityLayer(nn.Module):
    def __init__(self,monthly_dict,unique_items_dict,embedding_dim=128,hidden_dim=128,num_layers=1):
        super().__init__()
        self.monthly_dict=monthly_dict
        self.unique_items_dict=unique_items_dict
        self.LSTMFeatureAggregator=LSTMFeatureAggregator(embedding_dim=embedding_dim,hidden_dim=hidden_dim,num_layers=num_layers)
        self.W=nn.Parameter(torch.rand(hidden_dim,embedding_dim))
        nn.init.uniform_(self.W)
        self.a=nn.ReLU
    def forward(self, item_embeddings):
        
        x=torch.matmul(self.W,self.LSTMFeatureAggregator(all_utils.ordered_features_tensor))
        #x=self.LSTMFeatureAggregator(all_utils.ordered_features_tensor)
        return x
class RelationAttentionLayer(nn.Module):
    def __init__(self,         
        qry_feats,
        key_feats,
        val_feats,embedding_dim, hidden_dim,output_dim,num_heads=8):
        super(RelationAttentionLayer, self).__init__()
        self.attention_weights = nn.Linear(hidden_dim, 1, bias=False)
        self.fc = nn.Linear(hidden_dim, output_dim)  # 将 attended_output 压缩为 output_dim
        self.edge=EE.EE(embedding_dim=embedding_dim)
        self.edge_W=nn.Linear(embedding_dim,hidden_dim)
        self.fc_q = nn.Linear(qry_feats, val_feats, bias=True)
        self.fc_k = nn.Linear(key_feats, val_feats, bias=False)
        self.fc_v = nn.Linear(qry_feats, val_feats, bias=False)
        self.attn_e = nn.Parameter(
            th.randn(1, val_feats, dtype=th.float), requires_grad=True
        )
    def forward(self, x):
        if self.batch_norm_q is not None:
            ft_q = self.batch_norm_q(ft_q)
            ft_k = self.batch_norm_k(ft_k)
        times=all_utils.click_times[x]
        edge_f=self.edge_W*self.edge(times)
        # fc_q。。都是可学习的矩阵
        q = self.fc_q(self.feat_drop(ft_q))
        k = self.fc_k(self.feat_drop(ft_k))
        v = self.fc_v(self.feat_drop(ft_q)).view(-1, self.num_heads, self.head_feats)
        
        # 计算注意力分数 e = q + k
        e = F.u_add_v(g, q, k)
        # 聚合边的注意力
        if edge_f is not None:
            e = e + edge_f
        # 计算最终的注意力分数，使用 sigmoid 激活并与权重相乘，再进行求和
        e = (self.attn_e * th.sigmoid(e)).view(-1, self.num_heads, self.head_feats).sum(
            -1, keepdim=True
        )
        rst = F.u_mul_e_sum(g, v, a).view(-1, self.val_feats)
        
        # 激活层
        if self.activation is not None:
            rst = self.activation(rst)
        return rst
class ESSR(ESSEFrame):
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
        self.PSE_layer = ESSRLayer(
            embedding_dim,
            num_steps=1,
            batch_norm=batch_norm,
            feat_drop=feat_drop,
            relu=relu,
        )
        self.knowledge_graph=knowledge_graph
        self.relationAttention=RelationAttentionLayer
        input_dim = 3 * embedding_dim
        self.batch_norm = nn.BatchNorm1d(input_dim) if batch_norm else None
        self.fc_sr = nn.Linear(input_dim, embedding_dim, bias=False)
        self.popularityLayer=GlobalPopularityLayer(all_utils.monthly_dict,all_utils.unique_items_dict)

    # collate.py:return (inputs, new_seqs,extra_inputs), labels
    def forward(self, inputs, seqs,extra_inputs=None):
        KG_embeddings,item_embedding = super().forward(extra_inputs)
        #print("popularityEmbedding start")
        all_utils.popularityEmbedding=self.popularityLayer(item_embedding)
        #print("popularityEmbedding end")
        
        uid,raw_uids, uniq_uids,g= inputs
        # print("_________seqs_________")
        # print(new_seqs)
        # print("_________seqs_________")
        iid = g.ndata['iid']  # (num_nodes,)

        # 创建原始 uid 和重新编号 uid 的映射字典
        uid_mapping = {orig_uid: new_uid for orig_uid, new_uid in zip(uniq_uids.cpu(), range(len(uniq_uids)))}

        #print("UID_mapping",len(uid_mapping))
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


        new_feat_i = new_feat_i.to(device)
        feature_sequences = new_feat_i[adjusted_sequence]



        feat = self.fc_i(feat_i) + dgl.broadcast_nodes(g, self.fc_u(feat_u))
        feat_i = self.PSE_layer(g, feat, feat_u , feature_sequences)
        sr = th.cat([feat_i, feat_u], dim=1)
        if self.batch_norm is not None:
            sr = self.batch_norm(sr)
        logits = self.fc_sr(sr) @ self.item_embedding(self.item_indices).t()
        return logits


seq_to_graph_fns = [seq_to_weighted_graph]

config = Dict({
    'Model': ESSR,
    'seq_to_graph_fns': seq_to_graph_fns,
    'CollateFn': CollateFnGNN,
    'prepare_batch_factory': prepare_batch_factory_recursive,
})
