import torch as th
from torch import nn
import torch
import dgl
import dgl.ops as F
import all_utils
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class UpdateCell(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.x2i = nn.Linear(input_dim, 2 * output_dim, bias=True)
        self.h2h = nn.Linear(output_dim, 2 * output_dim, bias=False)

    def forward(self, x, hidden):
        i_i, i_n = self.x2i(x).chunk(2, 1)
        h_i, h_n = self.h2h(hidden).chunk(2, 1)
        input_gate = th.sigmoid(i_i + h_i)
        new_gate = th.tanh(i_n + h_n)
        return new_gate + input_gate * (hidden - new_gate)


class PWGGNN(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        num_steps=1,
        batch_norm=True,
        feat_drop=0.0,
        activation=None,
    ):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(input_dim) if batch_norm else None
        self.feat_drop = nn.Dropout(feat_drop) if feat_drop > 0 else None
        self.fc_i2h = nn.Linear(
            input_dim, hidden_dim, bias=False
        ) if input_dim != hidden_dim else None
        self.fc_in = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.fc_out = nn.Linear(hidden_dim, hidden_dim, bias=True)
        # self.upd_cell = nn.GRUCell(2 * hidden_dim, hidden_dim)
        self.upd_cell = UpdateCell(2 * hidden_dim, hidden_dim)
        self.fc_h2o = nn.Linear(
            hidden_dim, output_dim, bias=False
        ) if hidden_dim != output_dim else None
        self.hidden_dim = hidden_dim
        self.num_steps = num_steps
        self.activation = activation

    def propagate(self, g, rg, feat):
        if g.number_of_edges() > 0:
            feat_in = self.fc_in(feat)
            feat_out = self.fc_out(feat)
            a_in = F.u_mul_e_sum(g, feat_in, g.edata['iw'])
            a_out = F.u_mul_e_sum(rg, feat_out, rg.edata['ow'])
            # a: (num_nodes, 2 * hidden_dim)
            a = th.cat((a_in, a_out), dim=1)
        else:
            num_nodes = g.number_of_nodes()
            a = feat.new_zeros((num_nodes, 2 * self.hidden_dim))
        hn = self.upd_cell(a, feat)
        return hn

    def forward(self, g, rg, feat):
        if self.batch_norm is not None:
            feat = self.batch_norm(feat)
        if self.feat_drop is not None:
            feat = self.feat_drop(feat)
        if self.fc_i2h is not None:
            feat = self.fc_i2h(feat)
        for _ in range(self.num_steps):
            feat = self.propagate(g, rg, feat)
        if self.fc_h2o is not None:
            feat = self.fc_h2o(feat)
        if self.activation is not None:
            feat = self.activation(feat)
        return feat


class PAttentionReadout(nn.Module):
    def __init__(self, embedding_dim, batch_norm=False, feat_drop=0.0, activation=None):
        super().__init__()
        if batch_norm:
            self.batch_norm = nn.ModuleDict({
                'user': nn.BatchNorm1d(embedding_dim),
                'item': nn.BatchNorm1d(embedding_dim)
            })
        else:
            self.batch_norm = None
        self.feat_drop = nn.Dropout(feat_drop) if feat_drop > 0 else None
        self.fc_user = nn.Linear(embedding_dim, embedding_dim, bias=True)
        self.fc_key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.fc_last = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.fc_e = nn.Linear(embedding_dim, 1, bias=False)
        self.activation = activation

    def forward(self, g, feat_i, feat_u, last_nodes):
        if self.batch_norm is not None:
            feat_i = self.batch_norm['item'](feat_i)
            feat_u = self.batch_norm['user'](feat_u)
        if self.feat_drop is not None:
            feat_i = self.feat_drop(feat_i)
            feat_u = self.feat_drop(feat_u)
        feat_val = feat_i
        feat_key = self.fc_key(feat_i)
        feat_u = self.fc_user(feat_u)
        feat_last = self.fc_last(feat_i[last_nodes])
        feat_qry = dgl.broadcast_nodes(g, feat_u + feat_last)
        e = self.fc_e(th.sigmoid(feat_qry + feat_key))  # (num_nodes, 1)
        e = e + g.ndata['cnt'].log().view_as(e)
        alpha = F.segment.segment_softmax(g.batch_num_nodes(), e)
        rst = F.segment.segment_reduce(g.batch_num_nodes(), alpha * feat_val, 'sum')
        if self.activation is not None:
            rst = self.activation(rst)
        return rst

# 定义 Attention Layer
# class LSTMAttentionLayer(nn.Module):
#     def __init__(self, hidden_dim,num_heads,output_dim):
#         super(LSTMAttentionLayer, self).__init__()
#         self.attention_weights = nn.Linear(hidden_dim, 1, bias=False)
#         self.fc = nn.Linear(hidden_dim, output_dim)  # 将 attended_output 压缩为 output_dim
        
#     def forward(self, hidden_states):
#         # hidden_states: [batch_size, sequence_length, hidden_dim]
#         attention_scores = self.attention_weights(hidden_states).squeeze(-1)
#         attention_weights = torch.softmax(attention_scores, dim=-1)  # [batch_size, sequence_length]
        
#         # 扩展注意力权重的维度，以便对hidden_states进行加权
#         attention_weights = attention_weights.unsqueeze(-1)  # [batch_size, sequence_length, 1]
        
#         # 使用注意力权重聚合 hidden_states
#         attended_output = torch.sum(hidden_states * attention_weights, dim=1)  # [batch_size, hidden_dim]
#         attended_output=self.fc(attended_output)
#         return attended_output, attention_weights


# 定义 LSTM 层
class SessionLSTMLayer(nn.Module):
    def __init__(self, embedding_dim, hidden_dim):
        super(SessionLSTMLayer, self).__init__()
        self.hidden_dim=hidden_dim
        self.lstm = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_dim, batch_first=True)
        
    def forward(self, x):
        x = x.to(device)
        
        # 初始化隐藏状态和细胞状态
        h_0 = torch.zeros(1, x.size(0), self.hidden_dim).to(device)
        c_0 = torch.zeros(1, x.size(0), self.hidden_dim).to(device)
        
        # LSTM 输出
        output, (h_n, c_n) = self.lstm(x, (h_0, c_0))
        
        # h_n 是最后一个时间步的隐状态
        final_hidden_state = h_n.squeeze(0)  # [batch_size, hidden_dim]
        
        # output 是每个时间步的隐状态矩阵
        hidden_states_matrix = output  # [batch_size, sequence_length, hidden_dim]
        
        return final_hidden_state, hidden_states_matrix

# class ESSRLayer(nn.Module):
    # def __init__(
    #     self,
    #     embedding_dim,
    #     num_steps=1,
    #     batch_norm=True,
    #     feat_drop=0.0,
    #     relu=False,
    # ):
    #     super().__init__()
    #     self.fc_i = nn.Linear(embedding_dim, embedding_dim, bias=False)
    #     self.fc_u = nn.Linear(embedding_dim, embedding_dim, bias=False)
    #     self.pwggnn = PWGGNN(
    #         embedding_dim,
    #         embedding_dim,
    #         embedding_dim,
    #         num_steps=num_steps,
    #         batch_norm=batch_norm,
    #         feat_drop=feat_drop,
    #         activation=nn.ReLU() if relu else nn.PReLU(embedding_dim),
    #     )

    #     # W
    #     self.readout = PAttentionReadout(
    #         embedding_dim,
    #         batch_norm=batch_norm,
    #         feat_drop=feat_drop,
    #         activation=nn.ReLU() if relu else nn.PReLU(embedding_dim),
    #     )
    #     self.lstm=SessionLSTMLayer(embedding_dim,hidden_dim = 256)
    #     self.lstmAttention=LSTMAttentionLayer(hidden_dim=256,output_dim=embedding_dim)

    # def forward(self, g, feat, feat_u,seqs):
    #     rg = dgl.reverse(g, False, False)

    #     if g.number_of_edges() > 0:
    #         edge_weight = g.edata['w']
    #         in_deg = F.copy_e_sum(g, edge_weight)
    #         g.edata['iw'] = F.e_div_v(g, edge_weight, in_deg)
    #         out_deg = F.copy_e_sum(rg, edge_weight)
    #         rg.edata['ow'] = F.e_div_v(rg, edge_weight, out_deg)

    #     feat = self.pwggnn(g, rg, feat)# h_i
    #     last_nodes = g.filter_nodes(lambda nodes: nodes.data['last'] == 1)#h_last
        
    #     # 获取最终隐状态和过程中每个时间步的隐状态矩阵
    #     final_hidden_state, hidden_states_matrix = self.lstm(seqs)

    #     attended_output, attention_weights=self.lstmAttention(hidden_states_matrix)
    #     #print("Final hidden state shape:", final_hidden_state.shape)  # [batch_size, hidden_dim]
    #     #print("Hidden states matrix shape:", hidden_states_matrix.shape)  # [batch_size, sequence_length, hidden_dim]
    #     #print("Attention:",attended_output.shape)
        
        
    #     #print("last_node:")
    #     #print(last_nodes.shape)#torch.Size([128])
    #     #print("sequecne:")
    #     #print(seqs.shape)#torch.Size([128, 64, 128])


    #     a=0.3
    #     #原来：
    #     ct_l = a*feat[last_nodes]
    #     ct_l+=(1-a)*attended_output
        
    #     # 現在seqs里面按照顺序存储了每个用户对应的序列对，下面要做的就是一个GRU层，得到隐变量然后聚合
    #     ct_g = self.readout(g, feat, feat_u, last_nodes)#feat_u => u_KG
    #     sr = th.cat((ct_l, ct_g), dim=1)
    #     return sr
import torch
import torch.nn as nn

class VectorProcessor(nn.Module):
    def __init__(self, input_dim=128, reduced_dim=64, hidden_dim=128, num_layers=2):
        super(VectorProcessor, self).__init__()
        self.linear = nn.Linear(input_dim, reduced_dim)  # 线性降维层
        self.lstm = nn.LSTM(input_size=reduced_dim, hidden_size=hidden_dim, 
                            num_layers=num_layers, batch_first=True)  # LSTM 层

    def forward(self, vector_dict):
        # 将所有向量 stack 成批量张量 -> [batch_size, seq_length=1, input_dim]
        batch_tensor = torch.stack(list(vector_dict.values()), dim=0).unsqueeze(1)

        # 线性降维 -> [batch_size, seq_length=1, reduced_dim]
        reduced_tensor = self.linear(batch_tensor)

        # 动态获取设备
        device = batch_tensor.device

        # 初始化 LSTM 隐藏状态和细胞状态
        batch_size = reduced_tensor.size(0)  # 当前批量大小
        hidden_dim = self.lstm.hidden_size
        num_layers = self.lstm.num_layers

        h0 = torch.zeros(num_layers, batch_size, hidden_dim, device=device)  # [num_layers, batch_size, hidden_dim]
        c0 = torch.zeros(num_layers, batch_size, hidden_dim, device=device)  # [num_layers, batch_size, hidden_dim]

        # 一次性过 LSTM -> [batch_size, seq_length=1, hidden_dim]
        lstm_output, (hn, cn) = self.lstm(reduced_tensor, (h0, c0))

        # 获取每个向量的最后一个时间步的输出（实际上 seq_length=1，直接取 hn[-1]）
        final_result = hn[-1]  # [batch_size, hidden_dim]
        return final_result
# 定义多头注意力机制用于聚合LSTM隐变量，并使输出维度与原来一致
# 定义多头注意力机制用于聚合LSTM隐变量，并使输出维度与原来一致
class MultiheadAttentionAggregationLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads, output_dim,feature_dim=64,dropout=0.1,activation=nn.ReLU()):
        super(MultiheadAttentionAggregationLayer, self).__init__()
        self.multihead_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True,dropout=dropout)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.fc = nn.Linear(hidden_dim * num_heads*num_heads , output_dim)  # 将多头聚合后的输出映射为 output_dim
        self.dropout = nn.Dropout(dropout)
        self.activation = activation  # 激活函数
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.query_proj.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.key_proj.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.value_proj.weight, nonlinearity='relu')
        nn.init.xavier_normal_(self.fc.weight)
        
        if self.query_proj.bias is not None:
            nn.init.zeros_(self.query_proj.bias)
            nn.init.zeros_(self.key_proj.bias)
            nn.init.zeros_(self.value_proj.bias)
            nn.init.zeros_(self.fc.bias)
    def forward(self, hidden_states):
        # hidden_states: [batch_size, sequence_length, hidden_dim]
         # Q、K、V 投影
        Q = self.query_proj(hidden_states)
        K = self.key_proj(hidden_states)
        V = self.value_proj(hidden_states)
        # 多头注意力计算
        attended_output, attention_weights = self.multihead_attention(Q, K, V)
        
        # 结合各头的隐变量聚合输出并映射到原始输出维度
        #attended_output = attended_output.mean(dim=1)  # 对序列长度维度进行均值池化
        # 使用注意力权重对序列的所有时间步进行加权平均
        attention_weights = attention_weights.mean(dim=1)  # 获取所有头的平均注意力权重 [batch_size, sequence_length]
        attention_weights = attention_weights.unsqueeze(-1)  # 扩展维度用于加权
        
        # 按时间步进行加权平均，得到加权后的特征表示
        #attended_output = (attended_output * attention_weights).sum(dim=1)  # [batch_size, hidden_dim * num_heads]
        #print("attended_out:",attended_output.shape)

        attended_output = (attended_output * attention_weights).transpose(1, 2).contiguous()
        attended_output = attended_output.view(attended_output.size(0), -1)  # 拼接后的维度：[batch_size, hidden_dim * num_heads]
        
        attended_output = self.fc(attended_output)  # 压缩成指定输出维度
        attended_output = self.activation(attended_output)  # 激活函数
        attended_output = self.dropout(attended_output)
        return attended_output, attention_weights
# 在 ESSRLayer 中应用多头注意力
class ESSRLayer(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_steps=1,
        batch_norm=True,
        feat_drop=0.0,
        relu=False,
        num_heads=8  # 新增参数
    ):
        super().__init__()
        self.fc_i = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.fc_u = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.pwggnn = PWGGNN(
            embedding_dim,
            embedding_dim,
            embedding_dim,
            num_steps=num_steps,
            batch_norm=batch_norm,
            feat_drop=feat_drop,
            activation=nn.ReLU() if relu else nn.PReLU(embedding_dim),
        )

        self.readout = PAttentionReadout(
            embedding_dim,
            batch_norm=batch_norm,
            feat_drop=feat_drop,
            activation=nn.ReLU() if relu else nn.PReLU(embedding_dim),
        )
        self.lstm = SessionLSTMLayer(embedding_dim, hidden_dim=256)
        self.multihead_attention = MultiheadAttentionAggregationLayer(hidden_dim=256, num_heads=num_heads, output_dim=embedding_dim)
        self.timeLayer=nn.Embedding(128,embedding_dim);

        #self.Wp=nn.Linear(128,embedding_dim)
        # self.l = nn.LSTM(input_size=128, hidden_size=128, num_layers=2, batch_first=False)
        self.vectorProcessor=VectorProcessor(input_dim=128, reduced_dim=64, hidden_dim=128, num_layers=2)
    def forward(self, g, feat, feat_u, seqs):
        rg = dgl.reverse(g, False, False)

        if g.number_of_edges() > 0:
            edge_weight = g.edata['w']
            in_deg = F.copy_e_sum(g, edge_weight)
            g.edata['iw'] = F.e_div_v(g, edge_weight, in_deg)
            out_deg = F.copy_e_sum(rg, edge_weight)
            rg.edata['ow'] = F.e_div_v(rg, edge_weight, out_deg)

        feat = self.pwggnn(g, rg, feat)  # h_i
        last_nodes = g.filter_nodes(lambda nodes: nodes.data['last'] == 1)  # h_last
        #print(seqs.shape)
        # 使用 timeLayer 作为位置编码，将 seqs 和位置编码相加
        time_embed = self.timeLayer(torch.arange(seqs.size(1), device=seqs.device))  # 生成位置嵌入
        seqs = seqs + time_embed  # 将位置嵌入与原始序列相加
        #seqs=seqs+self.timeLayer
        #print(seqs.shape)
        # 获取最终隐状态和过程中每个时间步的隐状态矩阵
        final_hidden_state, hidden_states_matrix = self.lstm(seqs)

        # 使用多头注意力聚合多个隐变量
        attended_output, attention_weights = self.multihead_attention(hidden_states_matrix)
        
        #processed_results = self.vectorProcessor(all_utils.month2KCluaster)
        # print("processed_results:",processed_results[-1].shape)
        ct_l = attended_output+feat[last_nodes]+all_utils.popularityEmbedding#processed_results[-1]
        ct_l/=3.0
        
        # 聚合图嵌入特征
        ct_g = self.readout(g, feat, feat_u, last_nodes)  # feat_u => u_KG
        sr = torch.cat((ct_l, ct_g), dim=1)
        return sr