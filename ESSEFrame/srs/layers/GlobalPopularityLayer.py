import torch
import dgl
import torch.nn as nn
import torch.nn.functional as F
from dgl import DGLGraph
from dgl.nn import GraphConv
from torch.utils.data import DataLoader
import all_utils
# 假设每个物品有一个嵌入向量，用户的选择被记录为图中的边
# LSTM处理全局流行度

class GlobalPopularityLayer(nn.Module):
    def __init__(self, KG, embedding_dim, hidden_dim,seq_length=64):
        self.KG=KG
        self.embedding_dim=embedding_dim
        self.hidden_dim=hidden_dim
        self.all_seqs=all_utils.all_seqs
        self.max_len = max(len(seq) for seq in all_seqs)
        self.global_seqs=self.get_global_seq()

    def get_global_seq():
         global_seqs = []
        # 对每个时间步进行处理
        for t in range(max_len):
            time_step_items = []
            # 遍历每个会话，选择该时间点的物品ID
            for seq in seqs:
                if t < len(seq):
                    time_step_items.append(seq[t])  # 如果当前时间点有对应的物品ID
                else:
                    time_step_items.append(None)  # 如果当前时间点没有对应的物品，填充None
        
            global_seqs.append(time_step_items)
        return global_seqs

    def forward(self, g):
        
        print("节点信息：")
        print("User节点数量:", g.num_nodes('user'))  # 输出 user 节点的数量
        print("Item节点数量:", g.num_nodes('item'))  # 输出 item 节点的数量

        return output