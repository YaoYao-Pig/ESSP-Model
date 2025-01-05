import logging
from collections import defaultdict

import torch as th
from torch import nn
import dgl
import dgl.ops as F
from dgl.nn.pytorch import edge_softmax
import all_utils
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# class GlobalPopularityLayer(nn.Module):
#     def __init__(self, KG, embedding_dim, hidden_dim,seq_length=64):
#         super().__init__()
#         self.KG=KG
#         self.embedding_dim=embedding_dim
#         self.hidden_dim=hidden_dim
#         self.all_seqs=all_utils.all_seqs
#         self.max_len =128

#         self.global_seqs = []
#         # 对每个时间步进行处理
#         for t in range(self.max_len):
#             time_step_items = []
#             # 遍历每个会话，选择该时间点的物品ID
#             for seq in self.all_seqs:
#                 if t < len(seq):
#                     time_step_items.append(seq[t])  # 如果当前时间点有对应的物品ID
#                 else:
#                     time_step_items.append(-1)  # 如果当前时间点没有对应的物品，填充None
        
#             self.global_seqs.append(time_step_items)
#         self.global_seqs=torch.tensor(self.global_seqs).to(device)
#         self.lstm = nn.LSTM(input_size=128, hidden_size=128, num_layers=2, batch_first=False)

#     def forward(self, item_embeddings):
        
#         # 获取每个时间步的物品嵌入
#         embedding_seqs = []
#         for t in range(self.max_len):  # 这里的 t 是每个时间步的索引
#             current_time_step = self.global_seqs[:, t]  # 获取该时间步所有用户的物品ID
#              # 使用 embedding 查找对应的嵌入，-1 会被自动忽略或者设置为0向量
#             embeddings_at_time = item_embeddings(current_time_step[current_time_step != -1])  # 过滤掉无效值
#             mask = (current_time_step != -1).float() 
#             total_weight = torch.sum(mask)
#              # 如果总权重大于0，则计算加权平均
#             if total_weight > 0:
#                 weighted_sum = torch.sum(embeddings_at_time, dim=0)  # 加权求和
#                 weighted_avg = weighted_sum / total_weight  # 计算加权平均
#             else:
#                 weighted_avg = torch.zeros_like(embeddings_at_time[0])  # 如果没有有效物品，返回零向量

#             embedding_seqs.append(weighted_avg)  # 将当前时间步的加权平均添加到结果中

#         embedding_seqs_tensor = torch.stack(embedding_seqs)


#         # num_time_steps = 64
#         # seq_length = embedding_seqs_tensor.size(0)  # 获取原始数据的长度 (193970)
#         # step_size = seq_length // num_time_steps  # 每个时间段包含的物品数量
        
#         # # 将数据拆分为64个时间段
#         # # 通过reshape并计算每个时间段的平均值
#         # reshaped_seqs = embedding_seqs_tensor[:step_size * num_time_steps].reshape(num_time_steps, step_size, -1)
        
#         # # 计算每个时间段的平均值，结果形状为 [64, 128]
#         # averaged_seqs = reshaped_seqs.mean(dim=1)

#         print("\nGlobal Embedding Sequences")
#         # 通过 LSTM 层传递数据
#         embedding_seqs_tensor2 = embedding_seqs_tensor.unsqueeze(1) 

#         return embedding_seqs_tensor2
# 定义 LSTM 模型
# class LSTMFeatureAggregator(nn.Module):
#     def __init__(self, embedding_dim, hidden_dim, num_layers):
#         super(LSTMFeatureAggregator, self).__init__()
#         self.lstm = nn.LSTM(input_size=embedding_dim,
#                             hidden_size=hidden_dim,
#                             num_layers=num_layers,
#                             batch_first=False)  # batch_first=False because we use (seq_len, batch_size, input_size)
#         self.hidden_dim = hidden_dim

#     def forward(self, x):
#         # LSTM的输出包括output和(h_n, c_n)，其中h_n是每一层的最后隐藏状态
#         lstm_out, (h_n, c_n) = self.lstm(x)
#         final_hidden_state = h_n[-1]  # shape: (batch_size, hidden_size)
#         return final_hidden_state

# class GlobalPopularityLayer(nn.Module):
#     def __init__(self,monthly_dict,unique_items_dict,embedding_dim=128,hidden_dim=64,num_layers=1):
#         super().__init__()
#         self.monthly_dict=monthly_dict
#         self.unique_items_dict=unique_items_dict
#         self.LSTMFeatureAggregator=LSTMFeatureAggregator(embedding_dim=embedding_dim,hidden_dim=hidden_dim,num_layers=num_layers)

#     def forward(self, item_embeddings):

#         # print("ordered_features_tensor.shape")
#         # print(ordered_features_tensor.shape)

#         x=self.a(self.W(self.LSTMFeatureAggregator(ordered_features_tensor)))
#         #print("x.shape")
#         #print(x.shape)
#         return x

# 注意力层
class HomoAttentionAggregationLayer(nn.Module):
    def __init__(
        self,
        qry_feats,
        key_feats,
        val_feats,
        num_heads=8,
        feat_drop=0.0,
        attn_drop=0.0,
        activation=None,
        batch_norm=True,
    ):
        super().__init__()
        if batch_norm:
            self.batch_norm_q = nn.BatchNorm1d(qry_feats)
            self.batch_norm_k = nn.BatchNorm1d(key_feats)
        else:
            self.batch_norm_q = None
            self.batch_norm_k = None

        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)

        self.fc_q = nn.Linear(qry_feats, val_feats, bias=True)
        self.fc_k = nn.Linear(key_feats, val_feats, bias=False)
        self.fc_v = nn.Linear(qry_feats, val_feats, bias=False)
        self.attn_e = nn.Parameter(
            th.randn(1, val_feats, dtype=th.float), requires_grad=True
        )
        self.activation = activation

        self.val_feats = val_feats
        self.num_heads = num_heads
        self.head_feats = val_feats // num_heads

    def extra_repr(self):
        return '\n'.join([
            f'num_heads={self.num_heads}', f'(attn_e): Parameter(1, {self.val_feats})'
        ])
    #                e, v = self.edge_aggregate[etype](
    #                sg,
    #                ft_src[utype],
    #                ft_dst[vtype],
    #                ft_e=ft_e,
    #                return_ev=True,
    #               )
    def forward(self, g, ft_q, ft_k, ft_e=None, return_ev=False):
        if self.batch_norm_q is not None:
            ft_q = self.batch_norm_q(ft_q)
            ft_k = self.batch_norm_k(ft_k)

        # fc_q。。都是可学习的矩阵
        q = self.fc_q(self.feat_drop(ft_q))
        k = self.fc_k(self.feat_drop(ft_k))
        v = self.fc_v(self.feat_drop(ft_q)).view(-1, self.num_heads, self.head_feats)
        
        # 计算注意力分数 e = q + k
        e = F.u_add_v(g, q, k)
        # 聚合边的注意力
        if ft_e is not None:
            e = e + ft_e
        # 计算最终的注意力分数，使用 sigmoid 激活并与权重相乘，再进行求和
        e = (self.attn_e * th.sigmoid(e)).view(-1, self.num_heads, self.head_feats).sum(
            -1, keepdim=True
        )

        if return_ev:
            return e, v
        
        a = self.attn_drop(edge_softmax(g, e))
        
        rst = F.u_mul_e_sum(g, v, a).view(-1, self.val_feats)
        
        # 激活层
        if self.activation is not None:
            rst = self.activation(rst)
        return rst


class HeteroAttentionAggregationLayer(nn.Module):
    def __init__(
        self,
        kg,
        embedding_dim,
        num_heads=1,
        batch_norm=True,
        feat_drop=0.0,
        relu=False,
    ):
        super().__init__()
        self.batch_norm = nn.ModuleDict() if batch_norm else None
        self.feat_drop = nn.Dropout(feat_drop) if feat_drop > 0 else None
        self.edge_aggregate = nn.ModuleDict()
        self.edge_embedding = nn.ModuleDict()
        self.linear_agg = nn.ModuleDict()
        self.linear_self = nn.ModuleDict()
        self.activation = nn.ModuleDict()
        # 存储目标节点类型和与其相关的边及源节点类型
        self.vtype2eutypes = defaultdict(list)

        # 遍历知识图谱中的每种边类型
        for utype, etype, vtype in kg.canonical_etypes:
            print("--------type--------")
            print(utype)
            print(etype)
            print(vtype)
            print("--------type--------")
            
            # user
            # followedby
            # user
            # 为每种边类型初始化注意力聚合层
            self.edge_aggregate[etype] = HomoAttentionAggregationLayer(
                embedding_dim,
                embedding_dim,
                embedding_dim,
                num_heads=num_heads,
                batch_norm=False,
                feat_drop=0.0,
                activation=None,
            )

            # 如果边的数据中包含 'cnt'，则为该边类型创建嵌入层，这个层存储的就是点击的次数
            if 'cnt' in kg.edges[etype].data:
                num_cnt_embeddings = kg.edges[etype].data['cnt'].max() + 1
                self.edge_embedding[etype] = nn.Embedding(
                    num_cnt_embeddings, embedding_dim
                )
            self.vtype2eutypes[vtype].append((etype, utype))
        for vtype in self.vtype2eutypes:
            self.linear_agg[vtype] = nn.Linear(embedding_dim, embedding_dim, bias=True)
            self.linear_self[vtype] = nn.Linear(
                embedding_dim, embedding_dim, bias=False
            )
            self.activation[vtype] = nn.ReLU() if relu else nn.PReLU(embedding_dim)
        if self.batch_norm is not None:
            self.batch_norm.update({
                vtype: nn.BatchNorm1d(embedding_dim)
                for vtype in self.vtype2eutypes
            })
    # for layer, g in zip(self.layers, graphs):
    # out_feats = layer(g, feats)
    def forward(self, g, ft_src):
        # 归一化和Dropout
        if self.batch_norm is not None:
            ft_src = {ntype: self.batch_norm[ntype](ft) for ntype, ft in ft_src.items()}
        if self.feat_drop is not None:
            ft_src = {ntype: self.feat_drop(ft) for ntype, ft in ft_src.items()}
        device = next(iter(ft_src.values())).device
        # 获取目标节点的特征。对于图中的每种目标节点类型，获取相应的特征向量
        ft_dst = {
            vtype: ft_src[vtype][:g.number_of_dst_nodes(vtype)]
            for vtype in g.dsttypes
        }


        feats = {}
        # 遍历每种目标节点类型
        # self.vtype2eutypes[vtype].append((etype, utype))
        # vtype toeutypes(etype,utype)
        #--------type--------
        #item
        #clickedby
        #user
        #--------type--------
        #--------type--------
        #item
        #transitsto
        #item
        #--------type--------
        #--------type--------
        #user
        #clicks
        #item
        #--------type--------
        #--------type--------
        #user
        #followedby
        #user
        #--------type--------

        # 拿到四种子图，每种子图都做一个Attention聚合
        for vtype, eutypes in self.vtype2eutypes.items():
            src_nid = []
            dst_nid = []
            num_utypes_nodes = 0
            src_val = []
            attn_score = []
            # 遍历目标节点类型->对应的边类型和源节点类型
            for etype, utype in eutypes:
                sg = g[etype]
                # 如果该边类型有嵌入层，获取边的嵌入特征
                ft_e = (
                    self.edge_embedding[etype](sg.edata['cnt'].to(device))
                    if etype in self.edge_embedding else None
                )


                # 某个类型下的注意力聚合，这里其实可以加个关系注意力
                e, v = self.edge_aggregate[etype](
                    sg,
                    ft_src[utype],
                    ft_dst[vtype],
                    ft_e=ft_e,
                    return_ev=True,
                )
                # 获取源节点和目标节点 ID
                uid, vid = sg.all_edges(form='uv', order='eid')
                src_nid.append(uid + num_utypes_nodes)
                dst_nid.append(vid)
                num_utypes_nodes += sg.number_of_src_nodes()
                # 注意力分数和存储特征
                attn_score.append(e)
                src_val.append(v)
            
            src_nid = th.cat(src_nid, dim=0)
            dst_nid = th.cat(dst_nid, dim=0)
            
            # 构建异构图
            edge_softmax_g = dgl.heterograph(
                data_dict={('utypes', 'etypes', 'vtype'): (src_nid, dst_nid)},
                num_nodes_dict={
                    'utypes': num_utypes_nodes,
                    'vtype': g.number_of_dst_nodes(vtype)
                },
                device=device
            )
            # 将源节点特征和注意力分数拼接
            src_val = th.cat(src_val, dim=0)  # (num_utypes_nodes, num_heads, num_feats)
            attn_score = th.cat(attn_score, dim=0)  # (num_edges, num_heads, 1)
            
            # 注意力权重计算
            attn_weight = F.edge_softmax(edge_softmax_g, attn_score)
            
            # 聚合
            agg = F.u_mul_e_sum(edge_softmax_g, src_val, attn_weight)
            agg = agg.view(g.number_of_dst_nodes(vtype), -1)
            # 线性变换和激活，得到最终特征
            feats[vtype] = self.activation[vtype](
                self.linear_agg[vtype](agg) + self.linear_self[vtype](ft_dst[vtype])
            )

        return feats


class KnowledgeGraphEmbeddingLayer(nn.Module):
    def __init__(
        self,
        knowledge_graph,
        embedding_dim,
        num_layers,
        residual=True,
        batch_norm=True,
        feat_drop=0.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            HeteroAttentionAggregationLayer(
                knowledge_graph,
                embedding_dim,
                batch_norm=batch_norm,
                feat_drop=feat_drop,
            ) for _ in range(num_layers)
        ])
        self.residual = residual
    # graphs = [self.knowledge_graph] * len(self.KGE_layer.layers)
    def forward(self, graphs, feats):
        # 打包成元组，拿到每一层的layer和对应层的graph，每层都用一样的KG来训练和更新
        # print("seq")
        # print(all_utils.all_seqs) # [12704, 16845, 5549]
        # print("end seq")
        for layer, g in zip(self.layers, graphs):
            out_feats = layer(g, feats)
            if self.residual:
                feats = {
                    ntype: out_feats[ntype] + feat[:len(out_feats[ntype])]
                    for ntype, feat in feats.items()
                }
            else:
                feats = out_feats
        return feats

class ESSEFrame(nn.Module):
    def __init__(
        self,
        num_users,
        num_items,
        embedding_dim,
        knowledge_graph,
        num_layers,
        batch_norm=True,
        feat_drop=0.0,
        **kwargs,
    ):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim, max_norm=1)
        self.user_indices = nn.Parameter(
            th.arange(num_users, dtype=th.long), requires_grad=False
        )
        self.item_embedding = nn.Embedding(num_items, embedding_dim, max_norm=1)
        self.item_indices = nn.Parameter(
            th.arange(num_items, dtype=th.long), requires_grad=False
        )
        self.knowledge_graph = knowledge_graph
        self.KGE_layer = KnowledgeGraphEmbeddingLayer(
            knowledge_graph,
            embedding_dim,
            num_layers,
            batch_norm=batch_norm,
            feat_drop=feat_drop,
        )
        # self.globalSeqs_Layer=GlobalPopularityLayer(
        #     knowledge_graph,
        #     embedding_dim,
        #     hidden_dim=256,
        # )
        # self.times=0
        #self.popularityLayer=GlobalPopularityLayer(all_utils.monthly_dict,all_utils.unique_items_dict)

    def precompute_KG_embeddings(self):
        self.eval()
        kg_device = self.knowledge_graph.device
        ft_device = self.user_indices.device

        if kg_device != ft_device:
            logging.debug(f'Copying knowledge graph from {kg_device} to {ft_device}')
            self.knowledge_graph = self.knowledge_graph.to(ft_device)
        with th.no_grad():
            graphs = [self.knowledge_graph] * len(self.KGE_layer.layers)
            feats = {
                'user': self.user_embedding(self.user_indices),
                'item': self.item_embedding(self.item_indices),
            }
            self.KG_embeddings = self.KGE_layer(graphs, feats)
    def kmean_pic(self,month,item_features):
        # Kmeans
            data=item_features.detach().cpu().numpy()

            best_k = 5

            # 使用最佳聚类数量进行 K-means 聚类
            kmeans = KMeans(n_clusters=best_k, random_state=42)
            kmeans.fit(data)

            # 获取每个样本的聚类标签
            labels = kmeans.labels_

            # 获取聚类中心
            cluster_centers = kmeans.cluster_centers_
            cluster_centers=torch.tensor(cluster_centers).to(device)
            mean_vector = cluster_centers.mean(dim=0)
            all_utils.month2KCluaster[month]=mean_vector
            
            print("cluster_centers: ",cluster_centers.shape)
            # 使用 PCA 将数据和聚类中心降维到 2 维，以便可视化
            pca = PCA(n_components=2)
            data_2d = pca.fit_transform(data)
            centers_2d = pca.transform(cluster_centers)

            # 绘制聚类结果的散点图，并标注聚类中心
            plt.figure(figsize=(10, 8))
            colors = ['r', 'g', 'b', 'c', 'm']  # 不同聚类的颜色
            markers = ['o', 's', 'D', '^', 'v']  # 不同聚类中心的标记

            for i in range(best_k):
                cluster_points = data_2d[labels == i]
                plt.scatter(cluster_points[:, 0], cluster_points[:, 1], c=colors[i], label=f'Cluster {i+1}', alpha=0.6)
                plt.scatter(centers_2d[i, 0], centers_2d[i, 1], c=colors[i], marker=markers[i], edgecolor='k', s=200, label=f'Center {i+1}')

            plt.xlabel('主成分 1')
            plt.ylabel('主成分 2')
            plt.title('K-means 聚类结果及聚类中心')
            plt.legend()
            plt.savefig('./kmeans/kmeans_clusters_'+month+'.png') 

    def precompute_Popularity(self):
        print("precompute_Popularity")
                # 初始化一个字典来存储每个月份的总特征
        monthly_features = {}
        ordered_features = []
        # 遍历每个月份，计算加权总特征
        for month, unique_items in all_utils.unique_items_dict.items():
            # 将物品ID转换为整数
            #print("month")
            #print(month)
            #print("unique_items")
            #print(unique_items)
            item_ids = torch.tensor(unique_items, dtype=torch.long,device=device)
            #print("item_ids")
            #print(item_ids)
            # 获取物品的嵌入特征
            item_features = self.item_embedding(item_ids)  # shape: (num_items, embedding_dim)
            #self.kmean_pic(month,item_features)
            
            # 获取该月份的物品出现次数
            item_counts = all_utils.monthly_dict[month]["item_counts"]
            # 将权重（出现次数）转换为tensor，并与嵌入特征相乘
            weights = torch.tensor([item_counts[item] for item in unique_items], dtype=torch.float32,device=device)
            weighted_features = item_features * weights.view(-1, 1)  # shape: (num_items, embedding_dim)
            # 计算加权总特征
            total_feature = weighted_features.sum(dim=0)  # shape: (embedding_dim,)
            # 计算该月份物品的总出现次数
            total_item_count = weights.sum()
            # 计算加权平均特征
            average_feature = total_feature / total_item_count  # shape: (embedding_dim,)
            # 将该月份的平均特征存储到字典中
            monthly_features[month] = average_feature
            ordered_features.append(average_feature)
            # 打印每个月份的总特征

            # for month, feature in monthly_features.items():
            #     print(f"{month}: {feature}")
            
            all_utils.ordered_features_tensor = torch.stack(ordered_features)
        #print(all_utils.month2KCluaster)
    def forward(self, inputs):
        if inputs is None:
            return self.KG_embeddings
        else:
            graphs, used_nodes = inputs
            # print("userNode")
            # print(used_nodes['item'])
            # print(used_nodes['item'].shape)
            feats = {
                'user': self.user_embedding(used_nodes['user']),
                'item': self.item_embedding(used_nodes['item']),
            }
            
            return self.KGE_layer(graphs, feats),self.item_embedding
