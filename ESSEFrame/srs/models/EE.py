import torch as th
from torch import nn
import dgl

from ESSEFrame.srs.layers.ESSEFrame import ESSEFrame
from srs.layers.essr import ESSRLayer
from srs.utils.data.collate import CollateFnGNN
from srs.utils.Dict import Dict
from srs.utils.prepare_batch import prepare_batch_factory_recursive
from srs.utils.data.transform import seq_to_weighted_graph
import dgl.ops as F
import torch
import all_utils
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class EE(nn.modules):
     def __init__(self, embedding_dim, max_click=10,hidden_dim=16):
          self.LookUp=nn.Linear(max_click,embedding_dim);
          self.W=nn.Linear(embedding_dim,hidden_dim)
          self.W2=nn.Linear(hidden_dim,embedding_dim)
          self.a=th.sigmoid
          self.bias=nn.Linear(hidden_dim,1)
     def forward(self,x):
          feature=self.LookUp[x]
          feature=self.W2(self.a(self.W1(feature)+self.bias))
          self.LookUp[x]=x
          return x