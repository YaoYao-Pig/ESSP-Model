all_seqs=[]
# global_seqs=[]
all_time_stamp=[]

monthly_dict=[]
unique_items_dict=[]

import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
popularityEmbedding=torch.zeros(128, dtype=torch.float32,device=device)

start_counter=0
ordered_features_tensor=[]

month2KCluaster={}

click_times=[]