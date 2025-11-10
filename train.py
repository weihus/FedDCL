import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from model import Model, DM
from utils import *
import copy

import random
import os
import dgl
import argparse
from tqdm import tqdm

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Set argument
parser = argparse.ArgumentParser(description='CoLA: Self-Supervised Contrastive Learning for Anomaly Detection')
parser.add_argument('--dataset', type=str, default='cora')
parser.add_argument('--lr', type=float)
parser.add_argument('--weight_decay', type=float, default=0.0)
parser.add_argument('--seed', type=int, default=2)
parser.add_argument('--embedding_dim', type=int, default=64)
parser.add_argument('--num_epoch', type=int)
parser.add_argument('--clients', type=int, default=15)
parser.add_argument('--drop_prob', type=float, default=0.0)
parser.add_argument('--batch_size', type=int, default=300)
parser.add_argument('--subgraph_size', type=int, default=4)
parser.add_argument('--readout', type=str, default='avg')  
parser.add_argument('--auc_test_rounds', type=int, default=10)
parser.add_argument('--negsamp_ratio', type=int, default=1)

args = parser.parse_args()

if args.lr is None:
    if args.dataset in ['cora','citeseer','pubmed','Flickr','inj_cora','inj_amazon']:
        args.lr = 1e-3
    elif args.dataset == 'ACM':
        args.lr = 5e-4
    elif args.dataset == 'BlogCatalog':
        args.lr = 3e-3
    elif args.dataset == 'inj_amazon':
        args.lr = 1e-3

if args.num_epoch is None:
    if args.dataset in ['cora','citeseer','pubmed', 'inj_amazon']:
        args.num_epoch = 100
    elif args.dataset in ['BlogCatalog','Flickr','ACM']:
        args.num_epoch = 400

batch_size = args.batch_size
subgraph_size = args.subgraph_size

print('Dataset: ',args.dataset)


# Set random seed
dgl.random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
random.seed(args.seed)
os.environ['PYTHONHASHSEED'] = str(args.seed)
os.environ['OMP_NUM_THREADS'] = '1'
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if args.dataset == "inj_amazon":
    all_adj, all_features, all_labels, all_idx_train, idx_val,\
    idx_test, all_ano_label, str_ano_label, attr_ano_label = load_dataset(args.dataset)
else:
    all_adj, all_features, all_labels, all_idx_train, idx_val,\
    idx_test, all_ano_label, str_ano_label, attr_ano_label = load_mat(args.dataset)


rounds = 10

client_subgraphs = split_graph_by_metis_with_original_adj(all_adj, all_features, all_labels, all_ano_label, num_parts=args.clients, edge_mask_ratio=0.3, random_state=0)
adj, mask_adj, features, labels, ano_label, idx_train = client_subgraphs[1]


features, _ = preprocess_features(features)
ft_size = features.shape[1]
net_glob = Model(ft_size, args.embedding_dim, 'prelu', args.negsamp_ratio, args.readout)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
dm_glob = DM(d_in=64).to(device)
alphas, alphas_cumprod, alphas_bar_sqrt, alphas_cumprod_prev, sqrt_recip_alphas, sqrt_alphas_cumprod, one_minus_alphas_bar_sqrt, betas = init_diffusion_params(timesteps=500)
alphas = alphas.to(device)
alphas_bar_sqrt = alphas_bar_sqrt.to(device)
one_minus_alphas_bar_sqrt = one_minus_alphas_bar_sqrt.to(device)
sqrt_alphas_cumprod = sqrt_alphas_cumprod.to(device)
sqrt_recip_alphas = sqrt_recip_alphas.to(device)
alphas_cumprod = alphas_cumprod.to(device)
alphas_cumprod_prev = alphas_cumprod_prev.to(device)
betas = betas.to(device)
num_steps = 100

for round in range(rounds):
    print(f"=============================={round}==========================")
    w_locals = []
    loss_locals = []
    for client_idx in range(args.clients):
        client_subgraphs = split_graph_by_metis_with_original_adj(all_adj, all_features, all_labels, all_ano_label, num_parts=args.clients, edge_mask_ratio=0.5, random_state=0)

        dm = copy.deepcopy(dm_glob)
        # 示例：处理第一个子图
        print(f"Processing client {client_idx}")
        adj, mask_adj, features, labels, ano_label, idx_train = client_subgraphs[client_idx]
 
        features, _ = preprocess_features(features)
        dgl_graph = adj_to_dgl_graph(adj)
        nb_nodes = features.shape[0]
        ft_size = features.shape[1]
        nb_classes = labels.shape[1]

        adj = normalize_adj(adj)
        adj = (adj + sp.eye(adj.shape[0])).todense()
        mask_adj = normalize_adj(mask_adj)
        mask_adj = (mask_adj + sp.eye(mask_adj.shape[0])).todense()

        features = torch.FloatTensor(features[np.newaxis])
        adj = torch.FloatTensor(adj[np.newaxis])
        mask_adj = torch.FloatTensor(mask_adj[np.newaxis])
        labels = torch.FloatTensor(labels[np.newaxis])
        idx_train = torch.LongTensor(idx_train)

        model = copy.deepcopy(net_glob).to(device)

        if torch.cuda.is_available():
            print('Using CUDA')
            model.to(device)
            features = features.to(device)
            adj = adj.to(device)
            mask_adj = mask_adj.to(device)
            labels = labels.to(device)
            idx_train = idx_train.to(device)


        if torch.cuda.is_available():
            b_xent = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor([args.negsamp_ratio]).to(device))
        else:
            b_xent = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor([args.negsamp_ratio]))
        xent = nn.CrossEntropyLoss()
        cnt_wait = 0
        best = 1e9
        best_t = 0
        if nb_nodes % batch_size == 0:
            batch_num = nb_nodes // batch_size
        else:
            batch_num = nb_nodes // batch_size + 1

        added_adj_zero_row = torch.zeros((nb_nodes, 1, subgraph_size))
        added_adj_zero_col = torch.zeros((nb_nodes, subgraph_size + 1, 1))
        added_adj_zero_col[:,-1,:] = 1.
        added_feat_zero_row = torch.zeros((nb_nodes, 1, ft_size))
        if torch.cuda.is_available():
            added_adj_zero_row = added_adj_zero_row.to(device)
            added_adj_zero_col = added_adj_zero_col.to(device)
            added_feat_zero_row = added_feat_zero_row.to(device)

        # Test model


        print('Loading {}th epoch'.format(best_t))
        client_ckpt = torch.load(f'./checkpoints/{args.dataset}_{args.clients}_best_model.pt')

        model.load_state_dict(client_ckpt['state_dict'])

        multi_round_ano_score = np.zeros((args.auc_test_rounds, nb_nodes))
        multi_round_ano_score_mask = np.zeros((args.auc_test_rounds, nb_nodes))
        multi_round_ano_score_p = np.zeros((args.auc_test_rounds, nb_nodes))
        multi_round_ano_score_n = np.zeros((args.auc_test_rounds, nb_nodes))
        optimizer = torch.optim.Adam(dm.parameters(), lr=1e-3, weight_decay=0.)


        with tqdm(total=args.auc_test_rounds) as pbar_test:
            pbar_test.set_description('Testing')
            i = 0
            for round in range(args.auc_test_rounds):
                dm.train()

                all_idx = list(range(nb_nodes))
                random.shuffle(all_idx)

                
                subgraphs = generate_rwr_subgraph(dgl_graph, subgraph_size)

                for batch_idx in range(batch_num):
                    optimizer.zero_grad()

                    is_final_batch = (batch_idx == (batch_num - 1))

                    if not is_final_batch:
                        idx = all_idx[batch_idx * batch_size: (batch_idx + 1) * batch_size]
                    else:
                        idx = all_idx[batch_idx * batch_size:]

                    cur_batch_size = len(idx)
                    # ---- 原始版本 ----
                    ba_full = []
                    bf_full = []

                    # 原始的 padding 张量（subgraph_size + 目标节点）
                    added_adj_zero_row_full = torch.zeros((cur_batch_size, 1, subgraph_size))
                    added_adj_zero_col_full = torch.zeros((cur_batch_size, subgraph_size + 1, 1))
                    added_adj_zero_col_full[:, -1, :] = 1.
                    added_feat_zero_row_full = torch.zeros((cur_batch_size, 1, ft_size))

                    if torch.cuda.is_available():
                        added_adj_zero_row_full = added_adj_zero_row_full.cuda()
                        added_adj_zero_col_full = added_adj_zero_col_full.cuda()
                        added_feat_zero_row_full = added_feat_zero_row_full.cuda()

                    # === 构造子图 ===
                    for i in idx:
                        # 取出邻接矩阵和节点特征
                        cur_adj = adj[:, subgraphs[i], :][:, :, subgraphs[i]]   # (1, subgraph_size, subgraph_size)
                        cur_feat = features[:, subgraphs[i], :]                 # (1, subgraph_size, ft_size)

                        # 原始
                        ba_full.append(cur_adj)
                        bf_full.append(cur_feat)

                    # ---- 拼接 batch ----
                    # 原始
                    ba_full = torch.cat(ba_full)
                    ba_full = torch.cat((ba_full, added_adj_zero_row_full), dim=1)
                    ba_full = torch.cat((ba_full, added_adj_zero_col_full), dim=2)

                    bf_full = torch.cat(bf_full)
                    bf_full = torch.cat((bf_full[:, :-1, :], added_feat_zero_row_full, bf_full[:, -1:, :]), dim=1)


                    with torch.no_grad():
                        c, h_mv = model.encoder(bf_full, ba_full)

                loss = diffusion_loss_fn(dm, h_mv, c, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, num_steps, client_idx, device)
                print("loss: ",loss)
                loss.backward()
                optimizer.step()
                
                pbar_test.update(1)
        w_locals.append(copy.deepcopy(dm.state_dict()))
    w_dm_glob = FedAvg(w_locals)
    dm_glob.load_state_dict(w_dm_glob)

torch.save({
    'state_dict': dm_glob.state_dict(),
}, f'./checkpoints/DM_{args.dataset}_{args.clients}_best_model.pt')
