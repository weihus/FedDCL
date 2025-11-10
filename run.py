import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from model import Model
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
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--embedding_dim', type=int, default=64)
parser.add_argument('--num_epoch', type=int)
parser.add_argument('--clients', type=int, default=15)
parser.add_argument('--drop_prob', type=float, default=0.0)
parser.add_argument('--batch_size', type=int, default=300)
parser.add_argument('--subgraph_size', type=int, default=4)
parser.add_argument('--readout', type=str, default='avg')
parser.add_argument('--auc_test_rounds', type=int, default=256)
parser.add_argument('--negsamp_ratio', type=int, default=1)

args = parser.parse_args()

if args.lr is None:
    if args.dataset in ['pubmed','Flickr','bitcoin','inj_cora','inj_amazon']:
        args.lr = 1e-3
    elif args.dataset == 'ACM':
        args.lr = 5e-4
    elif args.dataset == 'BlogCatalog':
        args.lr = 3e-3
    elif args.dataset == 'cora':
        args.lr = 1e-2
    elif args.dataset == 'citeseer':
        args.lr = 3e-2

if args.num_epoch is None:
    if args.dataset in ['cora','bitcoin','inj_cora']:
        args.num_epoch = 30
    elif args.dataset == "citeseer":
        args.num_epoch = 5
    elif args.dataset == "inj_amazon" or args.dataset == "pubmed":
        args.num_epoch = 15
    elif args.dataset in ['BlogCatalog','Flickr','ACM']:
        args.num_epoch = 100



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


client_subgraphs = split_graph_by_metis_with_original_adj(all_adj, all_features, all_labels, all_ano_label, num_parts=args.clients, edge_mask_ratio=0.7, random_state=0)

adj, mask_adj, features, labels, ano_label, idx_train = client_subgraphs[0]

features, _ = preprocess_features(features)
ft_size = features.shape[1]
net_glob = Model(ft_size, args.embedding_dim, 'prelu', args.negsamp_ratio, args.readout)
w_locals = []
loss_locals = []

sum_nodes = 0
rounds = 50

for round in range(rounds):
    print("=============================", round)
    for client_idx in range(args.clients):
        # 示例：处理第一个子图
        chunks = []
        print(f"Processing client {client_idx}")
        adj, mask_adj, features, labels, ano_label, idx_train = client_subgraphs[client_idx]
        features, _ = preprocess_features(features)
        dgl_graph = adj_to_dgl_graph(adj)
        nb_nodes = features.shape[0]
        ft_size = features.shape[1]
        nb_classes = labels.shape[1]

        adj = normalize_adj(adj)
        adj = (adj + sp.eye(adj.shape[0])).todense()


        features = torch.FloatTensor(features[np.newaxis])
        adj = torch.FloatTensor(adj[np.newaxis])
        labels = torch.FloatTensor(labels[np.newaxis])
        idx_train = torch.LongTensor(idx_train)

        model = copy.deepcopy(net_glob).cuda()
        optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        if torch.cuda.is_available():
            print('Using CUDA')
            model.cuda()
            features = features.cuda()
            adj = adj.cuda()
            labels = labels.cuda()
            idx_train = idx_train.cuda()

        if torch.cuda.is_available():
            b_xent = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor([args.negsamp_ratio]).cuda())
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
            added_adj_zero_row = added_adj_zero_row.cuda()
            added_adj_zero_col = added_adj_zero_col.cuda()
            added_feat_zero_row = added_feat_zero_row.cuda()

        # Train model
        epoch_loss = []
        with tqdm(total=args.num_epoch) as pbar:
            pbar.set_description('Training')
            for epoch in range(args.num_epoch):

                loss_full_batch = torch.zeros((nb_nodes,1))
                if torch.cuda.is_available():
                    loss_full_batch = loss_full_batch.cuda()

                model.train()

                all_idx = list(range(nb_nodes))
                random.shuffle(all_idx)
                total_loss = 0.
                subgraphs = generate_rwr_subgraph(dgl_graph, subgraph_size)

                for batch_idx in range(batch_num):
                    optimiser.zero_grad()

                    is_final_batch = (batch_idx == (batch_num - 1))

                    if not is_final_batch:
                        idx = all_idx[batch_idx * batch_size: (batch_idx + 1) * batch_size]
                    else:
                        idx = all_idx[batch_idx * batch_size:]

                    cur_batch_size = len(idx)

                    lbl = torch.unsqueeze(torch.cat((torch.ones(cur_batch_size), torch.zeros(cur_batch_size * args.negsamp_ratio))), 1)

                    ba = []
                    bf = []
                    added_adj_zero_row = torch.zeros((cur_batch_size, 1, subgraph_size))
                    added_adj_zero_col = torch.zeros((cur_batch_size, subgraph_size + 1, 1))
                    added_adj_zero_col[:, -1, :] = 1.
                    added_feat_zero_row = torch.zeros((cur_batch_size, 1, ft_size))

                    if torch.cuda.is_available():
                        lbl = lbl.cuda()
                        added_adj_zero_row = added_adj_zero_row.cuda()
                        added_adj_zero_col = added_adj_zero_col.cuda()
                        added_feat_zero_row = added_feat_zero_row.cuda()

                    for i in idx:
                        # print(i)
                        cur_adj = adj[:, subgraphs[i], :][:, :, subgraphs[i]]
                        cur_feat = features[:, subgraphs[i], :]
                        ba.append(cur_adj)
                        bf.append(cur_feat)

                    ba = torch.cat(ba)
                    ba = torch.cat((ba, added_adj_zero_row), dim=1)
                    ba = torch.cat((ba, added_adj_zero_col), dim=2)
                    bf = torch.cat(bf)
                    bf = torch.cat((bf[:, :-1, :], added_feat_zero_row, bf[:, -1:, :]),dim=1)

                    logits = model(bf, ba)

                    loss_all = b_xent(logits, lbl)
                    loss = torch.mean(loss_all)
                    epoch_loss.append(loss.item())
                    loss.backward()
                    optimiser.step()

                    loss = loss.detach().cpu().numpy()
                    loss_full_batch[idx] = loss_all[: cur_batch_size].detach()

                    if not is_final_batch:
                        total_loss += loss

                mean_loss = (total_loss * batch_size + loss * cur_batch_size) / nb_nodes
                pbar.set_postfix(loss=mean_loss)
                pbar.update(1)

        loss_locals.append(copy.deepcopy(np.mean(epoch_loss)))
        w_locals.append(copy.deepcopy(model.state_dict()))

    print("loss: ", np.mean(loss_locals))
    w_dm_glob = FedAvg(w_locals)
    net_glob.load_state_dict(w_dm_glob)

torch.save({
    'state_dict': net_glob.state_dict(),
}, f'./checkpoints/{args.dataset}_{args.clients}_best_model.pt')
