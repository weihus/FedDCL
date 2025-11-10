import numpy as np
import networkx as nx
import scipy.sparse as sp
import torch
import scipy.io as sio
import random
import dgl
import torch.nn.functional as F
import copy
from pygod.utils import load_data
from torch_geometric.utils import to_scipy_sparse_matrix
import pickle


def FedAvg(w):
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[k] += w[i][k]
        w_avg[k] = torch.div(w_avg[k], len(w))
    return w_avg
def sparse_to_tuple(sparse_mx, insert_batch=False):
    """Convert sparse matrix to tuple representation."""
    """Set insert_batch=True if you want to insert a batch dimension."""
    def to_tuple(mx):
        if not sp.isspmatrix_coo(mx):
            mx = mx.tocoo()
        if insert_batch:
            coords = np.vstack((np.zeros(mx.row.shape[0]), mx.row, mx.col)).transpose()
            values = mx.data
            shape = (1,) + mx.shape
        else:
            coords = np.vstack((mx.row, mx.col)).transpose()
            values = mx.data
            shape = mx.shape
        return coords, values, shape

    if isinstance(sparse_mx, list):
        for i in range(len(sparse_mx)):
            sparse_mx[i] = to_tuple(sparse_mx[i])
    else:
        sparse_mx = to_tuple(sparse_mx)

    return sparse_mx

def preprocess_features(features):
    """Row-normalize feature matrix and convert to tuple representation"""
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features.todense(), sparse_to_tuple(features)

def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

def dense_to_one_hot(labels_dense, num_classes):
    """Convert class labels from scalars to one-hot vectors."""
    num_labels = labels_dense.shape[0]
    index_offset = np.arange(num_labels) * num_classes
    labels_one_hot = np.zeros((num_labels, num_classes))
    labels_one_hot.flat[index_offset+labels_dense.ravel()] = 1
    return labels_one_hot


def split_graph_by_metis_with_original_adj(adj, feat, labels, ano_labels, num_parts,
                                          edge_mask_ratio=0.0, random_state=42):
    """
    使用 METIS 将图划分为指定数量的子图，并保证：
      1. 没有孤立节点（除非原始图中就孤立）；
      2. 每个子图至少包含一个异常节点。

    返回:
        subgraphs (list): 每个子图的
            (orig_adj, masked_adj, sub_feat, sub_labels, sub_ano_labels, node_indices)
    """
    import numpy as np
    import networkx as nx
    import scipy.sparse as sp
    from collections import defaultdict
    import metis

    if not (0.0 <= edge_mask_ratio <= 1.0):
        raise ValueError("edge_mask_ratio must be in [0, 1].")

    rng = np.random.default_rng(random_state)

    # ---------- 构建 NetworkX 图 ----------
    G = nx.from_scipy_sparse_matrix(adj)

    # ---------- METIS 划分 ----------
    _, parts = metis.part_graph(G, num_parts)

    # 初始分区
    partitions = {i: [] for i in range(num_parts)}
    for node, part_id in enumerate(parts):
        partitions[part_id].append(node)

    # ---------- 修复孤立节点 ----------
    adj_csr = adj.tocsr()
    for pid, nodes in partitions.items():
        nodes_set = set(nodes)
        to_remove = []
        for node in nodes:
            neighbors = adj_csr[node].indices
            if len(neighbors) == 0:
                continue  # 原图孤立点
            if not any(n in nodes_set for n in neighbors):
                # 找到邻居最多的子图
                neighbor_parts = [parts[n] for n in neighbors]
                target_pid = max(set(neighbor_parts), key=neighbor_parts.count)
                partitions[target_pid].append(node)
                to_remove.append(node)
        for n in to_remove:
            partitions[pid].remove(n)

    # ---------- 修复“每个子图至少有一个异常节点” ----------
    ano_nodes = np.where(ano_labels != 0)[0].tolist()
    node_to_part = {n: pid for pid, nodes in partitions.items() for n in nodes}

    # 统计各分区中的异常节点数量
    part_ano_counts = {pid: len(set(nodes) & set(ano_nodes)) for pid, nodes in partitions.items()}

    # 找出缺失异常节点的分区
    missing_pids = [pid for pid, cnt in part_ano_counts.items() if cnt == 0]
    surplus_pids = [pid for pid, cnt in part_ano_counts.items() if cnt > 1]

    # 尝试迁移异常节点，尽量保持连通性
    for pid in missing_pids:
        if not surplus_pids:
            break  # 没有多余异常节点可分配
        # 从有富余的分区中选择一个 donor
        donor_pid = rng.choice(surplus_pids)
        donor_ano_nodes = list(set(partitions[donor_pid]) & set(ano_nodes))
        if not donor_ano_nodes:
            surplus_pids.remove(donor_pid)
            continue

        # 尽量选择一个与目标分区有边相连的异常节点
        candidate_node = None
        for n in donor_ano_nodes:
            neighbors = adj_csr[n].indices
            if any(node_to_part.get(nb) == pid for nb in neighbors):
                candidate_node = n
                break
        if candidate_node is None:
            candidate_node = rng.choice(donor_ano_nodes)

        # 迁移该异常节点
        partitions[pid].append(candidate_node)
        partitions[donor_pid].remove(candidate_node)
        node_to_part[candidate_node] = pid

        # 更新计数
        part_ano_counts[pid] += 1
        part_ano_counts[donor_pid] -= 1
        if part_ano_counts[donor_pid] <= 1 and donor_pid in surplus_pids:
            surplus_pids.remove(donor_pid)

    # ---------- 构建子图 ----------
    subgraphs = []
    for nodes in partitions.values():
        nodes = sorted(nodes)

        orig_adj = adj[nodes, :][:, nodes].tocsr()
        masked_adj = orig_adj.copy()

        # mask 边（保证每个节点至少保留 2 个邻居）
        if edge_mask_ratio > 0 and masked_adj.nnz > 0:
            sub_coo = masked_adj.tocoo()
            row, col, data = sub_coo.row, sub_coo.col, sub_coo.data

            upper_idx = np.where(row < col)[0]
            num_undirected = len(upper_idx)
            if num_undirected > 0:
                degrees = np.array(masked_adj.sum(axis=1)).flatten()

                num_remove = int(np.floor(num_undirected * edge_mask_ratio + 1e-12))
                remove_set = []
                for coo_i in rng.permutation(upper_idx):
                    if len(remove_set) >= num_remove:
                        break
                    u, v = int(row[coo_i]), int(col[coo_i])
                    if degrees[u] > 2 and degrees[v] > 2:
                        remove_set.append(coo_i)
                        degrees[u] -= 1
                        degrees[v] -= 1

                if remove_set:
                    idx_map = defaultdict(list)
                    for idx, (r, c) in enumerate(zip(row, col)):
                        idx_map[(int(r), int(c))].append(idx)

                    mask = np.ones(sub_coo.nnz, dtype=bool)
                    for coo_i in remove_set:
                        u, v = int(row[coo_i]), int(col[coo_i])
                        for pos in idx_map.get((u, v), []):
                            mask[pos] = False
                        for pos in idx_map.get((v, u), []):
                            mask[pos] = False

                    masked_adj = sp.coo_matrix(
                        (data[mask], (row[mask], col[mask])),
                        shape=sub_coo.shape
                    ).tocsr()

        sub_feat = feat[nodes]
        sub_labels = labels[nodes]
        sub_ano_labels = ano_labels[nodes]

        subgraphs.append((orig_adj, masked_adj, sub_feat, sub_labels, sub_ano_labels, nodes))

    return subgraphs


def load_dataset(dataset, train_rate=1., val_rate=0.):
    """
    Load pygod/torch_geometric Data object and split into train/val/test.
    
    Parameters:
    -----------
    data : torch_geometric.data.Data
        The input data object from pygod.utils.load_data
    train_rate : float
        Ratio of nodes for training
    val_rate : float
        Ratio of nodes for validation

    Returns:
    --------
    adj : scipy.sparse.csr_matrix
        Sparse adjacency matrix
    feat : scipy.sparse.lil_matrix
        Sparse node feature matrix
    labels : np.ndarray
        One-hot encoded class labels
    idx_train, idx_val, idx_test : list[int]
        Indices for train, validation, and test splits
    ano_labels : np.ndarray
        Anomaly labels
    str_ano_labels : np.ndarray or None
        Structural anomaly labels (if present)
    attr_ano_labels : np.ndarray or None
        Attribute anomaly labels (if present)
    """

    if dataset == "bitcoin":
        data = pickle.load(open('dataset/elliptic.dat', 'rb'))
    else:
        data = load_data(dataset)
    data.y = data.y.bool()
    # Convert edge_index to adjacency matrix (scipy sparse)
    adj = to_scipy_sparse_matrix(data.edge_index).tocsr()

    # Convert node features to sparse lil_matrix
    if torch.is_tensor(data.x):
        feat = sp.lil_matrix(data.x.cpu().numpy())
    else:
        feat = sp.lil_matrix(data.x)

    # Process class labels (if exist)
    if hasattr(data, 'y') and data.y is not None:
        labels_raw = data.y.cpu().numpy().astype(np.int64)
        num_classes = labels_raw.max() + 1
        labels = np.eye(num_classes)[labels_raw]
    else:
        labels = None

    ano_labels = data.y.numpy()



    # Anomaly labels
    # ano_labels = getattr(data, 'anomaly_label', None)
    # if ano_labels is not None and torch.is_tensor(ano_labels):
    #     ano_labels = ano_labels.cpu().numpy()

    # Structural anomaly labels
    str_ano_labels = getattr(data, 'structural_anomaly_label', None)
    if str_ano_labels is not None and torch.is_tensor(str_ano_labels):
        str_ano_labels = str_ano_labels.cpu().numpy()

    # Attribute anomaly labels
    attr_ano_labels = getattr(data, 'attribute_anomaly_label', None)
    if attr_ano_labels is not None and torch.is_tensor(attr_ano_labels):
        attr_ano_labels = attr_ano_labels.cpu().numpy()

    # Train/val/test split
    num_node = adj.shape[0]
    num_train = int(num_node * train_rate)
    num_val = int(num_node * val_rate)
    all_idx = list(range(num_node))
    random.shuffle(all_idx)
    idx_train = all_idx[:num_train]
    idx_val = all_idx[num_train:num_train + num_val]
    idx_test = all_idx[num_train + num_val:]

    return adj, feat, labels, idx_train, idx_val, idx_test, ano_labels, str_ano_labels, attr_ano_labels
def load_mat(dataset, train_rate=0.3, val_rate=0.1):
    """Load .mat dataset."""
    data = sio.loadmat("./dataset/{}.mat".format(dataset))
    label = data['Label'] if ('Label' in data) else data['gnd']
    attr = data['Attributes'] if ('Attributes' in data) else data['X']
    network = data['Network'] if ('Network' in data) else data['A']

    adj = sp.csr_matrix(network)
    feat = sp.lil_matrix(attr)

    labels = np.squeeze(np.array(data['Class'],dtype=np.int64) - 1)

    num_classes = np.max(labels) + 1
    labels = dense_to_one_hot(labels,num_classes)

    ano_labels = np.squeeze(np.array(label))

    if 'str_anomaly_label' in data:
        str_ano_labels = np.squeeze(np.array(data['str_anomaly_label']))
        attr_ano_labels = np.squeeze(np.array(data['attr_anomaly_label']))
    else:
        str_ano_labels = None
        attr_ano_labels = None

    num_node = adj.shape[0]
    num_train = int(num_node * train_rate)
    num_val = int(num_node * val_rate)
    all_idx = list(range(num_node))
    random.shuffle(all_idx)
    idx_train = all_idx[ : num_train]
    idx_val = all_idx[num_train : num_train + num_val]
    idx_test = all_idx[num_train + num_val : ]

    return adj, feat, labels, idx_train, idx_val, idx_test, ano_labels, str_ano_labels, attr_ano_labels


def adj_to_dgl_graph(adj):
    """Convert adjacency matrix to dgl format."""
    nx_graph = nx.from_scipy_sparse_matrix(adj)
    dgl_graph = dgl.DGLGraph(nx_graph)

    return dgl_graph

def generate_rwr_subgraph(dgl_graph, subgraph_size):
    """Generate subgraph with RWR algorithm."""
    
    # --------  【新增修复逻辑】 开始  --------
    # 1. 找到所有出度为0的 "死胡同" 节点 (sink nodes)
    out_degrees = dgl_graph.out_degrees()
    # 确保 sink_nodes 是在 CPU 上，并且是一维张量
    sink_nodes = torch.where(out_degrees == 0)[0].cpu() 

    # 2. 【已修改】为 sink_nodes 添加自环
    #    使用 dgl_graph.add_edges() 方法，它会 "in-place" 修改图
    if len(sink_nodes) > 0:
        dgl_graph.add_edges(sink_nodes, sink_nodes)
    # --------  【新增修复逻辑】 结束  --------

    # 现在 dgl_graph 已经被修复了，直接在它上面操作即可
    
    all_idx = list(range(dgl_graph.number_of_nodes()))
    reduced_size = subgraph_size - 1

    # 在 "修复后" 的 dgl_graph 上执行RWR
    traces = dgl.contrib.sampling.random_walk_with_restart(
        dgl_graph, # 直接使用被修改的 dgl_graph
        all_idx, 
        restart_prob=1, 
        max_nodes_per_seed=subgraph_size*3
    )
    
    subv = []

    for i,trace in enumerate(traces):
        subv.append(torch.unique(torch.cat(trace),sorted=False).tolist())
        retry_time = 0
        while len(subv[i]) < reduced_size:
            
            # 在 "修复后" 的 dgl_graph 上执行RWR
            cur_trace = dgl.contrib.sampling.random_walk_with_restart(
                dgl_graph, # 直接使用被修改的 dgl_graph
                [i], 
                restart_prob=0.9, 
                max_nodes_per_seed=subgraph_size*5
            )
            
            subv[i] = torch.unique(torch.cat(cur_trace[0]),sorted=False).tolist()
            retry_time += 1
            if (len(subv[i]) <= 2) and (retry_time >10):
                subv[i] = (subv[i] * reduced_size)
        
        subv[i] = subv[i][:reduced_size]
        subv[i].append(i)

    return subv

def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)
def init_diffusion_params(timesteps=500):
    # define beta schedule
    betas = linear_beta_schedule(timesteps=timesteps)

    # define alphas
    alphas = 1. - betas # alpha 
    alphas_cumprod = torch.cumprod(alphas, axis=0) # alpha! 
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0) # [1.0,α1,α1α2,…,α1α2…αT−1]
    alphas_bar_sqrt = torch.sqrt(alphas_cumprod)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas) # √ (1 / alpha)

    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod) # √（[1.0,α1,α1α2,…,α1α2…αT−1]）
    one_minus_alphas_bar_sqrt = torch.sqrt(1. - alphas_cumprod) # √（1-alpha！）
    return alphas, alphas_cumprod, alphas_bar_sqrt, alphas_cumprod_prev, sqrt_recip_alphas, sqrt_alphas_cumprod, one_minus_alphas_bar_sqrt, betas

def p_sample(model,x,x_con,t,betas,one_minus_alphas_bar_sqrt, client_idx, device):
    """从x[T]采样t时刻的重构值"""
    t = torch.tensor([t]).to(device)
    
    coeff = betas[t] / one_minus_alphas_bar_sqrt[t]
    
    with torch.no_grad():
        eps_theta = model(x,x_con,t)
    
    mean = (1/(1-betas[t]).sqrt())*(x-(coeff*eps_theta))
    
    z = torch.randn_like(x)
    sigma_t = betas[t].sqrt()
    
    if t > 0:
        sample = mean + sigma_t * z
    else:
        sample = mean 

    return sample

def q_x(x_0,t,alphas_bar_sqrt, sqrt_one_minus_alphas_cumprod):
    """可以基于x[0]得到任意时刻t的x[t]"""
    noise = torch.randn_like(x_0)
    alphas_t = alphas_bar_sqrt[t]
    alphas_1_m_t = sqrt_one_minus_alphas_cumprod[t]
    return (alphas_t * x_0 + alphas_1_m_t * noise)

def diffusion_loss_fn(model,x_0,x_con,alphas_bar_sqrt,one_minus_alphas_bar_sqrt,n_steps,client_idx,device):
    """对任意时刻t进行采样计算loss"""
    batch_size = x_0.shape[0]
    #对一个batchsize样本生成随机的时刻t
    t = torch.randint(0,n_steps,size=((batch_size)//2,))
    t = t.to(device)
    t = torch.cat([t,n_steps-1-t],dim=0)

    if batch_size % 2 != 0:
        extra_t = torch.randint(0, n_steps, size=(1,))
        extra_t = extra_t.to(device)
        t = torch.cat([t, extra_t], dim=0)

    t = t.unsqueeze(-1)

    #x0的系数
    a = alphas_bar_sqrt[t]
    #eps的系数
    aml = one_minus_alphas_bar_sqrt[t]

    e = torch.randn_like(x_0)
    #构造模型的输入
    x = x_0*a+e*aml

    output = model(x,x_con,t.squeeze(-1))
    output = output.cuda()    
    return (e - output).square().mean()