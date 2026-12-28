import argparse
from types import SimpleNamespace
from typing import Iterator, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tgb.linkproppred.evaluate import Evaluator
from torch_geometric.nn import GCNConv
from tqdm import tqdm

from tgm import DGBatch, DGraph, TimeDeltaDG
from tgm.constants import METRIC_TGB_LINKPROPPRED
from tgm.core.timedelta import TGB_TIME_DELTAS
from tgm.data import DGDataLoader, TGUFData
from tgm.hooks import (
    HookManager,
    RandomNegativeEdgeSamplerHook,
    TGUFPrecomputedNegativeEdgeSamplerHook,
)
from tgm.nn import LinkPredictor
from tgm.util.logging import enable_logging, log_gpu, log_latency, log_metric
from tgm.util.seed import seed_everything

parser = argparse.ArgumentParser(
    description='GCN LinkPropPred Example (tguf-backed)',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument('--seed', type=int, default=1337, help='random seed to use')
parser.add_argument('--dataset', type=str, default='tgbl-wiki', help='Dataset name')
parser.add_argument('--tguf-path', type=str, required=True, help='Path to .tguf file')
parser.add_argument('--device', type=str, default='cpu', help='torch device')
parser.add_argument('--epochs', type=int, default=15, help='number of epochs')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--dropout', type=str, default=0.1, help='dropout rate')
parser.add_argument('--n-layers', type=int, default=2, help='number of GCN layers')
parser.add_argument('--embed-dim', type=int, default=128, help='embedding dimension')
parser.add_argument(
    '--node-dim', type=int, default=256, help='node feat dimension if not provided'
)
parser.add_argument('--bsize', type=int, default=200, help='batch size')
parser.add_argument(
    '--snapshot-time-gran',
    type=str,
    default='D',
    help='time granularity to operate on for snapshots',
)
parser.add_argument(
    '--log-file-path', type=str, default=None, help='Optional path to write logs'
)

args = parser.parse_args()
enable_logging(log_file_path=args.log_file_path)


class GCNEncoder(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        out_channels: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.requires = {
            'edge_src',
            'edge_dst',
        }
        self.in_channels = in_channels
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()

        self.convs.append(GCNConv(in_channels, embed_dim))
        self.bns.append(torch.nn.BatchNorm1d(embed_dim))

        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(embed_dim, embed_dim))
            self.bns.append(torch.nn.BatchNorm1d(embed_dim))
        self.convs.append(GCNConv(embed_dim, out_channels))

    def reset_parameters(self) -> None:
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, batch: DGBatch, node_feat: torch.Tensor) -> torch.Tensor:
        edge_index = torch.stack([batch.edge_src, batch.edge_dst], dim=0)
        x = node_feat
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


class TGUFSnapshots:
    """Snapshot iterator over a TGUF-backed DGraph, equivalent to iterating
    `DGraph(data.discretize(gran))` with `DGDataLoader(batch_unit=gran)` in gcn.py.

    `TGUFData` is a read-only view of the file and has no `discretize()`, so the
    snapshots are built on the fly: snapshot b holds the edges with timestamps in
    [b * rate, (b + 1) * rate), read from the file with `slice_time`. As in
    `DGData.discretize(reduce_op='first')`, repeated (src, dst) pairs inside a
    snapshot keep only their first occurrence, `edge_time` is the snapshot index,
    and empty snapshots are skipped. Only one snapshot is in memory at a time.
    """

    def __init__(self, dg: DGraph, conversion_rate: int) -> None:
        self.dg = dg
        self.rate = conversion_rate

    def __iter__(self) -> Iterator[SimpleNamespace]:
        if self.dg.start_time is None:
            return
        b_first = int(self.dg.start_time) // self.rate
        b_last = int(self.dg.end_time) // self.rate
        for b in range(b_first, b_last + 1):
            snap = self.dg.slice_time(b * self.rate, (b + 1) * self.rate)
            src, dst = snap.edge_src, snap.edge_dst
            if src.numel() == 0:
                continue
            keep = _first_occurrence(src, dst)
            src, dst = src[keep], dst[keep]
            yield SimpleNamespace(
                edge_src=src,
                edge_dst=dst,
                edge_time=torch.full_like(src, b, dtype=torch.int64),
            )


def _first_occurrence(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Indices of the first occurrence of each (src, dst) pair, in original order."""
    key = src.to(torch.int64) * (int(dst.max()) + 1) + dst.to(torch.int64)
    sort_key, sort_idx = torch.sort(key, stable=True)
    is_first = torch.ones_like(sort_key, dtype=torch.bool)
    is_first[1:] = sort_key[1:] != sort_key[:-1]
    return sort_idx[is_first].sort().values


@log_gpu
@log_latency
def train(
    loader: DGDataLoader,
    snapshots_loader: TGUFSnapshots,
    encoder: nn.Module,
    decoder: nn.Module,
    opt: torch.optim.Optimizer,
    conversion_rate: int,
    static_node_x: torch.Tensor,
) -> Tuple[float, torch.Tensor]:
    encoder.train()
    decoder.train()
    total_loss = 0

    snapshots_iterator = iter(snapshots_loader)
    snapshot_batch = next(snapshots_iterator)
    z = encoder(snapshot_batch, static_node_x)
    z = z.detach()

    for batch in tqdm(loader):
        opt.zero_grad()

        pos_out = decoder(z[batch.edge_src], z[batch.edge_dst])
        neg_out = decoder(z[batch.edge_src], z[batch.neg])

        loss = F.binary_cross_entropy_with_logits(pos_out, torch.ones_like(pos_out))
        loss += F.binary_cross_entropy_with_logits(neg_out, torch.zeros_like(neg_out))
        loss.backward()
        opt.step()
        total_loss += float(loss) / batch.edge_src.shape[0]

        # update the model if the prediction batch has moved to next snapshot.
        while (
            batch.edge_time[-1] > (snapshot_batch.edge_time[-1] + 1) * conversion_rate
        ):
            try:
                snapshot_batch = next(snapshots_iterator)
                z = encoder(snapshot_batch, static_node_x)
                z = z.detach()
            except StopIteration:
                pass

    return total_loss, z


@log_gpu
@log_latency
@torch.no_grad()
def eval(
    loader: DGDataLoader,
    snapshots_loader: TGUFSnapshots,
    z: torch.Tensor,
    encoder: nn.Module,
    decoder: nn.Module,
    evaluator: Evaluator,
    conversion_rate: int,
    static_node_x: torch.Tensor,
) -> float:
    encoder.eval()
    decoder.eval()
    perf_list = []

    snapshots_iterator = iter(snapshots_loader)
    snapshot_batch = next(snapshots_iterator)

    for batch in tqdm(loader):
        neg_batch_list = batch.neg_batch_list
        for idx, neg_batch in enumerate(neg_batch_list):
            query_src = batch.edge_src[idx].repeat(len(neg_batch) + 1)
            query_dst = torch.cat([batch.edge_dst[idx].unsqueeze(0), neg_batch])

            y_pred = decoder(z[query_src], z[query_dst]).sigmoid()
            input_dict = {
                'y_pred_pos': y_pred[0],
                'y_pred_neg': y_pred[1:],
                'eval_metric': [METRIC_TGB_LINKPROPPRED],
            }
            perf_list.append(evaluator.eval(input_dict)[METRIC_TGB_LINKPROPPRED])

        # update the model if the prediction batch has moved to next snapshot.
        while (
            batch.edge_time[-1] > (snapshot_batch.edge_time[-1] + 1) * conversion_rate
        ):
            try:
                snapshot_batch = next(snapshots_iterator)
                z = encoder(snapshot_batch, static_node_x)
            except StopIteration:
                pass
    z = z.detach()

    return float(np.mean(perf_list)), z


seed_everything(args.seed)
evaluator = Evaluator(name=args.dataset)

full_data = TGUFData.from_tguf(args.tguf_path, TGB_TIME_DELTAS[args.dataset])
train_data, val_data, test_data = full_data.split()

train_dg = DGraph(train_data, device=args.device)
val_dg = DGraph(val_data, device=args.device)
test_dg = DGraph(test_data, device=args.device)

# Same fallback as gcn.py: random node features when the dataset has none.
# (TGUF graphs are read-only, so they are passed to train/eval explicitly.)
static_node_x = train_dg.static_node_x
if static_node_x is None:
    static_node_x = torch.randn((full_data.num_nodes, args.node_dim), device=args.device)
static_node_x = static_node_x.to(args.device)

snapshot_td = TimeDeltaDG(args.snapshot_time_gran)
conversion_rate = int(snapshot_td.convert(train_dg.time_delta))

dst = train_dg.edge_dst
hm = HookManager(keys=['train', 'val', 'test'])
hm.register(
    'train', RandomNegativeEdgeSamplerHook(low=int(dst.min()), high=int(dst.max()))
)
hm.register('val', TGUFPrecomputedNegativeEdgeSamplerHook())
hm.register('test', TGUFPrecomputedNegativeEdgeSamplerHook())
train_key, val_key, test_key = hm.keys

train_loader = DGDataLoader(train_dg, args.bsize, hook_manager=hm)
val_loader = DGDataLoader(val_dg, args.bsize, hook_manager=hm)
test_loader = DGDataLoader(test_dg, args.bsize, hook_manager=hm)

train_snapshots_loader = TGUFSnapshots(train_dg, conversion_rate)
val_snapshots_loader = TGUFSnapshots(val_dg, conversion_rate)
test_snapshots_loader = TGUFSnapshots(test_dg, conversion_rate)


encoder = GCNEncoder(
    in_channels=static_node_x.shape[1],
    embed_dim=args.embed_dim,
    out_channels=args.embed_dim,
    num_layers=args.n_layers,
    dropout=float(args.dropout),
).to(args.device)
decoder = LinkPredictor(node_dim=args.embed_dim, hidden_dim=args.embed_dim).to(
    args.device
)

hm.validate_requirement(encoder)
opt = torch.optim.Adam(
    set(encoder.parameters()) | set(decoder.parameters()), lr=float(args.lr)
)

best_val = 0.0

for epoch in range(1, args.epochs + 1):
    with hm.activate(train_key):
        loss, z = train(
            train_loader,
            train_snapshots_loader,
            encoder,
            decoder,
            opt,
            conversion_rate,
            static_node_x,
        )

    with hm.activate(val_key):
        val_mrr, z = eval(
            val_loader,
            val_snapshots_loader,
            z,
            encoder,
            decoder,
            evaluator,
            conversion_rate,
            static_node_x,
        )

    log_metric('Loss', loss, epoch=epoch)
    log_metric(f'Validation {METRIC_TGB_LINKPROPPRED}', val_mrr, epoch=epoch)
    if val_mrr > best_val:
        best_val = val_mrr
        with hm.activate(test_key):
            test_mrr, z = eval(
                test_loader,
                test_snapshots_loader,
                z,
                encoder,
                decoder,
                evaluator,
                conversion_rate,
                static_node_x,
            )
        log_metric(f'Test {METRIC_TGB_LINKPROPPRED}', test_mrr, epoch=args.epochs)
