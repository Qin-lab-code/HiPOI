import argparse
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from hipoi.data.modalities import modality_tensors
from hipoi.data.trajectories import CityPaths, load_city
from hipoi.utils.checkpoint import save_checkpoint
from hipoi.utils.metrics import ranking_metrics, target_ranks
from hipoi.utils.runtime import build_model, resolve_device
from hipoi.data.history import CandidateHistory
from hipoi.models.intent_tree import build_trees


def keep_samples(batch):
    return batch


def targets(model, sessions):
    pois = torch.tensor([session.target for session in sessions], device=model.categories.device)
    return pois, model.categories[pois]


def verify_graph(graph):
    row_sums = torch.sparse.sum(graph, dim=1).to_dense()
    torch.testing.assert_close(row_sums, torch.ones_like(row_sums))
    if not torch.isfinite(graph.values()).all():
        raise RuntimeError("Non-finite transition weights")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(args):
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    random = torch.Generator().manual_seed(args.seed)
    paths = CityPaths(args.dataset, args.intentions, args.city)
    data = load_city(paths)
    verify_graph(data.incoming)
    verify_graph(data.outgoing)
    train, val = data.train, data.val
    history = None
    if args.history_mode != "none":
        history = CandidateHistory(paths.csv("train"), data.poi_ids, train + val)
        print(f"Causal training-history features: {len(history.features)} prefixes", flush=True)
    active_pois = {poi for session in train + val for poi in session.pois}
    features, present = modality_tensors(
        data.poi_ids, active_pois, paths.vectors,
    )
    model = build_model(data, features, present, vars(args)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"PyTorch {torch.__version__}, device={device} ({label}), candidates={len(data.poi_ids)}, "
          f"train={len(train)}, val={len(val)}, batch size={args.batch_size}", flush=True)
    best_score = (-1, -1.0)
    for epoch in range(1, args.epochs + 1):
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        model.train()
        ids = model.refresh_semantic_ids()
        train_trees = build_trees(train, ids)
        loader = DataLoader(list(zip(train, train_trees, strict=True)), batch_size=args.batch_size,
                            shuffle=True, generator=random, collate_fn=keep_samples)
        for batch in loader:
            sessions, trees = zip(*batch, strict=True)
            optimizer.zero_grad(set_to_none=True)
            candidates = history.batch(sessions, device) if history is not None else None
            scores, category_scores = model(sessions, trees, candidates)
            poi_target, category_target = targets(model, sessions)
            poi_loss = F.cross_entropy(scores, poi_target)
            category_loss = F.cross_entropy(category_scores, category_target)
            rq_loss = model.rq_loss(sessions)
            recommendation = poi_loss + args.lambda_cat * category_loss
            loss = recommendation + args.lambda_rq * rq_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()

        sync(device)
        trained = perf_counter()
        model.eval()
        validation_ranks = []
        validation_loss = torch.zeros((), device=device)
        with torch.inference_mode():
            ids = model.refresh_semantic_ids()
            val_trees = build_trees(val, ids)
            val_loader = DataLoader(list(zip(val, val_trees, strict=True)), batch_size=args.batch_size,
                                    collate_fn=keep_samples)
            for batch in val_loader:
                sessions, trees = zip(*batch, strict=True)
                candidates = history.batch(sessions, device) if history is not None else None
                scores, category_scores = model(sessions, trees, candidates)
                poi_target, category_target = targets(model, sessions)
                loss = F.cross_entropy(scores, poi_target) + args.lambda_cat * F.cross_entropy(
                    category_scores, category_target
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite validation loss")
                validation_loss += loss * len(sessions)
                validation_ranks.append(target_ranks(scores, poi_target))
        sync(device)
        finished = perf_counter()
        print(f"Epoch {epoch}: validation forward passed on {len(val)} trajectories; "
              f"train {trained - started:.3f}s, validation {finished - trained:.3f}s", flush=True)
        hits, mrr, metrics = ranking_metrics(torch.cat(validation_ranks))
        print("Validation ranking: " + metrics, flush=True)
        print(f"Validation recommendation loss: {validation_loss.item() / len(val):.4f}", flush=True)
        score = (hits[1], mrr)
        if args.checkpoint is not None and score > best_score:
            save_checkpoint(args.checkpoint, model, optimizer, data, args, epoch, *score)
            best_score = score
            print(f"Saved best Acc@1 checkpoint (epoch {epoch}): {args.checkpoint}", flush=True)
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(device) / 1024 ** 2
            print(f"Peak CUDA tensor memory: {peak:.1f} MiB", flush=True)


def parse_args():
    workspace = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train HiPOI on cached next-POI trajectories.")
    data_options = parser.add_argument_group("data paths and preprocessing")
    optimization = parser.add_argument_group("training and checkpointing")
    architecture = parser.add_argument_group("model settings")
    extensions = parser.add_argument_group("personalization and readout")
    data_options.add_argument("--dataset", type=Path, default=workspace / "dataset")
    data_options.add_argument("--intentions", type=Path, default=workspace / "dataprocess" / "output")
    data_options.add_argument("--city", default="PHO", help="Default subdirectory and filename prefix")
    optimization.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    optimization.add_argument("--epochs", type=int, default=200)
    optimization.add_argument("--batch-size", type=int, default=32)
    optimization.add_argument("--seed", type=int, default=42)
    extensions.add_argument("--poi-id-features", type=int, default=0,
                        help="Width of trainable POI identity features at the GCN input")
    architecture.add_argument("--gcn-depth", type=int, choices=(1, 2, 3, 4), default=2)
    extensions.add_argument("--tie-poi-weights", action="store_true",
                        help="Share 128-D POI ID embeddings with the POI MLP output weights")
    architecture.add_argument("--dropout", type=float, default=0.1)
    extensions.add_argument("--last-visit-readout", action="store_true",
                        help="Gate the trajectory representation with the contextualized final visit")
    extensions.add_argument("--history-mode", choices=("none", "fixed", "learned"), default="none",
                        help="Use a causal historical POI preference score alongside HiPOI")
    extensions.add_argument("--history-strength", type=float, default=1.0)
    paper_weights = (0.2, 0.4, 0.6, 0.8, 1.0)
    architecture.add_argument("--lambda-cat", type=float, choices=paper_weights, default=0.8)
    architecture.add_argument("--lambda-rq", type=float, choices=paper_weights, default=0.4)
    optimization.add_argument("--checkpoint", type=Path,
                        help="Save the model with the highest validation Acc@1, using MRR to break ties")
    args = parser.parse_args()
    if args.poi_id_features < 0 or not 0 <= args.dropout < 1:
        parser.error("POI identity feature width must be nonnegative and dropout must be in [0, 1).")
    if not math.isfinite(args.history_strength) or args.history_strength <= 0:
        parser.error("--history-strength must be finite and positive")
    if args.tie_poi_weights and args.poi_id_features != 128:
        parser.error("--tie-poi-weights requires --poi-id-features 128")
    if args.checkpoint is not None and args.checkpoint.exists():
        parser.error(f"Checkpoint already exists: {args.checkpoint}")
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")
    return args


if __name__ == "__main__":
    run(parse_args())
