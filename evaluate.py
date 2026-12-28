import argparse
import math
from pathlib import Path

import torch

from hipoi.data.modalities import modality_tensors
from hipoi.data.trajectories import CityPaths, load_city, read_sessions
from hipoi.utils.metrics import ranking_metrics, target_ranks
from hipoi.utils.runtime import build_model, resolve_device
from hipoi.data.history import CandidateHistory
from hipoi.models.intent_tree import build_trees


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a saved HiPOI checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--intentions", type=Path)
    parser.add_argument("--city")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--history-strength", type=float, action="append",
                        help="Evaluate this history multiplier. Repeat to compare several strengths.")
    parser.add_argument("--include-history-only", action="store_true")
    args = parser.parse_args()
    if args.history_strength and any(not math.isfinite(w) or w < 0 for w in args.history_strength):
        parser.error("History strengths must be finite and nonnegative")
    return args


def run(args):
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    catalog = Path(config["poi_csv"]) if "poi_csv" in config else None
    city = args.city or config.get("city") or catalog.parent.name
    dataset = args.dataset or Path(config.get("dataset") or catalog.parents[1])
    intentions = args.intentions or Path(config.get("intentions") or Path(config["groups_json"]).parents[1])
    paths = CityPaths(dataset, intentions, city)
    data = load_city(paths)
    if tuple(checkpoint["poi_ids"]) != data.poi_ids or not torch.equal(
        checkpoint["poi_categories"], data.categories
    ):
        raise ValueError("The POI or category index differs from the checkpoint")
    split = paths.csv(args.split)
    evaluation = data.val if args.split == "val" else read_sessions(
        paths, "test", {poi: index for index, poi in enumerate(data.poi_ids)}
    )
    if not evaluation:
        raise ValueError("No compatible evaluation prefixes")

    features, present = modality_tensors(
        data.poi_ids, {poi for session in evaluation for poi in session.pois},
        paths.vectors,
    )
    mode = config.get("history_mode", "none")
    if mode == "none" and (args.history_strength is not None or args.include_history_only):
        raise ValueError("The checkpoint has no historical preference head")
    model = build_model(data, features, present, config).to(device)
    state = checkpoint["model"]
    if mode != "none":
        state.setdefault("history_weights", model.history_weights.detach().cpu())
    model.load_state_dict(state)
    model.eval()

    profile = CandidateHistory(paths.csv("train"), data.poi_ids, evaluation) if mode != "none" else None
    strengths = args.history_strength or ([model.history_strength] if profile is not None else [0.0])
    strengths = list(dict.fromkeys(strengths))
    choices = {f"history_strength={value:g}" if profile is not None else "HiPOI": []
               for value in strengths}
    history_label = "history_branch" if mode == "learned" else "history_only"
    if args.include_history_only:
        choices[history_label] = []
    with torch.inference_mode():
        trees = build_trees(evaluation, model.refresh_semantic_ids())
        batch_size = config["batch_size"]
        for start in range(0, len(evaluation), batch_size):
            stop = start + batch_size
            sessions = evaluation[start:stop]
            inputs = profile.batch(sessions, device) if profile is not None else None
            neural, _, history = model.score_components(sessions, trees[start:stop], inputs)
            target = torch.tensor([session.target for session in sessions], device=device)
            for value in strengths:
                if history is None:
                    choices["HiPOI"].append(target_ranks(neural, target))
                else:
                    choices[f"history_strength={value:g}"].append(target_ranks(neural + value * history, target))
            if args.include_history_only:
                choices[history_label].append(target_ranks(history, target))

    print(f"Checkpoint={args.checkpoint}, epoch={checkpoint['epoch']}, split={split}, "
          f"trajectories={len(evaluation)}", flush=True)
    for name, batches in choices.items():
        _, _, metrics = ranking_metrics(torch.cat(batches))
        print(f"{name}: {metrics}", flush=True)


if __name__ == "__main__":
    run(parse_args())
