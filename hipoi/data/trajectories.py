import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch


@dataclass(frozen=True)
class Session:
    trajectory_id: str
    pois: tuple[int, ...]
    hours: tuple[float, ...]
    coarse: tuple[tuple[int, ...], ...]
    target: int
    user_id: str = ""
    observed_start: datetime | None = None
    observed_end: datetime | None = None


@dataclass
class CityData:
    train: list[Session]
    val: list[Session]
    poi_ids: tuple[str, ...]
    coordinates: torch.Tensor
    categories: torch.Tensor
    node_features: torch.Tensor
    incoming: torch.Tensor
    outgoing: torch.Tensor


def read_keyed_json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as source:
        try:
            return json.load(source)
        except json.JSONDecodeError:
            source.seek(0)
            items = {}
            for line in source:
                if line.strip():
                    items.update(json.loads(line))
            return items


def coarse_groups(value, length: int) -> tuple[tuple[int, ...], ...]:
    raw = json.loads(value) if isinstance(value, str) else value
    if not isinstance(raw, list):
        raise ValueError("Expected a list of coarse groups")
    groups = []
    for group in raw:
        if not isinstance(group, list) or any(
            type(index) is not int or not 0 <= index < length for index in group
        ):
            raise ValueError("Invalid coarse group positions")
        if group:
            groups.append(tuple(sorted(set(group))))
    covered = {index for group in groups for index in group}
    groups.extend((index,) for index in range(length) if index not in covered)
    return tuple(groups)


@dataclass(frozen=True)
class CityPaths:
    dataset: Path
    intentions: Path
    city: str

    def csv(self, split):
        return self.dataset / self.city / f"{self.city}_{split}.csv"

    @property
    def catalog(self):
        return self.dataset / self.city / f"{self.city}_POI.csv"

    @property
    def vectors(self):
        return self.dataset / self.city / f"{self.city}_poi_vectors.npz"

    def cache(self, split):
        directory = self.intentions / self.city
        if any((directory / name).is_dir() for name in ("train", "val", "test")):
            directory = directory / split
        return (
            read_keyed_json(directory / f"{self.city}_output.json"),
            read_keyed_json(directory / f"{self.city}_trajinfo.json"),
        )


def read_sessions(paths, split, poi_index):
    path = paths.csv(split)
    groups, cached_prefixes = paths.cache(split)
    minimum_visits = 2 if split == "train" else 3
    trajectories = defaultdict(list)
    users = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            trajectory_id = row["traj_id"]
            trajectories[trajectory_id].append((row["POI_id"], row["local_time"]))
            users[trajectory_id] = row.get("user_id", trajectory_id.split("_")[0])

    sessions = []
    counts = Counter()
    for trajectory_id, visits in trajectories.items():
        if len(visits) < minimum_visits:
            counts["short"] += 1
            continue
        visits.sort(key=lambda visit: datetime.fromisoformat(visit[1]))
        prefix = visits[:-1]
        timestamps = [datetime.fromisoformat(visit[1]) for visit in prefix]
        if len(prefix) == 1:
            coarse = ((0,),)
        else:
            cached = cached_prefixes.get(trajectory_id)
            if cached is None or trajectory_id not in groups:
                counts["no_cache"] += 1
                continue
            if (tuple(visit[0] for visit in prefix) != tuple(cached["poi_ids"])
                    or tuple(timestamps) != tuple(map(datetime.fromisoformat, cached["time_feature"]))):
                counts["prefix_mismatch"] += 1
                continue
        try:
            if len(prefix) > 1:
                coarse = coarse_groups(groups[trajectory_id], len(prefix))
            pois = tuple(poi_index[poi] for poi, _ in prefix)
            target = poi_index[visits[-1][0]]
        except (KeyError, ValueError, TypeError):
            counts["invalid_cache_or_poi"] += 1
            continue
        hours = tuple((stamp - timestamps[0]).total_seconds() / 3600 for stamp in timestamps)
        sessions.append(Session(trajectory_id, pois, hours, coarse, target,
                                users[trajectory_id], timestamps[0], timestamps[-1]))
        counts["direct_group" if len(prefix) == 1 else "matched"] += 1
    print(f"{path.stem}: {dict(counts)}", flush=True)
    return sessions


def transition_graphs(prefixes, num_pois: int):
    outgoing = Counter()
    incoming = Counter()
    frequencies = Counter()
    for pois in prefixes:
        frequencies.update(pois)
        for previous, following in zip(pois, pois[1:]):
            outgoing[previous, following] += 1
            incoming[following, previous] += 1

    def normalized(edges):
        edges = edges.copy()
        edges.update((poi, poi) for poi in range(num_pois))
        row_sum = Counter()
        for (source, _), weight in edges.items():
            row_sum[source] += weight
        indices = torch.tensor(list(edges), dtype=torch.long).T.contiguous()
        weights = torch.tensor([weight / row_sum[source] for (source, _), weight in edges.items()])
        return torch.sparse_coo_tensor(indices, weights, (num_pois, num_pois)).coalesce()

    print(f"Train prefix transitions: {outgoing.total()} ({len(outgoing)} directed pairs)", flush=True)
    counts = torch.tensor([frequencies[poi] for poi in range(num_pois)], dtype=torch.float)
    return counts, normalized(incoming), normalized(outgoing)


def load_city(paths: CityPaths) -> CityData:
    with paths.catalog.open(encoding="utf-8-sig", newline="") as source:
        catalog = {row["POI_id"]: row for row in csv.DictReader(source)}
    poi_ids = tuple(sorted(catalog))
    poi_index = {poi: index for index, poi in enumerate(poi_ids)}
    category_index = {
        code: index for index, code in enumerate(sorted({row["POI_catid"] for row in catalog.values()}))
    }
    coordinates = torch.tensor(
        [(float(catalog[poi]["latitude"]), float(catalog[poi]["longitude"])) for poi in poi_ids],
        dtype=torch.float64,
    )
    categories = torch.tensor([category_index[catalog[poi]["POI_catid"]] for poi in poi_ids])
    train = read_sessions(paths, "train", poi_index)
    val = read_sessions(paths, "val", poi_index)
    if not train or not val:
        raise ValueError("No compatible training or validation prefixes")
    print(f"Transition graph uses {len(train)} training prefixes", flush=True)
    counts, incoming, outgoing = transition_graphs((session.pois for session in train), len(poi_ids))
    centered = coordinates - coordinates.mean(dim=0)
    coordinates_features = centered / centered.std(dim=0, correction=0).clamp_min(1e-6)
    node_features = torch.cat(
        (counts.log1p().unsqueeze(1), coordinates_features.float(),
         torch.nn.functional.one_hot(categories, len(category_index)).float()), dim=1,
    )
    return CityData(train, val, poi_ids, coordinates, categories, node_features, incoming, outgoing)
