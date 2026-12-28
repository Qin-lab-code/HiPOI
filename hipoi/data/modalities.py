import numpy as np
import torch


def modality_tensors(poi_ids, active_indices, table_path):
    with np.load(table_path, allow_pickle=False) as table:
        ids = table["poi_ids"]
        features = table["features"]
        present = table["present"]

    if ids.ndim != 1 or ids.dtype.kind != "U" or tuple(ids) != tuple(poi_ids):
        raise ValueError(f"POI index does not match the catalog: {table_path}")
    if features.ndim != 3 or features.shape[:2] != (len(ids), 3) or not features.shape[2]:
        raise ValueError("Expected features of shape [num_pois, 3, embedding_dim]")
    if features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError("Expected finite float32 POI vectors")
    if present.shape != features.shape[:2] or present.dtype != np.bool_:
        raise ValueError("Expected a boolean availability mask of shape [num_pois, 3]")

    active = np.zeros(len(ids), dtype=bool)
    active[sorted(active_indices)] = True
    present &= active[:, None]
    if not present.any():
        raise ValueError("No modality embeddings for the selected prefixes")
    features[~present] = 0
    print(f"Active POIs: {len(active_indices)}; available review/image/description: "
          f"{present.sum(axis=0).tolist()}", flush=True)
    return torch.from_numpy(features), torch.from_numpy(present)
