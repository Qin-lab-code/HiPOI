import torch

from hipoi.models.hipoi import HiPOI


MODEL_DEFAULTS = {
    "dropout": 0.1,
    "poi_id_features": 0,
    "gcn_depth": 2,
    "tie_poi_weights": False,
    "last_visit_readout": False,
    "history_mode": "none",
    "history_strength": 1.0,
}


def build_model(data, features, present, options):
    settings = {key: options.get(key, default) for key, default in MODEL_DEFAULTS.items()}
    return HiPOI(data, features, present, **settings)


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {device}. Choose cpu, cuda, cuda:N or auto.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable in PyTorch {torch.__version__}.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is unavailable.")
    return device
