import os
import tempfile
from pathlib import Path

import torch


def save_checkpoint(path, model, optimizer, data, args, epoch, hits_at_one, mrr):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "poi_ids": data.poi_ids,
        "poi_categories": data.categories,
        "config": {name: str(value.resolve()) if isinstance(value, Path) else value
                   for name, value in vars(args).items()},
        "validation": {"acc1_hits": hits_at_one, "mrr": mrr},
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
