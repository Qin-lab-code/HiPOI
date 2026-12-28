import torch


def target_ranks(scores, targets):
    candidate_order = scores.argsort(dim=-1, descending=True, stable=True)
    return candidate_order.eq(targets[:, None]).long().argmax(dim=-1).cpu() + 1


def ranking_metrics(ranks):
    size = len(ranks)
    hits = {k: (ranks <= k).sum().item() for k in (1, 5, 10, 20)}
    mrr = ranks.float().reciprocal().mean().item()
    formatted = ", ".join([f"Acc@{k}={count / size:.4f} ({count}/{size})"
                           for k, count in hits.items()] + [f"MRR={mrr:.4f}"])
    return hits, mrr, formatted
