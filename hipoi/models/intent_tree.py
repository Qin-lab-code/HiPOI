import torch


def partition(groups, codes, weights, threshold):
    subgroups, parents = [], []
    for parent, group in enumerate(groups):
        unassigned = list(group)
        while unassigned:
            seed, *others = unassigned
            seed_code = codes[seed]
            members, pending = [seed], []
            for index in others:
                similarity = sum(
                    weight for weight, left, right in zip(weights, seed_code, codes[index], strict=True)
                    if left >= 0 and left == right
                )
                if similarity + 1e-12 >= threshold:
                    members.append(index)
                else:
                    pending.append(index)
            subgroups.append(members)
            parents.append(parent)
            unassigned = pending
    return subgroups, parents


def build_trees(sessions, semantic_ids):
    codes_by_poi = semantic_ids.tolist()
    return [
        partition(session.coarse, [codes_by_poi[poi] for poi in session.pois],
                  weights=(0.4, 0.3, 0.2, 0.1), threshold=0.7)
        for session in sessions
    ]


def padded_tree_batch(sessions, trees, device):
    count = len(sessions)
    leaf_size = max(len(session.pois) for session in sessions)
    sub_size = max(len(subgroups) for subgroups, _ in trees)
    coarse_size = max(len(session.coarse) for session in sessions)
    poi = torch.zeros(count, leaf_size, dtype=torch.long)
    hours = torch.zeros(count, leaf_size)
    leaf_mask = torch.zeros(count, leaf_size, dtype=torch.bool)
    sub_mask = torch.zeros(count, sub_size, dtype=torch.bool)
    coarse_mask = torch.zeros(count, coarse_size, dtype=torch.bool)
    poi_to_sub = torch.zeros(count, sub_size, leaf_size)
    sub_to_coarse = torch.zeros(count, coarse_size, sub_size)
    for row, (session, (subgroups, parents)) in enumerate(zip(sessions, trees, strict=True)):
        visits = len(session.pois)
        poi[row, :visits] = torch.tensor(session.pois)
        hours[row, :visits] = torch.tensor(session.hours)
        leaf_mask[row, :visits] = True
        sub_mask[row, :len(subgroups)] = True
        coarse_mask[row, :len(session.coarse)] = True
        for sub, (members, parent) in enumerate(zip(subgroups, parents, strict=True)):
            poi_to_sub[row, sub, members] = 1 / len(members)
            sub_to_coarse[row, parent, sub] = 1
    sub_to_coarse /= sub_to_coarse.sum(dim=-1, keepdim=True).clamp_min(1)
    return tuple(tensor.to(device) for tensor in
                 (poi, hours, leaf_mask,
                  sub_mask, coarse_mask, poi_to_sub, sub_to_coarse))
