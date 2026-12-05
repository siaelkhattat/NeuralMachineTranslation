"""Models for Phase 4, using end-exclusive spans and Marian vocabulary IDs."""

import torch
from torch import nn
from torch.nn import functional as F


class BinaryTreeLSTM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gates = nn.Linear(2 * width, 5 * width)

    def forward(self, left, right):
        left_h, left_c = left
        right_h, right_c = right
        i, fl, fr, o, u = self.gates(torch.cat((left_h, right_h), -1)).chunk(5, -1)
        c = i.sigmoid() * u.tanh() + fl.sigmoid() * left_c + fr.sigmoid() * right_c
        return o.sigmoid() * c.tanh(), c


class LatentParser(nn.Module):
    """Adjacent straight-through merges during training, greedy merges for export."""

    def __init__(self, embedding_width, width):
        super().__init__()
        self.leaf = nn.Linear(embedding_width, 2 * width)
        self.english = nn.Linear(embedding_width, width)
        self.merge = BinaryTreeLSTM(width)
        self.priority = nn.Linear(width, 1, bias=False)

    def forward(self, words, lengths, temperature=1.0, record=False):
        h, c = self.leaf(words).tanh().chunk(2, -1)
        actions = []
        for step in range(words.shape[1] - 1):
            slot = torch.arange(h.shape[1] - 1, device=h.device)
            active = lengths - step > 1
            valid = (slot[None] < lengths[:, None] - step - 1) | (
                ~active[:, None] & (slot[None] == 0)
            )
            pair_h, pair_c = self.merge((h[:, :-1], c[:, :-1]), (h[:, 1:], c[:, 1:]))
            logits = self.priority(pair_h).squeeze(-1).float().masked_fill(~valid, -1e9)
            if self.training:
                pick = F.gumbel_softmax(logits, tau=temperature, hard=True)
            else:
                selected = logits.argmax(1)
                pick = F.one_hot(selected, logits.shape[1]).float()
                if record:
                    actions.append(selected)
            after = pick.cumsum(1)
            before = 1 - after

            def compact(values, merged):
                next_values = (before[..., None] * values[:, :-1]
                               + pick[..., None] * merged
                               + (after - pick)[..., None] * values[:, 1:])
                return torch.where(active[:, None, None], next_values, values[:, :-1])

            h, c = compact(h, pair_h), compact(c, pair_c)
        return h[:, 0], actions


def recover_trees(lengths, actions):
    trees = [{(i, i + 1): None for i in range(n)} for n in lengths]
    frontier = [list(tree) for tree in trees]
    if actions:
        for step, choices in enumerate(torch.stack(actions).cpu().tolist()):
            for row, choice in enumerate(choices):
                if step >= lengths[row] - 1:
                    continue
                left, right = frontier[row][choice:choice + 2]
                span = (left[0], right[1])
                trees[row][span] = left[1]
                frontier[row][choice:choice + 2] = [span]
    return trees


def tree_plan(requests, layouts, vectors):
    """Index only the leaves and merges needed by the requested spans."""
    leaves, levels = {}, []
    nodes = {}

    def visit(row, a, b):
        key = (row, a, b)
        if key in nodes:
            return nodes[key]
        assert 0 <= a < b <= len(vectors[row]), key
        if b == a + 1:
            node = (0, leaves.setdefault((row, a), len(leaves)))
        else:
            middle = layouts[row].get((a, b), (a + b + 1) // 2)
            left, right = visit(row, a, middle), visit(row, middle, b)
            depth = max(left[0], right[0]) + 1
            while len(levels) < depth:
                levels.append([])
            tier = levels[depth - 1]
            node = (depth, len(tier))
            tier.append((left, right))
        nodes[key] = node
        return node

    roots = [[visit(row, a, b) for a, b in spans] for row, spans in requests]
    offsets = [0]
    for count in [len(leaves)] + [len(tier) for tier in levels]:
        offsets.append(offsets[-1] + count)

    def index(node):
        return offsets[node[0]] + node[1]

    children = [[(index(left), index(right)) for left, right in tier] for tier in levels]
    return list(leaves), children, [[index(root) for root in group] for group in roots]


class ConstituentEncoder(nn.Module):
    def __init__(self, embedding_width, width):
        super().__init__()
        self.leaf = nn.Linear(embedding_width, 2 * width)
        self.merge = BinaryTreeLSTM(width)

    def forward(self, vectors, requests, layouts):
        leaves, levels, roots = tree_plan(requests, layouts, vectors)
        # Gather each sentence just once even when it appears in many candidate slots.
        rows = list(dict.fromkeys(row for row, _ in leaves))
        starts, offset = {}, 0
        for row in rows:
            starts[row] = offset
            offset += len(vectors[row])
        device = vectors[rows[0]].device
        flat = torch.cat([vectors[row] for row in rows])
        leaf_ids = torch.tensor([starts[row] + pos for row, pos in leaves], device=device)
        h, c = self.leaf(flat[leaf_ids]).tanh().chunk(2, -1)
        for tier in levels:
            left, right = torch.tensor(tier, device=device).unbind(1)
            new_h, new_c = self.merge((h[left], c[left]), (h[right], c[right]))
            h, c = torch.cat((h, new_h)), torch.cat((c, new_c))
        width = max(map(len, roots))
        indexes = torch.tensor([group + [0] * (width - len(group)) for group in roots],
                               device=device)
        sizes = torch.tensor(list(map(len, roots)), device=device)
        mask = torch.arange(width, device=device)[None] < sizes[:, None]
        return h[indexes], mask


class Discriminator(nn.Module):
    def __init__(self, embedding_width, width):
        super().__init__()
        self.source = ConstituentEncoder(embedding_width, width)
        self.target = ConstituentEncoder(embedding_width, width)

    def scores(self, src, src_mask, tgt, tgt_mask, task):
        batch, pieces, width = src.shape
        if task == "constituent":
            return torch.einsum("bd,bkd->bk", src[:, 0], tgt[:, 0].reshape(batch, -1, width))
        tgt = tgt.reshape(batch, -1, tgt.shape[1], width)
        tgt_mask = tgt_mask.reshape(batch, tgt.shape[1], -1)
        dots = torch.einsum("bid,bkjd->bkij", src, tgt)
        best = dots.masked_fill(~tgt_mask[:, :, None, :], -torch.inf).amax(-1)
        return (best * src_mask[:, None]).sum(-1) / src_mask.sum(-1)[:, None]


def npair_loss(scores):
    return F.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=scores.device))


def rank_metrics(scores):
    positive = scores[:, :1]
    greater = (scores[:, 1:] > positive).sum(1)
    tied = (scores[:, 1:] == positive).sum(1)
    return 1 + greater + tied.float() / 2, (greater == 0).float() / (1 + tied)
