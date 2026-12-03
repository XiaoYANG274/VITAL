import random
from collections import defaultdict

from torch.utils.data import Sampler


class BalancedDomainSampler(Sampler[int]):
    """Sample every source domain equally, with replacement for smaller domains."""

    def __init__(self, domain_ids, seed: int = 42):
        self.seed = int(seed)
        self.epoch = 0
        grouped = defaultdict(list)
        for index, domain_id in enumerate(domain_ids):
            grouped[int(domain_id)].append(index)
        if not grouped:
            raise ValueError("BalancedDomainSampler requires at least one sample")
        self.groups = dict(sorted(grouped.items()))
        self.samples_per_domain = max(map(len, self.groups.values()))

    def __len__(self):
        return self.samples_per_domain * len(self.groups)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = []
        for rows in self.groups.values():
            if len(rows) >= self.samples_per_domain:
                selected = rng.sample(rows, self.samples_per_domain)
            else:
                selected = [rows[rng.randrange(len(rows))] for _ in range(self.samples_per_domain)]
            indices.extend(selected)
        rng.shuffle(indices)
        return iter(indices)
