"""Bounded, in-memory caching for deterministic evaluation features."""

import operator

import torch
from torchvision.transforms import Compose

from .datasets import audioDataset
from .modelarchs import WaveToTensor


class FeatureCache:
    """Share a tensor-payload budget across validation and test datasets."""

    def __init__(self, max_bytes):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise TypeError("max_bytes must be an integer")
        if max_bytes < 0:
            raise ValueError("max_bytes must be nonnegative")
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self._features = {}

    def get(self, key):
        feature = self._features.get(key)
        # Callers may modify their batch. Never expose the stored tensor.
        return None if feature is None else feature.clone()

    def put(self, key, feature):
        size = feature.numel() * feature.element_size()
        if (key in self._features or feature.requires_grad
                or size > self.max_bytes - self.used_bytes):
            return
        self._features[key] = feature.detach().clone(
            memory_format=torch.contiguous_format)
        self.used_bytes += size


class CachedEvaluationDataset(torch.utils.data.Dataset):
    """Cache features by index for an immutable, deterministic audio dataset."""

    def __init__(self, dataset, cache, split):
        if (type(dataset) is not audioDataset or dataset.data_by_reference
                or type(dataset.transform) is not Compose
                or len(dataset.transform.transforms) != 1
                or type(dataset.transform.transforms[0]) is not WaveToTensor):
            raise ValueError(
                "Feature caching requires an in-memory audioDataset with only "
                "a deterministic WaveToTensor transform")
        self.dataset = dataset
        self.cache = cache
        self.split = split

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        key = (self.split, index)
        feature = self.cache.get(key)
        if feature is None:
            feature, target = self.dataset[index]
            self.cache.put(key, feature)
        elif self.dataset.y is None:
            target = torch.zeros((2), device=self.dataset.device)
        else:
            target = self.dataset.y[index]
        return feature, target


def cache_evaluation_datasets(datasets, max_bytes):
    """Wrap only val/test. A zero budget leaves the original datasets intact."""
    cache = FeatureCache(max_bytes)
    if not max_bytes:
        return datasets
    result = dict(datasets)
    for split in ("val", "test"):
        if split in result:
            result[split] = CachedEvaluationDataset(result[split], cache, split)
    return result
