"""Bounded, in-memory caching for deterministic evaluation features."""

import logging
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


def _auto_budget(device, required_bytes):
    """Limit feature payloads using free memory on the actual evaluation GPU."""
    if device.type != 'cuda':
        return 0
    free, _ = torch.cuda.mem_get_info(device)
    # Leave at least 75% of free memory and at least 1 GiB for other work.
    return max(0, min(required_bytes, free // 4, free - 2**30))


class _AutoFeatureCache(FeatureCache):
    """Size once on first use, after model setup, without an extra data pass."""

    def __init__(self, num_examples):
        super().__init__(0)
        self.num_examples = num_examples
        self.device = None

    def put(self, key, feature):
        if self.device is None:
            self.device = feature.device
            required = self.num_examples * feature.numel() * feature.element_size()
            self.max_bytes = _auto_budget(self.device, required)
            logging.getLogger(__name__).info(
                "Evaluation cache on %s: %d bytes (estimated full size %d)",
                self.device, self.max_bytes, required)
        if feature.device != self.device or not self.max_bytes:
            return
        try:
            super().put(key, feature)
        except torch.cuda.OutOfMemoryError:
            # The GPU may be shared. Only the optional storage copy can fail
            # here, so release it and keep serving the original features.
            self._features.clear()
            self.used_bytes = self.max_bytes = 0
            logging.getLogger(__name__).warning(
                "Disabled the evaluation cache after a CUDA allocation failure")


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
    """Wrap val/test with a shared byte limit, 'auto' on CUDA, or 0 to disable."""
    splits = [name for name in ('val', 'test') if name in datasets]
    if max_bytes == 'auto':
        cache = _AutoFeatureCache(sum(len(datasets[name]) for name in splits))
    else:
        cache = FeatureCache(max_bytes)
        if not max_bytes:
            return datasets
    result = dict(datasets)
    for split in splits:
        result[split] = CachedEvaluationDataset(datasets[split], cache, split)
    return result
