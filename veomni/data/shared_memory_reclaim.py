# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Allow training to continue while the pinning thread unmaps worker tensors."""

import sys
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path

import torch
from torch.utils.data._utils.pin_memory import pin_memory

from ..utils import logging


logger = logging.get_logger(__name__)


@cache
def _load_extension():
    # cpp_extension serializes builds in the shared cache. Load before starting workers.
    try:
        from torch.utils.cpp_extension import load

        return load(
            name="veomni_shared_memory_reclaim",
            sources=[str(Path(__file__).with_name("csrc") / "shared_memory_reclaim.cpp")],
            with_cuda=False,
        )
    except Exception as exc:
        logger.warning("Could not load the shared memory extension. Using default DataLoader pinning. %s", exc)
        return None


def _arm_tensors(obj, arm: Callable) -> None:
    if isinstance(obj, torch.Tensor):
        arm(obj)
    elif isinstance(obj, Mapping):
        for value in obj.values():
            _arm_tensors(value, arm)
    elif isinstance(obj, (tuple, list)):
        for value in obj:
            _arm_tensors(value, arm)


class ReclaimableBatch:
    """PyTorch calls pin_memory on this wrapper in the consumer process."""

    __slots__ = ("payload",)

    def __init__(self, payload):
        self.payload = payload

    def pin_memory(self):
        try:
            return pin_memory(self.payload)
        finally:
            # Only change the original worker storage. Views may outlive this batch.
            _arm_tensors(self.payload, _load_extension().arm)


class SharedMemoryReclaimCollator:
    def __init__(self, collate_fn: Callable):
        self.collate_fn = collate_fn

    def __call__(self, items):
        return ReclaimableBatch(self.collate_fn(items))


def wrap_collator(collate_fn: Callable) -> Callable:
    if sys.platform != "linux" or not torch.accelerator.is_available():
        return collate_fn
    if torch.multiprocessing.get_sharing_strategy() != "file_descriptor" or _load_extension() is None:
        return collate_fn
    logger.info_rank0("Releasing the GIL when unmapping shared DataLoader tensors.")
    return SharedMemoryReclaimCollator(collate_fn)
