import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data import data_loader
from veomni.data import shared_memory_reclaim as reclaim


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.mark.parametrize(
    "enabled, workers, pin, wrap",
    [(False, 1, True, False), (True, 0, True, False), (True, 1, False, False), (True, 1, True, True)],
)
def test_reclaim_only_wraps_worker_output(monkeypatch, enabled, workers, pin, wrap):
    monkeypatch.setattr(data_loader, "get_parallel_state", lambda: SimpleNamespace(dp_rank=0, dp_size=1, sp_size=1))
    monkeypatch.setattr(reclaim.sys, "platform", "linux")
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.multiprocessing, "get_sharing_strategy", lambda: "file_descriptor")
    load = Mock()
    monkeypatch.setattr(reclaim, "_load_extension", load)
    loader = data_loader.build_native_dataloader(
        dataset=[1, 2],
        micro_batch_size=1,
        global_batch_size=1,
        dataloader_batch_size=1,
        max_seq_len=8,
        train_steps=1,
        collate_fn=list,
        num_workers=workers,
        prefetch_factor=1 if workers else None,
        pin_memory=pin,
        release_shared_memory_gil=enabled,
    )
    assert isinstance(loader._dataloader.collate_fn, reclaim.SharedMemoryReclaimCollator) == wrap
    assert load.call_count == int(wrap)


def test_pin_only_arms_original_tensors(monkeypatch):
    source = torch.arange(4)
    pinned = source.clone()
    batch = reclaim.SharedMemoryReclaimCollator(list)([{"x": (source, "meta")}])
    ext = Mock()
    monkeypatch.setattr(reclaim, "_load_extension", lambda: ext)
    pin = Mock(return_value=pinned)
    monkeypatch.setattr(reclaim, "pin_memory", pin)
    assert batch.pin_memory() is pinned
    pin.assert_called_once_with(batch.payload)
    ext.arm.assert_called_once_with(source)

    pin.side_effect = RuntimeError("pin failure")
    with pytest.raises(RuntimeError, match="pin failure"):
        batch.pin_memory()
    assert ext.arm.call_count == 2


def test_load_failure_keeps_original_collator(monkeypatch):
    monkeypatch.setattr(reclaim.sys, "platform", "linux")
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.multiprocessing, "get_sharing_strategy", lambda: "file_descriptor")
    monkeypatch.setattr("torch.utils.cpp_extension.load", Mock(side_effect=RuntimeError("compiler unavailable")))
    reclaim._load_extension.cache_clear()
    try:
        assert reclaim.wrap_collator(list) is list
    finally:
        reclaim._load_extension.cache_clear()


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("ninja") or not shutil.which("c++"), reason="Linux JIT"
)
def test_reclaim_shared_storage_after_last_view():
    if torch.multiprocessing.get_sharing_strategy() != "file_descriptor":
        pytest.skip("Requires file descriptor sharing")
    ext = reclaim._load_extension()
    assert ext is not None
    assert not ext.arm(torch.ones(1))
    assert not ext.arm(torch.ones(1).share_memory_())

    (batch,) = DataLoader(torch.arange(8).reshape(1, 8), num_workers=1)
    view = batch[0, 2:]
    assert ext.arm(batch)
    assert not ext.arm(view)
    del batch
    assert torch.equal(view, torch.arange(2, 8))
