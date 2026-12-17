"""Process-group setup shared by training and CPU distributed regressions."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any

import torch.distributed as dist

LOGGER = logging.getLogger(__name__)


@contextmanager
def process_group_scope():
    """Release a group created in this scope, including when setup or training fails.

    A caller-owned group remains the caller's responsibility. Teardown adds no
    collective: a failed rank must not enter another barrier during cleanup.
    """
    initialized_before = dist.is_initialized()
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        if not initialized_before and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                if succeeded:
                    raise
                LOGGER.exception("Process-group cleanup failed while handling the original error")


def init_process_group(backend: str, **kwargs: Any) -> None:
    # 创建组前导入集合通信函数，避免默认参数持有组及其工作线程。
    # Import collectives before creation so defaults never retain a live Gloo group.
    if backend == "gloo":
        import torch.distributed.nn.functional  # noqa: F401

    dist.init_process_group(backend, **kwargs)
