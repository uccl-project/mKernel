"""Run a torch.distributed script with rendezvous through a file instead of a TCP store.

    python bench/sm120/file_store.py <script.py> [args...]

Needs MKERNEL_INIT_METHOD=file://..., RANK and WORLD_SIZE (see run_local.sh).
"""
import os
import runpy
import sys

import torch.distributed as dist

_init = dist.init_process_group


def _file_init(*args, **kwargs):
    kwargs.setdefault("init_method", os.environ["MKERNEL_INIT_METHOD"])
    kwargs.setdefault("rank", int(os.environ["RANK"]))
    kwargs.setdefault("world_size", int(os.environ["WORLD_SIZE"]))
    return _init(*args, **kwargs)


dist.init_process_group = _file_init
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name="__main__")
