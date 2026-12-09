#!/usr/bin/env python3
"""Pre-flight check for one SM120 host: GPUs and PCIe P2P.

    python3 bench/sm120/env_check.py
Prints a short report and exits non-zero if something the kernels need is missing.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "build"))
import mkernel_sm120 as mk  # noqa: E402

problems = []


def read(path, default=""):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


# --- GPUs and P2P -----------------------------------------------------------
import ctypes  # noqa: E402,F401

try:
    import torch
    ngpu = torch.cuda.device_count()
except ImportError:
    ngpu = int(os.environ.get("NGPU", "8"))
info = [mk.probe(d) for d in range(ngpu)]
print(f"GPUs: {ngpu} x {info[0]['name']} (cc {info[0]['cc']}, {info[0]['sms']} SMs, "
      f"smem opt-in {info[0]['smem_optin']} B)")
if not info[0]["cc"].startswith("12."):
    problems.append(f"expected compute capability 12.x (SM120), got {info[0]['cc']}")
print("P2P matrix (1 = cudaDeviceCanAccessPeer):")
for d, i in enumerate(info):
    print(f"  GPU{d}: {''.join(str(x) for x in i['p2p'])}")
    if not all(i["p2p"]):
        problems.append(f"GPU{d} lacks P2P to some local GPU; the SM120 kernels need full "
                        "PCIe P2P inside the node (check BIOS ACS / IOMMU, driver P2P support)")

print(json.dumps({"problems": problems}, ensure_ascii=False))
sys.exit(1 if problems else 0)
