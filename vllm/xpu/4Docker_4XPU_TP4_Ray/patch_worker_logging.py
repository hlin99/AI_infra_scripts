"""Inject a device-binding log line into the installed vLLM XPU worker.

Confirms each Ray worker really sits on a distinct physical XPU when the TP
group is spread over isolated containers.
"""

import glob

MARK = "XPU BIND"
OLD = "            torch.accelerator.empty_cache()\n"
NEW = OLD + """            import socket as _sk
            _p = torch.xpu.get_device_properties(self.local_rank)
            _free, _total = torch.xpu.mem_get_info(self.local_rank)
            logger.info(
                "XPU BIND host=%s rank=%s local_rank=%s device=%s uuid=%s "
                "free=%.2fGiB total=%.2fGiB visible=%d",
                _sk.gethostname(), self.rank, self.local_rank, self.device,
                _p.uuid, _free / 2**30, _total / 2**30,
                torch.xpu.device_count())
"""

for path in glob.glob("/opt/venv/lib/python*/site-packages/vllm/v1/worker/xpu_worker.py"):
    src = open(path).read()
    if MARK in src:
        print(f"  {path}: already patched")
        continue
    if OLD not in src:
        print(f"  {path}: anchor not found, skipped")
        continue
    open(path, "w").write(src.replace(OLD, NEW, 1))
    print(f"  {path}: patched with XPU BIND logging")
