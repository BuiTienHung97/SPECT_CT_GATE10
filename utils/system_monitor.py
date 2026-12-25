"""
Tiện ích giám sát tài nguyên hệ thống (CPU, RAM) theo thời gian thực.
Ưu tiên dùng `psutil`; nếu chưa cài đặt sẽ tự động fallback sang lệnh hệ thống (macOS/Linux).
"""

import os
import subprocess
from typing import Dict


def get_system_resources() -> Dict[str, float]:
    """
    Trả về dictionary gồm:
      - cpu_percent: % CPU đang sử dụng (0..100)
      - cpu_cores: Tổng số CPU logical cores
      - ram_percent: % RAM đang sử dụng (0..100)
      - ram_used_gb: Lượng RAM đã dùng (GB)
      - ram_total_gb: Tổng dung lượng RAM (GB)
    """
    try:
        import psutil  # type: ignore

        cpu_pct = float(psutil.cpu_percent(interval=None))
        cpu_cores = int(psutil.cpu_count(logical=True) or os.cpu_count() or 1)
        vm = psutil.virtual_memory()
        return {
            "cpu_percent": min(100.0, max(0.0, cpu_pct)),
            "cpu_cores": cpu_cores,
            "ram_percent": min(100.0, max(0.0, float(vm.percent))),
            "ram_used_gb": vm.used / (1024 ** 3),
            "ram_total_gb": vm.total / (1024 ** 3),
        }
    except ImportError:
        pass

    # Fallback cho macOS / Linux khi chưa cài psutil
    cpu_cores = int(os.cpu_count() or 1)
    try:
        load_1m = os.getloadavg()[0]
        cpu_pct = min(100.0, max(0.0, (load_1m / cpu_cores) * 100.0))
    except OSError:
        cpu_pct = 0.0

    ram_total_gb = 0.0
    ram_used_gb = 0.0
    ram_pct = 0.0
    try:
        total_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        ram_total_gb = total_bytes / (1024 ** 3)
        vm_out = subprocess.check_output(["vm_stat"], text=True)
        page_size = 4096
        pages = {}
        for line in vm_out.splitlines():
            if "page size of" in line:
                parts = line.split("page size of")[-1].strip().split()
                if parts and parts[0].isdigit():
                    page_size = int(parts[0])
            elif ":" in line:
                k, v = line.split(":", 1)
                v_clean = v.strip().rstrip(".")
                if v_clean.isdigit():
                    pages[k.strip()] = int(v_clean)
        active = pages.get("Pages active", 0)
        wired = pages.get("Pages wired down", 0)
        compressed = pages.get("Pages occupied by compressor", 0)
        used_bytes = (active + wired + compressed) * page_size
        ram_used_gb = used_bytes / (1024 ** 3)
        if ram_total_gb > 0:
            ram_pct = min(100.0, max(0.0, (ram_used_gb / ram_total_gb) * 100.0))
    except Exception:
        pass

    return {
        "cpu_percent": cpu_pct,
        "cpu_cores": cpu_cores,
        "ram_percent": ram_pct,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
    }
