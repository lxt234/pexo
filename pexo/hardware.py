"""Cross-platform GPU & device profiler for Linux and Android.

Detects:
- Nvidia GPUs via `nvidia-smi` (CUDA / Vulkan / OpenCL)
- AMD GPUs via `rocm-smi` and `/sys/class/drm` (ROCm / HIP / Vulkan / OpenCL)
- Intel GPUs via `/sys/class/drm` and `lspci` (SYCL / oneAPI / OpenCL / Vulkan)
- Android mobile GPUs (Qualcomm Adreno, ARM Mali, Samsung Xclipse) via `getprop`,
  `vulkaninfo`, and unified RAM from `/proc/meminfo`
- Universal Vulkan devices via `vulkaninfo --summary`
- Universal OpenCL devices via `clinfo`
- CPU & system RAM fallback everywhere (zero external dependencies)
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import socket
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

MB = 1024 * 1024
GB = 1024 * MB


@dataclass
class GpuDevice:
    """Represents a single physical GPU or compute accelerator."""

    id: str
    name: str
    vendor: str  # nvidia, amd, intel, qualcomm, arm, samsung, apple, unknown
    backend: str  # cuda, rocm, sycl, vulkan, opencl, cpu
    memory_total_bytes: int
    memory_free_bytes: int
    pci_bus_id: Optional[str] = None
    driver: Optional[str] = None
    is_integrated: bool = False
    compute_capability: Optional[str] = None
    supported_backends: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GpuDevice":
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            vendor=str(data.get("vendor", "unknown")),
            backend=str(data.get("backend", "cpu")),
            memory_total_bytes=int(data.get("memory_total_bytes", 0)),
            memory_free_bytes=int(data.get("memory_free_bytes", 0)),
            pci_bus_id=data.get("pci_bus_id"),
            driver=data.get("driver"),
            is_integrated=bool(data.get("is_integrated", False)),
            compute_capability=data.get("compute_capability"),
            supported_backends=list(data.get("supported_backends", [])),
        )


@dataclass
class DeviceCapabilities:
    """Hardware profile reported by a pexo node to the cluster."""

    hostname: str
    os_name: str  # linux, android, darwin, windows
    arch: str
    model: str
    cpu_count: int
    ram_total_bytes: int
    ram_available_bytes: int
    gpus: List[GpuDevice] = field(default_factory=list)
    preferred_backend: str = "cpu"
    is_android: bool = False
    unified_memory: bool = False
    llama_server_path: Optional[str] = None
    rpc_port: Optional[int] = None

    @property
    def total_vram_bytes(self) -> int:
        return sum(g.memory_total_bytes for g in self.gpus)

    @property
    def free_vram_bytes(self) -> int:
        return sum(g.memory_free_bytes for g in self.gpus)

    @property
    def usable_memory_bytes(self) -> int:
        """Memory budget used for memory-weighted ring partitioning."""
        if self.gpus and not self.unified_memory:
            # Prefer dedicated GPU VRAM when discrete GPUs are present.
            discrete = [g for g in self.gpus if not g.is_integrated and g.memory_total_bytes > 0]
            if discrete:
                return sum(g.memory_total_bytes for g in discrete)
            return sum(g.memory_total_bytes for g in self.gpus) or int(self.ram_available_bytes * 0.7)
        # Android / unified-memory devices pool system RAM directly.
        return int(self.ram_available_bytes * 0.7)

    @property
    def chip_summary(self) -> str:
        if not self.gpus:
            return f"CPU ({self.arch}, {self.cpu_count} cores)"
        if len(self.gpus) == 1:
            return self.gpus[0].name
        return f"{len(self.gpus)}x GPU ({', '.join(sorted({g.vendor.upper() for g in self.gpus}))})"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["usable_memory_bytes"] = self.usable_memory_bytes
        d["total_vram_bytes"] = self.total_vram_bytes
        d["free_vram_bytes"] = self.free_vram_bytes
        d["chip_summary"] = self.chip_summary
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "DeviceCapabilities":
        return cls(
            hostname=str(data.get("hostname", "unknown")),
            os_name=str(data.get("os_name", "linux")),
            arch=str(data.get("arch", "unknown")),
            model=str(data.get("model", "Generic Node")),
            cpu_count=int(data.get("cpu_count", 1)),
            ram_total_bytes=int(data.get("ram_total_bytes", 0)),
            ram_available_bytes=int(data.get("ram_available_bytes", 0)),
            gpus=[GpuDevice.from_dict(g) for g in data.get("gpus", [])],
            preferred_backend=str(data.get("preferred_backend", "cpu")),
            is_android=bool(data.get("is_android", False)),
            unified_memory=bool(data.get("unified_memory", False)),
            llama_server_path=data.get("llama_server_path"),
            rpc_port=int(data["rpc_port"]) if data.get("rpc_port") is not None else None,
        )


def _run_cmd(cmd: List[str], timeout: float = 4.0) -> Optional[str]:
    if not shutil.which(cmd[0]):
        return None
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
        return None
    except Exception:
        return None


def is_android_environment() -> bool:
    """Detect Android / Termux environments reliably."""
    if os.environ.get("ANDROID_ROOT") or os.environ.get("TERMUX_VERSION"):
        return True
    if Path("/system/build.prop").exists():
        return True
    return "android" in platform.platform().lower()


def _read_meminfo() -> Tuple[int, int]:
    """Read total and available RAM from /proc/meminfo (works on Linux & Android)."""
    total = 0
    available = 0
    free = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                elif line.startswith("MemFree:"):
                    free = int(line.split()[1]) * 1024
        except Exception:
            pass
    if total == 0:
        # Fallback if /proc/meminfo is unavailable
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            pages = os.sysconf("SC_PHYS_PAGES")
            total = int(page_size * pages)
            available = int(total * 0.6)
        except Exception:
            total = 4 * GB
            available = 2 * GB
    if available == 0:
        available = free or int(total * 0.5)
    return total, available


def _infer_vendor(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("nvidia", "geforce", "quadro", "tesla", "rtx", "gtx", "0x10de")):
        return "nvidia"
    if any(k in low for k in ("amd", "radeon", "advanced micro devices", "instinct", "ryzen", "0x1002")):
        return "amd"
    if any(k in low for k in ("intel", "arc", "iris", "uhd graphics", "xe graphics", "0x8086")):
        return "intel"
    if any(k in low for k in ("adreno", "qualcomm", "qcom")):
        return "qualcomm"
    if any(k in low for k in ("mali", "immortalis", "arm")):
        return "arm"
    if any(k in low for k in ("xclipse", "samsung")):
        return "samsung"
    if "apple" in low:
        return "apple"
    return "unknown"


def parse_nvidia_smi_output(output: str) -> List[GpuDevice]:
    """Parse CSV output from `nvidia-smi`."""
    gpus: List[GpuDevice] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx, name, total_mb, free_mb, driver = parts[:5]
        bus_id = parts[5] if len(parts) > 5 else None
        cc = parts[6] if len(parts) > 6 else None
        try:
            total_b = int(float(total_mb)) * MB
            free_b = int(float(free_mb)) * MB
        except ValueError:
            total_b = 0
            free_b = 0
        gpus.append(
            GpuDevice(
                id=f"nvidia:{idx}",
                name=name,
                vendor="nvidia",
                backend="cuda",
                memory_total_bytes=total_b,
                memory_free_bytes=free_b,
                pci_bus_id=bus_id or None,
                driver=driver or None,
                is_integrated=False,
                compute_capability=cc or None,
                supported_backends=["cuda", "vulkan", "opencl"],
            )
        )
    return gpus


def detect_nvidia_gpus() -> List[GpuDevice]:
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,driver_version,pci.bus_id,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return []
    return parse_nvidia_smi_output(out)


def parse_rocm_smi_json(raw: str) -> List[GpuDevice]:
    """Parse JSON output from `rocm-smi --showproductname --showmeminfo vram --json`."""
    import json

    gpus: List[GpuDevice] = []
    try:
        data = json.loads(raw)
    except Exception:
        return gpus
    for card_key, info in sorted(data.items()):
        if not isinstance(info, dict):
            continue
        idx = re.sub(r"\D+", "", card_key) or str(len(gpus))
        name = (
            info.get("Card Series")
            or info.get("Card model")
            or info.get("Market Name")
            or f"AMD Radeon GPU {idx}"
        )
        total_b = 0
        used_b = 0
        for k, v in info.items():
            kl = k.lower()
            if "total memory" in kl and "vram" in kl:
                try:
                    total_b = int(v)
                except (TypeError, ValueError):
                    pass
            elif "used memory" in kl and "vram" in kl:
                try:
                    used_b = int(v)
                except (TypeError, ValueError):
                    pass
        free_b = max(0, total_b - used_b)
        gpus.append(
            GpuDevice(
                id=f"amd:{idx}",
                name=str(name),
                vendor="amd",
                backend="rocm",
                memory_total_bytes=total_b,
                memory_free_bytes=free_b,
                is_integrated=False,
                supported_backends=["rocm", "vulkan", "opencl"],
            )
        )
    return gpus


def detect_amd_gpus() -> List[GpuDevice]:
    out = _run_cmd(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
    if out:
        parsed = parse_rocm_smi_json(out)
        if parsed:
            return parsed
    return []


def detect_drm_gpus(ram_available_bytes: int) -> List[GpuDevice]:
    """Detect AMD & Intel GPUs via Linux sysfs `/sys/class/drm/card*`."""
    gpus: List[GpuDevice] = []
    drm_root = Path("/sys/class/drm")
    if not drm_root.exists():
        return gpus

    lspci_map = _read_lspci_gpu_names()

    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        if not dev.exists():
            continue
        vendor_file = dev / "vendor"
        if not vendor_file.exists():
            continue
        vendor_id = vendor_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
        if vendor_id == "0x1002":
            vendor = "amd"
            backend = "rocm"
            supported = ["vulkan", "rocm", "opencl"]
        elif vendor_id == "0x8086":
            vendor = "intel"
            backend = "sycl"
            supported = ["vulkan", "sycl", "opencl"]
        elif vendor_id == "0x10de":
            vendor = "nvidia"
            backend = "cuda"
            supported = ["cuda", "vulkan", "opencl"]
        else:
            continue

        # PCI slot / bus id
        uevent = dev / "uevent"
        pci_slot = None
        driver = None
        if uevent.exists():
            for line in uevent.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("PCI_SLOT_NAME="):
                    pci_slot = line.split("=", 1)[1].strip()
                elif line.startswith("DRIVER="):
                    driver = line.split("=", 1)[1].strip()

        vram_total = 0
        vram_used = 0
        vram_total_path = dev / "mem_info_vram_total"
        vram_used_path = dev / "mem_info_vram_used"
        if vram_total_path.exists():
            try:
                vram_total = int(vram_total_path.read_text(encoding="utf-8").strip())
            except ValueError:
                pass
        if vram_used_path.exists():
            try:
                vram_used = int(vram_used_path.read_text(encoding="utf-8").strip())
            except ValueError:
                pass

        is_integrated = False
        if vram_total == 0:
            # Integrated GPUs (e.g. Intel UHD / Xe, AMD APU) share system RAM.
            is_integrated = True
            vram_total = int(ram_available_bytes * 0.5)
            vram_free = vram_total
        else:
            vram_free = max(0, vram_total - vram_used)

        name = _lookup_lspci_name(lspci_map, pci_slot) or f"{vendor.upper()} GPU ({card.name})"
        # Prefer vulkan when vendor-specific toolkit isn't detected on host
        if vendor == "intel" and not shutil.which("sycl-ls"):
            backend = "vulkan"
        if vendor == "amd" and not shutil.which("rocminfo"):
            backend = "vulkan"

        gpus.append(
            GpuDevice(
                id=f"{vendor}:{card.name}",
                name=name,
                vendor=vendor,
                backend=backend,
                memory_total_bytes=vram_total,
                memory_free_bytes=vram_free,
                pci_bus_id=pci_slot,
                driver=driver,
                is_integrated=is_integrated,
                supported_backends=supported,
            )
        )
    return gpus


def _read_lspci_gpu_names() -> dict:
    mapping = {}
    out = _run_cmd(["lspci", "-D"])
    if not out:
        return mapping
    for line in out.splitlines():
        if not any(tag in line.lower() for tag in ("vga", "3d", "display")):
            continue
        parts = line.split(" ", 1)
        if len(parts) != 2:
            continue
        slot = parts[0].strip().lower()
        desc = parts[1].split(":", 1)[-1].strip()
        # Clean trailing "(rev xx)"
        desc = re.sub(r"\s*\(rev\s+[0-9a-fA-F]+\)\s*$", "", desc)
        mapping[slot] = desc
    return mapping


def _lookup_lspci_name(lspci_map: dict, pci_slot: Optional[str]) -> Optional[str]:
    if not pci_slot:
        return None
    key = pci_slot.lower()
    if key in lspci_map:
        return lspci_map[key]
    short = key.split(":", 1)[-1]
    for slot, name in lspci_map.items():
        if slot.endswith(short):
            return name
    return None


def parse_vulkaninfo_summary(output: str, fallback_mem_bytes: int = 0) -> List[GpuDevice]:
    """Parse `vulkaninfo --summary` device entries (cross-vendor & Android)."""
    gpus: List[GpuDevice] = []
    current_name: Optional[str] = None
    current_type: Optional[str] = None
    idx = 0
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("deviceName"):
            current_name = stripped.split("=", 1)[1].strip()
        elif stripped.startswith("deviceType"):
            current_type = stripped.split("=", 1)[1].strip()
            if current_name and "CPU" not in current_type.upper():
                vendor = _infer_vendor(current_name)
                is_igpu = "INTEGRATED" in current_type.upper()
                gpus.append(
                    GpuDevice(
                        id=f"vulkan:{idx}",
                        name=current_name,
                        vendor=vendor,
                        backend="vulkan",
                        memory_total_bytes=fallback_mem_bytes,
                        memory_free_bytes=fallback_mem_bytes,
                        is_integrated=is_igpu,
                        supported_backends=["vulkan"],
                    )
                )
                idx += 1
            current_name = None
            current_type = None
    return gpus


def detect_android_gpu(ram_available_bytes: int) -> List[GpuDevice]:
    """Detect mobile GPU (Adreno/Mali/Xclipse) on Android/Termux."""
    gpus: List[GpuDevice] = []
    vk_out = _run_cmd(["vulkaninfo", "--summary"])
    if vk_out:
        gpus = parse_vulkaninfo_summary(vk_out, fallback_mem_bytes=int(ram_available_bytes * 0.65))
        if gpus:
            return gpus

    # Fallback: read hardware / renderer properties via getprop
    soc = (_run_cmd(["getprop", "ro.soc.model"]) or "").strip()
    egl = (_run_cmd(["getprop", "ro.hardware.egl"]) or "").strip()
    board = (_run_cmd(["getprop", "ro.board.platform"]) or "").strip()
    label = " ".join(p for p in (egl, soc or board) if p).strip() or "Android Mobile GPU"
    vendor = _infer_vendor(label)
    gpus.append(
        GpuDevice(
            id="android:0",
            name=label,
            vendor=vendor,
            backend="vulkan",
            memory_total_bytes=int(ram_available_bytes * 0.65),
            memory_free_bytes=int(ram_available_bytes * 0.65),
            is_integrated=True,
            supported_backends=["vulkan", "opencl", "cpu"],
        )
    )
    return gpus


def _normalize_pci_bus_id(bus_id: Optional[str]) -> Optional[str]:
    """Normalize PCI bus IDs such as `00000000:01:00.0` and `0000:01:00.0` to `0000:01:00.0`."""
    if not bus_id:
        return None
    parts = bus_id.strip().lower().split(":")
    if len(parts) == 3:
        try:
            domain = f"{int(parts[0], 16):04x}"
            return f"{domain}:{parts[1]}:{parts[2]}"
        except ValueError:
            pass
    return bus_id.strip().lower()


def _dedupe_gpus(primary: List[GpuDevice], secondary: List[GpuDevice]) -> List[GpuDevice]:
    """Merge GPU lists while avoiding duplicates matching normalized PCI bus ID or vendor+name."""
    merged = list(primary)
    seen_bus = {b for b in (_normalize_pci_bus_id(g.pci_bus_id) for g in merged) if b}
    seen_keys = {(g.vendor, re.sub(r"\W+", "", g.name.lower())) for g in merged}
    for g in secondary:
        norm_bus = _normalize_pci_bus_id(g.pci_bus_id)
        bus_hit = norm_bus is not None and norm_bus in seen_bus
        key = (g.vendor, re.sub(r"\W+", "", g.name.lower()))
        if bus_hit or key in seen_keys:
            continue
        merged.append(g)
        if norm_bus:
            seen_bus.add(norm_bus)
        seen_keys.add(key)
    return merged


def _detect_android_model() -> str:
    brand = (_run_cmd(["getprop", "ro.product.brand"]) or "").strip()
    model = (_run_cmd(["getprop", "ro.product.model"]) or "").strip()
    if brand or model:
        return f"{brand} {model}".strip()
    return "Android Device"


def _choose_preferred_backend(gpus: List[GpuDevice], forced: Optional[str] = None) -> str:
    if forced and forced != "auto":
        return forced.lower()
    if not gpus:
        return "cpu"
    backends = {g.backend for g in gpus}
    # If running mixed vendors (e.g., Nvidia + Intel or AMD + Intel), Vulkan unifies them.
    vendors = {g.vendor for g in gpus if not g.is_integrated} or {g.vendor for g in gpus}
    if len(vendors) > 1:
        return "vulkan"
    for candidate in ("cuda", "rocm", "sycl", "vulkan", "opencl"):
        if candidate in backends:
            return candidate
    return "cpu"


def _find_llama_server() -> Optional[str]:
    for name in ("llama-server", "llama-cli"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _find_rpc_server() -> Optional[str]:
    from .engine.rpc_runtime import find_rpc_server_binary

    return find_rpc_server_binary()


def default_rpc_port() -> int:
    from .engine.rpc_runtime import default_rpc_port as _default_rpc_port

    return _default_rpc_port()


def probe_device_capabilities(forced_backend: Optional[str] = None) -> DeviceCapabilities:
    """Inspect the local Linux or Android machine and return its capabilities."""
    android = is_android_environment()
    os_name = "android" if android else platform.system().lower()
    arch = platform.machine().lower()
    hostname = socket.gethostname()
    cpu_count = os.cpu_count() or 1
    ram_total, ram_avail = _read_meminfo()

    gpus: List[GpuDevice] = []
    if android:
        gpus = detect_android_gpu(ram_avail)
        model_name = _detect_android_model()
        unified = True
    else:
        nvidia = detect_nvidia_gpus()
        amd = detect_amd_gpus()
        drm = detect_drm_gpus(ram_avail)
        gpus = _dedupe_gpus(nvidia, amd)
        gpus = _dedupe_gpus(gpus, drm)
        if not gpus:
            vk_out = _run_cmd(["vulkaninfo", "--summary"])
            if vk_out:
                gpus = parse_vulkaninfo_summary(vk_out, fallback_mem_bytes=int(ram_avail * 0.6))
        model_name = f"{platform.system()} {arch} ({hostname})"
        unified = bool(gpus) and all(g.is_integrated for g in gpus)

    preferred = _choose_preferred_backend(gpus, forced_backend)
    rpc_binary = _find_rpc_server()
    return DeviceCapabilities(
        hostname=hostname,
        os_name=os_name,
        arch=arch,
        model=model_name,
        cpu_count=cpu_count,
        ram_total_bytes=ram_total,
        ram_available_bytes=ram_avail,
        gpus=gpus,
        preferred_backend=preferred,
        is_android=android,
        unified_memory=unified,
        llama_server_path=_find_llama_server(),
        rpc_port=default_rpc_port() if rpc_binary else None,
    )


def format_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}" if unit in ("GB", "TB") else f"{value:.0f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"
