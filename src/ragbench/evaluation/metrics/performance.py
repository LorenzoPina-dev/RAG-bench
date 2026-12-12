"""Resource and latency profiling."""
from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Dict, List, Optional

from .common import percentile

class _GpuAdapter:
    """Adapter GPU con disponibilità esplicita.

    Ogni adapter restituisce ``None`` quando la metrica non è ottenibile:
    nessun valore 0 usato come sostituto.
    """

    nome = "none"

    def disponibile(self) -> bool:
        return False

    def memoria_usata_mb(self) -> Optional[float]:
        return None

    def memoria_totale_mb(self) -> Optional[float]:
        return None

class _NvidiaAdapter(_GpuAdapter):
    nome = "nvidia"

    def __init__(self, index: int = 0):
        import pynvml

        pynvml.nvmlInit()
        self._pynvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)

    def disponibile(self) -> bool:
        return True

    def memoria_usata_mb(self) -> Optional[float]:
        try:
            return self._pynvml.nvmlDeviceGetMemoryInfo(self._handle).used / (1024**2)
        except Exception:
            return None

    def memoria_totale_mb(self) -> Optional[float]:
        try:
            return self._pynvml.nvmlDeviceGetMemoryInfo(self._handle).total / (1024**2)
        except Exception:
            return None

class _AmdLinuxAdapter(_GpuAdapter):
    nome = "amd_linux"

    def __init__(self, used_path: str, total_path: str):
        self._used_path = used_path
        self._total_path = total_path

    def disponibile(self) -> bool:
        return True

    def memoria_usata_mb(self) -> Optional[float]:
        try:
            with open(self._used_path, encoding="utf-8") as handle:
                return int(handle.read().strip()) / (1024**2)
        except Exception:
            return None

    def memoria_totale_mb(self) -> Optional[float]:
        try:
            with open(self._total_path, encoding="utf-8") as handle:
                return int(handle.read().strip()) / (1024**2)
        except Exception:
            return None

def rileva_gpu(gpu_index: Optional[int] = None) -> _GpuAdapter:
    """Rileva NVIDIA (se disponibile) o AMD Linux via sysfs.

    Su CPU-only o driver non supportati restituisce un adapter inattivo; il
    benchmark continua a funzionare.
    """
    try:
        return _NvidiaAdapter(gpu_index or 0)
    except Exception:
        pass

    import glob

    candidates = []
    for total_path in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
        used_path = total_path.replace("mem_info_vram_total", "mem_info_vram_used")
        try:
            with open(total_path, encoding="utf-8") as handle:
                total = int(handle.read().strip())
            candidates.append((total, used_path, total_path))
        except Exception:
            continue
    if candidates:
        _, used_path, total_path = max(candidates)
        return _AmdLinuxAdapter(used_path, total_path)
    return _GpuAdapter()

class PerformanceProfiler:
    """Profiler per fase, con metriche mancanti a ``None``."""

    def __init__(self, gpu_index: Optional[int] = None):
        self._process = None
        self._gpu = rileva_gpu(gpu_index)
        self.fasi: Dict[str, List[float]] = {}
        self.metriche: Dict[str, Any] = {}
        self._t0: Optional[float] = None
        self._ram0: Optional[float] = None
        self._gpu0: Optional[float] = None
        self._peak_ram: Optional[float] = None
        self._campioni_ram: List[float] = []
        self._campioni_gpu: List[float] = []
        self._campioni_cpu_percent: List[float] = []
        self._ram_end: Optional[float] = None
        self._gpu_end: Optional[float] = None
        self._cpu_start_s: Optional[float] = None
        self._sample_interval_s = 0.1
        self._sample_stop = threading.Event()
        self._sample_thread: Optional[threading.Thread] = None

    def _processo(self):
        if self._process is None:
            import psutil

            self._process = psutil.Process(os.getpid())
        return self._process

    def ram_mb(self) -> Optional[float]:
        try:
            return self._processo().memory_info().rss / (1024**2)
        except Exception:
            return None

    def _cpu_time_s(self) -> Optional[float]:
        try:
            times = self._processo().cpu_times()
            return float(times.user + times.system)
        except Exception:
            return None

    def _process_cpu_percent(self) -> Optional[float]:
        try:
            return float(self._processo().cpu_percent(interval=None))
        except Exception:
            return None

    def _campiona_risorse(self) -> None:
        cpu_percent = self._process_cpu_percent()
        if cpu_percent is not None and math.isfinite(cpu_percent):
            self._campioni_cpu_percent.append(cpu_percent)
        ram = self.ram_mb()
        if ram is not None:
            self._campioni_ram.append(ram)
            self._peak_ram = max(self._peak_ram or ram, ram)
        gpu = self._gpu.memoria_usata_mb()
        if gpu is not None and math.isfinite(float(gpu)):
            self._campioni_gpu.append(float(gpu))

    def _ciclo_campionamento(self) -> None:
        while not self._sample_stop.wait(self._sample_interval_s):
            self._campiona_risorse()

    def inizia(self) -> None:
        self._sample_stop.set()
        if self._sample_thread and self._sample_thread.is_alive():
            self._sample_thread.join(timeout=1.0)
        self._sample_stop.clear()
        self._t0 = time.perf_counter()
        self._ram0 = self.ram_mb()
        self._gpu0 = self._gpu.memoria_usata_mb()
        self._ram_end = self._ram0
        self._gpu_end = self._gpu0
        self._cpu_start_s = self._cpu_time_s()
        # Prime psutil's interval-less process CPU counter; discard this first
        # reading because it represents time since process creation.
        self._process_cpu_percent()
        self._peak_ram = self._ram0
        self._campioni_ram = [self._ram0] if self._ram0 is not None else []
        self._campioni_gpu = [float(self._gpu0)] if self._gpu0 is not None else []
        self._campioni_cpu_percent = []
        self._sample_thread = threading.Thread(
            target=self._ciclo_campionamento,
            name="ragbench-resource-profiler",
            daemon=True,
        )
        self._sample_thread.start()

    def termina(self) -> None:
        if self._t0 is None:
            return
        self._sample_stop.set()
        if self._sample_thread and self._sample_thread.is_alive():
            self._sample_thread.join(timeout=2.0)
        self._campiona_risorse()
        duration = time.perf_counter() - self._t0
        self.metriche["run_duration_s"] = duration
        self._ram_end = self.ram_mb()
        self._gpu_end = self._gpu.memoria_usata_mb()
        cpu_end = self._cpu_time_s()
        cpu_delta = (
            max(0.0, cpu_end - self._cpu_start_s)
            if cpu_end is not None and self._cpu_start_s is not None
            else None
        )
        self.metriche["process_cpu_time_s"] = cpu_delta
        self.metriche["cpu_core_equivalents_mean"] = (
            cpu_delta / duration if cpu_delta is not None and duration > 0 else None
        )
        self.metriche["ram_end_mb"] = self._ram_end
        self._t0 = None

    def registra(self, fase: str, secondi: float) -> None:
        self.fasi.setdefault(fase, []).append(secondi)

    def fase(self, nome: str):
        profiler = self

        class _Fase:
            def __enter__(self):
                self._t = time.perf_counter()
                return self

            def __exit__(self, exc_type, exc, tb):
                profiler.registra(nome, time.perf_counter() - self._t)
                return False

        return _Fase()

    def imposta(self, nome: str, valore: Any) -> None:
        self.metriche[nome] = valore

    def riepilogo(self) -> Dict[str, Any]:
        latenze = self.fasi.get("total", [])
        gpu_usata = self._gpu_end if self._t0 is None else self._gpu.memoria_usata_mb()
        gpu_totale = self._gpu.memoria_totale_mb()
        ram_finale = self._ram_end if self._t0 is None else self.ram_mb()
        ram_delta = (
            ram_finale - self._ram0
            if ram_finale is not None and self._ram0 is not None else None
        )
        out: Dict[str, Any] = {
            "gpu_tipo": self._gpu.nome,
            "gpu_memoria_usata_mb": gpu_usata,
            "gpu_memoria_totale_mb": gpu_totale,
            "gpu_memoria_delta_mb": (
                (gpu_usata - self._gpu0)
                if gpu_usata is not None and self._gpu0 is not None
                else None
            ),
            "gpu_memoria_max_sampled_mb": max(self._campioni_gpu) if self._campioni_gpu else None,
            "gpu_samples_count": len(self._campioni_gpu),
            "ram_start_mb": self._ram0,
            "ram_end_mb": ram_finale,
            "ram_max_sampled_mb": self._peak_ram,
            "ram_samples_count": len(self._campioni_ram),
            "resource_sample_interval_ms": int(self._sample_interval_s * 1000),
            "ram_delta_mb": ram_delta,
            "latenza_media_s": (sum(latenze) / len(latenze)) if latenze else None,
            "latenza_mediana_s": percentile(latenze, 50) if latenze else None,
            "latenza_p90_s": percentile(latenze, 90) if latenze else None,
            "latenza_p95_s": percentile(latenze, 95) if latenze else None,
            "process_cpu_percent_mean": (
                sum(self._campioni_cpu_percent) / len(self._campioni_cpu_percent)
                if self._campioni_cpu_percent else None
            ),
            "process_cpu_percent_peak": (
                max(self._campioni_cpu_percent) if self._campioni_cpu_percent else None
            ),
            "process_cpu_samples_count": len(self._campioni_cpu_percent),
            "process_cpu_percent_scope": "per-process percentage; can exceed 100% on multiple cores",
            "latenza_min_s": min(latenze) if latenze else None,
            "latenza_max_s": max(latenze) if latenze else None,
        }
        for fase, valori in self.fasi.items():
            out[f"{fase}_media_s"] = sum(valori) / len(valori) if valori else None
            out[f"{fase}_mediana_s"] = percentile(valori, 50) if valori else None
            out[f"{fase}_p90_s"] = percentile(valori, 90) if valori else None
            out[f"{fase}_p95_s"] = percentile(valori, 95) if valori else None
        out.update(self.metriche)
        return out

class ProfilerPerformance:
    def __init__(self, gpu_index: Optional[int] = None):
        self._p = PerformanceProfiler(gpu_index)

    def inizia(self):
        self._p.inizia()

    def termina(self):
        self._p.termina()

    def riepilogo(self):
        return self._p.riepilogo()
