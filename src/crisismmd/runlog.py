"""Experiment run log with energy and emissions tracking.

Every computational run inside the reporting boundary (debug, exploratory, final and
failed) is appended to ``results/runs/runs.csv`` with the fields required by the
coursework's environmental-impact guidance.

Example::

    with RunLogger(part="A", task="informative", model="fusion_textcnn", seed=0,
                   run_type="final", n_train=9601, batch_size=64) as run:
        history = train(...)
        run.update(epochs=history.epochs, val_macro_f1=history.best_val_f1)

Energy is measured with CodeCarbon when it is available. If it is not, energy is
estimated from runtime with the engineering formula in the guidance (Section 5.2),
and the row is marked ``estimated``.
"""

from __future__ import annotations

import csv
import logging
import platform
import time
import traceback
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

from crisismmd.paths import RUN_LOG

log = logging.getLogger(__name__)

RUN_TYPES = ("debug", "exploratory", "final", "failed")

# Fallback carbon intensity: GB grid, 2024 annual average (DESNZ/NESO, ~0.124 kgCO2e/kWh).
DEFAULT_CARBON_INTENSITY_G = 124.0

# Fallback power model for the laptop used in development (Section 5.2 of the guidance).
FALLBACK_POWER_W = {"cpu": 45.0, "gpu": 60.0, "ram": 5.0}
FALLBACK_UTILISATION = {"cpu": 0.5, "gpu": 0.3}
FALLBACK_PUE = 1.0  # personal machine, no data-centre overhead


@dataclass
class RunRecord:
    """One row of the run log. Field order is the CSV column order."""

    experiment_id: str = ""
    started_at: str = ""
    part: str = ""
    task: str = ""
    run_type: str = ""
    model: str = ""
    seed: int | None = None
    purpose: str = ""
    n_train: int | None = None
    data_fraction: float = 1.0
    batch_size: int | None = None
    epochs_completed: int | None = None
    best_epoch: int | None = None
    device: str = ""
    hardware: str = ""
    runtime_s: float | None = None
    energy_kwh: float | None = None
    energy_method: str = ""
    carbon_intensity_g_per_kwh: float | None = None
    carbon_intensity_source: str = ""
    emissions_kg: float | None = None
    val_macro_f1: float | None = None
    test_macro_f1: float | None = None
    status: str = ""
    reused_artefacts: str = ""
    rerun_reason: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict, repr=False)


COLUMNS = [f.name for f in fields(RunRecord) if f.name != "extra"]


def describe_hardware() -> tuple[str, str]:
    """Return (device, hardware description) for the current machine."""
    cpu = platform.processor() or platform.machine()
    ram = ""
    try:
        import psutil

        ram = f", {psutil.virtual_memory().total / 2**30:.0f} GB RAM"
    except ImportError:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
            return "cuda", f"{gpu}; {cpu}{ram}"
    except ImportError:
        pass
    return "cpu", f"{cpu}{ram}"


def next_experiment_id(log_path: Path, part: str, task: str, model: str, seed: int | None) -> str:
    """Sequential, descriptive ID such as ``R012-A-fusion_textcnn-s0``."""
    n = 0
    if log_path.exists():
        with log_path.open(encoding="utf-8", newline="") as fh:
            n = sum(1 for _ in csv.DictReader(fh))
    seed_part = f"-s{seed}" if seed is not None else ""
    return f"R{n + 1:03d}-{part}-{model}{seed_part}"


def estimate_energy_kwh(runtime_s: float, device: str) -> float:
    """Engineering estimate E = t * (P_cpu*u_cpu + P_gpu*u_gpu + P_ram) * PUE / 1000."""
    hours = runtime_s / 3600
    watts = FALLBACK_POWER_W["cpu"] * FALLBACK_UTILISATION["cpu"] + FALLBACK_POWER_W["ram"]
    if device == "cuda":
        watts += FALLBACK_POWER_W["gpu"] * FALLBACK_UTILISATION["gpu"]
    return hours * watts * FALLBACK_PUE / 1000


class RunLogger:
    """Context manager that times, measures and logs one run."""

    def __init__(
        self,
        *,
        part: str,
        task: str,
        model: str,
        run_type: str,
        seed: int | None = None,
        purpose: str = "",
        n_train: int | None = None,
        data_fraction: float = 1.0,
        batch_size: int | None = None,
        reused_artefacts: str = "",
        rerun_reason: str = "",
        track_energy: bool = True,
        log_path: Path = RUN_LOG,
    ) -> None:
        if run_type not in RUN_TYPES:
            raise ValueError(f"run_type must be one of {RUN_TYPES}, got {run_type!r}")
        self.log_path = Path(log_path)
        self.track_energy = track_energy
        device, hardware = describe_hardware()
        self.record = RunRecord(
            experiment_id=next_experiment_id(self.log_path, part, task, model, seed),
            part=part,
            task=task,
            run_type=run_type,
            model=model,
            seed=seed,
            purpose=purpose,
            n_train=n_train,
            data_fraction=data_fraction,
            batch_size=batch_size,
            device=device,
            hardware=hardware,
            reused_artefacts=reused_artefacts,
            rerun_reason=rerun_reason,
        )
        self._tracker = None
        self._t0 = 0.0

    @property
    def experiment_id(self) -> str:
        return self.record.experiment_id

    def update(self, **values) -> None:
        """Record outcome fields such as ``epochs_completed`` or ``val_macro_f1``."""
        for key, value in values.items():
            if key in COLUMNS:
                setattr(self.record, key, value)
            else:
                self.record.extra[key] = value

    def __enter__(self) -> "RunLogger":
        self.record.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if self.track_energy:
            self._tracker = self._start_tracker()
        self._t0 = time.perf_counter()
        log.info("run %s started", self.experiment_id)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.record.runtime_s = round(time.perf_counter() - self._t0, 2)
        self._stop_tracker()

        if exc_type is not None:
            planned = self.record.run_type
            error = "".join(traceback.format_exception_only(exc_type, exc)).strip()
            self.record.status = "interrupted" if exc_type is KeyboardInterrupt else "failed"
            self.record.run_type = "failed"
            self.record.notes = f"{self.record.notes} planned as {planned}; {error}".strip()
        elif not self.record.status:
            self.record.status = "completed"

        self._append()
        log.info("run %s %s in %.1fs", self.experiment_id, self.record.status, self.record.runtime_s)
        return False  # never swallow exceptions

    def _start_tracker(self):
        try:
            from codecarbon import OfflineEmissionsTracker

            tracker = OfflineEmissionsTracker(
                country_iso_code="GBR",
                project_name=self.experiment_id,
                output_methods=[],  # we write our own log row instead of emissions.csv
                log_level="error",
                measure_power_secs=5,
            )
            tracker.start()
            return tracker
        except Exception as err:  # pragma: no cover - depends on local hardware
            log.warning("CodeCarbon unavailable (%s); falling back to an energy estimate", err)
            return None

    def _stop_tracker(self) -> None:
        rec = self.record
        if self._tracker is not None:
            try:
                emissions = self._tracker.stop()
                data = self._tracker.final_emissions_data
                rec.energy_kwh = float(data.energy_consumed)
                rec.emissions_kg = float(emissions)
                rec.energy_method = "measured (CodeCarbon)"
                if rec.energy_kwh > 0:
                    rec.carbon_intensity_g_per_kwh = round(rec.emissions_kg / rec.energy_kwh * 1000, 1)
                rec.carbon_intensity_source = "CodeCarbon GBR grid average"
                return
            except Exception as err:  # pragma: no cover
                log.warning("CodeCarbon stop failed (%s); using estimate", err)

        rec.energy_kwh = estimate_energy_kwh(rec.runtime_s or 0.0, rec.device)
        rec.energy_method = "estimated (runtime x power model)"
        rec.carbon_intensity_g_per_kwh = DEFAULT_CARBON_INTENSITY_G
        rec.carbon_intensity_source = "GB 2024 annual average (assumed)"
        rec.emissions_kg = rec.energy_kwh * DEFAULT_CARBON_INTENSITY_G / 1000

    def _append(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.log_path.exists()
        row = {k: v for k, v in asdict(self.record).items() if k in COLUMNS}
        if self.record.extra:
            extras = "; ".join(f"{k}={v}" for k, v in self.record.extra.items())
            row["notes"] = f"{row['notes']} [{extras}]".strip()
        with self.log_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
