"""
CLI helper để chạy mô phỏng GATE 10 trong tiến trình riêng biệt,
giúp Streamlit thu nhận log theo thời gian thực và tránh xung đột luồng với Geant4.
"""

import json
import sys
from pathlib import Path

# Đảm bảo thư mục gốc dự án luôn nằm trong sys.path khi chạy qua subprocess
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.config_models import (
    SpectSimulationConfig,
    WorldConfig,
    CollimatorConfig,
    CrystalConfig,
    ShieldingConfig,
    MotionConfig,
    PhantomConfig,
    SourceConfig,
    PhysicsConfig,
    DigitizerConfig,
    DosimetryConfig,
    ExecutionConfig,
)
from core.simulation_engine import run_simulation


def load_config_from_json(json_path: str) -> SpectSimulationConfig:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    ph_raw = dict(raw["phantom"])
    if "organ_labels_map" in ph_raw and isinstance(ph_raw["organ_labels_map"], dict):
        ph_raw["organ_labels_map"] = {int(k): v for k, v in ph_raw["organ_labels_map"].items()}

    return SpectSimulationConfig(
        world=WorldConfig(**raw["world"]),
        collimator=CollimatorConfig(**raw["collimator"]),
        crystal=CrystalConfig(**raw["crystal"]),
        shielding=ShieldingConfig(**raw["shielding"]),
        motion=MotionConfig(**raw["motion"]),
        phantom=PhantomConfig(**ph_raw),
        source=SourceConfig(**raw["source"]),
        physics=PhysicsConfig(**raw["physics"]),
        digitizer=DigitizerConfig(**raw["digitizer"]),
        dosimetry=DosimetryConfig(**raw.get("dosimetry", {})),
        execution=ExecutionConfig(**raw["execution"]),
    )


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m core.run_cli <config.json>", file=sys.stderr)
        sys.exit(1)

    config_path = sys.argv[1]
    cfg = load_config_from_json(config_path)
    print(f"[GATE 10] Bắt đầu mô phỏng SPECT với {cfg.execution.number_of_threads} luồng CPU...", flush=True)
    result = run_simulation(cfg)
    print(f"[GATE 10] Hoàn tất! Kết quả: {json.dumps(result['output_paths'])}", flush=True)


if __name__ == "__main__":
    main()
