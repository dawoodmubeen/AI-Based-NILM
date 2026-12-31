from dataclasses import dataclass, asdict
from pathlib import Path
import json
import os


@dataclass(frozen=True)
class Settings:
    frequency: str = '5min'
    seed: int = 42
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    # Explicit compute bound per house, recorded in every experiment.
    max_train_rows_per_house: int = 20000
    min_target_rows: int = 300
    min_training_houses: int = 2

    def __post_init__(self):
        if self.frequency not in ('1min', '5min', '15min'):
            raise ValueError('frequency must be 1min, 5min or 15min')
        if not (0 < self.train_fraction < 1 and 0 < self.validation_fraction < 1
                and self.train_fraction + self.validation_fraction < 1):
            raise ValueError('Invalid split fractions')
        if self.min_target_rows < 2 or self.max_train_rows_per_house < self.min_target_rows or self.min_training_houses < 1:
            raise ValueError('Invalid row limits or training-house count')


def data_dir():
    return Path(os.environ.get('NILM_DATA_DIR', 'dataset/raw'))


def output_dir():
    return Path(os.environ.get('NILM_OUTPUT_DIR', 'outputs'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def load_settings():
    path = output_dir() / 'settings.json'
    return Settings(**json.loads(path.read_text())) if path.exists() else Settings()


def save_settings(settings):
    write_json(output_dir() / 'settings.json', asdict(settings))
