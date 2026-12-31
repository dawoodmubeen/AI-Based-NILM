"""
checkpoint.py
-------------
Incremental checkpoint/resume manager for Phase 5A LOHO experiments.
Keyed by (target_key, held_out_house, model_name, config_hash) so
incompatible checkpoints (changed features, row caps, seed, or sklearn
version) are never reused silently.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import sklearn


def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 prefix for experiment configuration."""
    payload = {
        "sklearn_version": sklearn.__version__,
        **config_dict,
    }
    serialized = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


class FoldCheckpointStore:
    """Appends and reloads completed LOHO fold records in JSONL format."""

    def __init__(self, checkpoint_dir: Path, target_key: str, config_hash: str) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.target_key = target_key
        self.config_hash = config_hash
        self.jsonl_path = self.checkpoint_dir / f"{target_key}_loho_checkpoints.jsonl"
        self.meta_path = self.checkpoint_dir / f"{target_key}_loho_meta.json"
        self._records: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if self.meta_path.exists():
            with open(self.meta_path, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
            if meta.get("config_hash") != self.config_hash:
                # Incompatible config -> do NOT reuse stale checkpoints
                return
        else:
            with open(self.meta_path, "w", encoding="utf-8") as fp:
                json.dump({"target_key": self.target_key, "config_hash": self.config_hash}, fp, indent=2)

        if self.jsonl_path.exists():
            with open(self.jsonl_path, "r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("config_hash") == self.config_hash:
                        key = (rec["held_out_house"], rec["model"])
                        self._records[key] = rec

    def has_record(self, held_out_house: str, model_name: str) -> bool:
        return (held_out_house, model_name) in self._records

    def get_record(self, held_out_house: str, model_name: str) -> Optional[Dict[str, Any]]:
        return self._records.get((held_out_house, model_name))

    def save_record(self, record: Dict[str, Any]) -> None:
        stamped = {"config_hash": self.config_hash, **record}
        key = (record["held_out_house"], record["model"])
        self._records[key] = stamped
        with open(self.jsonl_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(stamped) + "\n")

    def all_records(self) -> List[Dict[str, Any]]:
        return list(self._records.values())
