"""CLI script to train Semantic-Aware Transformer Network (SATN) weights."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import SATNConfig
from app.satn.trainer import train_satn_model


if __name__ == "__main__":
    report = train_satn_model(SATNConfig(), epochs=12)
    print(json.dumps(asdict(report), indent=2))
