"""W4 constants and imports into the existing W3 workflow."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
W3 = HERE.parent / "w3"
sys.path[:0] = [str(ROOT), str(W3)]

from common import read_json

CONFIG = HERE / "config.json"
DESIGN = read_json(CONFIG)
ARMS = DESIGN["half_lives_years"]
LOCAL = HERE / "local"
MODELS = LOCAL / "frozen"
PREDICTIONS = LOCAL / "predictions"
SCORES = LOCAL / "scores"
W3_LOCAL = W3 / "local"
SHADOW = LOCAL / "shadow"
EXT_CONFIG = HERE / "extension.json"
EXT_ARMS = read_json(EXT_CONFIG)["half_lives_years"]
EXT = LOCAL / "extension"
EXT_MODELS = EXT / "frozen"

SCOPES = ("extended_official_template_keys", "extended_roster_diagnostic")
L3_ORIGINAL = "L3-B-original"
L3_FIXED = "L3-B-corrected"
REFERENCE = "W3-2-B"
