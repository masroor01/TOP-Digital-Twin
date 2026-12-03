# -*- coding: utf-8 -*-
"""
Shared helper: target mode of each production model.

Most production models predict the LEVEL: log1p(price at t+h).
A few (see DELTA_MODELS in Script 23) predict the CHANGE: log1p(price at t+h)
minus log1p(price at t), the origin-week log price. Their raw .predict() output
is a log-change, so every consumer must add the origin log price back before
expm1(). Script 23 writes the mode of every model to target_modes.json next to
the .joblib files; a missing file or key means 'level' (all older commits).

Why: Script 23's level target made the potato 13w/26w and onion 13w models
early-stop at 1-10 trees on a 26-week validation window that was a level
regime shift. The change target beat the level target on all four of these
(crop, horizon) pairs in a 5-fold rolling-origin test -- see
Model_Output/_delta_target_test_2026-12-03/.
"""
import json
import os

import numpy as np
import pandas as pd

MODES_FILE = 'target_modes.json'


def load_target_modes(model_dir):
    path = os.path.join(model_dir, MODES_FILE)
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def is_delta(modes, key):
    return modes.get(key, 'level') == 'delta'


def restore_log_price(modes, key, raw_pred, X):
    """raw_pred: model.predict(X) output. X: the feature DataFrame the model was
    scored on (must hold the 'log_price' column). Returns the predicted
    log1p(price) at t+h."""
    raw = np.asarray(raw_pred, dtype=float)
    if not is_delta(modes, key):
        return raw
    origin = pd.to_numeric(X['log_price'], errors='coerce').to_numpy(dtype=float)
    return raw + origin
