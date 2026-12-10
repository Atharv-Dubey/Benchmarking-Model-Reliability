"""Generate next-day noon forecasts with the fitted residual model."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if __package__:
    from .features import feature_groups, join_groups
else:
    from features import feature_groups, join_groups

MODEL_PATH = Path(__file__).resolve().with_name('model.pkl')


@lru_cache(maxsize=1)
def _load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError('Run forecasting/pm25_forecasting.ipynb to fit the forecaster.')
    return joblib.load(MODEL_PATH)


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """Return one 24-hour PM2.5 prediction per station for a noon IST issue time."""
    model = _load_model()
    ids = model['sensor_ids']
    # Canonical order also handles a caller supplying columns in a different order.
    past = history.loc[:issue_time, ids]
    groups = feature_groups(past, issue_time, model['neighbours'], model['xy'],
                            extended=model['kind'] != 'baseline')
    X = join_groups(groups, model['groups'])
    prediction = model['model'].predict(X)
    if model['residual']:
        prediction = prediction + past.iloc[-1].to_numpy(dtype=float)
    return pd.Series(np.clip(prediction, 0, None), index=pd.Index(ids), name='pm25_forecast')
