"""Shared causal features used by both the notebook and the submitted forecaster."""
import numpy as np
import pandas as pd

GROUP_SIZES = {'hourly': 24, 'spatial': 8, 'calendar': 4,
               'multiday': 11, 'trends': 4, 'location': 2}


def feature_groups(history, issue_time, neighbours, xy, extended=True):
    """Use readings only through issue_time; no fitted statistics or future rows."""
    t = pd.Timestamp(issue_time)
    window = history.loc[:t].iloc[-(168 if extended else 24):].to_numpy(dtype=float)
    required = 168 if extended else 24
    if len(window) < required or history.loc[:t].index[-1] != t:
        raise ValueError('Insufficient hourly history or missing issue time')
    current = window[-1]
    n = len(current)
    last24 = window[-24:]
    day = (t.normalize() - pd.Timestamp('2024-01-01')).days
    season = [np.sin(2 * np.pi * day / 365), np.cos(2 * np.pi * day / 365)]
    hourly = last24[::-1].T
    nn10 = neighbours[:, :10]
    if not extended:
        return {'baseline': np.column_stack([
            hourly, current[nn10].mean(axis=1), last24.mean(axis=0)[nn10].mean(axis=1),
            np.full(n, current.mean()), np.tile(season, (n, 1))])}
    spatial = []
    for k in (3, 10, 30):
        near = neighbours[:, :k]
        spatial.extend([current[near].mean(axis=1), last24.mean(axis=0)[near].mean(axis=1)])
    spatial.extend([np.full(n, current.mean()), np.full(n, last24.mean())])
    calendar = np.tile(season + [np.sin(2 * np.pi * t.dayofweek / 7),
                                np.cos(2 * np.pi * t.dayofweek / 7)], (n, 1))
    multiday = [window[-1 - h] for h in (24, 48, 72, 120, 144)]
    for h in (48, 72, 168):
        multiday.extend([window[-h:].mean(axis=0), window[-h:].std(axis=0)])
    trends = [current - window[-25], current - window[-49],
              window[-6:].mean(axis=0) - window[-12:-6].mean(axis=0),
              last24.mean(axis=0) - window[-48:-24].mean(axis=0)]
    return {'hourly': hourly, 'spatial': np.column_stack(spatial), 'calendar': calendar,
            'multiday': np.column_stack(multiday), 'trends': np.column_stack(trends),
            'location': xy}


def join_groups(groups, selected):
    return np.column_stack([groups[name] for name in selected])
