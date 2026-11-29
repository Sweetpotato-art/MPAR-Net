"""Paper power/state metrics on explicitly selected, nonduplicated samples."""
import numpy as np


def f1_score(truth, prediction):
    truth, prediction = np.asarray(truth, bool), np.asarray(prediction, bool)
    denominator = np.count_nonzero(truth) + np.count_nonzero(prediction)
    return float(2 * np.count_nonzero(truth & prediction) / denominator) if denominator else 0.0


def summarize(truth_w, prediction_w, state_probability, targets, *, block=1200,
              threshold_w=15.0, state_mode='power'):
    truth_w, prediction_w = np.asarray(truth_w), np.asarray(prediction_w)
    if truth_w.shape != prediction_w.shape or truth_w.ndim != 2 or len(truth_w) == 0:
        raise ValueError('Aligned nonempty N x K arrays are required.')
    if truth_w.shape[1] != len(targets) or not targets:
        raise ValueError('Target identities must match the metric columns.')
    if state_probability is not None:
        state_probability = np.asarray(state_probability)
        if state_probability.shape != truth_w.shape or not np.isfinite(state_probability).all() or (state_probability < 0).any() or (state_probability > 1).any():
            raise ValueError('State probabilities must be aligned, finite and in [0,1].')
    if block < 1 or not np.isfinite(truth_w).all() or not np.isfinite(prediction_w).all():
        raise ValueError('Invalid metric input.')
    if state_mode not in ('power', 'state'):
        raise ValueError('state_mode must be power or state.')
    rows = []
    for k, name in enumerate(targets):
        error = prediction_w[:, k].astype(np.float64) - truth_w[:, k].astype(np.float64)
        blocks = len(error) // block
        sae = float(np.abs(error[:blocks * block].reshape(blocks, block).sum(1)).mean() / block) if blocks else None
        true_state = truth_w[:, k] > threshold_w
        pred_state = prediction_w[:, k] > threshold_w
        power_f1 = f1_score(true_state, pred_state)
        state_f1 = (f1_score(true_state, np.round(state_probability[:, k]).astype(bool))
                    if state_probability is not None else None)
        if state_mode == 'state' and state_f1 is None:
            raise ValueError('State-head probabilities are required.')
        rows.append({'appliance': name, 'MAE_W': float(np.abs(error).mean()),
                     'SAE_W': sae, 'bias_W': float(error.mean()), 'F1_power': power_f1,
                     'F1_state': state_f1, 'F1': power_f1 if state_mode == 'power' else state_f1})
    return {'points': len(truth_w), 'appliances': rows,
            'mean': {key: (float(np.mean([row[key] for row in rows]))
                           if all(row[key] is not None for row in rows) else None)
                     for key in ('MAE_W', 'SAE_W', 'F1')},
            'SAE_block_samples': block, 'state_mode': state_mode}
