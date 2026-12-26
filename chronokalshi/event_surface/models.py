"""Walk-forward covariance estimators in bucket and simplex coordinates."""

import numpy as np
from scipy.linalg import helmert

from .sample import CRAZY8, FUNDAMENTALS, MARKET, factor_changes, outer, terminal_cov


def psd(matrix, minimum=0.):
    eig, vectors = np.linalg.eigh((matrix + matrix.swapaxes(-1, -2)) / 2)
    return (vectors * eig.clip(min=minimum)[..., None, :]) @ vectors.swapaxes(-1, -2)


def correlation(matrix):
    volatility = np.sqrt(np.diagonal(matrix, axis1=-2, axis2=-1).clip(0))
    denom = outer(volatility)
    return np.divide(matrix, denom, out=np.full_like(matrix, np.nan), where=denom > 1e-12)


def moment(x):
    return outer(x).mean(axis=0)


def bucket_matrix(matrix, basis):
    return basis @ matrix @ basis.T


def conditional(train_state, score_state, targets, global_mean, prior=100):
    result = np.broadcast_to(global_mean, (len(score_state), *np.shape(global_mean))).copy()
    for state in np.unique(score_state):
        values = targets[train_state == state]
        result[score_state == state] = (values.sum(axis=0) + prior * global_mean) / (len(values) + prior)
    return result


def regimes(sample):
    frame = sample.features
    location = frame.past_location
    scale = frame.past_scale
    repriced = frame.past_rms > .085
    return np.select(
        [frame.maximum > .82, repriced, scale > .35, scale < -.35, location > .45, location < -.45],
        [5, 4, 2, 3, 0, 1], default=6,
    )


REGIMES = ["Warmer", "Colder", "Expansion", "Compression", "Repricing", "Convergence", "Quiet/mixed"]


def states(sample):
    frame = sample.features
    return (frame.time_band.to_numpy() * 6
            + np.digitize(frame.entropy, [.65, 1.15]) * 2
            + (frame.quote_coverage.to_numpy() >= .5))


def rolling(history, prior, weighted=False):
    valid = np.isfinite(history).all(axis=-1)
    weights = valid * (.83 ** np.arange(history.shape[1]) if weighted else 1.)
    clean = np.nan_to_num(history)
    total = weights.sum(axis=1)
    alpha = np.divide(total, total + 5)
    mean = (weights[..., None] * clean).sum(axis=1) / (total[:, None] + 5)
    second = np.einsum("nt,nti,ntj->nij", weights, clean, clean) / (total[:, None, None] + 5)
    return second + (1 - alpha[:, None, None]) * prior - outer(mean)


def dynamic_correlation(history, base):
    """Fixed-parameter DCC-style estimator with shrinkage and partial-evidence updates."""
    h = history.shape[1]
    weights = .86 ** np.arange(h)
    observed = np.isfinite(history)
    clean = np.nan_to_num(history)
    prior_var = np.diag(base).clip(1e-8)
    mass = np.einsum("t,nti->ni", weights, observed)
    v = (np.einsum("t,nti->ni", weights, clean**2) + 4 * prior_var) / (mass + 4)

    # Standardize each innovation using older observations. A missing innovation leaves its
    # standardized cross-product at the prior in the usual DCC recursion.
    older_sum = np.cumsum((clean**2)[:, ::-1], axis=1)[:, ::-1] - clean**2
    older_count = np.cumsum(observed[:, ::-1], axis=1)[:, ::-1] - observed
    z = clean / np.sqrt((older_sum + 4 * prior_var) / (older_count + 4))
    pair_weights = weights[None, :, None, None] * observed[..., :, None] * observed[..., None, :]
    q = (np.einsum("t,nti,ntj->nij", weights, z, z) + 5 * correlation(base)) / (pair_weights.sum(axis=1) + 5)
    q = psd(q, 1e-6)
    return correlation(q) * outer(np.sqrt(v))


def raw_prior(raw, fallback):
    observed = np.isfinite(raw).astype(float)
    clean = np.nan_to_num(raw)
    counts = observed.T @ observed
    return psd((clean.T @ clean + 40 * fallback) / (counts + 40), 1e-8)


def features(sample, fundamentals=False, crazy=False):
    columns = MARKET + (FUNDAMENTALS if fundamentals else []) + (CRAZY8 if crazy else [])
    return np.column_stack([sample.features[columns].to_numpy(float), sample.p]).astype("float32")


def xgb_cov(x, y, score, seed):
    from xgboost import XGBRegressor

    n = y.shape[1]
    upper = np.triu_indices(n)
    scale = np.trace(y.mean(axis=0)).clip(1e-8)
    model = XGBRegressor(n_estimators=65, max_depth=4, learning_rate=.07, tree_method="hist",
                         multi_strategy="multi_output_tree", subsample=.85, min_child_weight=25,
                         random_state=seed, n_jobs=3)
    model.fit(x, y[:, upper[0], upper[1]] / scale)
    output = np.zeros((len(score), n, n))
    output[:, upper[0], upper[1]] = model.predict(score) * scale
    output[:, upper[1], upper[0]] = output[:, upper[0], upper[1]]
    return psd(output)


def neural_cov(x, y, score, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    n = y.shape[1]
    rank = 3
    present = np.isfinite(x)
    count = present.sum(axis=0).clip(1)
    loc = np.nansum(x, axis=0) / count
    scale = np.sqrt(np.nansum((x - loc)**2, axis=0) / count).clip(1e-4)

    def transform(values):
        standard = np.nan_to_num((values - loc) / scale).clip(-8, 8)
        return torch.from_numpy(np.column_stack([standard, np.isfinite(values)]).astype("float32"))

    train_x, test_x = transform(x), transform(score)
    variance_scale = float(np.trace(y.mean(axis=0)).clip(1e-8))
    target = torch.from_numpy((y / variance_scale).astype("float32"))
    model = nn.Sequential(nn.Linear(train_x.shape[1], 48), nn.SiLU(), nn.Linear(48, 32),
                          nn.SiLU(), nn.Linear(32, n * (rank + 1)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.003)

    def covariance(value):
        output = model(value)
        factor = output[:, :n * rank].reshape(-1, n, rank)
        diagonal = torch.nn.functional.softplus(output[:, n * rank:] - 3)
        return factor @ factor.transpose(1, 2) + torch.diag_embed(diagonal)

    for _ in range(12):
        for index in torch.randperm(len(train_x)).split(256):
            prediction = covariance(train_x[index])
            loss = (prediction - target[index]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return covariance(test_x).numpy() * variance_scale


def fit_predict(train, test, seed=42, *, use_ml=True):
    train = train.subset(np.isfinite(train.move).all(axis=1))
    if not len(train.p):
        raise ValueError("No usable covariance labels in the training window")
    n = train.p.shape[1]
    basis = helmert(n).T
    move = train.move @ basis
    target = outer(move)
    static = moment(move)
    projection = basis @ basis.T
    predict = {
        "Static": np.broadcast_to(bucket_matrix(static, basis), (len(test.p), n, n)),
        "Rolling": bucket_matrix(rolling(test.past @ basis, static), basis),
        "EWMA": bucket_matrix(rolling(test.past @ basis, static, weighted=True), basis),
        "Conditional": bucket_matrix(conditional(states(train), states(test), target, static), basis),
        "Regimes": bucket_matrix(conditional(regimes(train), regimes(test), target, static), basis),
        "DCC bucket": projection @ dynamic_correlation(test.past,
                                                        psd(moment(train.move), 1e-8)) @ projection,
    }
    # The raw fit retains same-source labels and does not use simplex geometry for its updates.
    raw = raw_prior(train.raw_move, bucket_matrix(static, basis))
    predict["DCC raw"] = dynamic_correlation(test.past_raw, raw)
    increment = np.log(train.future.clip(.005)) - np.log(train.p.clip(.005))
    log_static = psd(moment(increment @ basis), 1e-8)
    log_pred = dynamic_correlation(test.past_log @ basis, log_static)
    jacobian = terminal_cov(test.p) @ basis
    predict["DCC ILR"] = jacobian @ log_pred @ jacobian.transpose(0, 2, 1)

    shocks, residual = factor_changes(train.move, train.exposure)
    factor_cov = conditional(states(train), states(test), outer(shocks), moment(shocks))
    res = conditional(states(train), states(test), outer(residual), moment(residual))
    systematic = test.exposure @ factor_cov @ test.exposure.transpose(0, 2, 1)
    predict.update({"Factors": systematic + res, "Factors only": systematic})

    # Estimate a time-conditional fraction of the remaining uncertainty spent over this horizon.
    terminal = terminal_cov(train.p)
    numerator = (outer(train.move) * terminal).sum(axis=(1, 2))
    denominator = (terminal**2).sum(axis=(1, 2))
    ratio = numerator.sum() / max(denominator.sum(), 1e-12)
    training_band, scoring_band = train.features.time_band.to_numpy(), test.features.time_band.to_numpy()
    scale = np.full(len(test.p), ratio)
    for band in np.unique(scoring_band):
        group = training_band == band
        scale[scoring_band == band] = (numerator[group].sum() + 10 * ratio) / (denominator[group].sum() + 10)
    predict["Martingale"] = terminal_cov(test.p) * scale.clip(0, 1)[:, None, None]

    if use_ml:
        x, score = features(train), features(test)
        predict["XGBoost market"] = bucket_matrix(xgb_cov(x, target, score, seed), basis)
        predict["Neural factor"] = bucket_matrix(neural_cov(x, target, score, seed), basis)
        predict["XGBoost weather"] = bucket_matrix(xgb_cov(features(train, True), target,
                                                            features(test, True), seed), basis)
        train_c8 = np.isfinite(train.features.c8_mean_gap).to_numpy()
        test_c8 = np.isfinite(test.features.c8_mean_gap).to_numpy()
        if train.features.loc[train_c8, "day"].nunique() >= 20 and test_c8.any():
            for name, weather, crazy in [("Matched market", False, False), ("Matched weather", True, False),
                                         ("Matched Crazy 8", True, True)]:
                value = xgb_cov(features(train, weather, crazy)[train_c8], target[train_c8],
                                features(test, weather, crazy)[test_c8], seed)
                full = np.full((len(test.p), n, n), np.nan)
                full[test_c8] = bucket_matrix(value, basis)
                predict[name] = full
    return predict
