"""
rnn_numpy.py
Small GRU and LSTM regressors written in NumPy (no deep-learning library is needed).

Each model reads a batch of sequences X with shape (batch, steps, features) and predicts one number per
sequence from the last hidden state. Gradients are computed by backpropagation through time and checked
against finite differences in gradient_check().
"""
import numpy as np


def _sigmoid(a):
    return 0.5 * (1.0 + np.tanh(0.5 * a))          # numerically stable logistic


def _orthogonal(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))


def _glorot(rng, n_in, n_out):
    lim = np.sqrt(6.0 / (n_in + n_out))
    return rng.uniform(-lim, lim, size=(n_in, n_out))


class GRURegressor:
    """Gated recurrent unit (Cho et al. 2014 form) with a linear read-out of the last hidden state."""

    kind = 'GRU'

    def __init__(self, n_in, n_hidden, seed=0):
        rng = np.random.default_rng(seed)
        H = n_hidden
        self.H = H
        self.p = {
            'Wx': np.concatenate([_glorot(rng, n_in, H) for _ in range(3)], axis=1),   # update, reset, candidate
            'Uh': np.concatenate([_orthogonal(rng, H) for _ in range(2)], axis=1),    # update, reset
            'Un': _orthogonal(rng, H),                                               # candidate
            'b': np.zeros(3 * H),
            'Wo': rng.normal(scale=0.1, size=(H, 1)),
            'bo': np.zeros(1),
        }

    def forward(self, X):
        B, T, _ = X.shape
        H = self.H
        p = self.p
        h = np.zeros((B, H))
        cache = []
        for t in range(T):
            x = X[:, t, :]
            xw = x @ p['Wx'] + p['b']
            hw = h @ p['Uh']
            z = _sigmoid(xw[:, :H] + hw[:, :H])
            r = _sigmoid(xw[:, H:2 * H] + hw[:, H:])
            rh = r * h
            n = np.tanh(xw[:, 2 * H:] + rh @ p['Un'])
            h_new = (1.0 - z) * n + z * h
            cache.append((x, h, z, r, rh, n))
            h = h_new
        yhat = (h @ p['Wo'] + p['bo'])[:, 0]
        return yhat, (cache, h)

    def backward(self, state, dyhat):
        cache, hT = state
        p = self.p
        H = self.H
        g = {k: np.zeros_like(v) for k, v in p.items()}
        dy = dyhat[:, None]
        g['Wo'] = hT.T @ dy
        g['bo'] = dy.sum(axis=0)
        dh = dy @ p['Wo'].T
        for x, h, z, r, rh, n in reversed(cache):
            dz = dh * (h - n)
            dn = dh * (1.0 - z)
            dh_prev = dh * z
            dn_pre = dn * (1.0 - n * n)
            g['Un'] += rh.T @ dn_pre
            drh = dn_pre @ p['Un'].T
            dr = drh * h
            dh_prev += drh * r
            dz_pre = dz * z * (1.0 - z)
            dr_pre = dr * r * (1.0 - r)
            dzr = np.concatenate([dz_pre, dr_pre], axis=1)
            g['Uh'] += h.T @ dzr
            dh_prev += dzr @ p['Uh'].T
            dall = np.concatenate([dz_pre, dr_pre, dn_pre], axis=1)
            g['Wx'] += x.T @ dall
            g['b'] += dall.sum(axis=0)
            dh = dh_prev
        return g


class LSTMRegressor:
    """Long short-term memory cell with a linear read-out of the last hidden state."""

    kind = 'LSTM'

    def __init__(self, n_in, n_hidden, seed=0):
        rng = np.random.default_rng(seed)
        H = n_hidden
        self.H = H
        b = np.zeros(4 * H)
        b[H:2 * H] = 1.0                                       # forget-gate bias starts at 1
        self.p = {
            'Wx': np.concatenate([_glorot(rng, n_in, H) for _ in range(4)], axis=1),   # input, forget, output, cell
            'Uh': np.concatenate([_orthogonal(rng, H) for _ in range(4)], axis=1),
            'b': b,
            'Wo': rng.normal(scale=0.1, size=(H, 1)),
            'bo': np.zeros(1),
        }

    def forward(self, X):
        B, T, _ = X.shape
        H = self.H
        p = self.p
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        cache = []
        for t in range(T):
            x = X[:, t, :]
            a = x @ p['Wx'] + h @ p['Uh'] + p['b']
            i = _sigmoid(a[:, :H])
            f = _sigmoid(a[:, H:2 * H])
            o = _sigmoid(a[:, 2 * H:3 * H])
            gg = np.tanh(a[:, 3 * H:])
            c_new = f * c + i * gg
            tc = np.tanh(c_new)
            h_new = o * tc
            cache.append((x, h, c, i, f, o, gg, tc))
            h, c = h_new, c_new
        yhat = (h @ p['Wo'] + p['bo'])[:, 0]
        return yhat, (cache, h)

    def backward(self, state, dyhat):
        cache, hT = state
        p = self.p
        g = {k: np.zeros_like(v) for k, v in p.items()}
        dy = dyhat[:, None]
        g['Wo'] = hT.T @ dy
        g['bo'] = dy.sum(axis=0)
        dh = dy @ p['Wo'].T
        dc = np.zeros_like(dh)
        for x, h, c, i, f, o, gg, tc in reversed(cache):
            do = dh * tc
            dct = dc + dh * o * (1.0 - tc * tc)
            di = dct * gg
            df = dct * c
            dg = dct * i
            dc = dct * f
            da = np.concatenate([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - gg * gg)], axis=1)
            g['Wx'] += x.T @ da
            g['Uh'] += h.T @ da
            g['b'] += da.sum(axis=0)
            dh = da @ p['Uh'].T
        return g


MODELS = {'GRU': GRURegressor, 'LSTM': LSTMRegressor}
DECAY_KEYS = ('Wx', 'Uh', 'Un', 'Wo')          # weight decay on weights, not biases


def mse_and_grad(model, X, y):
    yhat, state = model.forward(X)
    err = yhat - y
    loss = float(np.mean(err ** 2))
    grads = model.backward(state, 2.0 * err / len(y))
    return loss, grads


def train(kind, n_hidden, Xtr, ytr, Xva, yva, seed=0, lr=3e-3, weight_decay=1e-4, batch_size=64,
          max_epochs=400, patience=40, clip=1.0):
    """AdamW with global-norm clipping; returns the parameters with the best validation MSE."""
    rng = np.random.default_rng(seed + 10_000)
    model = MODELS[kind](Xtr.shape[2], n_hidden, seed=seed)
    m = {k: np.zeros_like(v) for k, v in model.p.items()}
    v = {k: np.zeros_like(v_) for k, v_ in model.p.items()}
    b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
    best = (np.inf, None, 0)
    history = []
    for epoch in range(max_epochs):
        order = rng.permutation(len(ytr))
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            _, grads = mse_and_grad(model, Xtr[idx], ytr[idx])
            norm = np.sqrt(sum(float((gv ** 2).sum()) for gv in grads.values()))
            scale = min(1.0, clip / (norm + 1e-12))
            step += 1
            for k in model.p:
                gk = grads[k] * scale
                m[k] = b1 * m[k] + (1 - b1) * gk
                v[k] = b2 * v[k] + (1 - b2) * gk * gk
                mh = m[k] / (1 - b1 ** step)
                vh = v[k] / (1 - b2 ** step)
                model.p[k] -= lr * mh / (np.sqrt(vh) + eps)
                if k in DECAY_KEYS:
                    model.p[k] -= lr * weight_decay * model.p[k]
        va = float(np.mean((predict(model, Xva) - yva) ** 2))
        history.append(va)
        if va < best[0] - 1e-6:
            best = (va, {k: w.copy() for k, w in model.p.items()}, epoch)
        elif epoch - best[2] >= patience:
            break
    model.p = best[1]
    model.best_epoch = best[2]
    model.best_val_mse = best[0]
    model.history = history
    return model


def predict(model, X, batch_size=2048):
    out = [model.forward(X[s:s + batch_size])[0] for s in range(0, len(X), batch_size)]
    return np.concatenate(out) if out else np.zeros(0)


def gradient_check(kind, seed=0, B=5, T=4, D=6, H=5, eps=1e-6):
    """Largest relative error between backprop and centred finite differences, over every parameter entry."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(B, T, D))
    y = rng.normal(size=B)
    model = MODELS[kind](D, H, seed=seed)
    for k in model.p:                                   # random non-trivial parameters
        model.p[k] = rng.normal(scale=0.5, size=model.p[k].shape)
    _, grads = mse_and_grad(model, X, y)
    worst = 0.0
    for k, w in model.p.items():
        it = np.nditer(w, flags=['multi_index'])
        for _ in it:
            ix = it.multi_index
            old = w[ix]
            w[ix] = old + eps
            lp = float(np.mean((model.forward(X)[0] - y) ** 2))
            w[ix] = old - eps
            lm = float(np.mean((model.forward(X)[0] - y) ** 2))
            w[ix] = old
            num = (lp - lm) / (2 * eps)
            rel = abs(num - grads[k][ix]) / max(1e-8, abs(num) + abs(grads[k][ix]))
            worst = max(worst, rel)
    return worst


if __name__ == '__main__':
    for kind in MODELS:
        print(f'{kind}: max relative gradient error = {gradient_check(kind):.2e}')
