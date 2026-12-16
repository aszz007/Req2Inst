"""Refit cross64 and fusion calibration exclusively on validation sources."""

from types import SimpleNamespace

import numpy as np
import torch
from rouge_score.rouge_scorer import RougeScorer
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from sklearn.model_selection import StratifiedGroupKFold
from tokenizers import Tokenizer

from .consensus import split
from .data import EXPERTS, atomic, read, references
from .evidence import learned_evidence
from .prompts import encode, load, prompt
from .ranker import EPOCHS, PAIRS, TIE, Config, preprocess, surface, train


def collect(base, work, part, rows):
    out = work / "Evidence" / part
    if all((out / f"{i:04d}.json").exists() for i in range(len(rows))):
        return
    lm = load(base, work / "Adapters", EXPERTS)
    decoder = SimpleNamespace(
        model=lm.model, device=torch.device(lm.device), _encode=lambda texts: encode(lm, texts[0])
    )
    with torch.no_grad():
        for i, row in enumerate(rows):
            torch.cuda.reset_peak_memory_stats()
            dest = out / f"{i:04d}.json"
            if dest.exists():
                continue
            cols = read(work / "experts" / part / f"{i:04d}.json")["columns"]
            candidates = [cols[e]["raw_token_ids"][:64] for e in EXPERTS]
            atomic(
                dest,
                dict(
                    row_id=row["row_id"],
                    **learned_evidence(decoder, prompt(row), candidates, 512),
                    peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                ),
            )
            print("cross64", part, i + 1, row["row_id"], flush=True)


def features(rows, columns, tokenizer, evidence, domains):
    surface64, _ = surface(rows, columns, tokenizer, (64,))
    js = np.asarray([p["js"] for p in evidence])
    entropy = np.asarray([p["first_entropy"] for p in evidence])
    shift = np.asarray([p["shift"] for p in evidence])
    ix, diag = np.arange(len(rows)), np.arange(4)
    prefill = np.stack(
        (
            np.log1p(shift),
            entropy[:, :4],
            entropy[:, :4] - entropy[:, -1:],
            js[:, :4, 4],
            js[:, :4, :4].sum(2) / 3,
            js[ix, domains, :4],
            js[:, 3, :4],
        ),
        axis=2,
    )
    raw = np.asarray([p["score"] for p in evidence])
    if raw.shape != (len(rows), 5, 4, 3, 4) or not np.isfinite(raw).all():
        raise ValueError("Unexpected cross64 evidence")
    lp = raw[:, :, :, 1, 0]
    own = lp[:, diag, diag]
    cross = np.stack(
        (
            -own,
            raw[:, diag, diag, 1, 1],
            raw[:, diag, diag, 1, 2],
            (lp[:, :4].sum(1) - own) / 3,
            lp[ix, domains],
            lp[:, 3],
            own - lp[:, -1],
        ),
        axis=2,
    )
    return np.concatenate(
        (surface64[64], prefill - prefill.mean(1, keepdims=True), cross - cross.mean(1, keepdims=True)),
        axis=2,
    )


def fit_temperature(scores, q, indices):
    left, right = np.argsort(-scores[indices], axis=1, kind="stable")[:, :2].T
    gap = scores[indices, left] - scores[indices, right]
    target = expit((q[indices, left] - q[indices, right]) / 0.05)

    def objective(inverse):
        x = inverse * gap
        return float((np.logaddexp(0, x) - x * target).mean() + 0.002 * (inverse - 1) ** 2)

    return 1 / float(minimize_scalar(objective, bounds=(0.25, 4.0), method="bounded").x)


def make_routes(scores, rows, tau):
    routes = {}
    for row, logits in zip(rows, scores, strict=True):
        a, b, c, _ = np.argsort(-logits, kind="stable")
        w = float(expit((logits[a] - logits[b]) / tau))
        routes[row["row_id"]] = {
            "pair": [EXPERTS[a], EXPERTS[b]],
            "weights": [w, 1 - w],
            "third": EXPERTS[c],
            "third_prob": float(softmax(logits)[c]),
        }
    return routes


def optimise(x, q, groups, domains):
    exact = q[:, PAIRS].min(axis=2) >= np.sort(q, axis=1)[:, -2, None] - TIE
    exact &= q[:, PAIRS].max(axis=2) >= q.max(1, keepdims=True) - TIE
    choices = {}
    cv = StratifiedGroupKFold(4, shuffle=True, random_state=42)
    for gamma in (0.0, 0.5):
        for beta in (0.0, 0.3, 0.5):
            cfg = Config(feature="cross64", gamma=gamma, beta=beta)
            predictions = {epoch: np.zeros_like(q) for epoch in EPOCHS}
            for train_ids, held in cv.split(x, domains, groups):
                assert not set(groups[train_ids]) & set(groups[held])
                z = preprocess(x, train_ids)
                history, _, _ = train(z, q, exact, train_ids, held, cfg, 42)
                for epoch, pred in history.items():
                    predictions[epoch][held] = pred
            for epoch, pred in predictions.items():
                pair = np.sort(np.argsort(-pred, axis=1, kind="stable")[:, :2], axis=1)
                hit = exact[(np.arange(len(q))[:, None]), np.arange(len(PAIRS))]
                matching = (pair[:, None, :] == PAIRS).all(2)
                pair_best = np.take_along_axis(q, pair, 1).max(1)
                baseline = np.maximum(q[np.arange(len(q)), domains], q[:, 3])
                gain = float((pair_best - baseline).mean())
                choices[(gamma, beta, epoch)] = (
                    (int(gain >= -TIE), float((hit & matching).sum() / len(q)), gain, -epoch),
                    pred,
                )
    gamma, beta, epoch = max(choices, key=lambda key: choices[key][0])
    return Config(feature="cross64", gamma=gamma, beta=beta), epoch, choices[(gamma, beta, epoch)][1], exact


def load_features(base, work, part, rows):
    cols, evidence = [], []
    for i, row in enumerate(rows):
        col = read(work / "experts" / part / f"{i:04d}.json")
        item = read(work / "Evidence" / part / f"{i:04d}.json")
        if not row["row_id"] == col["row_id"] == item["row_id"]:
            raise ValueError("cross64 shard identity mismatch")
        cols.append(col)
        evidence.append(item)
    domains = np.array([EXPERTS.index(r["domain"]) for r in rows])
    x = features(rows, cols, Tokenizer.from_file(str(base / "tokenizer.json")), evidence, domains)
    return x, domains, cols


def fit(base, work, val, smoke=False):
    if (work / "RouterFit.json").exists():
        return
    torch.set_num_threads(1)
    x, domains, cols = load_features(base, work, "val", val)
    scorer = RougeScorer(["rougeL"], use_stemmer=False)

    def rouge(ref, text):
        return scorer.score(ref, text)["rougeL"].fmeasure

    refs = references("val")
    q = np.array(
        [
            [rouge(refs[r["row_id"]], cols[i]["columns"][e]["text"]) for e in EXPERTS]
            for i, r in enumerate(val)
        ]
    )
    n = len(q)
    fit_ids = np.arange(n)
    if smoke:
        cfg, epoch = Config(feature="cross64"), 2
        exact = (q[:, PAIRS].min(2) >= np.sort(q, axis=1)[:, -2, None] - TIE) & (
            q[:, PAIRS].max(2) >= q.max(1, keepdims=True) - TIE
        )
        oof = None
    else:
        cfg, epoch, oof, exact = optimise(x, q, np.asarray([r["group_id"] for r in val]), domains)
    scaled = preprocess(x, fit_ids)
    history, model, _ = train(scaled, q, exact, fit_ids, fit_ids, cfg, 42, epoch)
    tau = 1.0 if smoke else fit_temperature(oof, q, fit_ids)
    bias = {}
    for d in EXPERTS[:3]:
        residual = []
        for i, row in enumerate(val):
            if row["domain"] != d:
                continue
            ref = split(refs[row["row_id"]])
            a, b = (split(cols[i]["columns"][e]["text"]) for e in (d, "general"))
            if ref and a and b:
                residual.append(
                    np.array([rouge(r, x) - rouge(r, y) for r, x, y in zip(ref, a, b, strict=True)])
                    - (q[i, EXPERTS.index(d)] - q[i, 3])
                )
        count = len(residual)
        bias[d] = (
            np.clip(np.mean(residual, axis=0) * count / (count + 20) / 0.05, -0.5, 0.5).tolist()
            if count
            else [0.0] * 3
        )
    torch.save(model.state_dict(), work / "Router.pt.tmp")
    (work / "Router.pt.tmp").replace(work / "Router.pt")
    atomic(
        work / "RouterFit.json",
        {
            "smoke": smoke,
            "epochs": epoch,
            "config": vars(cfg),
            "tau": tau,
            "domain_vs_general_log_bias": bias,
            "mean": x.mean(axis=(0, 1)).tolist(),
            "std": x.std(axis=(0, 1)).clip(1e-5).tolist(),
            "smoke_routes": make_routes(history[epoch], val, tau) if smoke else None,
        },
    )


def predict(base, work, test, smoke=False):
    from time import perf_counter

    from .ranker import Scorer

    if (work / "Router.json").exists():
        return
    cfg = read(work / "RouterFit.json")
    if smoke:
        atomic(
            work / "Router.json",
            {"val": cfg["smoke_routes"], "domain_vs_general_log_bias": cfg["domain_vs_general_log_bias"]},
        )
        return
    start = perf_counter()
    values, _, _ = load_features(base, work, "test", test)
    x = np.clip(
        (values.astype(np.float32) - np.asarray(cfg["mean"], dtype=np.float32))
        / np.asarray(cfg["std"], dtype=np.float32),
        -5,
        5,
    )
    model = Scorer(x.shape[-1], cfg["config"]["architecture"])
    model.load_state_dict(torch.load(work / "Router.pt", map_location="cpu", weights_only=True))
    model.eval()
    prep = (perf_counter() - start) / len(test)
    routes = {}
    with torch.inference_mode():
        for i, row in enumerate(test):
            start = perf_counter()
            logits = model(torch.from_numpy(x[i : i + 1])).numpy()
            route = make_routes(logits, [row], cfg["tau"])[row["row_id"]]
            route["cpu_seconds"] = prep + perf_counter() - start
            routes[row["row_id"]] = route
    atomic(
        work / "Router.json",
        {"test": routes, "domain_vs_general_log_bias": cfg["domain_vs_general_log_bias"]},
    )
