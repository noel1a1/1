"""Trains the claim risk model on INVENTED claims and measures it on others from the same recipe.

Run: uv run python -m training.train_risk

READ THIS BEFORE QUOTING A NUMBER. The patterns below were written by us, so a good score shows
that the method works, not that ADRIAN can catch real fraud. The threshold rule was fixed before
any score was seen: catch the most abuse while sending at most 3% of honest claims to a person.
"""

import json

import numpy as np
import xgboost as xgb
from scipy.stats import binomtest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adrian.domain.models import RiskFacts
from adrian.models.risk import FACTS, MODEL_FILE, table
from training.track import track

CLAIMS, ABUSE_RATE, MOST_HONEST = 30_000, 0.05, 0.03


def invent(count: int, seed: int) -> tuple[list[RiskFacts], np.ndarray]:
    """Honest and abusive claims overlap on every fact, and 3% of the labels are wrong."""
    rng = np.random.default_rng(seed)
    abuse = rng.random(count) < ABUSE_RATE
    other_orders = rng.geometric(0.15, count) - 1  # many customers are new; the same for both
    share = rng.beta(np.where(abuse, 2.2, 1.0), np.where(abuse, 3.5, 11.0))
    earlier = rng.binomial(other_orders, share)
    amount = np.exp(rng.normal(np.where(abuse, 7.2, 6.5), 0.8)).clip(49, 60_000)
    days = np.where(
        abuse & (rng.random(count) < 0.4), rng.integers(5, 9, count), rng.geometric(0.35, count)
    )
    damage = rng.beta(np.where(abuse, 1.5, 4), np.where(abuse, 2.0, 1.5))
    match = rng.beta(np.where(abuse, 2.0, 6), 1.5)
    no_photo = rng.random(count) < np.where(abuse, 0.35, 0.25)
    differs = rng.random(count) < np.where(abuse, 0.10, 0.01)
    label = abuse ^ (rng.random(count) < 0.03 * np.where(abuse, 1, ABUSE_RATE))
    claims = [
        RiskFacts(
            earlier_claims=int(earlier[i]),
            claim_share=float(earlier[i] / other_orders[i]) if other_orders[i] else None,
            amount_rupees=float(amount[i]),
            days_since_delivery=int(days[i]),
            damage_score=None if no_photo[i] else float(damage[i]),
            item_match_score=None if no_photo[i] else float(match[i]),
            bill_differs=bool(differs[i]),
        )
        for i in range(count)
    ]
    return claims, label.astype(int)


def main() -> None:
    names = list(FACTS)
    (train, y_train), (held, y_held), (test, y_test) = (
        invent(n, seed) for n, seed in ((CLAIMS, 11), (10_000, 12), (10_000, 13))
    )
    x_train, x_held, x_test = table(train), table(held), table(test)
    model = xgb.train(
        {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 4,
            "eta": 0.05,
            "subsample": 0.8,
            "seed": 0,
        },
        xgb.DMatrix(x_train, y_train, feature_names=names),
        num_boost_round=1000,
        evals=[(xgb.DMatrix(x_held, y_held, feature_names=names), "validation")],
        early_stopping_rounds=30,
        verbose_eval=False,
    )
    simple = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=1000))
    simple.fit(x_train, y_train)
    scorers = {
        "XGBoost": lambda x: model.predict(xgb.DMatrix(x, feature_names=names)),
        "Logistic regression": lambda x: simple.predict_proba(x)[:, 1],
        "Only past claims": lambda x: x[:, 0] / 20,
    }
    print(f"INVENTED claims: {len(train)} to train, {len(held)} validation, {len(test)} test")
    for name, scorer in scorers.items():
        limit = float(np.quantile(scorer(x_held)[y_held == 0], 1 - MOST_HONEST))
        limit = np.nextafter(limit, 2)
        said, found = scorer(x_test), scorer(x_test) >= limit
        caught, honest = int(found[y_test == 1].sum()), int(found[y_test == 0].sum())
        low, high = binomtest(caught, int(y_test.sum())).proportion_ci()
        print(f"{name}: threshold {limit:.3f}, average precision", end=" ")
        print(f"{average_precision_score(y_test, said):.2f}")
        print(f"  abuse sent to a person {caught} of {y_test.sum()} ({low:.0%} to {high:.0%})")
        print(f"  honest sent to a person {honest / (y_test == 0).sum():.1%}, ", end="")
        print(f"flags that are right {caught / max(caught + honest, 1):.0%}")
        if name == "XGBoost":
            print(f"  Brier score {brier_score_loss(y_test, said):.3f} ", end="")
            print(f"(always guessing the average: {y_test.mean() * (1 - y_test.mean()):.3f})")
            for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)):
                part = (said >= lo) & (said < hi)
                print(f"  said {lo:.0%} to {min(hi, 1):.0%}: n={part.sum()}, ", end="")
                print(f"average said {said[part].mean():.0%}, true {y_test[part].mean():.0%}")
    score = scorers["XGBoost"]
    limit = np.nextafter(np.quantile(score(x_held)[y_held == 0], 1 - MOST_HONEST), 2)
    first_orders = x_test[np.isnan(x_test[:, 1]) & (y_test == 0)]
    share = (score(first_orders) >= limit).mean()
    print(f"honest first orders sent to a person: {share:.1%} of {len(first_orders)}")
    print(f"exact threshold {limit:.5f}")
    pushes = model.predict(xgb.DMatrix(x_test, feature_names=names), pred_contribs=True)[:, :-1]
    print("average push (SHAP):", end=" ")
    print(json.dumps(dict(zip(names, np.abs(pushes).mean(0).round(2).tolist(), strict=True))))
    MODEL_FILE.parent.mkdir(exist_ok=True)
    model.save_model(MODEL_FILE)
    said = score(x_test)
    track(
        "claim-risk",
        {"data": "INVENTED", "rows": CLAIMS, "max_depth": 4, "eta": 0.05, "seed": 0},
        {
            "threshold": float(limit),
            "average_precision": float(average_precision_score(y_test, said)),
            "brier": float(brier_score_loss(y_test, said)),
            "abuse_caught": float((said[y_test == 1] >= limit).mean()),
            "honest_flagged": float((said[y_test == 0] >= limit).mean()),
        },
        MODEL_FILE,
    )
    print(f"saved {MODEL_FILE.name}, {MODEL_FILE.stat().st_size // 1000} KB")


if __name__ == "__main__":
    main()
