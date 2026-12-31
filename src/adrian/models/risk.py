"""How unusual a claim looks, from records and photo scores. A high score sends it to a person.

XGBoost adds up many small decision trees, each correcting the ones before it. SHAP values then
split one score into how much each fact pushed it up or down, so a reviewer sees the reasons.

The model is trained on INVENTED claims, because no public data links claims to confirmed abuse.
It never sees mood, wording, language or voice, and a low score never helps a claim.
"""

from pathlib import Path

import numpy as np
import xgboost as xgb

from adrian.domain.models import RiskCheck, RiskFacts
from adrian.settings import ROOT

MODEL_FILE = ROOT / "models" / "risk.json"
FACTS = {
    "earlier_claims": "claims on other orders",
    "claim_share": "share of other orders with a claim",
    "amount_rupees": "order amount",
    "days_since_delivery": "days since delivery",
    "damage_score": "how visible the damage is",
    "item_match_score": "how well the photo matches the item",
    "bill_differs": "bill differs from the order",
}


def table(claims: list[RiskFacts]) -> np.ndarray:
    """Missing facts stay empty (NaN); XGBoost learns what to do without them."""
    rows = [[getattr(claim, name) for name in FACTS] for claim in claims]
    return np.array(rows, dtype=np.float32)


class XgbRisk:
    def __init__(self, path: Path = MODEL_FILE):
        self._model = xgb.Booster(model_file=str(path))
        if self._model.feature_names != list(FACTS):
            raise ValueError("risk model was trained on different facts")

    def check(self, facts: RiskFacts) -> RiskCheck:
        data = xgb.DMatrix(table([facts]), feature_names=list(FACTS))
        score = float(self._model.predict(data)[0])
        pushes = self._model.predict(data, pred_contribs=True)[0][:-1]  # SHAP values
        top = [i for i in np.argsort(-pushes)[:3] if pushes[i] > 0]
        names = list(FACTS.values())
        return RiskCheck(score=score, reasons=tuple(names[i] for i in top))
