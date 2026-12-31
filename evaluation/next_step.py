"""Which planner picks the best next step? SYNTHETIC messages. Needs Ollama.

    uv run --env-file .env python -m evaluation.next_step validation   # choose
    uv run --env-file .env python -m evaluation.next_step test         # once, after choosing

Rule fixed before any score was seen: of the planners that give a valid plan at least 95% of the
time, the most accurate on validation; within 3 points, the fastest. A wrong step matters most
when the customer needed a person and did not get one ("left stuck").
"""

import statistics
import sys
import time
from collections import Counter
from datetime import date

import yaml
from scipy.stats import binomtest

from adrian.agent.planner import LlamaPlanner
from adrian.agent.tools import AgentPlanner
from adrian.domain.models import Action, ClaimType, Evidence, Order, PhotoCheck
from adrian.knowledge.meaning import Embedder
from adrian.knowledge.search import PolicySearch
from adrian.models.next_step import LearnedPlanner
from adrian.settings import load_company
from training.train_next_step import MESSAGES

STEP = {Action.ASK: "ask", Action.ANSWER: "quote_policy", Action.ESCALATE: "escalate"}
ORDER = Order(
    tenant_id="demokart",
    order_id="EVAL",
    customer_id="EVAL",
    product="household item",
    amount_paise=49900,
    delivered_on=date(2026, 12, 30),
    in_stock=True,
)


def main() -> None:
    part = sys.argv[1]
    if part not in ("validation", "test"):
        sys.exit("say validation or test")
    company, embedder = load_company(), Embedder()
    search = PolicySearch(company.thresholds.policy_min_score, embedder)
    rows = yaml.safe_load(MESSAGES.read_text(encoding="utf-8"))[part]
    agent = AgentPlanner(
        company,
        lambda q, order: search.search(ClaimType.OTHER, q, order),
        lambda: date(2027, 1, 1),
    )
    planners = {
        "Llama, picks from a list": LlamaPlanner(company),
        "Llama agent with tools": agent,
        "Learned ranking": LearnedPlanner(company, embedder),
    }
    agent.warm_up()
    print(f"SYNTHETIC messages, {part}: {len(rows)}")
    for name, planner in planners.items():
        right = valid = stuck = 0
        seconds, mistakes, tools = [], Counter(), Counter()
        for row in rows:
            damaged = row["waiting_for"] != "describe"
            blurred = PhotoCheck(usable=True, damage_score=0.02, item_match_score=0.99)
            kind = ClaimType.DAMAGED if damaged else ClaimType.OTHER
            evidence = Evidence(
                text=row["message"],
                claim_type=kind,
                claim_confidence=0.9 if damaged else 0.3,
                photo=blurred if row["waiting_for"] == "clearer_photo" else None,
                policies=search.search(kind, row["message"], ORDER),
            )
            start = time.perf_counter()
            try:
                plan = planner.plan(evidence, ORDER)
                chose = STEP[plan.action]
                tools.update(plan.source.split(" + ")[1:])
                valid += 1
            except Exception:
                chose = "escalate"  # what the app does when a planner fails
            seconds.append(time.perf_counter() - start)
            right += chose == row["step"]
            stuck += row["step"] == "escalate" and chose != "escalate"
            if chose != row["step"]:
                mistakes[f"{row['step']} -> {chose}"] += 1
        n, people = len(rows), sum(r["step"] == "escalate" for r in rows)
        low, high = binomtest(right, n).proportion_ci()
        print(f"{name}: right {right}/{n} = {right / n:.0%} ({low:.0%} to {high:.0%}),", end=" ")
        print(f"valid {valid}/{n}, left stuck {stuck}/{people},", end=" ")
        print(f"median {statistics.median(seconds) * 1000:.0f} ms")
        print(f"   {dict(mistakes)} {dict(tools) or ''}")


if __name__ == "__main__":
    main()
