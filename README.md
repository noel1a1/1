# ADRIAN

**Agentic Dispute Resolution with Image, Audio and NLP**

ADRIAN handles customer claims for an online store from text, voice and photos. It checks the evidence, applies company policy, takes the permitted action and explains it. Risky or unclear claims go to a person.

Every AI model runs on your own computer. There are no paid APIs and no API keys. The store, customers, orders and refunds are invented, and no money moves.

**Status: Phase 3 of 8, finished and waiting for approval.** Damaged-item claims work end to end. Other claim types go to a person.

## Run it

You need Windows, Python 3.12, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). It was built on 16 GB of RAM and a 4 GB NVIDIA GPU, and has not been tried on other machines.

```powershell
ollama pull llama3.2:3b
Copy-Item .env.example .env    # then edit HF_HOME if you have no D: drive
uv sync
uv run --env-file .env python -m training.train_claim_type 0    # once, about 25 minutes
uv run --env-file .env python -m adrian.datasets.sources         # optional, for sentiment: 3.9 GB
uv run --env-file .env python -m training.train_sentiment        # optional, about 45 minutes
uv run --env-file .env python -m adrian
```

The training step downloads DistilBERT (268 MB) and trains the claim classifier, which is too large for Git. Without it ADRIAN still starts, but sends every claim to a person. Without the sentiment model, waiting claims are ordered without looking for upset customers.

The first start downloads about 1.1 GB of speech and photo models. Loading Llama can take a few minutes the first time after a restart.

## How a claim moves

```mermaid
flowchart LR
    A[Text, voice, photo, bill] --> B[Listen<br/>Whisper]
    B --> C[Understand<br/>claim type from DistilBERT and Llama,<br/>photo and bill checks, risk score,<br/>policy search]
    C --> D[Plan<br/>code, or Llama if unclear]
    D --> E{Rule checker<br/>plain code}
    E -->|approved| F[Audit log, then refund or replacement]
    E -->|unclear| G[Ask one question]
    E -->|risky or failed| H[Person<br/>most urgent first]
```

Models only propose. [`checker.py`](src/adrian/rules/checker.py) decides, and the amount always comes from the order record.

## Test it

```powershell
uv run pytest
```

Tests use fake models, so they need no downloads, GPU or Ollama. Measured results and known limits are in [docs/PHASE_0.md](docs/PHASE_0.md), [docs/PHASE_2.md](docs/PHASE_2.md) and [docs/PHASE_3.md](docs/PHASE_3.md). Design choices are in [DECISIONS.md](DECISIONS.md).

## Credits

Catalogue photos of the demo products come from [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), © Amazon.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each one is listed in [catalogue.yaml](data/demo/catalogue.yaml). DemoKart has no link to Amazon.
