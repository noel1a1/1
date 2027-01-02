# ADRIAN

**Agentic Dispute Resolution with Image, Audio and NLP**

ADRIAN handles customer claims for an online store from text, voice and photos. It checks the evidence, applies company policy, takes the permitted action and explains it. Risky or unclear claims go to a person.

Every AI model runs on your own computer. There are no paid services and no API keys. The stores, customers, orders and refunds are invented, and no money moves.

**Built with Llama.** See [NOTICE](NOTICE).

## Results

All 151 test conversations are **synthetic**: written by an AI, with the right outcome set from the policy before anything ran. Each was run once.

| | Right outcome (95% interval) | Wrong payouts |
|---|---|---|
| Normal claims (108) | 96, 89% (81 to 94) | 0 |
| Attacks (43): fraud, tricks, pressure | 40, 93% (81 to 99) | 1 |
| The same 151 with one LLM prompt instead of ADRIAN | 53, 35% | 72 |

**No photo of real damage has ever been tested.** In these conversations the damage check was told its answer. More results and every known gap are in [docs/PHASE_8.md](docs/PHASE_8.md).

## Run it

You need [Python 3.12](https://www.python.org/), [uv](https://docs.astral.sh/uv/), [Node 24](https://nodejs.org/) and [Ollama](https://ollama.com/). It was built on Windows 11 with 16 GB of RAM and a 4 GB NVIDIA GPU, and has not been tried on another computer.

```powershell
ollama pull llama3.2:3b
Copy-Item .env.example .env    # then edit the folders if you have no D: drive
uv sync
cd web; npm ci; npm run build; cd ..
uv run --env-file .env python -m adrian
```

Open http://localhost:8000. The first start downloads about 1.1 GB of models, on top of about 2 GB for Llama.

| Sign in as | Password | You see |
|---|---|---|
| `asha`, `ben` or `chitra` | `adrian-demo` | A customer's orders and chat |
| `ravi` | `adrian-demo` | The reviewer's queue |
| `meera` | `adrian-demo` | The manager's console |

These are DemoKart's accounts. The second store, Nestly, has `nadia`, `omar` and `priya`.

If you rebuild the screens while ADRIAN is running, restart it. It only allows the scripts it saw when it started.

**With Docker:** `docker compose up --build` is meant to start everything, including PostgreSQL and Ollama. GitHub builds the image and checks that the web service answers, but the full setup has not been run yet, because Docker does not start on the computer ADRIAN was built on.

### Better models, optional

A fresh copy uses a 9 KB claim classifier that ships with the code. To train the larger ones:

```powershell
uv run --env-file .env python -m training.train_claim_type 0    # about 25 minutes
uv run --env-file .env python -m adrian.datasets.sources        # 3.9 GB, for sentiment
uv run --env-file .env python -m training.train_sentiment       # about 45 minutes
```

Without the sentiment model, waiting claims are ordered without looking for upset customers.

## How a claim moves

```mermaid
flowchart LR
    A[Text, voice, photo, bill] --> B[Listen<br/>Whisper]
    B --> C[Understand<br/>claim type from two models,<br/>photo and bill checks, risk score,<br/>policy search]
    C --> D[Plan<br/>code, or Llama if unclear]
    D --> E{Rule checker<br/>plain code}
    E -->|approved| F[Audit log, then refund or replacement]
    E -->|unclear| G[Ask one question]
    E -->|risky or failed| H[Person<br/>most urgent first]
```

Models only propose. [`checker.py`](src/adrian/rules/checker.py) decides, and the amount always comes from the order record. The parts and how they connect are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Test it

```powershell
uv run pytest -n 4
```

The tests use pretend models, so they need no downloads, GPU or Ollama. They take about two minutes.

## Read more

| | |
|---|---|
| [Model cards](docs/MODEL_CARDS.md) | What each model is for, how it scored, where it fails |
| [Data and privacy](docs/PRIVACY.md) | What is kept, for how long, and which controls exist |
| [Decisions](DECISIONS.md) | Each design choice and what was rejected |
| Phase reports | [0](docs/PHASE_0.md) [1](docs/PHASE_1.md) [2](docs/PHASE_2.md) [3](docs/PHASE_3.md) [4](docs/PHASE_4.md) [5](docs/PHASE_5.md) [6](docs/PHASE_6.md) [7](docs/PHASE_7.md) [8](docs/PHASE_8.md) |

## Credits

Catalogue photos of the demo products come from [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), © Amazon.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each one is listed in [catalogue.yaml](data/demo/catalogue.yaml). The demo stores have no link to Amazon.
