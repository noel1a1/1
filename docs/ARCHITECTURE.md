# Architecture

One Python application, started as a web service and one or more workers. They share a database and nothing else.

```mermaid
flowchart TB
    subgraph Browser
        C[Customer chat]
        R[Reviewer queue]
        M[Manager console]
    end
    subgraph Web["Web service, FastAPI"]
        API[Sign-in, roles, limits,<br/>upload checks]
    end
    DB[(SQLite or PostgreSQL<br/>cases, job queue, audit log,<br/>payment slots)]
    subgraph Worker["Worker, one or more"]
        G[LangGraph steps<br/>listen, understand, plan,<br/>check, act, queue]
        K{Rule checker<br/>plain code}
    end
    subgraph Models["Models on this computer"]
        W[Whisper]
        T[Claim type:<br/>DistilBERT and Llama]
        V[CLIP, OpenCV, RapidOCR]
        X[XGBoost risk]
        E[Embeddings for policy search]
        L[Llama planner]
    end
    S[Demo store or<br/>Shopify development store]

    C & R & M --> API
    API --> DB
    DB <--> G
    G --> W & T & V & X & E & L
    G --> K
    K -->|approved only| S
    S -->|signed messages| API
```

## Where things live

| Folder in `src/adrian` | Holds |
|---|---|
| `rules` | The checker, the word screens and the autonomy levels. No model is used here |
| `agent` | The steps, the planners, payouts and fixed reply texts |
| `models` | Every model, each behind a small interface |
| `knowledge` | Dated policies and the search over them |
| `integrations` | The demo store and Shopify, behind one interface |
| `service` | Web service, workers, reviewing, simulator, monitoring, privacy |
| `storage` | Tables, job queue, accounts, backups |

Company rules are in `config/companies`, and policies in `config/policies`.

## Three lines that are never crossed

1. **A model never pays.** Its answer goes to the checker, which reads limits from the company's file and the amount from the order.
2. **An order has one payment slot.** The database key makes a second one impossible, even when two workers race.
3. **The audit entry comes first.** The decision is written to a log that cannot be edited, and only then acted on.
