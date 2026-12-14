# Pre-declared pass bar (v1)

Evaluated **only** on the five held-out test books, using identical next-token targets for both models.

## Criteria

The experiment **passes** if **both**:

1. The causal Transformer’s **unweighted mean** test loss (nats/token) is at least **5% lower** than the smoothed n-gram baseline’s mean.
2. The Transformer has **lower loss on at least four of the five** test books.

## Outcomes

| Outcome | Action |
|--------|--------|
| **Pass** | Run again with a **second random seed** before any scaling work. |
| **Miss** | **Keep the negative result**; do not scale model size or data yet. |
| **Inconclusive** | Time cap hit before the 5,000,000-token training cap, or a data/manifest/scoring integrity check fails — **fix the blocker** (no extra books or parameters). |

## Training cap (Transformer)

Stop at **60 minutes wall clock** or **5,000,000 training tokens processed**, whichever comes first.

This document is fixed for v1; results are interpreted against these rules only.