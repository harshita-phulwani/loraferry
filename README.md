<p align="center"><img src="docs/hero.svg" alt="loraferry: move every LoRA adapter to the new base model" width="100%"></p>

<p align="center">
<a href="https://github.com/harshita-phulwani/loraferry/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/harshita-phulwani/loraferry/actions/workflows/ci.yml/badge.svg"></a>
<a href="https://github.com/harshita-phulwani/loraferry/actions/workflows/release.yml"><img alt="Release status" src="https://github.com/harshita-phulwani/loraferry/actions/workflows/release.yml/badge.svg"></a>
<img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square">
<img alt="dependencies: none" src="https://img.shields.io/badge/dependencies-none-2ea44f?style=flat-square">
<img alt="cost: free" src="https://img.shields.io/badge/cost-free-2ea44f?style=flat-square">
<img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-555?style=flat-square">
</p>

**You serve one base model with a LoRA adapter for each customer, and the base model gets an update.** An adapter that was trained on the old base still loads on the new one, without any error. For some customers it works, for some it quietly gets worse. loraferry finds out which, uses the cheapest move that passes a test, and rolls single customers back if live traffic disagrees.

## Results

<p align="center"><img src="docs/results.svg" alt="Bar chart of tenants that lost more than 3 points: copy 10, retrain 4, loraferry 0" width="100%"></p>

These are real adapters: 48 tenants with a small text task each, trained with PEFT on [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m). The tasks are generated text, and the final score uses 2,000 examples per tenant that loraferry never saw.

**Upgrade A** is a published one, from training step 100,000 of Pythia to 143,000:

| Policy | Tenants worse | Largest drop | Mean accuracy | Training steps |
|---|---:|---:|---:|---:|
| Copy every adapter | 10 | 6.8 points | 95.4% | 0 |
| Retrain every adapter | 4 | 6.0 points | 96.7% | 9,600 |
| **loraferry** | 0 | 2.6 points | 96.6% | 1,880 |

32 copied, 9 refreshed, 0 retrained, 7 held on the old base. Tenants on hold are scored on the old base.

**Upgrade B** changes much more. The same model was trained further on Python source code:

| Policy | Tenants worse | Largest drop | Mean accuracy | Training steps |
|---|---:|---:|---:|---:|
| Copy every adapter | 48 | 71.0 points | 43.9% | 0 |
| Retrain every adapter | 10 | 20.2 points | 94.9% | 9,600 |
| **loraferry** | 0 | 0.7 points | 97.3% | 11,040 |

0 copied, 0 refreshed, 35 retrained, 13 held on the old base. Here trying the cheap moves first costs 15% more training than retraining everybody at once. If you know that the base changed a lot, start with retraining.

A tenant on hold keeps the old base model, so both must stay in service until it is moved. That is a cost, but the tenant does not get worse.

## Quick start

```sh
pip install git+https://github.com/harshita-phulwani/loraferry
loraferry demo
```

The demo moves a simulated fleet of 24 tenants, including one whose problem only shows in live traffic:

```text
24 adapters: 13 retrain, 9 copy, 2 refresh
3,050 training steps instead of 4,800 (36% saved)

Canary waves, smallest tenants first:
  wave 1: 0 of 1 live on the new base
    tenant-05 rolled back at 5% after 41 requests
  wave 2: 5 of 5 live on the new base
  wave 3: 18 of 18 live on the new base
```

For your own fleet, give loraferry two functions:

```python
from loraferry import migrate

class MyFleet:
    def evaluate(self, tenant, base, adapter): ...   # right or wrong for each held-out example
    def train(self, tenant, base, start, steps): ... # start is an adapter to continue from, or None

for outcome in migrate(MyFleet(), adapters, old_base="v1", new_base="v2"):
    print(outcome.tenant, outcome.how, outcome.cost)
```

`loraferry.hf.PeftBackend` does this for classification tasks with Hugging Face PEFT. Install it with the `hf` extra.

## How it works

```mermaid
flowchart LR
  C[Copy<br/>0 steps] --> G1{{Gate}}
  G1 -->|fails| R[Refresh<br/>30 steps from the old adapter]
  R --> G2{{Gate}}
  G2 -->|fails| T[Retrain<br/>200 steps from zero]
  T --> G3{{Gate}}
  G3 -->|fails| H[Hold on the old base]
  G1 -->|passes| K[Canary<br/>5%, 25%, 100%]
  G2 -->|passes| K
  G3 -->|passes| K
  K -->|new adapter is worse| B[Roll this tenant back]
```

1. **The gate asks for proof.** Old and new answer the same examples, and only the examples where they disagree count. An adapter passes if the data rule out a drop larger than the margin. "No significant difference" is not enough, because a small test set would let everything through.
2. **Trying several times is paid for.** Each extra attempt is another chance to pass by luck, so every step of the ladder is tested more strictly.
3. **The canary can be read at any moment.** It uses a betting score that stays valid however often you look. A healthy adapter is rolled back by mistake with a chance of at most 1%.
4. **The registry refuses wrong pairs.** Every adapter is stored with a fingerprint of the base model's weights. `loraferry check` exits with 1 if a tenant's live adapter was made for another base.

```sh
loraferry add registry.json acme adapters/acme models/base-v1
loraferry check registry.json acme models/base-v2     # refused: made for another base
loraferry rollback registry.json acme
```

## Limits

- The measured models are small and the tasks are simple. Expect other shares of copied and retrained adapters on yours.
- The gate is only as good as the held-out examples. It needs several hundred for each tenant to prove a 3-point margin.
- The canary needs to know whether a live answer was right, from user feedback or from a second check. While it runs, both adapters answer the watched requests.
- The new base must have the same architecture. Otherwise only retraining applies.

## Development

```sh
git clone https://github.com/harshita-phulwani/loraferry
cd loraferry
pip install -e ".[test,hf]"
pytest
python benchmarks/run.py    # downloads Pythia-14M, takes about an hour on a laptop CPU
```

Every push runs lint, tests on two Python versions, a small benchmark, and real adapter training on a tiny model. A version tag builds the package and publishes a GitHub release.

## License

[MIT](LICENSE)
