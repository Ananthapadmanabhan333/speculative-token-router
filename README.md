# speculative-token-router

[![CI](https://github.com/Ananthapadmanabhan333/speculative-token-router/actions/workflows/ci.yml/badge.svg)](https://github.com/Ananthapadmanabhan333/speculative-token-router/actions/workflows/ci.yml)
[![Pages](https://github.com/Ananthapadmanabhan333/speculative-token-router/actions/workflows/pages.yml/badge.svg)](https://ananthapadmanabhan333.github.io/speculative-token-router/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Dynamic Speculative Decoding Router with Adaptive Draft Scaling and Memory-Bounded KV-Cache Management.**

[**Live Interactive Demo & Verification Visualizer ↗**](https://ananthapadmanabhan333.github.io/speculative-token-router/) | [**Technical Report ↗**](docs/REPORT.md) | [**Benchmark Results ↗**](benchmarks/BENCHMARK_REPORT.md)

---

## Architecture Overview

```
                      +-----------------------------+
                      |   Incoming User Prompt      |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |  Speculative Token Router   |
                      |  - Dynamic EMA K Adapter    |
                      |  - KV Headroom Governor     |
                      +--------------+--------------+
                                     |
                +--------------------+--------------------+
                |                                         |
                v                                         v
   +------------------------+                +-------------------------+
   | Fast Draft Model (1B)  |                | KV-Cache Budget Manager |
   | Generates K candidates |                | Allocates tentative KV  |
   +------------+-----------+                +------------+------------+
                |                                         |
                +--------------------+--------------------+
                                     |
                                     v
                      +-----------------------------+
                      |   Target Model Verifier     |
                      |  (Single parallel forward)  |
                      +--------------+--------------+
                                     |
                    +----------------+----------------+
                    |                                 |
                    v                                 v
          [ Accepted Tokens ]              [ Discarded Candidates ]
          Kept in active KV                Trimmed from KV immediately
```

---

## Key Capabilities

1. **Adaptive Draft Length Scaling ($K$)**: Dynamically tunes draft window lengths ($K \in [1, 8]$) based on exponential moving average acceptance rates, preventing speculative overhead during hard generation steps.
2. **Headroom-Bounded KV-Cache Manager**: Allocates tentative KV memory with strict capacity enforcement, preventing memory starvation and OOM crashes during high-concurrency bursts.
3. **Guaranteed Distributional Parity**: Strictly implements modified speculative rejection sampling, guaranteeing output equivalence to direct target model generation.
4. **Interactive Visualizer**: Zero-dependency browser-based visualizer exploring verification trees, speculative speedups, and KV memory utilization in real-time.

---

## Empirical Benchmark Results

Measured across 50 concurrent sequence requests (~1,600 tokens generated):

| Routing Policy / Mode | Draft Length ($K$) | Acceptance Rate | Target Passes | Tokens / Step | Throughput | Speedup vs AR |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `autoregressive` | N/A (AR) | N/A | 1,600 | 1.00 | **83.33 tok/s** | **1.00x** |
| `fixed_speculative` | 1 | 79.0% | 910 | 1.79 | **131.44 tok/s** | **1.58x** |
| `fixed_speculative` | 2 | 67.2% | 778 | 2.12 | **138.92 tok/s** | **1.67x** |
| `fixed_speculative` | 4 | 48.7% | 688 | 2.41 | **130.58 tok/s** | **1.57x** |
| `fixed_speculative` | 6 | 37.3% | 659 | 2.53 | **116.95 tok/s** | **1.40x** |
| `fixed_speculative` | 8 | 27.2% | 691 | 2.41 | **96.91 tok/s** | **1.16x** |
| **`dynamic_adaptive`** | **Dynamic (1-8)** | **57.1%** | **763** | **2.16** | **134.55 tok/s** | **1.61x** |

---

## Quickstart

### Installation

```bash
git clone https://github.com/Ananthapadmanabhan333/speculative-token-router.git
cd speculative-token-router
pip install -e ".[dev]"
```

### Python API Usage

```python
from speculative_router import (
    RouterConfig,
    RoutingPolicy,
    SimulatedDraftModel,
    SimulatedTargetModel,
    SpeculativeTokenRouter,
)

draft = SimulatedDraftModel(vocab_size=10000, per_token_latency_ms=1.2, random_seed=42)
target = SimulatedTargetModel(vocab_size=10000, base_acceptance_prob=0.78, random_seed=123)
config = RouterConfig(default_draft_length=4, max_draft_length=8, policy=RoutingPolicy.KV_BUDGET_AWARE)

router = SpeculativeTokenRouter(draft, target, config)
tokens, steps = router.route_sequence("req_001", prefix_tokens=[10, 20, 30], max_new_tokens=32)

print(f"Generated {len(tokens)} tokens in {len(steps)} target passes")
print("Metrics:", router.get_metrics())
```

### Running Tests

```bash
pytest tests -v --cov=speculative_router --cov-report=term-missing
```

### Reproducing Benchmarks

```bash
python3 benchmarks/run_benchmark.py
```

### Running with Docker

```bash
docker build -t speculative-token-router .
docker run --rm speculative-token-router
```

---

## License

MIT License. Designed and authored by Ananthapadmanabhan DS.
