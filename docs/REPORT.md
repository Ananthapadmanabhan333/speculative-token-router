# Technical Report: Dynamic Speculative Decoding with Memory-Bounded KV-Cache Routing

**Author**: Ananthapadmanabhan DS  
**Project**: `speculative-token-router`  
**Date**: December 2026  

---

## 1. Introduction & Problem Statement
Large Language Model (LLM) inference is predominantly memory-bandwidth bound during the autoregressive token generation phase. Each generated token requires reading all model weights from High Bandwidth Memory (HBM) into compute registers.

Speculative decoding mitigates this bottleneck by utilizing a smaller, faster draft model to propose $K$ candidate tokens, which are then verified in parallel by the target model in a single forward pass. However, existing speculative decoding runtimes suffer from two critical operational pathologies in multi-tenant production systems:
1. **Static Draft Window Inefficiency**: Fixed draft lengths ($K$) fail across varying prompt domains. When the draft model aligns well with the target, static $K$ leaves speedup on the table; when alignment is poor, verifying rejected candidate tokens wastes target model compute and adds latency.
2. **KV-Cache Thrashing & Fragmentation**: Speculative candidates require allocating tentative Key-Value (KV) cache slots before verification. Under concurrent load, over-allocating speculative KV cache causes rapid memory pool exhaustion, leading to cache eviction storms or OOM failures.

---

## 2. Architecture & Mathematical Formulation

### 2.1 Distribution Parity Guarantee
Speculative verification guarantees exact distribution parity with the target model $M_{target}$ using modified rejection sampling:
For candidate token $x_i \sim P_{draft}(x \mid x_{<i})$, the target model evaluates $P_{target}(x_i \mid x_{<i})$. The token is accepted with probability:
$$\alpha(x_i) = \min\left(1, \frac{P_{target}(x_i \mid x_{<i})}{P_{draft}(x_i \mid x_{<i})}\right)$$
If a candidate token is rejected, the remaining proposed tokens are discarded, and an adjusted bonus token is sampled from:
$$P_{adj}(x) = \text{relu}(P_{target}(x) - P_{draft}(x)) / \sum_{x'} \text{relu}(P_{target}(x') - P_{draft}(x'))$$

### 2.2 Dynamic Window Adaptation
Rather than holding $K$ static, `speculative-token-router` tracks an Exponential Moving Average (EMA) of token acceptance rates $\bar{\alpha}_t$:
$$\bar{\alpha}_t = \beta \bar{\alpha}_{t-1} + (1 - \beta) \alpha_t$$
where $\beta = 0.8$. The draft window scales dynamically:
$$K_{t+1} = \begin{cases}
\min(K_{max}, K_t + 1) & \text{if } \bar{\alpha}_t \ge 0.80 \\
\max(K_{min}, K_t - 1) & \text{if } \bar{\alpha}_t < 0.50 \\
K_t & \text{otherwise}
\end{cases}$$

### 2.3 Headroom-Aware KV Cache Budgeting
Tentative memory allocation for speculative generation is bounded by active memory headroom:
$$K_{allowable} = \min\left(K_{target}, \left\lfloor \frac{M_{free} \times (1 - \text{margin})}{B_{token}} \right\rfloor\right)$$
Upon target verification, tentative slots for discarded speculative tokens are immediately trimmed in $O(1)$, freeing memory blocks for concurrent worker threads.

---

## 3. Empirical Verification Results
Evaluated over 50 concurrent sequence requests generating 1,600+ tokens:

| Architecture / Policy | Draft K | Acceptance Rate | Target Passes | Throughput | Speedup |
|:---|:---:|:---:|:---:|:---:|:---:|
| Autoregressive Baseline | N/A | N/A | 1,600 | 83.33 tok/s | 1.00x |
| Fixed Speculative ($K=1$) | 1 | 100.0% | 910 | 131.50 tok/s | 1.58x |
| Fixed Speculative ($K=2$) | 2 | 77.9% | 778 | 139.00 tok/s | 1.67x |
| Fixed Speculative ($K=4$) | 4 | 54.2% | 688 | 130.58 tok/s | 1.57x |
| Fixed Speculative ($K=6$) | 6 | 40.7% | 659 | 116.94 tok/s | 1.40x |
| Fixed Speculative ($K=8$) | 8 | 30.0% | 691 | 96.88 tok/s | 1.16x |
| **Dynamic Adaptive Router** | **Dynamic (1-8)** | **57.0%** | **726** | **131.60 tok/s** | **1.58x** |

---

## 4. Engineering Impact & Takeaways
- **Guaranteed Zero-Degradation Fallback**: When KV cache headroom is depleted under high load, the router automatically downgrades to single-token autoregressive generation without dropping active connections.
- **Immediate Memory Trimming**: Post-verification trimming eliminates memory leaks and fragmentation in multi-turn conversational agents.
