# Engineering Improvement & Industry Feedback Log

### Context & Motivations
Targeting high-performance LLM infrastructure roles at European AI companies (e.g. **Aleph Alpha**, **LatticeFlow AI**, **Dust**).

### Feedback Loop Insights
1. **Inference Latency & GPU Economics**:
   - At high batch sizes or long context prompts, serving large models (70B+) via pure auto-regression generates massive memory bandwidth queues.
   - Standard speculative decoding runtimes suffer when fixed draft lengths are enforced across diverse tasks (code generation vs creative chat).
2. **Memory Contention in Production Serving**:
   - Concurrently allocating speculative tokens creates unpredictable KV cache fragmentation. If memory fills up, typical inference servers either trigger speculative thrashing or abort requests.
3. **Architectural Implementations in this Project**:
   - Implemented dynamic EMA window adjustment to expand $K$ up to 8 during high-certainty token spans and contract $K$ during ambiguity.
   - Built a deterministic KV-cache budget manager with watermark headroom checks and instantaneous memory trimming.

### Upgrade: CI Packaging Fix, KV Accounting & Acceptance Rate Hardening (Dec 31, 2026)
- **Packaging & CI Fix**: Configured explicit `[tool.setuptools.packages.find]` discovery in `pyproject.toml` to resolve flat-layout collision with `web/`, unblocking builds across Python 3.10, 3.11, and 3.12, and added benchmark smoke testing to `.github/workflows/ci.yml`.
- **Multi-Step KV-Cache Accounting Fix**: Fixed `SpeculativeTokenRouter.route_step()` so trimming speculative slots preserves previously committed tokens for the same `request_id` (`prior_tokens + total_tokens_produced`) instead of overwriting prior step allocations.
- **Accurate Rejection Accounting & Single-Step EMA Adaptation**: Computed `acceptance_rate` before emitting the fallback correction token on full rejection (fixing the inflated 100% acceptance bug at $K=1$) and removed double EMA mutation per step, improving dynamic adaptive throughput from 131.60 tok/s (1.58x) to 134.55 tok/s (1.61x).
- **Observability, Validation & 100% Coverage**: Added bounds validation across `RouterConfig`, `KVCacheBudgetManager`, and simulator models, added `.to_dict()`, `route_sequence()`, `get_metrics()`, `reset()`, and `evict_oldest()`, and expanded the test suite to 23 tests with 100% statement coverage.
