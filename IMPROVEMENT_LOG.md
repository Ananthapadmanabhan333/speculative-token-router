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
