# Production RAG Monitoring Strategy

## What to track

| Area | Metric | Why it matters |
|---|---|---|
| API reliability | Request count, 4xx/5xx rate, uptime | Detect availability and application failures |
| Latency | p50, p95 and p99 end-to-end latency | Find slow requests and regressions |
| LLM runtime | Model response time, timeout rate, tokens/sec | Detect overloaded or unhealthy inference |
| Retrieval | Recall@k, Precision@k, empty retrieval rate | Detect retrieval degradation |
| Answer quality | Faithfulness, answer relevance, context precision | Detect unsupported or irrelevant answers |
| Resources | CPU, RAM, GPU/VRAM, disk usage | Prevent resource exhaustion |
| Data | Index size, ingestion failures, document freshness | Detect stale or incomplete knowledge |

Use a fixed, versioned evaluation set. Record model, prompt, embedding model, chunk size, top-k, and index version with every evaluation.

## Suggested alert conditions

Tune thresholds to a measured baseline before production use.

- API 5xx rate above 5% for 5 minutes.
- p95 API latency above 5 seconds for 10 minutes (adjust to the product SLO).
- LLM timeout rate above 2% over 10 minutes.
- Ollama readiness check fails for 3 consecutive checks.
- Retrieval empty-result rate doubles from its 7-day baseline.
- Faithfulness or answer relevance falls more than 10 percentage points from the approved evaluation baseline.
- CPU or memory above 85% for 10 minutes; disk above 80%.
- Any detected secret exposure or unauthorized access: page immediately.

## Retraining / re-indexing triggers

RAG systems do not always need model retraining. Prefer the least costly corrective action:

1. **Re-index** when source documents change, ingestion is incomplete, or embeddings/index schema changes.
2. **Retune retrieval** when Recall@k or Precision@k declines: inspect chunking, metadata filters, embedding model, and top-k.
3. **Revise prompts** when retrieved context is relevant but answers are unfaithful or poorly formatted.
4. **Evaluate a new embedding model** when semantic retrieval remains weak after chunking and query improvements.
5. **Fine-tune/retrain a model only** when a representative labelled dataset demonstrates a persistent model capability gap that cannot be solved by retrieval, prompt, or configuration changes.

Require an offline evaluation, regression tests, human review for high-impact changes, and a rollback plan before release.

## Operational safeguards

- Never log raw secrets, authorization headers, or unnecessary personal data.
- Prefer structured logs with request ID, status, latency, model and retrieval metadata.
- Set timeouts and bounded retries; avoid retry storms.
- Back up source documents and persistent indexes.
- Keep model and dataset versions so incidents can be reproduced.
- Review dashboards and alert noise weekly.
