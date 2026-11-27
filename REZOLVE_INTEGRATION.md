# Rezolve Labs Integration Boundary (`REZOLVE_INTEGRATION.md`)

## Official Specification Finding

Inspection of the official competition problem statement PDF (*Techfest 2026–27 AgentX, Challenge 2: Selling to Machines*) and the official starter archive (`ps2-selling-to-machines-no-rezolve.zip`) confirms:

- The PDF states: **"Teams may use any model or framework."**
- `starter_kit/README.md` specifies: **"Python 3.9 or later, standard library only. Nothing to install."**
- Neither `starter_kit/` nor the challenge specification ships or mandates a proprietary Rezolve Labs SDK/endpoint for Round 1 evaluation.

## How Project Medium Integrates Optional Rezolve / LLM Providers Safely

Even without a mandatory SDK requirement, Project Medium provides a clean, configuration-driven boundary in [`src/llm_client.py`](src/llm_client.py) supporting `LLM_PROVIDER=rezolve` alongside `openai_compatible`, `gemini`, and `ollama`, controlled strictly through `.env`:

```ini
LLM_ENABLED=false
LLM_PROVIDER=rezolve          # or openai_compatible | gemini | ollama
LLM_MODEL=<model-id>
LLM_API_KEY=<secret-in-.env>
LLM_BASE_URL=<rezolve-or-compatible-endpoint-url>
```

### Architectural Boundary & Guardrail Wrapping

1. **Core Independence:** Stages 1–2 (`src/policy.py`, `src/parser.py`, `src/seller.py`, `src/messages.py`, `src/truthfulness.py`) operate 100% offline with zero network calls and zero LLM dependencies (`LLM_ENABLED=false`).
2. **Tone-Only Paraphrase Boundary (`Seller._maybe_paraphrase`):** When `LLM_ENABLED=true` and `PARAPHRASE_ENABLED=true`, the external provider (Rezolve or compatible LLM endpoint) receives only the verified offer items and draft template—never `unit_cost` or `floor`.
3. **Deterministic Gate:** Every LLM-rewritten string passes through `verify_outgoing_message()` (`src/truthfulness.py`), which enforces exact match on every price (`>= 100`), discount percentage, stock count against `store.csv`, zero pressure tactics, zero hidden fees, and zero cost/floor leaks. Any mismatch silently falls back to the verified deterministic template.
4. **Stage 3 Agentic Buyers:** `src/agentic_buyers.py` also uses `LLMClient` to simulate 5 adversarial/realistic LLM buyer personas via `.env` credentials without exposing keys in code, logs, or version control.
