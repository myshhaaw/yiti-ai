# Yiti AI

## Project evidence

- [Architecture and evaluation](docs/architecture.md)
- [Current and historical prompts](prompts/README.md)
- [Public demonstration questions](evaluation/public-smoke-questions.json)
- [Source-referenced C1 regression cases](evaluation/c1-test-cases.json)
- [Test data and how to run it](test-data/README.md)
- [Teacher review guide](review/README.md)
- [Change log](CHANGELOG.md)

After a successful `web/` production build with the private index available, run `node scripts/check-public-smoke.cjs` from `web/` for three offline refusal checks. The question set is a demonstration aid, not a human-reviewed evaluation benchmark. Do not commit policy passages, the private index, vectors, model artifacts or credentials.

Run `npm run test:c1` from `web/` to exercise six source-referenced cases against the built chat route and local index. Gemini is mocked and no network requests are made; this is a regression check, not a live-model accuracy score or an independently reviewed held-out evaluation.

Yiti AI is a campus-policy assistant. The intended production application is `web/`: a Next.js interface and server-side chat route using a private local BM25 policy index and Gemini. The local unified artifact currently contains 24 documents and 1,370 chunks. Citations link to source documents when URLs are available. Gemini output is validated against retrieved source identifiers and exact source sentences; this does not independently establish policy currency or answer entailment.

From `web/`, run `npm ci`, provision the private artifact, then `npm run build` and `npm run start`. The server requires `GEMINI_API_KEY` for generated answers; the private build requires `YITI_POLICY_ARTIFACT_REPO`, `YITI_POLICY_ARTIFACT_TOKEN` and `YITI_POLICY_INDEX_SHA256`. See `DEPLOYMENT.md` and the workspace's `FINAL_VALIDATION.md` for setup, review and exact upload commands. Never commit keys or the private index.

On 2026-12-04 the local build and focused mocked checks passed, and the outer Python suite passed 193 tests. One separately authorized browser retest returned a Gemini-selected refund-policy sentence and its citation opened the PDF. This is a single successful case, not proof that all answers are correct or that a public deployment works. Independent policy, OCR, evaluation and live deployment checks remain necessary.

## Local semantic retrieval experiment

Production and the default local chat remain BM25. The built chat route also has an experimental Node.js E5/ONNX hybrid mode with automatic BM25 fallback when its verified local artifacts are unavailable. Semantic-only matches are presented as related passages, without treating them as answer-ready evidence. The workspace's `FINAL_HYBRID_RAG_REPORT.md` records the offline validation, partial-answer limitations and private provisioning requirements. Never publish the model vectors or private policy inputs.

The provisional development retrieval evaluation measured hybrid target-document Hit@1 31/35 and Hit@5 35/35, with refusal proxies 0/16 false acceptance and 0/35 false refusal; these are not answer correctness or independent held-out results. A bounded authorized live check produced one validated refund answer; a second hostel answer failed exact-quotation validation and used retrieval fallback. Hybrid remains opt-in pending answer-quality review. The 30-question held-out candidate set remains machine-reviewed and private. See the workspace's `QUOTATION_DISCREPANCY_REVIEW.md` and `HYBRID_PREVIEW_DEPLOYMENT.md` for source-review limitations and preview requirements. No public deployment is claimed.

The later generation path supplies complete source quotations with server-issued identifiers and inserts selected text itself. An independently checked, unambiguous quotation may also be used as an extractive fallback; otherwise the route refuses. An authorized three-request retest returned validated quotations for refund, hostel and mixed personal-status questions, with a separate local refusal check. This small assistant-checked sample is not independent evaluation; programme scope, conflicting versions and citation-link verification still need review. Optional local-only diagnostic metadata is enabled with `YITI_LOCAL_DIAGNOSTICS=1` and contains no prompt, policy text, response or credential.
