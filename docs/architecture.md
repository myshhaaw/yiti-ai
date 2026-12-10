# Architecture and evaluation

The deployment application is the Next.js app in `web/`. Its chat API receives a question, applies request and personal-information safeguards, loads a private policy index, and retrieves relevant passages with BM25. An optional multilingual E5-small INT8 ONNX path can combine semantic and keyword candidates; BM25 remains the fallback. Hybrid availability and the deployed corpus version must be verified on the actual deployment.

The server prepares source-bound quotations. Gemini selects quotation identifiers, and the server checks and inserts the source text and numbered citations. If a requested fact is missing or evidence cannot be safely matched, the route refuses or provides a conservative fallback. A clickable citation and exact quotation do not by themselves establish that a policy is current or that a claim answers the question.

The policy index, vectors, model artifacts, keys and source-backed evaluation data are intentionally excluded from the public repository. Build-time artifact provisioning is documented in [DEPLOYMENT.md](../DEPLOYMENT.md). A private local development benchmark and a separate held-out candidate set exist, but their annotations require independent review; do not represent document retrieval scores as answer accuracy.

[`evaluation/public-smoke-questions.json`](../evaluation/public-smoke-questions.json) supplies a small, non-sensitive question set for demonstration and review. It is not a validated accuracy benchmark. The public automated smoke runner tests request validation, refusal of personal-information requests, and prompt-injection handling without calling an external model.

[`evaluation/c1-test-cases.json`](../evaluation/c1-test-cases.json) contains six provisional source-referenced cases for grounded answer, citation, partial-answer and refusal regression checks. After building the app with the permitted private index, run `npm run test:c1` from `web/`. The runner mocks Gemini and checks source identifiers, page numbers, source URLs, exact returned quotations and selected fact terms. It does not prove live Gemini performance, current policy validity or independent human review.
