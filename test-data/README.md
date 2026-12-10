# Test data

This directory provides an index to the public test data; the canonical files remain in `evaluation/` so there is only one copy of each set.

| Data | Contents | How to check |
| --- | --- | --- |
| [Public demonstration questions](../evaluation/public-smoke-questions.json) | Six student questions, including three refusal cases. | Run `node scripts/check-public-smoke.cjs` from `web/` after building. It checks the three refusal cases. |
| [C1 regression cases](../evaluation/c1-test-cases.json) | Six provisional cases for grounded answers, source references, partial answers and refusals. | Run `npm run test:c1` from `web/` after building with the approved private policy index. Gemini is mocked and no API call is made. |

The source-referenced checks require access to the private index. The public files contain questions and limited source metadata, not the private index or policy passages. These cases are provisional regression checks, not an independently reviewed accuracy benchmark.

See the [testing guide](../docs/testing.md) for prerequisites and interpretation.
