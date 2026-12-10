# Reviewer guide

| Review area | Evidence in this repository | What still needs checking |
| --- | --- | --- |
| Design and prompt iterations | [Prompt history](../prompts/README.md), [architecture](../docs/architecture.md) | The prompt files are versions recoverable from Git; earlier drafts are not claimed. |
| Implementation | [Next.js chat route](../web/app/api/chat/route.ts), [retrieval](../web/lib/policy-search.ts), [Gemini integration](../web/lib/gemini.ts) | Confirm the deployed application works; the presence of code alone is not proof. |
| Demonstration | [Test-data index](../test-data/README.md), [testing guide](../docs/testing.md) | The six C1 cases are provisional; source-backed automated checks require the private index. |
| Repository | [README](../README.md), [docs](../docs), [prompts](../prompts), [test data](../test-data) | Verify links and access to any separately submitted materials. |

The supporting document and reel were reported as complete in the marking feedback. Their files and links are not asserted here because this repository does not independently verify them.
