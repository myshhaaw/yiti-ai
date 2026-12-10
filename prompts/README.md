# Prompt history

The application keeps its active Gemini system instruction in [`web/lib/gemini.ts`](../web/lib/gemini.ts), inside `requestContents`. The numbered files here document versions recoverable from Git history; they do not change the running prompt. User questions and retrieved policy quotations are supplied separately at runtime.

| Version | Source | Design |
| --- | --- | --- |
| [v1](v1.md) | commit `1d9b729` | Grounded natural-language answers with numbered citations. |
| [v2](v2.md) | commit `1fd8631` | Added a separate verbatim evidence-quote block. |
| [v3](v3.md) | commit `74a31fb` and current `web/lib/gemini.ts` | Selects server-prepared quotation IDs; the server constructs the cited answer. |

History is limited to versions actually present in this repository. It does not prove that earlier drafts were saved or independently assessed.
