# Testing and demonstration

The submission's public questions are listed in [test-data](../test-data/README.md). They support inspection and regression checks; they are not a human-reviewed measure of chatbot accuracy.

## Setup and offline checks

Use Node.js and install the Next.js dependencies with `npm ci` in `web/`. The production build also needs the approved private policy index, provisioned as described in [DEPLOYMENT.md](../DEPLOYMENT.md). Do not put credentials or the index into Git.

After `npm run build` succeeds, run these commands from `web/`:

```text
node scripts/check-public-smoke.cjs
npm run test:c1
```

The first runs three refusal checks. The second runs six cases through the built chat route with the real local index and a mocked Gemini response. It checks source mapping, quotation inclusion, partial answers and refusals. Neither command calls Gemini or proves live model quality. The index and source policy should be reviewed for currency separately.

## Demonstration

Use the public questions to demonstrate a supported policy answer and its citation, a mixed policy/personal-information question, and an unsupported question. Open the cited source and check that the relevant conditions and programme match. A live generated response requires an authorized Gemini key and available quota; the offline checks are not evidence of a live response.

The Python router is a separate legacy/development implementation; its external workspace test suite is not included in this public checkout. Its results should not be represented as tests of the deployed Next.js application.
