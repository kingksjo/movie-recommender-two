# 4. People — Codes Into Names

IMDb gives codes (`nm0000158`), not names. Two jobs (V2 cell 18):

**a) Cast (from `principals`)**
Keep `actor / actress / self` only → sort by `ordering` (star first) → code→name → drop dupes → top 5 per movie → `cast_names`.

**b) Directors / Writers (from `crew`)**
A cell can be `nm0005690,nm0002136`. V1 matched the whole cell exactly → no ID equals that string → blank. That's the preserved bug (kept in efficient for parity).

V2 `split_names(cell)`:
1. Split on `,` → `[nm0005690, nm0002136]`
2. Look up each one → `[Francesco Bertolini, Adolfo Padovan]`
3. Dedupe, skip unknowns, cap: directors top 2, writers top 3.
4. Drop writers already listed as directors.

Dials: `CAST_N = 5, DIRECTOR_N = 2, WRITER_N = 3` — change for A/B tests.
