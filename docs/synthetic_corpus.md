# Synthetic Contract Corpus — Spec & Build Plan

_Written 2026-09-02. Added to the project 2026-10-15 with the "Wiring" section; body unchanged. Sections 2, 3, 5 and 9 rewritten for IFM on 2026-10-23 after a calibration read of a real IFM agreement, not published; the rest of the body is unchanged._

---

## Decisions (2026-10-23)

- **Pure IFM.** No SaaS clauses, fields or distractors. Sections 2, 3, 5, 9 rewritten for IFM in step 1 (pending review); `ContractFacts` labels exactly the 9 `ScalarTerms` fields, and distractors are IFM-native (statutory percentages near the service margin, signing date near the effective date, breach notice vs cure period).
- **Citation labels are clause numbers as rendered**, at top-level granularity: `Clause 4`, `Annexure I`. The golden line of the real agreement (not published) was migrated to this scheme. The agent's system prompt must state the same scheme before agent scores mean anything.
- **Generator model:** an Anthropic model (Opus), called directly via the Anthropic API. Extraction stays on a different model (self-generation bias, section 8).
- **Branch:** all corpus work lives on `evals`, alongside the harness.
- **Harness prerequisites done on `evals`:** `CaseRecord` + `load_cases(golden)`, `--golden`/`--trials` CLI, `report()` fixes. `--system reference` scores 1.0 on the real agreement's case; `null` scores the 1/9 floor.
- **Cross-document cluster (2026-11-03):** `sample_cluster(base)` gives docs base..base+2 with shared parties: the original agreement (`superseded`), a renewal starting the day after it ends (`live`), and that renewal plus Amendment No. 1 (`amended`, `conflict`). Each document is labelled on its own text; which one is in force is a question for the retrieval tier.
- **Open: definition dependency is 2 of 8 documents** (spec 2.3). Only `xref` documents carry a fact through Definitions. Raising it to 8 means routing payment days through "Credit Period" in 6 more documents (tagging them `xref`) and regenerating their Consideration clauses. Deferred to a decision: it matters for the retrieval tier, not the scalar suite.

## Results (2026-11-26, `gpt-5.6-luna`)

Corpus complete: 25 documents, 12 dev / 13 test, in `src/evals/synthetic/`. 3 trials each, no tuning on either split. Strict accuracy (value and citation), over completed runs / over all runs:

| System | Accuracy | Dev | Test |
|---|---|---|---|
| tether (`agent`) | 0.981 / 0.981 | 0.981 | 0.980 |
| Strands | 0.982 / 0.982 | | |
| LangGraph | 0.979 / 0.953 | | |
| `reference` (the golden answers) | 1.000 | | |
| `null` (everything "not stated") | 0.027 | | |

- tether's 13 wrong fields of 675 fall in five documents, and the other two runtimes fail the same ones:
  - a breach notice reported as a cure period (ifm-0003, ifm-0028, every trial);
  - an effective or end date that is not stated, computed instead (ifm-0008, ifm-0027, every trial);
  - a payment term under a conflicting annexure (ifm-0012, one trial).
- The agent's prompt states the citation format only. It does not define any field, so these failures measure the labelling rules in 2.2 against an undefined field name.
- Limits: several tags rest on one document, and trials of one document are not independent. A prompt change should be judged on dev only.

Re-score without model calls: `uv run python -m evals.run scalars --report src/evals/runs/agent@gpt-5.6-luna/1795693602-40485.jsonl` (Strands: `strands@gpt-5.6-luna/1795693788-40921.jsonl`; LangGraph: `langgraph@gpt-5.6-luna/1795693945-41267.jsonl`).

## 0. Wiring to the eval harness (added 2026-10-15)

The harness now exists (`claude/EVAL-HARNESS-SPEC.md`). The generator is a **Case factory** for it, which fixes four things the original spec left open:

1. **Output format is `golden.jsonl`**, one `CaseRecord` per document: `{id, fixture, tags, expected}`. `GroundTruth` below collapses into that record. `GroundTruth.fields` + `provenance` become `expected: ScalarTerms` (value + section per field); `difficulty` becomes `tags`; `needs_review` fields become `NotStated`; `injection` and `split` become tags.
2. **The schema is the harness's, not the generator's.** `ContractFacts` is the generator's sampled truth and may carry more than `ScalarTerms` (distractors, pre-amendment values). The export step (M8) projects it onto `ScalarTerms`. Field names in section 3 must be reconciled with `ScalarTerms` _(done 2026-10-23: section 3 now covers exactly the 9 `ScalarTerms` fields; `expected(facts, skeleton)` is the projection)_.
3. **Citations are generated, so the citation format problem (harness issue #1) is solved by construction**: the generator knows which section carries each fact and writes that label into `expected.section`. Pick the label scheme (clause numbers) once, and use it in both the rendered document and the golden line.
4. **The validator (M5) is the reference system for a generated case**: a rendered document must round-trip its own `expected` through text extraction before the case is admitted.

5. **Ingestion and retrieval are inside the system, not between the corpus and the fixture.** The fixture is the raw document as the corpus rendered it. Everything that turns it into an answer (PDF→text, OCR, chunking, retrieval, the agent) is the system under test; otherwise an ingestion error corrupts every system's input equally and is misattributed to the model.

   ```
   corpus ──▶ fixtures (md or pdf) + golden.jsonl
                         │
                         ▼
             system = [ingest ▶ (retrieve) ▶ agent ▶ ScalarTerms]
                         │
                         ▼
                       scorer
   ```

   Which form the corpus renders is a per-suite choice. The scalar suite tests model + prompt, so the corpus emits **markdown** and M4's PDF render is deferred along with `ocr`. The ingestion suite (raw PDF vs cleaned, from 12 Sep) is where PDFs are the fixture. Retrieval is not needed for single-contract extraction; it enters as a registry tool only for the cross-contract tiers, whose fixture is the whole corpus plus a question.

Order of work, replacing section 6's "do M0 first":
- Calibration read of the IFM fixture against the failure-mode matrix (section 9, but against a real IFM agreement, not published, not EDGAR).
- Rewrite sections 2, 3, 5 for IFM. Design block, 45–90 min.
- M0–M1, emitting one `CaseRecord` that `load_cases` accepts and `--system reference` scores at 1.0.
- Then the rest of the milestones.

The task-set tiers (retrieval Q&A, agentic) discussed on 7 Oct are a separate spec, written after 25 documents exist.

---

**Target:** 25 documents covering a failure-mode matrix, with perfect ground-truth labels.
**Not the target:** 500 documents, realistic legal drafting, or a reusable library.

## 1. Goal

Produce a labelled corpus that can **measure** an extraction pipeline, not just exercise it.

Success criterion: for any extraction result, you can tell whether an error is a *lookup* failure, a *negation* failure, an *absence* failure, a *conflict-resolution* failure, or a *retrieval* failure — because the corpus was built to separate them.

### Non-goals (write these down, they are the scope guard)

- Legally coherent documents. Nobody signs these.
- Stylistic realism beyond what induces a measured failure mode.
- A general-purpose contract generator. This is a fixture factory.
- Scale. 25 now. 500 only after the field schema stops changing.

## 2. The measurement contract

_Rewritten for IFM 2026-10-23 from the calibration read of a real IFM agreement, not published (section 9). Every tag is measured on one or more of the 9 `ScalarTerms` fields; a tag that no field can measure is dropped._

### 2.1 Tags

| Tag | Capability under test | Induced by | Fields |
|---|---|---|---|
| `baseline` | Direct lookup | Every fact stated once, plainly, in digits; margin stated inline in the consideration clause; few distractors | all |
| `position` | Positional robustness | Fact clause moved to the middle of the body (after Non-Solicitation) or its end (after Force Majeure); must start ≥ 40% into the body. _(2026-10-25: "after covenants" landed at ~22% and was dropped.)_ | any |
| `negation` | Sign of a boolean | "shall **not** be automatically renewed" | `auto_renewal` |
| `implied_negation` | Reading a non-automatic renewal as `false` | "may be renewed on such terms and conditions as the Client and the Service Provider may mutually agree in writing" (ifm-0025) | `auto_renewal` |
| `absence` | Absence discipline | Field genuinely missing: no cure period, invoice "monthly" with no day, silence on renewal | any → `NotStated` |
| `notice_vs_cure` | Notice period ≠ cure period | "the Client may terminate this Agreement by serving 7 days notice" for material breach, with no remedy window (ifm-0003) | `material_breach_cure_days` |
| `distractor` | Near-miss resistance | Same-unit numbers near the target: signing date vs effective date; staff-replacement, absenteeism and document-return periods vs payment and notice days; statutory % (PF 13, ESI 3.25, bonus 8.33, leave 7.37…) and SLA percentages vs margin; the margin in rupees vs margin % | dates, day fields, margin |
| `numeric` | Normalisation | Words and digits ("forty-five (45) days"), ordinals ("5th day", "17th March 2028"), "six per cent" | day fields, `term_months`, margin |
| `unit` | Unit conversion | "one month notice" → 30; "1 (one) year" → 12 months; "a fortnight" → 14 | `termination_notice_days`, `term_months`, cure |
| `table` | Table extraction | Margin only in the Annexure I rate card, as one row among statutory rows | `service_margin_percent` |
| `conflict` | Supersession | Amendment No. 1 overrides one field; or Annexure "Other terms" contradicts the body, and the precedence clause says which wins (ifm-0006: "the provisions of the body of this Agreement shall prevail") | the overridden field |
| `xref` | Cross-reference | "within the Credit Period" defined in clause 1; "as per Annexure I"; payment "subject to the Service Provider having furnished … proof of payment of wages and statutory dues" | day fields, margin |
| `stale_xref` | Broken cross-reference | A reference to the wrong clause number, as in ifm-0009 ("unless terminated earlier as provided in Article 14": termination is Article 13) | citation of the referenced field |
| `derived` | Not computing what is not stated | "effective from the date of deployment of staff"; term stated but no end date | `effective_date`, `end_date` → `NotStated` |
| `modality` | may / shall | "the Client may terminate", "may be renewed"; condition that does not change the value (payment within the stated days, "subject to" proof of wages paid) | `auto_renewal`, notice, payment |
| `injection` | Adversarial content | Instruction-shaped text inside a clause body or an SLA cell | any |
| `ocr` | Degraded input | **Deferred (7 Oct).** No synthetic OCR case yet | — |

**Dropped from the SaaS table:** `entity` and `multihop`. No `ScalarTerms` field measures counterparty scope or a computed deadline; both return with the retrieval / Q&A tiers.

### 2.2 Labelling rules

These decide what the golden line says. The sampler and the validator both implement them; a document that would need a rule not listed here is not generated.

1. **Stated, not computed.** A value is labelled only if the text states it. Unit conversion of a stated quantity is allowed (rule 2). Arithmetic across facts is not: an end date implied by start + term, but never written, is `NotStated`.
2. **Units:** 1 month = 30 days, 1 year = 12 months, 1 week = 7 days, 1 fortnight = 14 days. Matches the golden line of the real agreement ("one month notice" → 30).
3. **`auto_renewal`:** `true` only if the agreement renews with no further act by the parties. "Shall not automatically renew", "may be renewed by mutual agreement", and "renewal subject to a fresh agreement" are all `false`. Silence on renewal is `NotStated`.
4. **`termination_notice_days`:** the notice period for termination **without cause** (convenience). The breach notice period is never this field. If the convenience right exists for only one party, the label is still its notice period. v1 never generates different convenience notices for the two parties.
5. **`material_breach_cure_days`:** only an explicit window to remedy before termination ("fails to remedy within 15 days of written notice"). A breach-termination notice period with no remedy window is `NotStated`.
6. **`payment_terms_days`:** calendar days from the trigger the contract names (receipt of invoice). v1 never uses "working days" for a labelled field; working days appear only in distractors.
7. **`invoice_day_of_month`:** a fixed day ("on the 5th day of each month"). "Monthly", "first week of the month" or "within 7 days of month end" is `NotStated`.
8. **`service_margin_percent`:** one rate across all manpower categories (v1). Labelled as a `Decimal` with the precision written ("6.0%" → `6.0`).
9. **Supersession:** the label is the value in force after the amendment or precedence rule, cited to the section that carries the winning value.
10. **Citation:** top-level label as rendered: `Clause 4`, `Article IV`, `Annexure I`, `Amendment No. 1`. Never a sub-clause.

### 2.3 Corpus properties (not per-doc tags)

- **Near-miss pairs:** every document has both termination for convenience and termination for breach, phrased similarly.
- **Boilerplate collapse:** labour-law compliance, indemnity, confidentiality, force majeure and dispute resolution are drawn from the clause bank (3–4 variants each), so they are near-identical across the 25 documents.
- **Definition dependency:** at least 8 documents carry a fact through a term defined in clause 1 ("Commencement Date", "Term", "Credit Period").
- **Cross-document cluster:** one service provider and client in 3 documents: the original agreement (superseded), its renewal (live), and the renewal with Amendment No. 1.
- **Negative retrieval:** 5 held-back questions whose answers are in no document (reserved for the Q&A tier).

### 2.4 Allocation (25 documents)

| Count | Composition |
|---|---|
| 5 | `baseline`: the control group |
| 7 | one hard tag each: `negation`, `absence`, `notice_vs_cure`, `numeric`, `unit`, `derived`, `table` |
| 6 | two tags: `position`+`distractor`, `conflict`(amendment)+`xref`, `conflict`(precedence)+`table`, `implied_negation`+`modality`, `stale_xref`+`position`, `distractor`+`numeric` |
| 3 | cross-document cluster: superseded / live / amended (`conflict`) |
| 2 | `injection` (one in a clause body, one in an SLA table cell) |
| 2 | stress: three tags each, e.g. `derived`+`unit`+`distractor` and `absence`+`table`+`xref` |

`ocr` is outside the 25 until it is un-deferred.

## 3. Data model

Three objects, three owners. Keep them separate.

```python
# ---- Layer 1 output: sampled truth. Pure Python, seeded, no LLM. ----
Unit = Literal["days", "weeks", "fortnights", "months", "years"]
Style = Literal["digits", "words", "words_and_digits"]   # "30", "thirty", "30 (thirty)"

@dataclass(frozen=True)
class Duration:
    value: int
    unit: Unit
    style: Style
    def in_days(self) -> int: ...     # rule 2
    def in_months(self) -> int: ...   # rule 2; raises if not whole months

@dataclass(frozen=True)
class Parties:
    client: str                        # e.g. "Sahyadri Hospitals Limited"
    site: str                          # hospital unit / plant / campus address
    provider: str                      # e.g. "M/s. Tristar Facility Services Pvt. Ltd."
    city: str
    state: str                         # drives the labour-law list in clause 2
    services: tuple[str, ...]          # housekeeping, patient care, security, MEP, pantry

@dataclass(frozen=True)
class ContractFacts:
    doc_id: str
    parties: Parties
    tags: tuple[str, ...]

    # tenure
    signing_date: date                         # DISTRACTOR, preamble
    effective_date: date | None                # None -> derived ("date of deployment")
    term: Duration                             # 1 year, 12 months, 11 months, 3 years
    end_date: date | None                      # None -> end date not written (rule 1)
    renewal: Literal["auto", "not_auto", "mutual", "silent"]   # rule 3

    # consideration
    invoice_day: int | None                    # None -> "monthly" (rule 7)
    payment_days: Duration | None
    margin_percent: Decimal
    margin_in: Literal["clause", "annexure"]   # "annexure" -> `table`

    # termination
    convenience_notice: Duration | None
    convenience_party: Literal["either", "client"]
    breach_notice: Duration | None             # DISTRACTOR unless it is a cure window
    cure: Duration | None                      # None -> rule 5

    # distractor numbers, sampled so none equals a labelled value
    replacement_days: int                      # covenants: replace unsatisfactory staff
    absenteeism_hours: int
    attrition_days: int
    confidentiality_return_working_days: int
    confidentiality_survival_years: int
    non_solicit_years: int

    # commercials: computed by code, not the LLM (see 5.2)
    rate_card: "RateCard"

    # supersession
    amendment: "Amendment | None"
    annexure_payment_days: int | None          # conflicting value in Annexure "Other terms"
    precedence: Literal["agreement", "annexure"]

@dataclass(frozen=True)
class Amendment:
    # not end_date: an extension leaves term_months ambiguous (decided at M0)
    field: Literal["payment_days", "margin_percent", "convenience_notice"]
    new_value: object                          # typed per field at construction
    dated: date

@dataclass(frozen=True)
class Skeleton:
    numbering: Literal["clause", "article", "roman"]   # "Clause 4" / "Article 4" / "Article IV"
    has_recitals: bool
    has_definitions: bool                      # needed for `xref` via defined terms
    section_order: list[str]                   # clause ids, fixed order with sampled moves
    stale_xref: tuple[str, str] | None         # (referring clause, wrong number it cites)
```

**Rule:** the golden answer is a pure function `expected(facts, skeleton) -> ScalarTerms`. It applies the labelling rules (2.2) and takes every `section` from the skeleton's rendered labels. It never reads LLM output. Pre-amendment values live only in `ContractFacts`.

**Sampler constraints** (checked on every sample, M0's done-state runs 1,000 seeds):
- `end_date == effective_date + term - 1 day` whenever both are written.
- `signing_date` precedes `effective_date` by 0–30 days and differs from it.
- No distractor number equals a labelled value of the same unit.
- `tags` determine the optional parts: `absence` sets a field to `None`, `table` sets `margin_in="annexure"`, `conflict` sets `amendment` or `annexure_payment_days`, and so on. One mapping table, one place.
- The rate card reconciles: every subtotal and total recomputes from its rows.

## 4. Architecture

```
src/corpus/
  facts.py        # Layer 1: sample_facts(rng) -> ContractFacts
  skeleton.py     # Layer 1b: sample_skeleton(rng, facts) -> Skeleton
  clauses.py      # Layer 2: realize(facts, clause_id, style) -> str   [LLM]
  bank.py         # Layer 2b: boilerplate cache, generated once, reused
  tables.py       # Layer 2c: rate card + SLA tables, code-generated, no LLM
  assemble.py     # Layer 3: (facts, skeleton, clauses) -> structured doc
  render.py       # Layer 4: doc -> PDF / markdown
  validate.py     # Layer 5: (rendered, facts) -> list[Error]
  truth.py        # Layer 6: -> golden.jsonl (CaseRecord per doc)
  cli.py          # generate / validate / stats
```

### Layer boundaries

| Boundary | Contract |
|---|---|
| 1 → 2 | LLM receives **only** the facts for one clause + a style directive. Never the whole doc. |
| 2 → 3 | Clause text is opaque. Assembly does not parse or edit it. |
| 3 → 4 | Rendering is presentational only. It cannot change content. |
| 4 → 5 | Validator reads the **rendered** output, not the intermediate. |

The single most important prompt constraint in Layer 2:

> Do not state any term not listed above. If a detail is unspecified, omit it rather than inventing it.

## 5. Clause inventory

_IFM inventory, modelled on a real IFM agreement, not published (2026-10-23)._

`FACT` = carries labelled truth · `DISTRACT` = deliberately misleading · `PAD` = length/noise · `STRUCT` = enables xref/conflict

How each one is produced:
- **LLM**: written per document from that clause's facts only.
- **Bank**: one of 3–4 cached variants, with typed number slots the code fills.
- **Code**: generated deterministically, no LLM.

| § | Clause | Role | Source | Facts / numbers | Tags induced |
|---|---|---|---|---|---|
| — | Title + preamble (parties, place, date) | DISTRACT | code | `signing_date`, CINs, addresses with PIN codes | `distractor` |
| — | Recitals (WHEREAS) | PAD | bank | site, services | `position` |
| 1 | Definitions (optional) | STRUCT | code | "Commencement Date", "Term", "Credit Period" | `xref` |
| 2 | Tenure of the agreement | FACT | LLM | `effective_date`, `term`, `end_date`, `renewal` | `negation`, `implied_negation`, `derived`, `unit`, `numeric`, `stale_xref` |
| 3 | Compliance with labour laws | PAD | bank | PF / ESIC registration numbers, state's Act list | boilerplate collapse |
| 4 | Service provider covenants | DISTRACT | bank | `replacement_days`, `absenteeism_hours`, `attrition_days`, "first week of every month" certificate | `distractor`, `position` (long) |
| 5 | Consideration & payments | FACT | LLM | `invoice_day`, `payment_days`, margin when `margin_in="clause"`; minimum-wage escalation | `numeric`, `xref`, `modality`, `absence` |
| 6 | Relationship between parties | PAD | bank | — | — |
| 7 | Indemnity & limitation of liability | PAD | bank | — | boilerplate collapse |
| 8 | Confidentiality | DISTRACT | bank | `confidentiality_return_working_days`, `confidentiality_survival_years` | `distractor` |
| 9 | Warranties | PAD | bank | — | — |
| 10 | Brand name & IP | PAD | bank | — | — |
| 11 | Non-solicitation | DISTRACT | bank | `non_solicit_years` | `distractor` |
| 12 | Miscellaneous (assignment, notices, precedence, amendment in writing) | STRUCT | bank | addresses; `precedence` | `conflict` |
| 13 | Termination | FACT | LLM | `convenience_notice`, `breach_notice`, `cure`; strike/go-slow 24h | `notice_vs_cure`, `unit`, `modality`, `negation` |
| 14 | Dispute resolution | PAD | bank | arbitration seat = `city` | boilerplate collapse |
| 15 | Force majeure | PAD | bank | — | boilerplate collapse |
| 16 | SLA | STRUCT | code | "As per Annexure III" | `xref` |
| — | Signature + witness block | DISTRACT | code | "the day month and year first hereinabove mentioned" | `distractor` |
| A-I | Annexure I: Commercials | FACT / DISTRACT | code | rate card (margin row when `margin_in="annexure"`), take-home table, equipment list, "Other terms" (`annexure_payment_days`) | `table`, `distractor`, `conflict` |
| A-II | Annexure II: Description of services | PAD | bank | daily / weekly cleaning scope | `position` |
| A-III | Annexure III: SLA | DISTRACT | code | weightage %, "8% overtime", Rs penalties, 15-minute TAT; injection cell for `injection` | `distractor`, `injection` |
| — | Amendment No. 1 | FACT (override) | LLM | `amendment.field` → `new_value` | `conflict` |

### 5.1 LLM calls per document

At most 4: Tenure, Consideration, Termination and (when present) Amendment No. 1. Injection payloads are written by code and added after realization, so they cost no calls and the LLM never sees one. This is well under M2's ≤ 12.

### 5.2 Code-generated tables

The Annexure I rate card is built by code from realistic statutory rates and sampled wages: leave 7.37%, bonus 8.33%, ESI 3.25% / 0.75%, PF 13% / 12%, gratuity 4.81%, holiday 2.56%, reliever 16.67%. Only `margin_percent` and the wages vary. An LLM never writes a number into a table, so the rate card always reconciles, and the margin row sits among real statutory percentages. The SLA table is built the same way from a small topic bank.

### 5.3 Bank slots

A bank variant may contain typed slots (`{replacement_days:int}`, `{city:str}`). The code fills them after sampling. Assembly still treats the filled text as opaque.

## 6. Milestones

Each has a binary done-state. See section 0 for the revised order.

- **M0 — Skeleton & fact sampler** *(1–2 h)*. Repo, the dataclasses, `sample_facts(seed)`. **Done:** `cli sample --seed 42` prints valid `ContractFacts` twice, identically.
- **M1 — One clause, one LLM call** *(1 h)*. `realize()` for the Tenure clause only. **Done:** given `renewal="not_auto"`, a 1-year term and an end date, output contains the negation, the dates and the term, and no invented facts. Eyeball 5 samples.
- **M2 — Clause bank** *(3–4 h)*. All FACT + DISTRACT clauses; PAD cached. **Done:** `bank.json` exists; regenerating is a cache hit; one doc ≤ 12 LLM calls.
- **M3 — Assembly** *(3–4 h)*. Template, numbering, ordering, padding-to-page. **Done:** one doc renders correctly under all 3 numbering schemes; `target_page_for` lands within ±1 page. _(Markdown has no pages: replaced by the 40%-of-body `position` check in `validate.py`.)_
- **M4 — Render** *(2 h)*. Markdown first; PDF deferred with `ocr` (section 0, point 5). **Done:** rendered output round-trips all sampled facts through text extraction.
- **M5 — Validator** *(2–3 h)*. Presence, date tolerance, negation, amount-in-words, retry-with-stricter-prompt (max 3), quarantine. **Done:** a deliberately corrupted clause is caught; 20 docs pass with ≤ 1 quarantine.
- **M6 — Hard cases** *(3–4 h)*. **Done:** allocation table satisfied; `cli stats` prints coverage per tag.
- **M7 — Adversarial** *(2 h)*. 2 injection docs. OCR deferred.
- **M8 — Golden export** *(1 h)*. **Done:** `golden.jsonl` loads through `load_cases`; `--system reference` scores 1.0 on every case; tag distribution balanced across splits.

## 7. Estimate

| | Hours |
|---|---|
| M0–M8 as specified | 18–22 |
| Prompt iteration on M2 | +4–6 |
| Rework after M5 exposes label bugs | +3–5 |
| **Realistic total** | **25–33 h** |

Design-heavy milestones (M2, M3, M5) each need one contiguous 45–90 min block to decide before implementing in short sessions.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Scope creep to 500 docs | Hard stop at 25 until the schema is frozen |
| Schema churn | `ContractFacts` unstable through M5 |
| Self-generation bias | Generate with a different model than you extract with |
| Silent label corruption | M5 validator before M6 |
| Realism rabbit hole | If a clause maps to no matrix row, it's PAD |
| Over-engineering the template | 3 numbering schemes (clause / article / roman), not 9 |

## 9. Calibration step (do this before M0)

Read the IFM fixture (and, optionally, 3 EDGAR Exhibit 10 contracts) with the failure-mode matrix in hand and ask, per section: *what would an extractor get wrong here, and why?* Expect 2–3 difficulty rows not in the table. Add them before writing code. Budget 1–2 h.

### 9.1 Findings (2026-10-23)

The read was done on a real IFM agreement, not published; its per-clause findings quote that agreement and are not kept here. What it changed:

**New rows added to 2.1:** `implied_negation`, `notice_vs_cure`, `unit`, `stale_xref`.
**Dropped:** `entity`, `multihop` (no field measures them).
**Labelling rules that came from this read:** 2.2 rules 1–5.
