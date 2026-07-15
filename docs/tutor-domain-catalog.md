# Tutor Domain Catalog

> **Status:** research / planning (not a commitment). This is a scoping map of every subject
> domain an AI tutor could plausibly cover, the concrete model-invokable **functions** (tools)
> each would expose, and — critically — an honest **feasibility** judgment for each.
>
> Read this before proposing "add domain X". Most of the value of this doc is the pushback in
> the [Feasibility](#feasibility--what-is-actually-worth-building) section: **many "domains" are
> not tool domains at all** in this architecture, and building tools for them is wasted effort.
>
> Related: [ADR 0002 — two-layer exemplar tool routing](adr/0002-two-layer-exemplar-tool-routing.md),
> [ADR 0003 — escalation audit vs cache split](adr/0003-escalation-audit-vs-cache-split.md).

## How to read this

A **domain** in this system is a `ToolDomain` taxonomy entry with its own package under
`src/tools/<domain>/` (`tools.py` with `RAW_TOOLS` + `__init__.py`). Layer 1 of the
router classifies a question into a domain; Layer 2 ranks that domain's tools. See
[CLAUDE.md → Tool routing](../CLAUDE.md).

Legend:

- ✅ **exists today** — shipped domain package
- 🟢 **high ROI** — crisp, deterministic, testable functions; good tool-domain fit
- 🟡 **partial** — a few real tools, the rest is LLM/`escalation` work
- 🔴 **poor fit** — "domain" is interpretive; almost no deterministic tools; route to a module/`escalation`, do **not** build a tool package

The single most important idea in this doc:

> **Tool-shaped ≠ subject area.** The axis that decides whether something deserves a tool domain
> is *"is the answer a deterministic computation the model can verify?"* — not *"is it a school
> subject?"* Geometry area is a tool. "Analyze the theme of Hamlet" is not, and never will be.

---

## 1. STEM — core sciences & math

| Domain | Fit | Functions (tools) |
|---|---|---|
| **math** | ✅🟢 | arithmetic, simplify_expression, solve_equation, factor, expand, differentiate, integrate, limits, matrix_ops, determinant, gcd_lcm, prime_factorize, evaluate_function, solve_system, sequence_sum |
| **quant** (stats/prob) | ✅🟢 | descriptive_stats, probability, distributions (normal/binomial/poisson), hypothesis_test, confidence_interval, regression, correlation, combinatorics, permutations |
| **physics** | ✅🟢 | kinematics, newton_forces, energy_work, momentum, circuits (ohm/kirchhoff), waves, optics, thermodynamics, gravitation |
| **chemistry** | ✅🟢 | balance_equation, molar_mass, stoichiometry, molarity/concentration, gas_laws, pH_calc, periodic_lookup, oxidation_state, empirical_formula |
| **measurement** | ✅🟢 | unit_convert, dimensional_analysis, significant_figures, scientific_notation, rounding |
| **geometry** | 🟢 | area, perimeter, volume, surface_area, pythagorean, trig_ratios, angle_solve, coordinate_geometry, vector_ops, transformations |
| **calculus** (split from math) | 🟡 | taylor_series, partial_derivatives, multiple_integrals, differential_equations, gradient/divergence/curl |
| **computer_science** | 🟢 | evaluate_code, complexity_analysis (big-O), base_convert (bin/hex), boolean_logic, algorithm_trace, data_structure_ops, regex_test |
| **biology** | 🟡 | punnett_square, genetics_ratios, classify_taxonomy, protein_synthesis_steps, ecosystem_energy_flow, cell_process_lookup |
| **earth_science** | 🔴🟡 | astronomy_positions, seasonal_calc, weather_calc, plate_tectonics_lookup, rock_cycle_lookup |
| **engineering** | 🟡 | beam/statics, fluid_mechanics, control_systems, signal_processing, electrical_design |

## 2. Language & writing

| Domain | Fit | Functions |
|---|---|---|
| **text** | ✅🟡 | word_count, readability_score, summarize, grammar_check, spell_check, tone_analysis, paraphrase, extract_keywords |
| **grammar_writing** | 🟡 | parse_sentence, identify_parts_of_speech, check_agreement, punctuation_fix, citation_format (APA/MLA), essay_structure_feedback |
| **foreign_language** | 🟢 | translate, conjugate_verb, decline_noun, vocabulary_lookup, pronunciation_guide (IPA), sentence_correct |
| **vocabulary** | 🟡 | define, synonym/antonym, etymology, morpheme_breakdown, word_in_context |
| **literature** | 🔴 | literary_device_lookup, meter/rhyme_scan (only crisp tools); theme/character/genre = interpretive |
| **reading_comprehension** | 🔴 | passage_question_gen, main_idea_extract (generative, not deterministic) |

## 3. Social sciences & humanities

| Domain | Fit | Functions |
|---|---|---|
| **economics** | 🟢 | supply_demand_solve, elasticity, gdp/inflation_calc, compound_interest, opportunity_cost, market_equilibrium |
| **geography** | 🟡 | distance_between, timezone_lookup, capital/country_facts, climate_zone, coordinate_locate |
| **philosophy_logic** | 🟢 | truth_table, syllogism_validate, logical_fallacy_detect, formal_proof_check |
| **history** | 🔴🟡 | date_lookup, timeline_build (crisp); causation/significance = interpretive |
| **civics_law** | 🔴 | government_structure_lookup, legislative_process_lookup — mostly reference lookups, thin tools |
| **psychology** | 🔴🟡 | stats_for_psych (reuse quant), theory_lookup; most is interpretive |

## 4. Practical / applied quantitative

| Domain | Fit | Functions |
|---|---|---|
| **datetime** | ✅🟢 | date_diff, add_duration, weekday_of, timezone_convert, business_days, age_calc |
| **finance** | 🟢 | compound_interest, loan/amortization, npv/irr, tax_estimate, currency_convert, budget_split, tip_calc |
| **conversions** | 🟢 | temperature, cooking_measures, speed/distance, data_size, fuel_economy (overlaps **measurement** — see pushback) |
| **health_fitness** | 🟢 | bmi, calorie/tdee, macro_split, heart_rate_zones, dosage_calc |
| **coding_practice** | 🟡 | run_snippet, test_case_gen, debug_trace, lint (overlaps **computer_science**) |

## 5. Test-prep / cross-cutting (pedagogy, not subjects)

| Domain | Fit | Functions |
|---|---|---|
| **escalation** | ✅ | catch-all for computational questions no domain covers (LLM-backed, semantic-cached) |
| **exam_prep** | 🔴 | question_generate, answer_grade, hint_ladder, mistake_diagnose — these are *capabilities/flows*, not tools |
| **study_skills** | 🔴 | flashcard_gen, outline_build, concept_map, mnemonic_gen — same: generative capabilities |

---

## Feasibility — what is actually worth building

This is the pushback. **Do not treat the tables above as a backlog.** Roughly a third of the rows
should never become tool packages.

### 🟢 Build these — genuine deterministic tool domains (high ROI)

`geometry`, `finance`, `computer_science`, `foreign_language`, `economics`, `philosophy_logic`,
`health_fitness`.

Why: every function returns a *verifiable, deterministic* answer from structured input. They're
cheap, cacheable, unit-testable, and grade cleanly in evals (`EvalCase.expected_tool_domain`).
`geometry` and `finance` are the two highest-value gaps given current coverage.

### 🟡 Build selectively — a few real tools, the rest is LLM work

`biology` (Punnett/genetics ratios are tools; "explain mitosis" is a module),
`grammar_writing`, `vocabulary`, `calculus` (arguably just belongs *in* `math`), `engineering`.

Pushback: for these, resist scaffolding 15 tools. Ship the 3–4 truly deterministic ones and let
everything else fall through to an LLM module or `escalation`. A tool that just wraps an LLM call
is an anti-pattern here — that's what modules are for.

### 🔴 Do NOT build as tool domains

`literature`, `reading_comprehension`, `history` (mostly), `civics_law`, `psychology`,
`exam_prep`, `study_skills`, most of `earth_science`.

Two distinct reasons, both disqualifying:

1. **Interpretive, not computational.** "Analyze the theme," "was this cause significant,"
   "summarize this passage" have no deterministic answer to verify. A `@tool` here would just be
   an LLM call in a trench coat — violating the tools-are-deterministic principle and adding a
   routing hop for nothing. These belong in a **module** (typed single LLM call) reached via a
   capability, or in `escalation`.
2. **They're pedagogy, not subjects.** `exam_prep`, `study_skills`, `hint_ladder`,
   `mistake_diagnose`, `flashcard_gen` cut *across* every subject. They are **capabilities/flows**
   (like the existing `hints`/`solution` flows), not `ToolDomain`s. Modeling them as tool domains
   fights the architecture — see [Adding a capability](../CLAUDE.md#adding-a-capability) vs
   [Adding a tool](../CLAUDE.md#adding-a-tool).

### ⚠️ Overlap / de-duplication hazards

- **`conversions` vs `measurement`** — heavily overlapping. Don't add `conversions` as a new
  domain; extend `measurement`. Two domains competing for the same query poisons Layer-1
  MAX-similarity ranking.
- **`coding_practice` vs `computer_science`** — merge. One `computer_science` domain.
- **`calculus` vs `math`** — splitting calculus out risks a `math ↔ calculus` routing coin-flip.
  Prefer one `math` domain with more tools unless the tool list gets genuinely unwieldy.
- **`economics`/`psychology` stats vs `quant`** — reuse `quant` tools; don't reimplement
  regression/hypothesis-testing per subject.

### 🧭 Routing risk to budget for

Every new domain sharpens or blurs Layer-1 classification. Known confusable clusters:

- `math ↔ geometry ↔ physics ↔ calculus`
- `quant ↔ economics ↔ finance`
- `text ↔ grammar_writing ↔ literature ↔ vocabulary`

Each new domain in a cluster **must** ship strong `TOOL_EXEMPLARS` and a
`just check-tool-domain <domain> "<question>" expect="<substring>"` stress test, or it will steal
traffic from its neighbors. This is real, recurring cost — factor it into "is this domain worth
it," not an afterthought.

### Hard / infeasible without new infrastructure

- **Anything needing live external data** — `currency_convert` (live FX), `geography` country
  facts, `history` date lookups, `civics_law` current statutes. Tools must be self-contained and
  deterministic; a network-calling tool breaks the no-network test suite and caching model. Either
  ship a frozen embedded dataset (and accept staleness) or don't build it.
- **`pronunciation_guide` / audio** — no audio pipeline exists; IPA text is fine, actual audio is
  out of scope.
- **`run_snippet` / arbitrary code execution** — sandboxing is a security project of its own, not
  a tool. Out of scope until there's a real sandbox.

---

## Recommended first wave

If we build anything from this doc, do it in this order (each is pure, testable, low routing risk):

1. **geometry** 🟢 — biggest gap, crisp tools, high student demand
2. **finance** 🟢 — highly tool-shaped, broad appeal
3. **computer_science** 🟢 — deterministic (base convert, big-O, boolean, regex)
4. **foreign_language** 🟢 — conjugation/translation are genuinely tool-shaped

Everything 🔴 should instead be proposed as a **capability** (module + flow) or left to
`escalation`. That is the honest answer to "I want all": *all the subjects can be tutored, but
they should not all be tool domains.*
