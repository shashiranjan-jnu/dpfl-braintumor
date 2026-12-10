# Final pre-submission review, Intelligent Oncology (10 Dec 2026)

Scope: `paper/main.tex`, `paper/supplement/supplement.tex`, figures, graphical abstract, highlights, cover letter, title page, declarations and the `paper/submission/` package, all at commit after D112. The review follows the "Before submission" list of the project instructions. Nothing in this document has been changed in the paper yet. Items marked **[fix]** are objective errors. Items marked **[decide]** need an author decision.

## 1. Critical reviewer report

### 1.1 Major concerns a reviewer is likely to raise

1. **Size of the guarantees.** Useful accuracy needs per-patient ε of 16 to 32, and learning-rate selection multiplies every guarantee by 2.41 to 3.29 (ε=32 becomes 89.90 per patient over five runs). A privacy reviewer will say that such budgets give little formal protection. The paper states this in the Discussion and Limitations, and the audits are consistent with it. The cover letter and the abstract should not suggest more. *Response available:* the comparison between privacy units holds at every budget, and the audits show no measurable leakage under DP.
2. **"Matched" accuracy is not an equivalence result.** Patient-level ε=32 (0.792) against record-level ε=8 (0.757) is a non-significant difference (Holm p=0.211), not a demonstrated equivalence; no equivalence test was run for accuracy. Highlight 2 ("matched the accuracy"), the abstract conclusion ("at the accuracy of record-level DP") and contribution 5 ("reaches the balanced accuracy") read as equivalence. **[decide]** Suggested wording in Section 2.
3. **Federated arm is weaker than the title suggests.** Federated configurations were tuned among two learning rates only and not retuned, and federated patient-level DP at ε=8 reached 0.387. The partitions are simulated, and the natural partition is one source per client. Reviewers will ask whether the federated conclusions (client-count cost, drift correction) depend on the untuned rates. The paper already shows that the rate of 0.003 removes the client-count slope at ε=8 (−0.014, p=0.377), which supports this concern. **[decide]** Keep as a stated limitation, or soften "federated" claims in the abstract and contribution 2.
4. **Reconstructed patient identity.** Stems as patients, SARTAJ and Br35H look-alike groups as units, and 5 multi-unit patients. Stated in Limitations; Li and Oluwadare is now cited for the stems.
5. **Screening recall.** L3 and L4 recall 0.311 and 0.115, so the primary set may still contain altered copies, and the validation split was not cleaned (47 near-identical training and validation pairs still chose the released round). Stated in Limitations and S14.
6. **Novelty.** Patient-level DP is user-level DP (McMahan et al.), as the paper itself says. The contribution is the measured comparison on screened slice data with audits. This is honest but reviewers at an oncology journal may ask for the clinical take-away; the Discussion gives it (class-wise review, explanation stability). No "first"/"novel" claims appear in the text.
7. **Clinical level of performance.** Balanced accuracy of 0.757 to 0.792 under DP is far from clinical use, and only 4 Br35H test images remain. A reviewer may ask what a clinician gains. Consider one sentence in the Discussion that the models are research baselines, not clinical tools. **[decide]**
8. **Unpublished "earlier analysis".** The main text (5 places) and the supplement (8 places) refer to "the earlier analysis", "the earlier conclusion", "the revised article" and "this revision". A first-time reader has never seen an earlier version. Line 755 ("The earlier conclusion that patient-level DP needs a budget eight times larger was an artefact of one learning rate") is the clearest case. **[fix]** Define the fixed-rate analysis once (learning rate 0.02, first evaluated on the 747-image clean set) and refer to it by that name; delete "revised article" and "this revision".

### 1.2 Minor issues

1. **Three values for patient-level ε=32.** 0.792 (Table 3, full training data), 0.784 (slice-cap comparison, data trimmed to 32 slices per unit) and 0.790 (retrained explanation arm). Each is correct, but the text never says why they differ. **[fix]** Add "on the trimmed data" in Section 3.3 and "retrained" in Section 3.7.
2. **p-value label.** Section 3.2 gives "−0.013 (p=0.64)" while the other two comparisons of the same family give Holm p. Table S24 shows Holm p=0.640. **[fix]** "Holm p=0.640".
3. **Slice-cap range.** "−0.125 to −0.210" comes from unrounded means (Table S24); the rounded means in the text give 0.784−0.575=0.209. Harmless, but a careful reviewer may notice. Optional note "(differences from unrounded means)".
4. **Abstract compares unlike quantities.** "attacks found 11.4% … whereas under DP, after composition matching, they found at most 1.8%": the first figure is pooled, the second matched. The matched no-DP value is 9.1% (used in highlight 4 and the graphical abstract). **[fix]** "11.4% (9.1% after composition matching) … at most 1.8%".
5. **Contribution 5 heading** "Evidence that patient-level privacy is practical" overstates given minor issue 4 and major concern 1. **[decide]** e.g. "Main findings".
6. **Person counts.** LiRA uses 107 training and 34 test persons (from the D86 and D88 runs), the explanation comparison 35 test persons, and the training split holds 115 Figshare persons. **[CHECK]** The difference is probably the requirement of at least one IN and one OUT shadow per person; a short clause would pre-empt the question.
7. **Keywords.** "Federated averaging" repeats "federated" from the title. Optional swap to "Explainable artificial intelligence" or "Data leakage".
8. **Heading** "Ethic statement" should read "Ethics statement" (or the exact heading of the journal's guide). **[fix]**
9. **Source header comment** (main.tex lines 3–4) still points to `FROZEN_MANIFEST.json` at tag v0.9.5. It is in the LaTeX source that is uploaded. **[fix]** Point to manifest v2.3.

### 1.3 Remaining overclaiming (summary)

Highlight 2, the abstract conclusion and contribution 5 (equivalence wording), and the contribution 5 heading ("practical"). Everything else is hedged ("consistent with", "suggests", "cannot support"). "Significant" is used only for statistical tests.

## 2. Consistency pass

Numbers checked against Tables 1–5 and Supplementary Tables S17–S34:

| Item | Abstract | Highlights | Contributions | Graphical abstract | Conclusions | Tables | Status |
|---|---|---|---|---|---|---|---|
| Test images removed / primary set | 602 | 211 | 211, 602 | 211, 602 | — | Table 1: 813−211=602 | ✓ |
| Central no DP / record ε=8 | 0.881 / 0.757 | — | 0.757 | 0.757 | — | Table 3 | ✓ |
| Median patient ε | 250.70 | — | 250.70 | 250.70 | "above 250" | Table 4 | ✓ |
| Patient ε=32 | 0.792 | ε=32 | 0.792 | 0.792 | — | Table 3 | ✓ (wording, see 1.1.2) |
| Slice-cap loss | 0.125–0.210 | 0.125–0.210 | 0.125–0.210 | 0.125–0.210 | — | S24 | ✓ |
| LiRA no DP | 11.4% (pooled) | 9.1% (matched) | 9.1% | 9.1% | — | Table 5: 0.114, 0.091 | ✓ values; abstract mixes pooled and matched |
| LiRA under DP, matched | ≤1.8% | ≤1.8% | ≤1.8% | ≤1.8% | ≤1.8% | Table 5 max 0.013, S28 0.018 | ✓ |
| Canary bound | 2.32 | — | — | 2.32 | — | S29 | ✓ |
| Consistency drop | 0.058–0.282 | — | 0.058–0.282 | 0.058–0.282, 16/16 | — | S30 | ✓ |
| Tuning factor | 2.41–3.29 | — | — | — | — | Table 4: 2.41/1.00=2.41 (record ε=1), 105.16/32.00=3.29 (slice cap) | ✓ |
| Client-count slope | — | — | −0.146 | — | — | S25 | ✓ |
| Cover letter | — | — | — | — | — | — | ✗ v1 numbers throughout (see 5) |

Derived numbers re-computed: 0.881−0.757=0.124; 0.813−0.742=0.071; 0.648−0.338=0.310; 2610/634=4.117; 21.20/7.96=2.66; 89.90/29.57=3.04; 13·e^(12·8)·10⁻⁵ = 6.4×10³⁷ ≈ 6×10³⁷; 0.581−0.572=0.009; 0.659−0.577=0.082. All correct.

Notation: ε, δ, σ, q, C, K, N, U, T, S, m, k_max, s_agg and s are used with one meaning each; equations (1)–(7) and Algorithms 1–4 match between main text and S13. Cross-references: none undefined in either document (D111).

## 3. Figures

| Figure | Finding | Status |
|---|---|---|
| 1 Framework | Readable, panels match the method, no overlap | ✓ |
| 2 Utility | Legend reads "Record-level DP, lr 0.02 **(v1)**" and "Patient-level DP, lr 0.02 **(v1)**". Internal version label in a published figure | **[fix]** change label in `scripts/phase7_figures.py` line 111 and regenerate on Kaggle |
| 3 Slice caps | Row label "Record level (m ≥ k_max)" uses notation the caption does not define | minor, add to caption |
| 4 Client count | Caption explains only the dashed line; the orange ε=3 series and the solid blue ε=8 series are not described, and the legend shows ε=3 as a thin line while the plot draws it thick. "K=3" (orange) and "K=10" (dashed blue) labels sit close at s_agg ≈ 0.032 | **[fix]** caption; legend style on next regeneration |
| 5 LiRA ROC | Legend matches Table 5, shading explained | ✓ |
| 6 Canary | Values match S29 (96, 65, 58, 75 of 100; 2.32, 0.26, 0, 0.70) | ✓ |
| 7 Explanations | Markers explained in caption and legend | ✓ |
| 8 Grad-CAM examples | Caption does not say these are record-level models at learning rate 0.02 | minor, add to caption |

## 4. Data and code availability

**[fix, needs authors]** The statement cites release v1.0-submission, DOI 10.5281/zenodo.23601090 and tag v0.9.5-results-frozen. The reported results are manifest v2.3 (results commit d86fff6). Steps: create tag `v2.0-results` on GitHub → new Zenodo version → send the DOI → update the statement, the `zenodocode` reference, the supplement overview [CHECK] and the cover letter. No private review link appears anywhere.

## 5. Journal package

| Item | Requirement | Status |
|---|---|---|
| Title | ≤ about 15 words, no hype | 15 words ✓ (MRI is a standard acronym) |
| Abstract | ≤ 250 words, no citations | 244 words ✓ |
| Keywords | ≤ 6 | 6 ✓ |
| Main text | ≤ 7,000 words | about 5,400 ✓ |
| Highlights | 3–5, ≤ 85 characters | 5, longest 81 ✓. **[fix]** `highlights.txt` contains the LaTeX escape `\%` (the .docx is clean); fix in `build.py` |
| Graphical abstract | 5 × 13 cm, ≥ 531 × 1328 px | 13.0 × 5.0 cm, PNG 3071 × 1182 px at 600 dpi ✓ |
| Declarations | CRediT, competing interests, funding, ethics, data availability, acknowledgements | present; "Ethic" → "Ethics" |
| AI declaration | own section before the references, Elsevier wording | ✓ placement and wording |
| Title page | authors, affiliations, corresponding author | telephone blank **[authors]** |
| Cover letter | one page, scope fit, journal papers cited | **[fix]** entirely v1: old title ("Patient-level differential privacy, membership leakage and explanation fidelity…"), dated 23 October, old numbers (0.076, 0.130, ε=64, 11.1%, 1.0–1.5%, AUC 0.745), old DOI; suggested reviewers and telephone blank **[authors]**. The scope paragraph citing four *Intelligent Oncology* papers can stay |
| References | verified, AMA | 55, all verified; qazi2026 still online-only |
| Supplement | — | 23 pages, references and cross-references checked (D110, D111) |

## 6. Proposed order of work

1. Text fixes that need no decision: 1.1.8, 1.2.1, 1.2.2, 1.2.4, 1.2.8, 1.2.9, Fig. 3, 4 and 8 captions, `highlights.txt`.
2. Author decisions: wording for 1.1.2 (equivalence), 1.1.3 (federated), 1.1.7 (clinical sentence), 1.2.5 (heading), 1.2.7 (keyword).
3. Fig. 2 label and Fig. 4 legend: one CPU notebook on Kaggle.
4. Cover letter rewrite with v2 numbers.
5. Zenodo release, then data availability and DOI everywhere.
6. Telephone number and suggested reviewers.

## 7. Resolution (10 Dec 2026, D113)

All items of 1.1 (text-level responses), 1.2 and 3 were applied, except those the authors deferred: cover letter, Zenodo release and DOI, telephone and suggested reviewers. Version wording was removed throughout, and the fixed-rate analysis is now the "base grid". Figure 2 and Figure 3 labels and the supplement table labels are corrected in the generator scripts and take effect after notebook 38 runs on Kaggle.
