# SAP Public Redaction Log

This log documents the exact non-scientific redactions applied when preparing the public repository copy of the locally locked Statistical Analysis Plan.

## Provenance & Digests

| Artifact | Path | SHA-256 |
| :--- | :--- | :--- |
| Original local locked SAP (unmodified, held locally) | `SAP_v4.9.1_checklist_B.md` (recorded in `SAP_v4.9.1_checklist_B.sha256`, locked `2026-12-08T14:34:04+08:00`) | `14d0520ba805acba182d057da2615d3659c650a626da8a7c5b882d8468c5e029` |
| Public redacted copy (distributed in this repository) | `protocol/SAP_v4.9.1_checklist_B_public_redacted.md` | `0fde8e3e5a5f2986deeb7e0cb5eb66733584644193d295233b6aa0beec0c7d52` |

> **Transparency Notice:** Because non-scientific local paths and personal cloud-account balance details were removed prior to public release, `protocol/SAP_v4.9.1_checklist_B_public_redacted.md` does **not** hash to the original pre-redaction digest (`14d0520ba805acba...`). Both digests are reported openly here and in Appendix B of the manuscript.

## Exact List of Redactions (Zero Scientific Changes)

1. **11 Markdown `file:///` links** pointing to the local project directory converted to repository-relative links (`../...`) so all links resolve directly inside this repository.
2. **1 explicit local Windows path** converted to repository-relative path `day1_pilot/paper2_v491_blind_coding_2026-12-08.json`.
3. **3 personal cloud compute-unit (CU) & account-name notes** (Lines 26, 180, 183: `~15 CU`, `~72 CU`, and personal account label / remaining CU balance) removed; GPU wall-clock runtime limits (`8.11 h`, `< 14 h`, `<= 38 h`) are preserved verbatim.
4. **1 header comment** prepended noting that this file is the public redacted copy.

No hypotheses, contrasts, seeds (`20261206`), sample sizes, equivalence bounds (`+/- 12` tokens), homogeneity thresholds (`20.0` tokens), tier-downgrade criteria, or statistical tests were added, deleted, or modified.
