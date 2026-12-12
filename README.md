# beyond-the-verdict-gate

Code, redacted public analysis plan, stimulus generators, trained linear probes, structured evaluation outputs, raw rollout archives, and figure scripts for:

> **Beyond the Verdict Gate: Dissecting Substantive Verification, Local Consistency, and the Single-Step Proxy Illusion in Large Reasoning Model Termination**  
> Binrong Zhu, Yalin He

## Overview

This repository accompanies our zero-quantization (`bf16`/`fp16`/`fp32`) mechanistic and behavioral study of `<think>...</think>` stopping decisions across five Qwen-family Large Reasoning Models (`DeepSeek-R1-Distill-Qwen-1.5B/7B`, `Qwen3-1.7B/4B/8B`) and two natural math benchmarks (`GSM8K`, `MATH`):

- **12-Cell and Reused 2x2 Factorial Stimuli (`day1_pilot/`):** Deterministic generation (`seed = 20261206`) of 1,020 math problems partitioned into five disjoint splits (`D_probe_train`, `D_probe_cal`, `D_gate`, `D_discover`, `D_confirm`) with exact zero-token length matching via 0/1 knapsack sentence selection (`max|Delta tok| = 0`), separating local candidate-derivation consistency (`C_cons`), derivation arithmetic truth (`D_arith`), explicit verdict polarity (`S_verd`), and substantive verification (`B_sub`).
- **Representational Adjudication and 28-Layer Attribution Patching (`phase1_discovery/`):** Cross-template OOD linear probing across all 28 layers (`y_t` inversion to `0.000-0.012` AUROC under conflict across `R1-1.5B`, `Qwen3-1.7B`, and `R1-7B`; orthogonal `D_arith` rising from `0.769` to `0.846` across the three probed models) and top-20 validated 28-layer AtP (`12/12` pairs, Spearman `rho = 0.865-0.982`).
- **Confirmatory Evaluation, Causal Validation, and Natural Transfer (`phase2_confirm/`):** Held-out `D_confirm` behavioral suite (`138,240` `R1-7B bf16` rollouts), non-circular Layer 27 double dissociation, full `9/9` discrete cluster patching and matched-norm linear steering suites, exact-sample tokenized length baselines on `GSM8K` (`94/12`) and `MATH` (`56/4`), and exploratory `Qwen3-4B` (`fp16`, `5,760` rollouts) vs. `Qwen3-8B` (`bf16`, `23,040` rollouts) comparisons on `#1a`.
- **Reproducible Figures and Audit Manifest (`paper_figures/`, `protocol/`, `SHA256SUMS.txt`):** Plotting scripts outputting canonical filenames (`Fig1`–`Fig6`, `FigA1`, `Graphical_Abstract`), alongside SHA-256 verification digests and a redaction log for the public SAP copy.

## Repository Layout

| Path | Description |
| :--- | :--- |
| `protocol/` | Path- and account-redacted public Statistical Analysis Plan (`SAP_v4.9.1_checklist_B_public_redacted.md`), explicit redaction log (`REDACTION_LOG.md`), and original pre-redaction lock digest (`SAP_v4.9.1_checklist_B.sha256`). |
| `day1_pilot/` | Deterministic stimulus generator (`stimuli_generator.py`), calibration runner (`day1_calibration_runner.py`), blind-coding agreement scorer (`score_human_vs_judge_kappa.py`), five disjoint stimulus JSONLs (`generated_stimuli/`), `D_gate` calibration results (`results/`, `results_v491/`), and label-blinded coding exports (`MiniMax 4` and author coding). |
| `phase1_discovery/` | Behavioral rollout runner (`phase1_behavior_runner.py`), 28-layer probing and AtP pipeline (`phase1_mechanistic_atp.py`), archived `D_discover` rollouts (`29,280` traces), trained `R1-7B bf16` probe directions (`probe_directions_bf16_meta.pt`), cosine matrices, and AtP summaries. |
| `phase2_confirm/` | L3 intervention suite (`phase2_l3_intervention.py`), natural benchmark transfer (`phase2_natural_transfer.py`), probe parity check (`rebuild_probes_5L.py`), raw-trace audit script (`audit_batchA_raw_traces.py`), `D_confirm` renderer (`render_batchB_deliverables.py`), archived `batchB_full.tar.gz` (`138,240` rollouts), `phase2_batchA_tail_full.tar.gz`, `Qwen3-8B` rollouts (`23,040` traces), and `t4_cross_family_verified_summary.json`. |
| `paper_figures/` | Matplotlib scripts (`generate_fig1_fig2_figA1.py`, `generate_fig3_cross_lineage.py`, `generate_fig5_causal_proxy_vs_rmst.py`, `generate_fig6_natural_transfer_qwen3.py`, `generate_graphical_abstract.py`) and final vector PDF figures (`Fig1`–`Fig6`, `FigA1`, `Graphical_Abstract.pdf`). |
| `SHA256SUMS.txt` | SHA-256 verification digests for the public redacted SAP, blind-coding exports, and archived confirmatory outputs. |

## Quick Start (CPU Verification & Figure Regeneration)

Requires Python `>= 3.10`. Checksum verification, blind-coding agreement scoring, raw-trace auditing, and figure rendering run on CPU without GPU hardware:

```bash
pip install -r requirements.txt

# 1. Verify SHA-256 integrity of archived outputs (16/16 entries)
sha256sum -c SHA256SUMS.txt

# 2. Verify blind-coding agreement (Human rater vs. MiniMax 4, 160 items)
python day1_pilot/score_human_vs_judge_kappa.py   --judge-json day1_pilot/paper2_v491_blind_coding_2026-12-08.json   --human1-json day1_pilot/paper2_v491_human_rater1_2026-12-11.json   --out-json day1_pilot/kappa_recheck.json

# 3. Recompute exact-sample natural length baselines, L3 power stats, and Qwen3-8B audits.
#    Note: On first run without a local `phase2_confirm/r1_7b_tokenizer.json`, the script
#    downloads `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` tokenizer files from Hugging Face;
#    once pre-placed locally, this audit runs fully offline.
python phase2_confirm/audit_batchA_raw_traces.py

# 4. Regenerate Figures 1-6, Figure A.1, and Graphical Abstract (canonical filenames)
python paper_figures/generate_fig1_fig2_figA1.py
python paper_figures/generate_fig3_cross_lineage.py
python phase2_confirm/render_batchB_deliverables.py
python paper_figures/generate_fig5_causal_proxy_vs_rmst.py
python paper_figures/generate_fig6_natural_transfer_qwen3.py
python paper_figures/generate_graphical_abstract.py
```

### GPU Reproduction (Zero Quantization)

Full rollout generation, 28-layer AtP, and multi-step intervention runs require CUDA GPUs (`NVIDIA A100-40GB` or `L4-24GB` for `bf16` 7B/8B runs; `T4-16GB` for `fp16`/`fp32` 1.5B/1.7B/4B runs) with `torch`, `transformers`, `vllm`, and `datasets`. All evaluated models (`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`) and natural benchmarks (`openai/gsm8k`, `Hendrycks MATH`) are publicly hosted on Hugging Face.

```bash
# Example: regenerate deterministic 5-partition stimuli (seed 20261206)
python day1_pilot/stimuli_generator.py --out-dir day1_pilot/generated_stimuli

# Example: run confirmatory D_confirm behavioral suite (R1-7B bf16)
python phase1_discovery/phase1_behavior_runner.py   --partition D_confirm --preset confirm   --sap-lock-file protocol/SAP_v4.9.1_checklist_B_public_redacted.md   --out-dir phase2_confirm/results/batchB
```

## Notes on Archived Provenance

- **Public Redacted SAP (`protocol/SAP_v4.9.1_checklist_B_public_redacted.md`):** To remove local absolute file paths (`file:///...`, `c:\...`) and personal cloud-account compute-unit balances before public release while preserving complete scientific fidelity, the public repository provides a transparently redacted copy in its original Chinese text alongside `protocol/REDACTION_LOG.md` and the original pre-redaction lock digest (`14d0520ba805...`) in `protocol/SAP_v4.9.1_checklist_B.sha256`. Because non-scientific paths and account balances were removed, the public redacted file carries its own SHA-256 digest in `SHA256SUMS.txt` rather than matching the pre-redaction local hash.
- `phase2_confirm/results/batchB/batchB_full.tar.gz` contains the complete 138,240-rollout `D_confirm` JSONL (`rollouts_D_confirm_confirm.jsonl`, ~60.9 MB uncompressed) together with `analysis_D_confirm_confirm.json` and `env_manifest.json`.
- `phase2_confirm/results/phase2_batchA_tail_full.tar.gz` archives the complete causal L3 summary, `GSM8K`/`MATH` baseline traces and probe summaries, and `Qwen3-8B` `#1a` outputs.
- Raw execution metadata (`env_manifest.json` and rollout JSONLs) retain standard Linux runtime paths (e.g., `/content/...`) recorded during Colab execution for provenance.

## License

Released under the [MIT License](LICENSE).
