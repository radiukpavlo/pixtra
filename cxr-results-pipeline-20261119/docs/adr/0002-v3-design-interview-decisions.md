# ADR-0002: Version 3.0.0 design decisions from the September 24, 2026 interview

**Status:** accepted. **Supersedes:** the cohort decision of ADR-0001 is retained; every other v2.0.0 default was re-examined.

## Context

`SPECIFICATION.md` 2.0.0 unified two incompatible strategy drafts. Before implementation, the six methodological sources were re-read with page-referenced fact sheets, every dataset, standards and journal claim was checked against primary sources, and the principal investigator settled twenty-one open decisions in a structured interview (options with a recommended default, one design branch per round). Several inherited claims turned out to be inaccurate (for example P4's rules are not pure and it emits labels on conflict; P5 locked one global ridge penalty; PadChest-GR's paper licence is not the dataset licence; RSNA publishes an official mapping to NIH identifiers).

## Decisions

1. **Cohorts (D1).** PadChest-GR development; RSNA and a 2,000-patient MIMIC-CXR sample as two independent frozen external tests; MS-CXR as a selected positive stratum. All required.
2. **Access (D2).** Unverified at authoring; real `BLOCKED_DATA_ACCESS` gates remain; publicly documented file schemas become verify-on-mount bindings.
3. **Compute (D3) and runtime (D18).** One 8–24 GB GPU; Linux or WSL2; Python 3.12; `uv` lockfile; optional Docker.
4. **Venue (D4).** *Journal of Imaging* (MDPI) primary; IJIGSP fallback.
5. **Predictor (D5, D9, D14).** Multi-label ResNet-50 (`IMAGENET1K_V2`); audited head = core union {alveolar pattern, consolidation, infiltrates}; auxiliary heads = every PadChest-GR stratification category with ≥ 100 positive training studies, frozen from counts.
6. **Primary semantic family (D6).** Image-frame box geometry carries the primary hypothesis; core laterality is the key secondary endpoint.
7. **Lung masks (D7, D16).** CheXmask admitted as a quality-gated secondary algorithmic tier; mask-assigned box side is the RSNA laterality reference and the PadChest cross-check; primary targets stay mask-free.
8. **Negatives (D8).** Released negative sentences and Negative-category studies are negatives in separate tiers; whitelist-only is a sensitivity.
9. **Detector (D10).** Faster R-CNN required as a secondary output.
10. **Rules (D11, D13).** Variable-precision discovery (β = 0.10) primary with the strict subset flagged; gate Wilson lower bound ≥ 0.75 on ≥ 30 anchors; consequent `d_model`; label companion and measured-B oracle as separate artifacts.
11. **Primary test (D12).** Ridge versus training mean on a three-family geometry aggregate with a smallest effect of interest: 95 % lower bound of the relative MAE reduction above 0.10.
12. **WEDD (D15).** P4 Gaussian candidate-wise min–max profile plus the P5 500-replicate stability gate.
13. **ETM (D17).** Optional, minimal preregistered scope (translation and small rotation) plus the flip-consistency diagnostic.
14. **Deliverables and files (D19, D20, D21).** `SPECIFICATION.md` replaced in place as 3.0.0 with v2 archived under `docs/history/`; machine-readable registry, frozen configs, reason codes, estimator-to-partition template and pytest skeletons; README, `CONTEXT.md` and this ADR refreshed; `AGENTS.md` and `CLAUDE.md` kept as historical drafts; freeze by signed git tag without external preregistration.

## Consequences

- The registry grows from 41 to 75 features (248 typed columns) because of the mask tier, the auxiliary-category features, the device features and reviewed location labels; every added feature is a candidate, not a promise.
- Two negative-evidence tiers and one algorithmic geometry tier must be reported wherever they influence a metric.
- Fact corrections to the lineage are recorded in SPECIFICATION.md Section 2.3 and must not be reverted by copying older drafts.
- Nothing empirical exists yet; every claim remains conditional on executing the frozen pipeline with authorized data on the declared hardware.
