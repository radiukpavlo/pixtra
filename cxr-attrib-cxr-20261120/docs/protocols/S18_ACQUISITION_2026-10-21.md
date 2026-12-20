# MIMIC acquisition evidence — 21 October 2026

This records completed workstation acquisition only. It does not authorize or complete S18 analysis, open sealed outcomes, accept frozen encoders/crosswalk/Freeze3, or close HG-7/HG-8/HG-9. S18 analysis remains after its prescribed prerequisites and before S19.

The separately PI-authorized AWS Labels and Jpg StageAndAdopt phases completed, followed by read-only postchecks and acquire.sh status, both exit0/noOOM. The owner explicitly released the entire-main stability hold at dbc67562 after postchecks ended at18:25:17.3740476 UTC. All containers and dated evidence remain retained; no data cleanup, new transfer or redraw follows from this record.

| Phase | Files | Bytes | Start UTC | End UTC | MB/s | Exit/category |
|---|---:|---:|---|---|---:|---|
| Labels | 67 | 6,586,384,201 | 11:37:14.3630868 | 12:28:59.3159808 | 2.1212517545 | 0/complete |
| Jpg | 7,993 | 14,086,807,166 | 12:28:59.3401334 | 18:14:20.5584916 | 0.6798252449 | 0/complete |

Both phases skipped0. Rates use whole-phase time, including HEAD, checksum and adoption work. Labels comprises65 payload files (6,586,376,804 bytes) and two checksum roots (7,397 bytes), including the report archive and the prescribed label/derivative releases. Jpg comprises the frozen6,973 sample images plus1,020 additional images from the1,047-image MS-CXR stratum, preserving all7,993 unique JPGs.

The aggregate postcheck reports every selected payload matched checksum/size, worker receipt, ledger and adoption receipt. Catalog and report archive each contain227,835 studies; symmetric difference0. The existing HTTPS index (12 files,209,763,528 bytes) was reused and its three checksum roots reverified unchanged. Chest ImaGenome1.0.0 and MS-CXR1.1.0 checksum roots came from their official AWS access points: no independent HTTPS-equality claim is made for those two roots. No requester-pays flag, HTTP fallback, own cloud storage, image build or pull was used.

Freeze e6ddb55702e8444f76bf1f39e78157c4735ee571 was committed at09:13:20 UTC, before the earliest label payload worker timestamp11:39:45 UTC and ledger timestamp12:28:58 UTC. Label-blind timing passed; the original2,000-patient sample remains unchanged (6,973 images: AP4,213/PA2,760). Freeze SHA-256:852014a3dfd718caa88b84dfcc80c52548f1dfc6847c335a36254b37ab2e47bc.

Pinned aggregate receipt: __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/evidence/20261021_mimic_acquisition_completion/post_download_20261021T1814455474916Z_receipt.json; SHA-2561c7934da3b2974e7cf3e7afb8b567e0bc5605afd4b9ea94950894c381a73bada. The integrator checked that receipt, all referenced evidence hashes/sizes, seven before/after source hashes, actual retained verifier/status container exits and isolation, aggregate timing/count consistency, and23 protected paths across seven clones. This is an integrity review of the executed postchecks, not a second run on study data or a full source-suite claim. Raw evidence and restricted material stay outside Git on the workstation.
