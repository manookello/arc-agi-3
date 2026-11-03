# grigoriyzatravkin: Franzen's harness on a vLLM 0.30 serve (top-scored public notebook, mirrored 2026-11-03)

Reference material only. These are another competitor's published files, mirrored unchanged. Nothing here is our code,
and nothing here runs as part of this repo. **Never edit these files**; `SHA256SUMS` pins every one.

## Why it is here

The user asked on 2026-11-03 for "a notebook scoring 54 on the LB" from the competition's public Code section. Its
author is Grigoriy Zatravkin (Kaggle `grigoriyzatravkin`). Sorted by best score (`kaggle kernels list --competition
arc-prize-2026-arc-agi-3 --sort-by scoreDescending`), its two notebooks are first and second. The API does not return
the score itself; ~54 is the user's figure. For scale, our best draw is 33.95.

## What it is (from the author's own notebook text)

"Franzen's Milestone-2 agent on our serve." It is Daniel Franzen's published M2 harness: his patch on Tufa Labs' Duck
bundle, both unchanged by the author's account. It runs on the author's own **vLLM 0.30** serving stack instead of
Franzen's SGLang/Pennyroyal. What differs from Franzen's notebook:

- **Serving.** The server cell, server address, model name and reasoning-history key. The vLLM 0.30 runtime is shipped
  flat (`arc3-vllm030-runtime-flat`) and patched by `arc3-serving-unified59h`. That dataset holds about 170 files of
  runtime patches, kernels and tables, among them:
  - speculative decoding: `accept_lambda*`, `block_verify*`, `draft_budget*`, `draft_capture`;
  - QSA attention: `qsa_hisparse.py`, `qsa_kv8.py`;
  - PLE: `ple_hot.py`, `ple_qhot_rows.npy`;
  - a W4A8 fix: `w4a8fix_op.so`;
  - other kernels: `gdn_fused.py`, `marlin_sum.py`;
  - cache retention: `cache_keep*`;
  - paused sessions: `paused.py`.
  The serve loads a **q6-quantized PLE table** (`arc3-ple-q6-*`, 3 x 13 GB) and custom **MTP drafters**
  (`arc3-mtp-k400d`, `-c512`, `-hour2`, `arc3-drafter-snapb`).
- **Scheduling.** "Plain lanes with one clock for every game instead of his priority scheduler." Games are admitted
  "from the serve's own block ledger (rotation policy exact, worst reply bound)". A rotation gives places up at turn
  boundaries, and paused sessions are released on the serve when the host KV pool is pressed (notebook section 7c).
- **Memory.** At build time it edits 4 harness files so the notebook's own memory grows less per action, behind
  `ARC3_STATE_INCREMENTAL`, `ARC3_SHARE_GRID_ROWS`, `ARC3_VIEWER_EVENTS_DROP`, `ARC3_TRANSCRIPT_OFFSET` and
  `ARC3_SANDBOX_STATE_RELEASE`. "The prompts the model receives are the same byte for byte."
- **Safety gates.** A prod-knob gate refuses any debug/trace knob in a serve profile. The serve cell stops with
  `SERVE ABORT` when no profile loads, and checks a `LOADED` line (quantization, expert counts, KV dtype, pool sizes).
  A read-only memory logger runs throughout.
- **Weights.** Same base weights as ours: `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` plus the albucino
  drafter (model sources).

So the gain over Franzen is in the serving and scheduling, not the prompts or the model: "a faster machine" on the same
card. Compare our own attempts, all closed (`data/run_archive/README.md`): 14/18 streams, spec4, LHS vLLM and MXFP8.

## Layout

| Path | What | Source |
|---|---|---|
| `notebooks/franzen-bulletk400hb1101/` | the top-scored notebook (`.ipynb` + `kernel-metadata.json`), last run 2026-11-01 23:23 UTC | `kaggle kernels pull grigoriyzatravkin/franzen-bulletk400hb1101 -m` |
| `notebooks/franzen-bulletk400vh1104/` | its sibling, second by score, last run 2026-10-31 22:58 UTC | `kaggle kernels pull grigoriyzatravkin/franzen-bulletk400vh1104 -m` |
| `datasets/arc3-serving-unified59h/` | all ~170 serving files (21.3 MB), unzipped as published | `kaggle datasets download -d grigoriyzatravkin/arc3-serving-unified59h --unzip` |
| `datasets/franzen-srck400hx1101/src.tar.gz.bin` | the source bundle as published (4.0 MB) | `kaggle datasets download -d grigoriyzatravkin/franzen-srck400hx1101` |
| `datasets/franzen-srck400hx1101/src/` | the same bundle extracted (359 members; Python `tarfile` `filter='data'`): `harness_presets/current/ARC3-Inference/...`, `drift_turns.jsonl.gz.bin`, ... | extracted here |
| `datasets/<name>/` (small) | the small manifests of the binary datasets: `SEED_SOURCE.json`, `runtime-flat.json`, `runtime-manifest.json`, `ple_q6_summary.json` (x3), `drafter_h200_snapB.sha256` | `kaggle datasets download -f <file>` |
| `datasets/_meta/<name>/dataset-metadata.json` | each dataset's Kaggle metadata, licenses included | `kaggle datasets metadata` |

## Not mirrored (binaries; GitHub caps files at 100 MB)

Fetch them from Kaggle by ref when needed. Sizes are from `kaggle datasets files` on 2026-11-03.

| Dataset | Files | Size |
|---|---|---|
| `grigoriyzatravkin/arc3-vllm030-runtime-flat` | `chunk-00..17-*.tar.zst` (the vLLM 0.30 runtime) | ~7.4 GB |
| `grigoriyzatravkin/arc3-ple-q6-0` / `-1` / `-2` | `ple_q6.taafq6.part{0,1,2}of3` | 3 x 13.0 GB |
| `grigoriyzatravkin/arc3-start-seed` | `compile-seed.tar.bin`, `pyc-seed.tar.bin` | 3.44 GB + 0.16 GB |
| `grigoriyzatravkin/arc3-drafter-snapb` | `drafter_h200_snapB_dense.safetensors`, `..._experts_int4.safetensors` | 0.18 GB + 1.42 GB |
| `grigoriyzatravkin/arc3-mtp-k400d` | `mtp_k400d.safetensors` | 0.18 GB |
| `grigoriyzatravkin/arc3-mtp-c512` | `mtp_c512.safetensors` | 0.18 GB |
| `grigoriyzatravkin/arc3-mtp-hour2` | `mtp_hour2.safetensors` | 0.18 GB |

## License

`arc3-serving-unified59h`'s description: "Our own code and data: CC0-1.0 (public domain dedication). Bundled
third-party wheels and vLLM-derived files keep their licenses (vLLM: Apache-2.0)."
- Each dataset's own license field is in `datasets/_meta/`.
- Kaggle notebooks are Apache-2.0 unless stated otherwise.
- Franzen's harness and Tufa Labs' Duck/TAAF keep their own licenses.
- Credit: Grigoriy Zatravkin, building on Daniel Franzen (Milestone-2) and Tufa Labs (Duck/TAAF).
