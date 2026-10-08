# Milestone 2 public solutions (reference material)

The four public notebooks that scored 20+ at the Milestone 2 deadline (2026-09-30), with their
write-ups and source bundles where we could get them. Pulled 2026-10-01; re-checked 2026-10-02.
Other people's code, kept here as diff baselines. **Never edit these files.**
`kaggle_submission_franzen/build_notebook.py` builds our arms from `dfranzen/` directly and refuses to
run if the notebook's sha256 changes. `dfranzen/bundle_manifest.json` holds the hashes of every file in
his attached bundle; `_local_validate.py` uses it to prove our local tree is what Kaggle mounts.

| dir | team | LB | serving | notebook sha256 (first 16) |
|---|---|---|---|---|
| `dfranzen/` | Daniel Franzen | 27.89 | SGLang Pennyroyal v2.5.3, Intel W4A16 AutoRound, FP8 KV, 10 streams x 128K | `7b76c194b478faa0` |
| `lordhansolo/` | Lord Han Solo | 23.84 | vLLM main e975732 + patches, primitive-ai mixed NVFP4/FP8, FP8 KV, 14 streams | `945f21f2b0486763` |
| `sirikilohit/` | rellik13 | 22.53 | SGLang Pennyroyal v2.5.0, W4A16 + FP8 PLE, FP8 KV + 48 GB host tier, 16 streams x 69K | `93076f5d78843484` |
| `richardcsaky/` | face-of-agi | 20.00 | own vLLM fork ("arena"), NVFP4 + GPTQ-ARC experts, int4 KV, 33 live games | `e2528d0154ba46fb` |

Provenance and status:

- **dfranzen** -- `dfranzen/arc-agi-3-milestone-2-solution` (scriptVersionId 354090904). Byte-identical
  to his current version and to our submitted copy `nancyadhiambo/arc-agi-3-milestone-2-solution`, which
  drew **27.94** (ref 56748192, 2026-10-01). His attached `dfranzen/taaf-kaggle-source-bundle-copy` is
  byte-identical to `notebooks/taaf-source-stock` in every `src/` file and both pickles. Only
  `setup_commands.json` differs, and his notebook never reads it. The harness changes are the
  `git apply` patch in notebook cell 2. Write-up repo: github.com/da-fr/arc-agi-3-solution.
  **v3 (2026-10-03, sha `88a379f1...`) differs only in Save & Run settings**: 4 passes over all 25 demo games, each
  with the rerun's time share per game (`532*60*concurrency//110`). The harness and scored branch are unchanged,
  so our pin to v1 stands. Its result (`data/run_traces/franzen_own_v3_4pass/summary.txt`, gitignored): 100
  runs, **104.2 levels per pass**, mean score 46.49, 594 tok/s. That agrees with our single runs (108-111),
  and it is the best external reference for this stack.
- **lordhansolo** -- `lordhansolo/arc-agi-3-milestone-2` (scriptVersionId 353922905). **The kernel returns
  404 since 2026-10-02**; this copy and `source/` (from his `lordhansolo/taaf-kaggle-source` dataset) are the
  only ones we have. No write-up was published. `source/prompts.py` holds `save_module` (code persisted only
  if its tests pass against frozen observations) and the strategy-audit prompt.
- **sirikilohit** -- `sirikilohit/arc-agi-3-duck-18-1gc-submit` (scriptVersionId 354134140). Write-up repo:
  github.com/LohitSiriki/arc-agi-3-milestone2-solution. 14.49 -> 22.53 came from FP8 KV plus longer
  history alone.
- **richardcsaky** -- the submission notebook is a 2-cell launcher, byte-identical to `hero-v2-runb-v1/`.
  `runtime/` is the extracted `richardcsaky/arc-arena-hero-v2-runb-runtime` tarball without the 258 MB blob.
  Its int4/int8 QSA KV kernels are in `runtime/src/arc_infra/kv4_runtime.py` and `kv8_runtime.py`.
  `blocks2-p37-int3-v1/` is the later int3-expert variant (unsubmitted as of 09-30). The run output of the
  public preview is in `data/run_traces/csaky_runb_preview_0930/` (gitignored).

`forum/744792_comparing_m2_solutions_20261001.txt` is the side-by-side table of the three winners
(models, KV pools, patches, context policy). The other forum dumps are context from 10-01 and 10-02,
including 745062: hundreds of one-shot copies of the Franzen notebook drew mean 25.77, sd 3.93.
