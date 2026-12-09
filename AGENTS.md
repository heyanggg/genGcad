# Experiment continuation

- For every project task, read README.md, docs/PAPER_WRITING_GUIDE.md and
  project_directory.txt first; docs/PROJECT_CONVENTIONS.md applies to all tasks.
  Use only codex/smartgen-gcad-rasr as the published project, never main.
- formal_experiments/current_results.json identifies the 27 current formal
  selections (9 Gen+GCAD, 9 complete, 9 Gen+RaSR). Old result/registry snapshots
  do not override it. FR-MT Gen+GCAD is ONLY p85 / 97.826087%; its 99.447514%
  record is historical, not another current formal choice. US-DT complete uses
  99.656652%. Keep every sealed source record unchanged.
- Use ST/TT/NT in papers, captions, tables and paper-facing group names. Keep
  ST/DT/MT in executable identifiers and repository paths; DT maps to TT and
  MT to NT. Do not rename local or GitHub experiment directories.

- Follow the user's one-scenario-at-a-time Gen+RaSR workflow. Before changing a
  poorly performing run or regenerating it, inspect the corresponding
  `formal_experiments/Gen_GCAD_RaSR/<scenario>` record and relevant prior attempts
  in `rasr_research/formal_records`, `runs`, and the documented local archives.
  Read historical findings as evidence, not as fresh authorization to run their
  old commands or restore obsolete modules.
- Compare actual training/calibration use, input representation, optimizer,
  scoring, generation scale, SSC/Prompt exposure and TOF. Check historical
  measurements against their saved assets when practical. Do not repeat an
  unsuccessful search unchanged without a new reason.
- First reuse this scenario's own generated/TOF data for diagnosis and bounded
  repairs. Consult complete-model results without relabelling its data, model or
  responses as a Gen+RaSR run. Only regenerate after these checks and reasonable
  repairs; declare a finite, scenario-specific call budget before generation.
- Keep the existing runtime. Do not add a generator, a network, CBRT, environment
  mining or a replacement RaSR algorithm. Keep C/T/S augmentation unchanged unless
  the human explicitly requests otherwise.
- Fix parameter rules before a confirmation; use source/training/development data
  for calibration and parameter selection, not target-test F1. Desired score
  ordering is a research goal, not a value to fabricate or force by test tuning.
- Preserve every actual outcome and its configuration. Never overwrite sealed
  records, alter labels or silently replace a user's formal selection. FR-ST
  Gen+RaSR 96.174863% is formal; the 98.876404% Gen+RaSR attempts are not. The
  separate Gen+GCAD+RaSR FR-ST formal group is unaffected.
- Keep unsuccessful/non-formal attempts local and separate from formal records.
  Do not upload them or push mixed local changes without appropriate scope.
- When explaining GCAD, follow `docs/PAPER_WRITING_GUIDE.md` and preserve actual
  executable configurations and provenance in the internal records.
