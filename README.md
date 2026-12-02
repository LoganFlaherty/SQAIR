# SQAIR

SQAIR generates traffic journals from selected video observations on a laptop CPU. Entries describe traffic light colors and nearby vehicles. Each entry includes the original frame, model choice, processing time and image quality measurements. The deadline is one second per observation, after initialization and warmup.

## Downloads and dataset

The [project release](https://github.com/LoganFlaherty/SQAIR/releases/tag/v1.0.0) contains the trained models, complete saved experiment artifacts, local dataset subset and file checksums. Download and extract every ZIP archive into the project root. The archives contain different files and restore the original folder layout.

The dataset archives contain the Bremen and Bochum images used in this workspace, their locally retained annotations and the fifty experiment scenes. They are a project subset rather than the complete DTLD image collection. See [dataset source, terms and layout](DATASET.md). Dataset and third party model rights remain with their respective providers. See [model notices](THIRD_PARTY_NOTICES.md).

## Review the project

| Material | Location |
| :--- | :--- |
| Fifty experiment scenes and their source paths | [Scene manifest](data/experiment_scenes_50/manifest.jsonl), [experiment metadata](data/experiment_scenes_50/metadata.json) |
| Policy timing and coverage | [Table](runs/policy_comparison/policy_table.png), [graphs](runs/policy_comparison/policy_graphs.png) |
| Traffic light grading | [Table](runs/automatic_caption_grading/grading_table.png), [graph](runs/automatic_caption_grading/grading_graph.png) |
| Vehicle annotation agreement | [Table](runs/automatic_caption_grading/vehicle_agreement_table.png), [graph](runs/automatic_caption_grading/vehicle_agreement_graph.png) |
| Methods, detailed scores and provenance | [Policy report](runs/policy_comparison/report.txt), [deadline assessment](runs/policy_comparison/deadline_assessment.json), [grading report](runs/automatic_caption_grading/report.txt), [scene metadata](data/experiment_scenes_50/metadata.json) |

For scene review only, extract [dataset part 4, about 297 MiB](https://github.com/LoganFlaherty/SQAIR/releases/download/v1.0.0/SQAIR_dataset_04.zip) into the source folder and open `data/experiment_scenes_50/index.html` locally. That archive contains the complete fifty scene browser with images, object boxes, journal entries and quality measurements. The model and training archives are not needed for viewing the saved reviews.

The prototype evaluation uses fifty scenes from four driving sequences. Four counterbalanced repetitions compare the small model, large model, adaptive routing with quality screening and adaptive routing without quality screening. All 800 recorded attempts finished within one second, with a maximum of 983.2 milliseconds.

Signal scores compare predictions with DTLD annotations. Vehicle scores compare position, size flags and ordering with the automatic geometry annotations used for training. They measure annotation agreement. Independent vehicle correctness and collision prediction are unverified. Positive ordering recall is currently zero.

## How it works

RT DETR detects traffic objects. A trained color classifier reads traffic lights. Original image features and filtered object geometry feed a grounded Transformers T5 journal model. The small model has 14.3 million parameters. Confidence below 0.85 requests the 45.5 million parameter expert when time permits. An experimental sharpness and contrast gate can withhold captions. Offline evaluation and video replay share this pipeline.

Source code is in [src](src) and tests are in [tests](tests). After extracting the release, trained artifacts are in `runs/traffic_training`, and `runs/traffic_training/journal_single/runtime/profile.json` identifies the deployed models and thresholds. Downloaded data belongs in `data`.

## Run

The saved profiles retain the original Windows workspace paths. On another computer, configure local model and dataset paths and regenerate the path bound quality evidence for that workspace before running the complete gated pipeline. The original recorded results remain unchanged in the release.

```powershell
python -m pip install -r requirements.txt
python -B -m src caption-video footage.mp4 --output-dir runs/footage_journal --interval 1
```

Use a new output directory for each video run. Its `journal.html` displays frames and captions. `journal.jsonl` contains structured records. Vehicle identifiers apply to one observation.

## Reproduce and check

```powershell
python -B -m src focus grade-captions
python -B -m src focus compare-policies --output-dir runs/policy_comparison_new --repetitions 4
python -B -m pytest -q
python -B -m ruff check src tests --no-cache
```

Grading refreshes scores for saved predictions. The comparison command runs fresh timed inference in a new directory. The reduced test suite covers critical routing, deadline, image integrity and scoring behavior.
