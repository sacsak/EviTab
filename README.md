# EviTab

Verify the released table images and evidence labels, score predictions and render fresh views. Python 3.10+ with assertions enabled is sufficient for verification and scoring. Model inference and archived predictions are separate.

## Verify the data

Keep the extracted EviTab dataset in a separate folder, here called `../EviTab_Data`. It contains `data/`, `benchmarks/`, `prompt.txt`, the dataset card and its license notices. Verify `DATA_SHA256SUMS` from that folder before use. Run these commands from the code directory.

```bash
DATA=../EviTab_Data
(cd "$DATA" && sha256sum -c DATA_SHA256SUMS --quiet)
python code/study.py --data-root "$DATA" --check
python benchmarks/replay.py --data-root "$DATA" --check
```

The Main296 check verifies 1,480 image digests and reconstructs mask eligibility from visible formulas, completion constraints and exclusions. It compares the reconstructed rows with the shipped ledgers. The external check verifies 600 TableBench300 and 1,500 OOD300 images. Use the released PNGs when comparing results. If the code and dataset share a root, omit `--data-root "$DATA"` and set `DATA=.`.

## Score Main296

```bash
python code/evaluate.py --data-root "$DATA" --panel reference --check --inputs visual.jsonl
# Supply predictions/<model>/responses.jsonl before the next command.
python code/study.py --data-root "$DATA" --raw predictions --out results/main
```

The export file must be new. Submit each prompt and its single image in isolation. Image paths are relative to the dataset root. Keep identifiers, gold labels and grids out of model inputs. Each model needs 1,480 JSON lines with the exported `sample_id`, `question`, `image_sha256` and the added string `raw_response`. The evaluator reads the last `FINAL:` field or a standalone refusal.

Read `scores.csv` using panel `witness` for the 173 scored masks. The 113 recoverable items require the original answer. The 60 underdetermined items require abstention. The other 123 masks are unscored for this decision. The `archive` panel covers all 296 groups. For multiple systems, `pairs.csv` compares shared original successes, `paired_by_version.csv` splits them by input changes and `one_per_table.csv` checks repeated tables.

## Score external predictions

```bash
python benchmarks/replay.py --data-root "$DATA" --spans predictions.csv --out results/external
```

Use a UTF-8 CSV with header `dataset,model,sample_id,final_span`. Use `anchor_id::view` as the key, and include each view in the corresponding JSONL manifest once per model. TableBench300 needs 600 rows and OOD300 needs 1,500. The CSV can cover either or both. The final span contains the extracted answer without the field label. Read `historical.csv` for the external protocol, `percent_word.csv` for unit sensitivity and `ood_refusals.csv` for pairwise refusal counts. OOD Stop counts refusals and does not adjudicate whether each one was warranted.

For archived Main296 extractions use `--spans FILE` in place of `--raw predictions` with columns `model,index0,view,final,legacy`. The last two fields store the primary and earlier parser outputs. Without explicit input, the scorers look for `data/spans.csv` and `benchmarks/spans.csv` respectively. If absent they run checks only. Historical scores require those extractions, which the dataset-only release omits. Choose a fresh output folder for each run.

## Main296 diagnostics for the v51 paper

Run [EviTab_controls.py](EviTab_controls.py) from the repository root with the [EviTab dataset](https://huggingface.co/datasets/sacsak/EviTab). Set `DATA` to the directory containing `DATA_SHA256SUMS`. This command needs no predictions or model access.

```bash
DATA=../EviTab_Data
python EviTab_controls.py --data "$DATA" --code . > controls.json
```

The JSON report checks the grid-only rule, crossed masks, competing derivations after edits and overlapping answer tolerances. On the released data, the rule classifies 162 of 173 scored masks correctly. On 49 tables with two questions and two masks each, it classifies 98 of 196 combinations correctly. These checks use transcribed tables and exact arithmetic.

To compare systems, supply the complete Main296 predictions described above. Use one of these commands, depending on your input format.

```bash
python EviTab_controls.py --data "$DATA" --code . --raw predictions > controls_raw.json
python EviTab_controls.py --data "$DATA" --code . --spans spans.csv > controls_spans.json
```

The CSV requires `model,index0,view,final` with zero-based indices and 1,480 rows per model. The report separates action and joint correctness, compares shared original successes, and checks grid-stratified gains and scoring sensitivity. Reproducing historical model comparisons requires the corresponding answer extractions. The script leaves the released labels and scorer unchanged.

## Optional rendering

```bash
python -m pip install -r render/requirements.txt
python -m playwright install chromium
python render/generate.py "$DATA/data/reference296.jsonl" --archive-width --limit 1 --out preview_main
python render/generate.py "$DATA/benchmarks/TableBench300.jsonl" --archive-width --limit 1 --out preview_tb
python render/generate.py "$DATA/benchmarks/OOD300.jsonl" --limit 1 --out preview_ood
```

For a local browser use `--chrome PATH`. Main296 and TableBench use HTML and Chromium. Browser versions and Arial fallback can change pixels even at the recorded width. OOD uses Pillow and DejaVu Sans. Use `--fonts DIR` if necessary. For authorized watermark files, pass `--stamps DIR` with files matching `render/stamp_hashes.json`. Missing stamps are skipped. Check each output's `manifest.jsonl` for byte matches and differences. New images require new predictions.

The renderer adapts earlier table-layout and appearance routines. See the companion dataset card under **Attribution and terms** for the source methods, datasets, modifications and conditions. The [MIT license](LICENSE) applies to the authors' code. Data and third-party assets retain their own terms.
