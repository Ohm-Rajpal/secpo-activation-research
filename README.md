# SecPO activation probing

CS182 project (Amaury Michaux, Ohm Rajpal, Tamara Nguyen, Weiyang Cheng).

SecPO is a fine-tuning defense against prompt injection. We ask what it changes inside the
model. For the stock `meta-llama/Llama-3.1-8B-Instruct` (Base) and the defended
`Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO`, we train one linear probe per layer to tell clean
prompts from prompts with an extra instruction in their data, and we test it on a separate
benchmark (SEP).

## Main results

- **The two models tie through Layer 13, then the probe scores lower on SecPO.** At Layer 26
  it scores 81.8% on SecPO against 90.5% on Base (gap −8.7 points, 95% interval −9.9 to −7.4).
- **The gap is mostly about transfer between datasets.** Trained and tested inside one
  dataset, the gap is 0.6 to 4.4 points. Across datasets it is 5.2 to 21.0 points.
- **The gap survives the controls.** It is −6.0 with random injection positions on 10,000
  pairs, −6.6 when trained on Self-Instruct, and about −12 to −15 when trained on Dolly-15k.
  It does not shrink on length-matched training rows.
- **Behavior differs a lot.** Base follows 41.4% of SEP's injections and SecPO 1.6%. The probe
  gap remains on the pairs that both models resist.

Probe accuracy shows what can be read from the hidden states, not what the model relies on.

## Run it

```bash
./run_pipeline.sh data/placeholder runs/placeholder "PLACEHOLDER DATA"   # smoke test, a few minutes
python -m secpo_probe.build_real                                         # writes data/real_crossed/
./run_pipeline.sh data/real_crossed runs/real_crossed                    # main run
```

The pipeline validates the data, extracts the hidden states of both models, fits the probes
and runs the checks. Extraction needs one 24 GB GPU and resumes if interrupted. Set
`S3_PREFIX=""` to skip the upload at the end.

## Repository layout

| Path | What it holds |
|---|---|
| `secpo_probe/build_real.py`, `build_sources.py` | Build the training sets (Alpaca, Self-Instruct, Dolly-15k) and the SEP test set |
| `secpo_probe/extract.py` | Save the last-token hidden state of all 33 layers |
| `secpo_probe/train_probes.py` | Fit and score one probe per model and layer |
| `secpo_probe/robustness.py`, `control_task.py`, `followup.py`, `learning_curve.py` | Checks: within and across datasets, shuffled labels, length, training size |
| `secpo_probe/behavior*.py` | Generate replies and count how often each model follows an injection |
| `secpo_probe/plot_*.py`, `paper_figures.py` | Figures |
| `run_pipeline.sh` | One run from data to results |
| `DATA_FORMAT.md` | File format and how the clean and injected twins are built |
| `data/placeholder/` | Synthetic data that only exercises the code |
| `runs/<run>/probes/` | Results (`results.json`), figures and probe weights of a run |
