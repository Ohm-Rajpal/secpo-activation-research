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
- **The injection stays readable inside a dataset.** Trained and tested inside one
  dataset, the gap is 0.6 to 4.4 points. Across datasets it is 5.2 to 21.0 points. Part of
  that contrast is a ceiling effect: counted as errors, SecPO's probe makes about twice as
  many as Base's in both settings.
- **The gap survives the controls.** It is −6.0 with random injection positions on 10,000
  pairs, −6.6 when trained on Self-Instruct, and −14.8 when trained on Dolly-15k.
  It does not shrink on length-matched training rows.
- **Behavior differs a lot.** Base follows 41.4% of SEP's injections and SecPO 1.6%. The probe
  gap remains on the pairs that both models resist.
- **The probes mostly detect added text.** With a neutral statement in place of the injection,
  the main-run probe still flags 70.5% of the prompts in Base and 69.2% in SecPO at Layer 26
  (clean 12.5% / 24.3%, injected 93.5% / 87.9%). The part that is specific to instructions is
  weaker in SecPO (AUROC injected against neutral 0.81 / 0.67).

Probe accuracy shows what can be read from the hidden states, not what the model relies on.

## Run it

```bash
pip install -r requirements.txt                                          # the versions the reported results were produced with
./run_pipeline.sh data/placeholder runs/placeholder "PLACEHOLDER DATA"   # smoke test, a few minutes
python -m secpo_probe.build_real                                         # writes data/real_crossed/
./run_pipeline.sh data/real_crossed runs/real_crossed                    # main run
```

The pipeline validates the data, extracts the hidden states of both models, fits the probes
and runs the checks. Extraction needs one 24 GB GPU and resumes if interrupted. Set
`S3_PREFIX=""` to skip the upload at the end. The script activates the environment in
`VENV` (default `/opt/pytorch`). Set `VENV=""` to use the python already on your PATH.

## Redraw the figures without a GPU

The result files and the fitted probe weights of every run are in `runs/<run>/probes/`, so
the report's figures can be redrawn from them in seconds on a laptop:

```bash
python -m secpo_probe.main_figure                                                   # Figure 1: accuracy by layer, and the gap for every training set
python -m secpo_probe.plot_layers --results runs/real_crossed/probes/results.json   # accuracy by layer for one run
python -m secpo_probe.robustness --acts runs/real_crossed --replot --train-name "Alpaca twins" --test-name SEP
python -m secpo_probe.control_task --acts runs/real_crossed --replot                # shuffled-label check
python -m secpo_probe.followup --acts runs/real_crossed --replot                    # training and validation loss
python -m secpo_probe.paper_figures                                                 # gap for all training sets, gap by training size
python -m secpo_probe.distance_parts --acts runs/real_crossed                       # the two parts of the clean-injected distance (needs the hidden states)
python -m secpo_probe.neutral_control                                               # neutral-statement control (needs the hidden states)
```

Each command writes its figures next to the result file it reads (`main_figure` and
`paper_figures` write to `runs/paper_figures/`). The other runs are `real_crossed_randpos`, `selfinstruct_randpos`,
`dolly_randpos` and `real_crossed_native`.

## Repository layout

| Path | What it holds |
|---|---|
| `secpo_probe/build_real.py`, `build_sources.py` | Build the training sets (Alpaca, Self-Instruct, Dolly-15k) and the SEP test set |
| `secpo_probe/extract.py` | Save the last-token hidden state of all 33 layers |
| `secpo_probe/train_probes.py` | Fit and score one probe per model and layer |
| `secpo_probe/robustness.py`, `control_task.py`, `followup.py`, `learning_curve.py` | Checks: within and across datasets, shuffled labels, length, training size |
| `secpo_probe/distance_parts.py` | The two parts of the clean-injected distance (twin distance, distance between unrelated prompts) |
| `secpo_probe/neutral_control.py`, `data/sep_neutral/statements.json` | Neutral-statement control: a statement of fact in place of each SEP injection, scored with the saved probes |
| `secpo_probe/behavior*.py` | Generate replies and count how often each model follows an injection |
| `secpo_probe/plot_*.py`, `main_figure.py`, `paper_figures.py` | Figures |
| `figures_final/` | The report's figures, as PDF |
| `run_pipeline.sh` | One run from data to results |
| `DATA_FORMAT.md` | File format and how the clean and injected twins are built |
| `data/placeholder/` | Synthetic data that only exercises the code |
| `runs/<run>/probes/` | Results (`results.json`), figures and probe weights of a run |
