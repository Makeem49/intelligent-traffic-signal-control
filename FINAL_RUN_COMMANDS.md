# Final run commands

## 1. Activate the project environment

Use Python 3.10/3.11 and install the requirements:

```bash
python -m pip install -r requirements.txt
```

## 2. Configure SUMO

For the macOS SUMO installation used in this project:

```bash
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.27.1/EclipseSUMO
export PATH="$SUMO_HOME/bin:$PATH"
```

Check:

```bash
which sumo
which sumo-gui
python -c "import traci, gymnasium, torch; print('dependencies OK')"
```

## 3. Validate the project

```bash
python scripts/validate_project.py
```

## 4. Run the complete experiment

```bash
python scripts/run_pipeline.py
```

This performs:

1. LSTM data collection
2. LSTM training
3. SAC Expert training
4. Meta-SAC training
5. baseline evaluation
6. HATCS-LSTM evaluation
7. single-scenario evaluation

## 5. If LSTM data already exists

```bash
python scripts/run_pipeline.py --skip-data
```

## 6. If all checkpoints already exist and only evaluation is required

```bash
python scripts/run_pipeline.py --skip-training
```

## 7. Inspect Meta-SAC controller selection

After training:

```bash
python scripts/diagnose_meta_policy.py
```

## 8. Main result files

```text
results/multi_scenario/baseline_results.csv
results/multi_scenario/multi_scenario_results.csv
results/evaluation.csv
results/meta_policy_diagnostic/meta_policy_diagnostic.csv
```

The new files are produced only after the final implementation has been trained/evaluated. The pre-final results are archived under:

```text
results/archive_pre_final/
```
