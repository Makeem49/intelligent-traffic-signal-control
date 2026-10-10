````markdown
# HATCS-LSTM: Hierarchical Adaptive Traffic Signal Control

This project implements a hierarchical traffic signal control system that combines:

- Long Short-Term Memory (LSTM) traffic forecasting
- Discrete Soft Actor-Critic (SAC)
- Classical traffic signal controllers
- SUMO traffic simulation

The proposed HATCS-LSTM system uses an LSTM model to forecast short-term traffic conditions and a Meta-SAC controller to select an appropriate low-level traffic signal controller.

The Meta-SAC controller selects between:

1. Fixed-Time
2. Webster
3. SOTL
4. SAC Expert

---

## 1. System Architecture

```text
                 SUMO Simulation
                       |
                       v
              Traffic Observations
                       |
                       v
              Feature Construction
                       |
                       v
              LSTM Traffic Forecast
                       |
                       v
        Current State + Traffic Forecast
                       |
                       v
                  Meta-SAC
                       |
          +------------+------------+
          |            |            |
          v            v            v
      Fixed-Time   Webster        SOTL
          |            |            |
          +------------+------------+
                       |
                       v
                  SAC Expert
                       |
                       v
             Traffic Signal Control
                       |
                       v
                  SUMO Network
````

### Meta-SAC Action Mapping

```text
Action 0 -> Fixed-Time
Action 1 -> Webster
Action 2 -> SOTL
Action 3 -> SAC Expert
```

---

# 2. Requirements

## Python

Python 3.10 is recommended.

Check your Python version:

```bash
python3 --version
```

## SUMO

The project requires Eclipse SUMO.

The project was developed and tested using SUMO 1.27.1.

Download SUMO from:

[https://eclipse.dev/sumo/](https://eclipse.dev/sumo/)

Verify the installation:

```bash
sumo --version
```

---

# 3. Configure SUMO_HOME

Set `SUMO_HOME` to your SUMO installation directory.

For the macOS installation used during development:

```bash
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.27.1/EclipseSUMO
export PATH="$SUMO_HOME/bin:$PATH"
```

Verify:

```bash
echo $SUMO_HOME
sumo --version
```

To make this permanent on macOS, add the following to `~/.zshrc`:

```bash
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.27.1/EclipseSUMO
export PATH="$SUMO_HOME/bin:$PATH"
```

Then reload the shell:

```bash
source ~/.zshrc
```

---

# 4. Clone the Repository

```bash
git clone <REPOSITORY_URL>
cd hatcs_lstm_scratch
```

Replace `<REPOSITORY_URL>` with the URL of the project repository.

---

# 5. Create a Virtual Environment

Create a Python virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

### macOS / Linux

```bash
source .venv/bin/activate
```

### Windows

```powershell
.venv\Scripts\activate
```

---

# 6. Install Dependencies

Upgrade `pip`:

```bash
pip install --upgrade pip
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

---

# 7. Project Structure

```text
hatcs_lstm_scratch/
│
├── checkpoints/
│
├── configs/
│   └── config.yaml
│
├── controllers/
│   ├── controller_manager.py
│   ├── rules.py
│   └── sac_expert.py
│
├── env/
│   └── sumo_env.py
│
├── models/
│   ├── lstm_predictor.py
│   └── meta_sac.py
│
├── network/
│
├── results/
│
├── scripts/
│   ├── generate_sumo_network.py
│   ├── collect_lstm.py
│   ├── train_lstm.py
│   ├── train_sac.py
│   ├── train_meta.py
│   ├── evaluate.py
│   ├── evaluate_scenarios.py
│   ├── diagnose_meta_policy.py
│   ├── run_pipeline.py
│   ├── validate_project.py
│   └── verification/
│       ├── audit_pathway.py
│       ├── audit_critic_counterfactual.py
│       ├── verify_lstm_data.py
│       └── test_meta_sac_math.py
│
├── utils/
│   └── replay.py
│
├── requirements.txt
└── README.md
```

---

# 8. Generate the SUMO Network

The project includes a script for generating the SUMO network and traffic demand.

Run:

```bash
python scripts/generate_sumo_network.py --scenario asymmetric
```

Available scenarios:

```text
balanced
ns_heavy
ew_heavy
asymmetric
```

For example:

```bash
python scripts/generate_sumo_network.py --scenario balanced
```

The generated SUMO network files are placed in:

```text
network/
```

The route file used by the environment is:

```text
network/network.rou.xml
```

---

# 9. Training Pipeline

The models should be trained in the following order:

```text
Generate SUMO Network
        ↓
Collect LSTM Training Data
        ↓
Train LSTM
        ↓
Train SAC Expert
        ↓
Train Meta-SAC
        ↓
Evaluate
```

---

# 10. Collect LSTM Training Data

Run:

```bash
python scripts/collect_lstm.py
```

The number of collection episodes is configured in:

```yaml
data:
  lstm_collection_episodes: 50
```

inside:

```text
configs/config.yaml
```

---

# 11. Train the LSTM

Run:

```bash
python scripts/train_lstm.py
```

The LSTM uses:

```text
Input size:        14
History length:    12
Output size:       12
Forecast horizon:  6
```

The trained model is saved to:

```text
checkpoints/traffic_lstm.pt
```

The checkpoint also contains the normalization statistics required during Meta-SAC training and evaluation.

---

# 12. Train the SAC Expert

Run:

```bash
python scripts/train_sac.py
```

The SAC Expert is the low-level reinforcement-learning traffic signal controller.

The trained model is saved to:

```text
checkpoints/sac_expert.pt
```

---

# 13. Train Meta-SAC

After training the LSTM and SAC Expert, train the Meta-SAC controller:

```bash
python scripts/train_meta.py
```

Meta-SAC receives an 86-dimensional state:

```text
14 current traffic/state features
+
72 LSTM forecast features
=
86 features
```

The Meta-SAC controller selects between:

```text
0 -> Fixed-Time
1 -> Webster
2 -> SOTL
3 -> SAC Expert
```

The trained Meta-SAC model is saved to:

```text
checkpoints/meta_sac.pt
```

---

# 14. Verify the Controllers

Run:

```bash
python scripts/verification/audit_pathway.py .
```

This runs every controller in every scenario through the same pathway Meta-SAC uses. It checks that each episode return matches `results/multi_scenario/baseline_results.csv`, and that SUMO's actual signal phase never drifts from the environment's stage. It also reports the longest green each controller holds. Other checks are in `scripts/verification/`; see `FINAL_RUN_COMMANDS.md`.

---

# 15. Evaluate the Integrated HATCS-LSTM System

Run:

```bash
python scripts/evaluate_scenarios.py
```

This evaluates the four controllers and the integrated hierarchical system in all four scenarios, with Meta-SAC choosing a controller every 15 s. It writes `results/multi_scenario/multi_scenario_results.csv`.

`python scripts/evaluate.py` is a single-scenario cross-check. It evaluates whichever route file is currently in `network/`, and its Meta-SAC re-selects the controller every second.

---

# 16. Multi-Scenario Evaluation

The main comparative evaluation is performed using:

```bash
python scripts/evaluate_scenarios.py
```

The evaluation compares:

```text
Fixed-Time
Webster
SOTL
SAC Expert
HATCS-LSTM
```

under the following traffic scenarios:

```text
balanced
ns_heavy
ew_heavy
asymmetric
```

### Traffic Demand

#### Balanced

```text
North = 360 veh/h
South = 360 veh/h
East  = 240 veh/h
West  = 240 veh/h
```

#### NS Heavy

```text
North = 600 veh/h
South = 600 veh/h
East  = 150 veh/h
West  = 150 veh/h
```

#### EW Heavy

```text
North = 150 veh/h
South = 150 veh/h
East  = 600 veh/h
West  = 600 veh/h
```

#### Asymmetric

```text
North = 600 veh/h
South = 200 veh/h
East  = 500 veh/h
West  = 100 veh/h
```

The evaluation script automatically generates the required traffic scenario before running the simulation.

---

# 17. Meta-SAC Policy Diagnostics

To inspect the behaviour of the trained Meta-SAC policy:

```bash
python scripts/diagnose_meta_policy.py
```

This script examines the learned Meta-SAC policy, including controller-selection probabilities and Q-values.

It is a diagnostic tool and is not the main performance evaluation script.

---

# 18. Checkpoints

The complete HATCS-LSTM evaluation requires the following trained models:

```text
checkpoints/
├── traffic_lstm.pt
├── sac_expert.pt
└── meta_sac.pt
```

If these files are not provided with the repository, generate them by running the training pipeline.

---

# 19. Configuration

Experiment parameters are controlled through:

```text
configs/config.yaml
```

Important SUMO parameters include:

```yaml
sumo:
  step_length: 1.0
  yellow_time: 3.0
  min_green: 10.0
  max_green: 60.0
  episode_seconds: 900
```

The LSTM configuration includes:

```yaml
lstm:
  hidden_size: 64
  num_layers: 2
  dropout: 0.1
  learning_rate: 0.001
  epochs: 30
  batch_size: 128
```

The SAC configuration includes:

```yaml
sac:
  gamma: 0.99
  tau: 0.005
  alpha: 0.2
  actor_lr: 0.0003
  critic_lr: 0.0003
  batch_size: 128
  replay_size: 100000
  warmup_steps: 1000
  update_after: 1000
  updates_per_step: 1
  episodes: 100
```

The Meta-SAC configuration includes:

```yaml
meta:
  gamma: 0.99
  tau: 0.005
  alpha: 0.2
  actor_lr: 0.0003
  critic_lr: 0.0003
  batch_size: 128
  replay_size: 100000
  episodes: 100
  decision_interval: 15
```

---

# 20. Reproduce the Complete Experiment

For a fresh installation, use the following sequence:

```bash
# Activate the virtual environment
source .venv/bin/activate

# Generate the SUMO network
python scripts/generate_sumo_network.py --scenario asymmetric

# Collect LSTM training data
python scripts/collect_lstm.py

# Train LSTM
python scripts/train_lstm.py

# Train SAC Expert
python scripts/train_sac.py

# Train Meta-SAC
python scripts/train_meta.py

# Verify the individual controllers
python scripts/verification/audit_pathway.py .

# Run single-scenario cross-check
python scripts/evaluate.py

# Run multi-scenario evaluation
python scripts/evaluate_scenarios.py

# Optional: inspect Meta-SAC policy
python scripts/diagnose_meta_policy.py
```

---

# 21. Main Outputs

Training produces the following checkpoints:

```text
checkpoints/
├── traffic_lstm.pt
├── sac_expert.pt
└── meta_sac.pt
```

Evaluation results are stored under:

```text
results/
```

The main evaluation metrics include:

* Waiting time
* Queue length
* Throughput
* Reward
* Controller selection frequency

---

# 22. Traffic Signal Constraints

The traffic signal controller uses the following constraints:

```text
Minimum green: 10 seconds
Maximum green: 60 seconds
Yellow time:    3 seconds
```

These parameters are configured in:

```text
configs/config.yaml
```

and enforced by the SUMO environment.

---

# 23. Research Scope

The experiments focus on a single four-arm signalised intersection simulated in SUMO.

The evaluation investigates the performance of the proposed hierarchical traffic signal control system under different traffic-demand patterns within this simulation environment.

The results should not be interpreted as demonstrating generalisation to arbitrary road-network topologies or real-world traffic networks.

---

# 24. Troubleshooting

## SUMO cannot be found

Check:

```bash
echo $SUMO_HOME
```

and:

```bash
sumo --version
```

If SUMO cannot be found, configure `SUMO_HOME` and add `$SUMO_HOME/bin` to your `PATH`.

## Python module cannot be found

Make sure the virtual environment is active:

```bash
source .venv/bin/activate
```

Then reinstall the dependencies:

```bash
pip install -r requirements.txt
```

## Missing checkpoint

If a checkpoint is missing, run the corresponding training stage.

### LSTM

```bash
python scripts/train_lstm.py
```

produces:

```text
checkpoints/traffic_lstm.pt
```

### SAC Expert

```bash
python scripts/train_sac.py
```

produces:

```text
checkpoints/sac_expert.pt
```

### Meta-SAC

```bash
python scripts/train_meta.py
```

produces:

```text
checkpoints/meta_sac.pt
```

---

# 25. Quick Start

For users who already have Python, SUMO, and `SUMO_HOME` configured:

```bash
git clone <REPOSITORY_URL>
cd hatcs_lstm_scratch

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

python scripts/generate_sumo_network.py --scenario asymmetric
python scripts/collect_lstm.py
python scripts/train_lstm.py
python scripts/train_sac.py
python scripts/train_meta.py

python scripts/evaluate_scenarios.py
python scripts/verification/audit_pathway.py .
```

---


```
```

## Reproducible final run

Set SUMO first:

```bash
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.27.1/EclipseSUMO
export PATH="$SUMO_HOME/bin:$PATH"
```

Validate the installation:

```bash
python scripts/validate_project.py
```

Run the complete experiment:

```bash
python scripts/run_pipeline.py
```

To retain the existing LSTM data and only retrain/evaluate:

```bash
python scripts/run_pipeline.py --skip-data
```

To evaluate existing checkpoints without retraining:

```bash
python scripts/run_pipeline.py --skip-training
```

The principal multi-scenario result is written to:

```text
results/multi_scenario/multi_scenario_results.csv
```

Baseline-only results are written to:

```text
results/multi_scenario/baseline_results.csv
```

The evaluation uses the final cumulative SUMO throughput value for each episode rather than summing the cumulative value at every simulation step.

