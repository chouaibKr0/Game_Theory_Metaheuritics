import json, pathlib

# Paths
json_path = pathlib.Path('/home/chouaib/Projects/Academic/TJ_Metaheuritics/results/benchmark_results_1795807228.json')

with json_path.open() as f:
    data = json.load(f)

required_keys = {"family","algo_label","algo_class","benchmark","dimension","run_idx","seed","best_fitness","optimal_value","gap_percent","evaluations","iterations","evals_to_target","convergence_auc","runtime_seconds","success"}

missing_indices = []
for idx, rec in enumerate(data):
    if 'HybridDynamicDE' in rec.get('algo_label','') and 'history_leader_qualities' not in rec:
        missing_indices.append(idx)

print(f"Found {len(missing_indices)} missing histories")

# Function to run a single benchmark and capture history
# NOTE: adjust import according to project structure
from experiments.run_benchmarks import run_one_experiment

for idx in missing_indices:
    rec = data[idx]
    cfg = {
        'family': rec['family'],
        'algo_label': rec['algo_label'],
        'benchmark': rec['benchmark'],
        'dimension': rec['dimension'],
        'seed': rec['seed'],
        'run_idx': rec['run_idx'],
    }
    # Run the experiment again to obtain the missing history
    result = run_one_experiment(cfg)
    if 'history_leader_qualities' in result:
        rec['history_leader_qualities'] = result['history_leader_qualities']
    else:
        print(f"Warning: no history for {cfg}")

# Write back JSON with proper formatting
with json_path.open('w') as f:
    json.dump(data, f, indent=2)

print('JSON updated with recovered histories')
