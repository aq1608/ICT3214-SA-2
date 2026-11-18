#!/bin/sh
# Rebuild every batch result on the dashboard from the raw data, in order.
#
#   sh scripts/reproduce.sh              # everything (about 1-2 hours on a laptop CPU)
#   sh scripts/reproduce.sh train demo   # only the named steps
#
# Steps: data synth train augment wallets attribution demo
#
# Run it where the Python dependencies are installed: inside the project image
# (see docs/USER_MANUAL.md, "Reproduce the results") or in a virtualenv with
# `pip install -e .[all]`. The `synth` step needs the `synth` extra (SDV +
# matplotlib); without it CTGAN / TVAE are skipped and the step still completes.
# Raw data must already be in data/raw (python scripts/fetch_data.py).
set -eu
cd "$(dirname "$0")/.."

# Cap the numeric libraries' threads. On a many-core machine they otherwise start one
# thread per core in several layers at once, and the small matrix work in the DiGress
# step runs many times slower (over 20 minutes instead of about 2). Override by
# setting OMP_NUM_THREADS yourself.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"

STEPS="${*:-data synth train augment wallets attribution demo}"
GENERATORS="${GENERATORS:-smote graphsmote ctgan tvae digress}"
CORE_MODELS="random_forest isolation_forest graphsage temporal_gnn subgraph_contrastive"

want() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
say() { printf '\n==== %s ====\n' "$1"; }

if want data; then
    say "1/7 data: transaction graph + wallet graph + feed tables"
    python scripts/build_data.py --config configs/default.yaml
    python scripts/build_data.py --dataset elliptic++wallets --out artifacts/wallets
fi

if want synth; then
    say "2/7 synth: generate + validate synthetic illicit data"
    python scripts/run_synth.py --config configs/default.yaml
fi

if want train; then
    say "3/7 train: every detector, winner chosen on validation"
    # headline: training data + refit protocol from configs/default.yaml (detect:)
    python scripts/train_detect.py
    # real-data, train-only baseline for the augmentation + feature-set comparisons
    # (the five core detectors, the same roster as the augment step)
    python scripts/train_detect.py --graph artifacts/graph --split artifacts/splits \
        --no-refit --results artifacts/results_real --checkpoints= --models $CORE_MODELS
fi

if want augment; then
    say "4/7 augment: the core detectors retrained on each augmented graph"
    for g in $GENERATORS; do
        if [ -d "artifacts/synth/$g/graph" ]; then
            python scripts/train_detect.py --graph "artifacts/synth/$g/graph" \
                --split "artifacts/synth/$g/splits" --results "artifacts/results_aug/$g" \
                --no-refit --checkpoints= --models $CORE_MODELS
        else
            echo "skip $g: artifacts/synth/$g/graph not found (run the synth step)"
        fi
    done
fi

if want wallets; then
    say "5/7 wallets: wallet detector (threshold tuned on validation)"
    python scripts/train_wallet_detector.py
fi

if want attribution; then
    say "6/7 attribution: feed matching, actors, ATT&CK, STIX"
    python scripts/run_attribution.py --scores artifacts/scores_wallets.npy
fi

if want demo; then
    say "7/7 demo: forensic reports, explanations, stream replay"
    python scripts/demo.py --seed 42
fi

say "done: $STEPS"
