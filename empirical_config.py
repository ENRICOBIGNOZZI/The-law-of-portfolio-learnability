from pathlib import Path

import numpy as np


RESULTS_DIR = Path(__file__).resolve().parent / "results"
START_YEAR = 1951
END_YEAR = 2024
TRAIN_YEARS = 10
VALIDATION_YEARS = 5
TEST_YEARS = 3
LAMBDA_GRID = np.r_[
    0.0,
    np.geomspace(1e-30, 1e-12, 181)[:-1],
    np.geomspace(1e-12, 1e-2, 300),
]

NN_CONFIGURATIONS = {
    "NN1": {"hidden_size": [16, 32], "epochs": 50, "lr": 0.01},
    "NN2": {
        "hidden_sizes": [[16, 32], [32, 64]],
        "epochs": 50, "lr": 0.01,
    },
}
