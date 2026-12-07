import numpy as np
from scipy.stats import kendalltau, spearmanr

labels = ["mountain_bike", "mousetrap", "paintbrush", "peacock", "piggy_bank"]

for label in labels:
    lime = np.load(f"results/lime_{label}.npz")
    segments = lime["segments"]
    coefficients = lime["coefficients"]
    smooth_map = np.load(f"results/sg_{label}.npy")

    smooth_scores = np.array([
        smooth_map[segments == i].sum()
        for i in range(len(coefficients))
    ])

    kendall = kendalltau(coefficients, smooth_scores)[0]
    spearman = spearmanr(coefficients, smooth_scores)[0]

    print(f"{label}: Kendall-Tau = {kendall:.4f}, Spearman = {spearman:.4f}")