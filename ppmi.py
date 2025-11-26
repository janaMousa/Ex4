
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------
# PPMI matrix for 20 terms (basketball + fashion)
# -----------------------------------------

def generate_data(seed: int = 42):
    np.random.seed(seed)

    terms = [
        # basketball-related
        "basketball", "dribble", "rebound", "three_pointer", "slam_dunk",
        "point_guard", "NBA", "playoffs", "court", "coach",
        # fashion-related
        "sneakers", "runway", "designer", "streetwear", "hoodie",
        "jeans", "heels", "accessories", "jersey", "athleisure"
    ]

    n = len(terms)

    # 1) draw frequencies between 20 and 100 for each term
    freqs = np.random.randint(20, 101, size=n)

    # 2) draw co-occurrence counts for each pair (i, j)
    # between 0 and min(freq[i], freq[j])
    cooc = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            max_ij = min(freqs[i], freqs[j])
            if max_ij > 0:
                c = np.random.randint(0, max_ij + 1)
            else:
                c = 0
            cooc[i, j] = c
            cooc[j, i] = c  # symmetric

    return terms, freqs, cooc


def compute_ppmi(cooc: np.ndarray):
    # total co-occurrence counts
    total = cooc.sum()
    if total == 0:
        raise ValueError("Total co-occurrence is zero, cannot compute probabilities.")

    # P(i, j)
    P_ij = cooc / total

    # P(i) from row sums of cooc
    row_sums = cooc.sum(axis=1)
    P_i = row_sums / total

    # Compute PMI and then PPMI
    n = cooc.shape[0]
    PMI = np.zeros((n, n), dtype=float)

    # avoid division by zero with masking
    with np.errstate(divide='ignore', invalid='ignore'):
        denom = np.outer(P_i, P_i)  # P(i)*P(j)
        mask = (P_ij > 0) & (denom > 0)
        PMI[mask] = np.log2(P_ij[mask] / denom[mask])

    # Positive PMI
    PPMI = np.maximum(PMI, 0.0)
    return PPMI


def plot_heatmap(ppmi: np.ndarray, terms):
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(ppmi)

    ax.set_xticks(range(len(terms)))
    ax.set_yticks(range(len(terms)))
    ax.set_xticklabels(terms, rotation=90)
    ax.set_yticklabels(terms)

    ax.set_title("PPMI Heatmap (Basketball & Fashion Terms)")
    fig.tight_layout()
    plt.show()


def main():
    terms, freqs, cooc = generate_data()

    print("Terms:")
    for t, f in zip(terms, freqs):
        print(f"  {t:15s} freq={f}")
    print()

    print("Co-occurrence matrix (counts):")
    print(cooc)
    print()

    ppmi = compute_ppmi(cooc)

    print("PPMI matrix (rounded to 2 decimals):")
    rounded = np.round(ppmi, 2)
    print(rounded)
    print()

    # show interesting patterns via heatmap
    plot_heatmap(ppmi, terms)


if __name__ == "__main__":
    main()
