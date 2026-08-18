import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")

CHART_FOLDER = "charts"

os.makedirs(CHART_FOLDER, exist_ok=True)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(f"{CHART_FOLDER}/{name}.png")
    plt.close()