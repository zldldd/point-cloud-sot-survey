from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
LITERATURE_DIR = DATA_DIR / 'literature'
BENCHMARK_DIR = DATA_DIR / 'benchmarks'
EVALUATION_DIR = DATA_DIR / 'evaluation'
OUTPUT_DIR = ROOT / 'output'
FIGURES_DIR = OUTPUT_DIR / 'figures'


def ensure_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR


def setup_plot():
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.facecolor': '#EAEAF2',
        'axes.edgecolor': 'white',
        'axes.grid': True,
        'grid.color': 'white',
        'grid.linewidth': 0.8,
        'axes.axisbelow': True,
        'font.size': 10,
        'svg.fonttype': 'none',
    })
