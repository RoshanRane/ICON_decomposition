'''Shared figure style for every ISIC (melanoma) figure of the ICON paper.

Imported by 05_show_results.ipynb (Fig. 3, Fig. 4, Extended Data isic_results_abs) and
01_prepare_data.ipynb (Extended Data isic_data-dist), so that method colours, layer line
styles, concept colours and fonts are defined exactly once.

Nature Machine Intelligence artwork rules: vector PDF, <= 180 mm wide, all text 5-7 pt
sans-serif, fonts embedded as TrueType (pdf.fonttype 42). Arial is not installed on the
cluster, so 'Liberation Sans' (metrically identical to Arial) is used as the fallback.
'''
import matplotlib as mpl
import seaborn as sns

MM = 1 / 25.4                 # mm -> inch
FIG_WIDTH_MM = 180            # Nature double column

# ---- font sizes (pt) ----------------------------------------------------------------------
FS_LABEL  = 7                 # axis labels, panel titles, row/column titles
FS_TICK   = 6                 # tick labels
FS_LEGEND = 6                 # legend entries
FS_LETTER = 7                 # bold lower-case panel letters

RCPARAMS = {
    'pdf.fonttype': 42, 'ps.fonttype': 42,       # embed TrueType, keep text editable
    'svg.fonttype': 'none',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Liberation Sans', 'mathtext.sf': 'Liberation Sans',
    'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold',
    'mathtext.cal': 'cmsy10',
    'font.size': FS_LABEL,
    'axes.labelsize': FS_LABEL, 'axes.titlesize': FS_LABEL,
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_LEGEND, 'legend.title_fontsize': FS_LABEL,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'lines.linewidth': 1.0,
    'savefig.dpi': 300,
}


def apply_style():
    '''Apply the shared rcParams (call after any seaborn/matplotlib style call, since those reset fonts).'''
    mpl.rcParams.update(RCPARAMS)


# ---- methods -----------------------------------------------------------------------------
# Keys are the metametadata.json metric names; colours are the sim_toybrains METHOD_COLORS so the
# same method has the same colour in every ICON manuscript figure.
METRIC_KEYS = ['icon', 'lin_probe', 'mean-sensitivity_logistic', 'mean-sensitivity_signal']
METRIC_DISPLAY = {
    'icon':                      'ICON',
    'lin_probe':                 'Linear probe',
    'mean-sensitivity_logistic': 'CAV-classic',
    'mean-sensitivity_signal':   'CAV-signal',
}
METHOD_COLORS = {
    'ICON':         '#267A21',
    'Linear probe': '#b15928',
    'CAV-classic':  '#cab2d6',
    'CAV-signal':   '#6a3d9a',
}

# ---- layers ------------------------------------------------------------------------------
# DeepRepViz layer ids -> paper notation (L = 18; item i of the numbers-for-text cell of 05_show_results.ipynb).
LAYER_DISPLAY = {
    'layer1':  r'$\mathbf{H}_{L-17}$',
    'layer7':  r'$\mathbf{H}_{L-11}$',
    'layer14': r'$\mathbf{H}_{L-4}$',
    'layer16': r'$\mathbf{H}_{L-2}$',
    'layer17': r'$\mathbf{H}_{L-1}$',
    'layer18': r'$\mathbf{H}_{L}$',
}
QUAL_LAYERS = ['layer1', 'layer7', 'layer14', 'layer16', 'layer17', 'layer18']  # Fig. 4, bottom -> top
LINE_LAYERS = ['layer18', 'layer17']                                           # Fig. 3 line plots
LAYER_LINESTYLES = {'layer18': '-', 'layer17': '--'}

# ---- concepts (C') -----------------------------------------------------------------------
OUTCOME_CLASSES = ['AK', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'SCC', 'UNK', 'VASC']
CONCEPTS = ['band_aid', 'microscope', 'piano_like_ruler', 'red_color', 'reflection',
            'ruler', 'skin_marker', 'white_dots', 'timestamp']
UNEXPLAINED_COLOR = 'black'


def _build_concept_colors():
    '''Fixed colour per variable, as used in Fig. 4 (outcome classes = shades of
    forestgreen, darkest first; concepts = Set3 without greens) but computed ONCE on the full,
    fixed variable list, so a variable keeps its colour whichever subset a panel contains.'''
    import colorsys
    greens = list(sns.light_palette('forestgreen', len(OUTCOME_CLASSES) + 2))
    colors = {f'lbl-{c}': greens.pop() for c in OUTCOME_CLASSES}
    set3 = [c for c in sns.color_palette('Set3', 2 * (len(OUTCOME_CLASSES) + len(CONCEPTS)))]
    def _greenish(rgb):
        h, l, s = colorsys.rgb_to_hls(*rgb)
        return 0.20 <= h <= 0.45 and s > 0.2
    set3 = [c for c in set3 if not _greenish(c)]
    for c in CONCEPTS:
        colors[c] = set3.pop(0)
    colors['unexplained'] = UNEXPLAINED_COLOR
    return colors


CONCEPT_COLORS = _build_concept_colors()
VAR_ORDER = [f'lbl-{c}' for c in OUTCOME_CLASSES] + CONCEPTS    # stacking order of the bars


def var_display(v):
    return v.replace('lbl-', '')


# ---- the three tests (order of Fig. 3b-d) ---------------------------------------------
TEST_PANELS = [
    dict(panel='b', title='Shortcut strength', exp='c', concept='microscope',
         xlabel='microscope in k% of MEL\nsamples in training dataset', hline0=False),
    dict(panel='c', title='Concept–outcome collinearity', exp='a', concept='microscope',
         xlabel='microscope in k% of MEL\nsamples in screening dataset', hline0=True),
    dict(panel='d', title='Concept–concept collinearity', exp='b', concept='timestamp',
         xlabel='timestamp in k% of microscope\nsamples in screening dataset', hline0=True),
]
HLINE0_KW = dict(color='#b0b0b0', linewidth=0.8, linestyle='--', zorder=0)

INK = '#0b0b0b'
GRIDLINE = '#e1e0d9'
STRIP_GREY = '#8c8c8c'


def panel_letter(ax, letter, x=-0.18, y=1.01):
    ax.text(x, y, letter, transform=ax.transAxes, ha='left', va='bottom',
            fontweight='bold', fontsize=FS_LETTER, color=INK)


def method_handles():
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], color=c, linestyle='-', linewidth=1.2, marker='o', markersize=2.5, label=n)
            for n, c in METHOD_COLORS.items()]


def layer_handles():
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], color=INK, linestyle=LAYER_LINESTYLES[l], linewidth=1.2, label=LAYER_DISPLAY[l])
            for l in LINE_LAYERS]
