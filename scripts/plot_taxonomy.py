"""Generate the editable two-level taxonomy diagram used in Figure 3."""
import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def build_taxonomy_figure():
    plt.rcParams['svg.fonttype'] = 'none'
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8)
    ax.axis('off')

    def box(x, y, width, height, title, body, color):
        identifier = re.sub(r'[^A-Za-z0-9]+', '_', title).strip('_')
        patch = FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0.03,rounding_size=0.12', fc=color, ec='#555555', lw=1.1)
        patch.set_gid('panel_' + identifier)
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height * .72, title, ha='center', va='center', fontsize=11, weight='bold').set_gid('title_' + identifier)
        ax.text(x + width / 2, y + height * .39, body, ha='center', va='center', fontsize=10, linespacing=1.4).set_gid('body_' + identifier)

    box(.2, 6.5, 14.6, 1.15, 'DIRECT LiDAR POINT-CLOUD SOT', 'One primary decision mechanism + any number of non-exclusive attributes', '#E8F0F8')
    box(.35, 4.25, 4.55, 1.65, 'M: Similarity matching', 'SC3D, P2B, BAT, PTTR, CXTrack\nM3SOT, PillarTrack, OST, TrackAny3D\nSiamCUT, UniKPT, versatile Transformers', '#DDE8F6')
    box(5.22, 4.25, 4.55, 1.65, 'T: Inter-frame motion', 'M2-Track, BEVTrack, VoxelTrack\nP2P, FocusTrack, SeqTrack3D\nMoCUT uses a motion decision', '#E2EFDA')
    box(10.10, 4.25, 4.55, 1.65, 'H: Hybrid modeling', 'MTM, SiamMo, CMM, StreamTrack\nPointRePar-CU (motion + relation parsing)\nBoth correspondence and motion affect the decision', '#FCE4D6')
    for index, x in enumerate([2.6, 7.5, 12.4]):
        ax.annotate('', (x, 6.05), (x, 5.93), arrowprops={'arrowstyle': '-|>', 'color': '#555555'}).set_gid(f'primary_arrow_{index + 1}')
    attributes = [('Representation', 'point / graph / voxel\npillar / BEV'), ('Interaction', 'attention / correlation\none-stream / two-stream'), ('Temporal state', 'template / memory\nsequence / recovery'), ('Sensors and scope', 'multi-modal / unified\npretrained / language'), ('Deployment', 'lightweight / robustness\nadversarial safety')]
    for index, (title, body) in enumerate(attributes):
        box(.2 + index * 2.94, 1.9, 2.78, 1.4, title, body, '#F1F1F1')
    ax.annotate('', (7.5, 3.42), (7.5, 4.2), arrowprops={'arrowstyle': '-|>', 'color': '#555555'}).set_gid('attributes_arrow')
    box(.65, .25, 13.7, 1.1, 'OUTSIDE DIRECT LiDAR SOT', 'Adjacent: RGB-D/depth, detection–MOT, monocular 3D VLT, open-vocabulary MOT\nSupporting: generic backbones, datasets, 2D trackers, enabling techniques', '#FFF2CC')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'output/figures')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    figure = build_taxonomy_figure()
    png = args.output / 'fig03_taxonomy.png'
    svg = args.output / 'fig03_taxonomy_editable.svg'
    figure.savefig(png, dpi=300, bbox_inches='tight')
    figure.savefig(svg, format='svg', bbox_inches='tight', metadata={'Title': 'Two-level taxonomy of LiDAR point-cloud SOT', 'Date': None})
    plt.close(figure)
    root = ET.parse(svg).getroot()
    text_objects = sum(element.tag.endswith('text') for element in root.iter())
    assert text_objects == 32
    assert not any(element.tag.endswith('image') for element in root.iter())
    print({'png': str(png), 'svg': str(svg), 'editable_text_objects': text_objects})


if __name__ == '__main__':
    main()
