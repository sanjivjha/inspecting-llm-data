"""Front matter. Draws the stage map in Start here (images/start_fig_01.png).
Companion code for 'Inspecting LLM Data: What Did the Model Read?'. No data is needed.
Run:  python ch00_front.py   (figure to ../images/)
"""
import os
ROOT = os.environ.get('LLMEDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, BLUE, GREY, ORANGE, GREEN

IMG = os.path.join(ROOT, 'images', '')

# The six stages for LLM data, each ending in a gate, with the chapters that teach it.
STAGES = [
    ('0  Question', 'Which data do you hold,\nfor which decision?', 'Chapter 1'),
    ('1  Provenance', 'Where from, which license,\nwho wrote it?', 'Chapter 2'),
    ('2  Quality', 'Valid, unique,\nwithin length?', 'Chapters 2 and 3'),
    ('3  Shape', 'Tokens, languages, topics,\nlabels, outputs?', 'Chapters 4, 5 and 8'),
    ('4  Fitness', 'Contamination, sensitive\ncontent, label trust?', 'Chapters 5, 6 and 7'),
    ('5  Decide', 'Go, fix, collect more\nor stop; data card', 'Chapter 8'),
]

apply()
fig, ax = plt.subplots(figsize=(6.9, 4.3))
ax.axis('off'); ax.grid(False)
ax.set_xlim(0, 100); ax.set_ylim(2, 66)
w, h = 28, 20.5
xs = [2, 36, 70]                         # three columns
y_top, y_bot = 40, 11                    # two rows; the second row runs right to left
pos = [(xs[0], y_top), (xs[1], y_top), (xs[2], y_top), (xs[2], y_bot), (xs[1], y_bot), (xs[0], y_bot)]


def box(x, y, stage, gate, chapters, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.6', fc=fc, ec='none'))
    ax.text(x + w / 2, y + h - 3.6, stage, ha='center', va='center', color='white', fontsize=10.5,
            fontweight='bold')
    ax.text(x + w / 2, y + h / 2 - 0.6, gate, ha='center', va='center', color='white', fontsize=8.3,
            linespacing=1.25)
    ax.text(x + w / 2, y + 3.0, chapters, ha='center', va='center', color='white', fontsize=8.8)


for i, ((st, gt, ch), (x, y)) in enumerate(zip(STAGES, pos)):
    box(x, y, st, gt, ch, ORANGE if i == len(STAGES) - 1 else BLUE)

arr = dict(arrowstyle='-|>', mutation_scale=13, color=GREY, lw=1.8)
for a, b in [(0, 1), (1, 2)]:            # top row, left to right
    ax.add_patch(FancyArrowPatch((pos[a][0] + w + 1.0, y_top + h / 2), (pos[b][0] - 1.0, y_top + h / 2), **arr))
ax.add_patch(FancyArrowPatch((xs[2] + w / 2, y_top - 1.2), (xs[2] + w / 2, y_bot + h + 1.2), **arr))
for a, b in [(3, 4), (4, 5)]:            # bottom row, right to left
    ax.add_patch(FancyArrowPatch((pos[a][0] - 1.0, y_bot + h / 2), (pos[b][0] + w + 1.0, y_bot + h / 2), **arr))

ax.text(2, 64, 'Each stage runs as expect, check, revise, and ends in a gate record',
        fontsize=9.5, color=GREY, va='center')
ax.text(2, 5.5, 'Chapter 8 reads model outputs, then closes the trail for Dolly with a data card',
        fontsize=9.5, color=GREEN, va='center')
fig.savefig(IMG + 'start_fig_01.png', bbox_inches='tight')
plt.close(fig)
print('start_fig_01.png written')
