"""
Paper Visualizations for Error Analysis
=======================================
Generates publication-ready figures for the SNOMED CT Entity Linking paper.

Usage:
    python paper_visualizations.py

Output: Saves all figures to ../results/figures/
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# =============================================================================
# CONFIGURATION
# =============================================================================
PRED_PATH = Path('../results/stage2_output/merged_dict_gatortron_krissbert_linked.csv')
GOLD_PATH = Path('../data/test_annotations_cleaned.csv')
TERMS_PATH = Path('../data/snomedgraph/terms.parquet')
FSN_TYPE_ID = '900000000000003001'

# Output directory
OUTPUT_DIR = Path('../results/figures')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Color palette - Grayscale (lighter, more spread)
COLORS = {
    'primary': '#3a3a3a',    # Dark gray
    'secondary': '#6a6a6a',  # Medium-dark gray
    'tertiary': '#9a9a9a',   # Medium gray
    'quaternary': '#c5c5c5', # Light gray
    'neutral': '#e0e0e0',    # Very light gray
}

# Figure settings - crisp fonts
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Helvetica', 'Liberation Sans']
plt.rcParams['font.size'] = 11
plt.rcParams['font.weight'] = 'light'
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['figure.facecolor'] = 'white'

# =============================================================================
# DATA LOADING & PROCESSING
# =============================================================================
print("Loading data...")

pred = pd.read_csv(PRED_PATH)
gold = pd.read_csv(GOLD_PATH)

print(f"  Predictions: {len(pred):,}")
print(f"  Gold annotations: {len(gold):,}")

# Enrich gold with FSN and semantic tags
terms_df = pd.read_parquet(TERMS_PATH)

# Get FSN terms for display names
fsn_df = terms_df[terms_df['desc_type_id'] == FSN_TYPE_ID][['concept_id', 'term']].copy()
fsn_df = fsn_df.drop_duplicates('concept_id')
fsn_df.columns = ['concept_id', 'fsn']
fsn_df['concept_id'] = fsn_df['concept_id'].astype(str)

# Get semantic tags from ALL terms (not just FSN) for better coverage
semantic_df = terms_df[['concept_id', 'semantic_tag']].drop_duplicates('concept_id')
semantic_df['concept_id'] = semantic_df['concept_id'].astype(str)

# Normalize and merge
pred['note_id'] = pred['note_id'].astype(str)
gold['note_id'] = gold['note_id'].astype(str)
gold['concept_id'] = gold['concept_id'].astype(str).str.replace('.0', '', regex=False)
pred['concept_id'] = pred['concept_id'].astype(str).str.replace('.0', '', regex=False)

gold = gold.merge(fsn_df[['concept_id', 'fsn']], on='concept_id', how='left')
gold = gold.merge(semantic_df[['concept_id', 'semantic_tag']], on='concept_id', how='left')

# Create keys for matching
pred['key'] = pred['note_id'] + '_' + pred['start'].astype(str) + '_' + pred['end'].astype(str)
gold['key'] = gold['note_id'] + '_' + gold['start'].astype(str) + '_' + gold['end'].astype(str)

pred_keys = set(pred['key'])
gold_keys = set(gold['key'])

# =============================================================================
# COMPUTE ERROR CATEGORIES
# =============================================================================
print("\nComputing error categories...")

exact_match_keys = pred_keys & gold_keys
pred_only_keys = pred_keys - gold_keys  # False positives
gold_only_keys = gold_keys - pred_keys  # False negatives

# False negatives analysis
missed = gold[gold['key'].isin(gold_only_keys)].copy()

# Partial overlap analysis
print("  Analyzing partial overlaps (this may take a minute)...")
partial_matches = []
completely_undetected = []

for _, g_row in missed.iterrows():
    note_preds = pred[pred['note_id'] == g_row['note_id']]
    overlapping = note_preds[
        (note_preds['start'] < g_row['end']) &
        (note_preds['end'] > g_row['start'])
    ]
    if len(overlapping) > 0:
        p = overlapping.iloc[0]
        partial_matches.append({
            'gold_start': g_row['start'],
            'gold_end': g_row['end'],
            'pred_start': p['start'],
            'pred_end': p['end'],
            'gold_fsn': g_row['fsn'],
            'semantic_tag': g_row['semantic_tag'],
            'pred_mention': p['mention']
        })
    else:
        completely_undetected.append(g_row)

partial_df = pd.DataFrame(partial_matches)
completely_undetected_df = pd.DataFrame(completely_undetected)
no_overlap_count = len(completely_undetected_df)

# False positives
fp = pred[pred['key'].isin(pred_only_keys)].copy()

print(f"\n{'='*50}")
print("SUMMARY")
print('='*50)
print(f"Total FN (missed): {len(missed):,}")
print(f"  - Partial overlap: {len(partial_matches):,} ({len(partial_matches)/len(missed):.1%})")
print(f"  - Completely undetected: {no_overlap_count:,} ({no_overlap_count/len(missed):.1%})")
print(f"Total FP (spurious): {len(fp):,}")
print('='*50)

# =============================================================================
# FIGURE 1: False Negatives Donut Chart (for LaTeX subfigure)
# =============================================================================
print("\n[1/7] Generating False Negatives Donut Chart...")

total_fn = len(partial_matches) + no_overlap_count
sizes = [len(partial_matches) / total_fn * 100, no_overlap_count / total_fn * 100]
labels = ['Partial Overlap\n(Boundary Issues)', 'Completely\nUndetected']
colors = [COLORS['primary'], COLORS['secondary']]

fig, ax = plt.subplots(figsize=(10, 10))

wedges, texts, autotexts = ax.pie(
    sizes,
    labels=labels,
    colors=colors,
    autopct=lambda pct: f'{pct:.1f}%',
    startangle=90,
    textprops={'fontsize': 18, 'fontweight': 'bold'},
    pctdistance=0.75,
    wedgeprops=dict(width=0.5, edgecolor='white', linewidth=3)
)

# Big black percentages
for autotext in autotexts:
    autotext.set_color('black')
    autotext.set_fontsize(28)
    autotext.set_fontweight('bold')

ax.text(0, 0, f'{total_fn:,}\nMissed\nMentions', ha='center', va='center',
        fontsize=18, fontweight='bold', color='#333333')
# Title removed - use LaTeX caption instead

plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'false_negatives_donut.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'false_negatives_donut.png'}")

# =============================================================================
# FIGURE 2: Top Undetected Mentions (Horizontal Bar - for LaTeX subfigure)
# =============================================================================
print("\n[2/7] Generating Top Undetected Mentions...")

# Large figure for readability when scaled in LaTeX
fig, ax = plt.subplots(figsize=(16, 12))

top_missed = completely_undetected_df['fsn'].value_counts().head(10)
terms = top_missed.index.tolist()
counts = top_missed.values.tolist()

# Truncate long terms for readability
terms_display = [t[:40] + '...' if len(t) > 40 else t for t in terms]

# Use matching orange color from donut
SECONDARY = COLORS['secondary']
bars = ax.barh(terms_display[::-1], counts[::-1], color=SECONDARY, edgecolor='white', linewidth=2)

ax.set_xlabel('Count', fontsize=22, fontweight='bold')
ax.tick_params(axis='y', labelsize=20)
ax.tick_params(axis='x', labelsize=18)
# Make y-axis labels bold
for label in ax.get_yticklabels():
    label.set_fontweight('bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Large count labels
for bar, count in zip(bars, counts[::-1]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            str(count), va='center', fontsize=20, fontweight='bold')

plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'undetected_mentions_bars.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'undetected_mentions_bars.png'}")

# =============================================================================
# FIGURE 3: Boundary Error Distribution
# =============================================================================
print("\n[3/7] Generating Boundary Error Distribution...")

if len(partial_df) > 0:
    partial_df['start_diff'] = abs(partial_df['pred_start'] - partial_df['gold_start'])
    partial_df['end_diff'] = abs(partial_df['pred_end'] - partial_df['gold_end'])
    partial_df['total_diff'] = partial_df['start_diff'] + partial_df['end_diff']

    fig, ax = plt.subplots(figsize=(10, 5))

    bins = [0, 1, 2, 3, 5, 10, 20, 50, 100, float('inf')]
    bin_labels = ['1', '2', '3', '4-5', '6-10', '11-20', '21-50', '51-100', '100+']

    partial_df['diff_bin'] = pd.cut(partial_df['total_diff'], bins=bins, labels=bin_labels, right=True)
    bin_counts = partial_df['diff_bin'].value_counts().reindex(bin_labels).fillna(0)

    colors_hist = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(bin_labels)))
    bars = ax.bar(range(len(bin_counts)), bin_counts.values, color=colors_hist, edgecolor='white', linewidth=1.5)

    ax.set_xticks(range(len(bin_labels)))
    ax.set_xticklabels([f'{l} chars' for l in bin_labels], fontsize=10)
    ax.set_xlabel('Boundary Difference (characters)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Boundary Error Distribution (Partial Overlap Cases)', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar in bars:
        if bar.get_height() > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                    f'{int(bar.get_height())}', ha='center', fontsize=9)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'fig3_boundary_errors.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'fig3_boundary_errors.png'}")
    print(f"  Mean boundary diff: {partial_df['total_diff'].mean():.1f} chars")
    print(f"  Median boundary diff: {partial_df['total_diff'].median():.1f} chars")

# =============================================================================
# FIGURE 4: False Negatives by Semantic Category
# =============================================================================
print("\n[4/7] Generating FN by Semantic Category...")

fig, ax = plt.subplots(figsize=(10, 5))

cat_counts = missed['semantic_tag'].value_counts().head(7)
categories = cat_counts.index.tolist()
counts = cat_counts.values.tolist()

colors_cat = plt.cm.tab10(np.linspace(0, 0.7, len(categories)))
bars = ax.barh(categories[::-1], counts[::-1], color=colors_cat[::-1], edgecolor='white')

ax.set_xlabel('Count', fontsize=12)
ax.set_title('False Negatives by Semantic Category', fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

for bar, count in zip(bars, counts[::-1]):
    ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2,
            f'{count}', va='center', fontsize=10)

plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'fig4_fn_by_category.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'fig4_fn_by_category.png'}")

# =============================================================================
# FIGURE 5: Partial vs Complete Miss by Semantic Category (Stacked Bar)
# =============================================================================
print("\n[5/7] Generating Stacked Bar by Category...")

partial_fsns = set(partial_df['gold_fsn'].values) if len(partial_df) > 0 else set()
missed['is_partial'] = missed['fsn'].isin(partial_fsns)

tag_partial = missed[missed['is_partial']].groupby('semantic_tag').size()
tag_complete = missed[~missed['is_partial']].groupby('semantic_tag').size()

top_tags = missed['semantic_tag'].value_counts().head(6).index.tolist()
partial_counts = [tag_partial.get(t, 0) for t in top_tags]
complete_counts = [tag_complete.get(t, 0) for t in top_tags]

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(top_tags))
width = 0.6

bars1 = ax.bar(x, partial_counts, width, label='Partial Overlap (Boundary Issue)', color=COLORS['primary'])
bars2 = ax.bar(x, complete_counts, width, bottom=partial_counts, label='Completely Undetected', color=COLORS['secondary'])

ax.set_ylabel('Count', fontsize=12)
ax.set_title('False Negatives: Partial vs Complete Miss by Semantic Category', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(top_tags, fontsize=10, rotation=15, ha='right')
ax.legend(loc='upper right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

for i, (p, c) in enumerate(zip(partial_counts, complete_counts)):
    ax.text(i, p + c + 30, f'{p+c}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'fig5_stacked_by_category.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'fig5_stacked_by_category.png'}")

# =============================================================================
# FIGURE 6: Two-Panel Combo (Donut + Top Missed)
# =============================================================================
print("\n[6/7] Generating Two-Panel Combo Figure...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Donut
ax_left = axes[0]
sizes = [len(partial_matches) / total_fn * 100, no_overlap_count / total_fn * 100]

wedges, texts, autotexts = ax_left.pie(
    sizes, labels=['Partial Overlap\n(Boundary Issues)', 'Completely\nUndetected'],
    colors=[COLORS['primary'], COLORS['secondary']],
    autopct=lambda pct: f'{pct:.1f}%\n(n={int(pct/100 * total_fn):,})',
    startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'}, pctdistance=0.75,
    wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2)
)
for autotext in autotexts:
    autotext.set_color('white')

ax_left.text(0, 0, f'{total_fn:,}\nMissed', ha='center', va='center', fontsize=12, fontweight='bold')
ax_left.set_title('(a) False Negative Breakdown', fontsize=12, fontweight='bold')

# Right: Top missed terms
ax_right = axes[1]
top_5 = completely_undetected_df['fsn'].value_counts().head(5)
terms_short = [t[:35] + '...' if len(t) > 35 else t for t in top_5.index]
counts_short = top_5.values.tolist()

colors_bar = plt.cm.Oranges(np.linspace(0.4, 0.8, len(terms_short)))[::-1]
bars = ax_right.barh(terms_short[::-1], counts_short[::-1], color=colors_bar[::-1], edgecolor='white')

ax_right.set_xlabel('Count', fontsize=11)
ax_right.set_title('(b) Top Undetected Mentions', fontsize=12, fontweight='bold')
ax_right.spines['top'].set_visible(False)
ax_right.spines['right'].set_visible(False)

for bar, count in zip(bars, counts_short[::-1]):
    ax_right.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                  str(count), va='center', fontsize=10)

plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'fig6_combo_fn.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'fig6_combo_fn.png'}")

# =============================================================================
# FIGURE 7: Word Cloud
# =============================================================================
print("\n[7/7] Generating Word Cloud...")

try:
    from wordcloud import WordCloud

    fsn_freq = completely_undetected_df['fsn'].value_counts().to_dict()

    wordcloud = WordCloud(
        width=1200, height=600,
        background_color='white',
        colormap='YlOrRd',
        max_words=80,
        min_font_size=12,
        max_font_size=100,
        prefer_horizontal=0.7
    ).generate_from_frequencies(fsn_freq)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title('Completely Undetected Mentions', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'fig7_wordcloud.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'fig7_wordcloud.png'}")

except ImportError:
    print("  Skipped - install wordcloud: pip install wordcloud")

# =============================================================================
# FIGURE 8: Gold Concept Rank Distribution (Concept Linking Errors)
# =============================================================================
print("\n[8/8] Generating Gold Concept Rank Distribution...")

# Build comparison for exact span matches
pred_matched = pred[pred['key'].isin(exact_match_keys)].drop_duplicates('key').set_index('key')
gold_matched = gold[gold['key'].isin(exact_match_keys)].drop_duplicates('key').set_index('key')

# Find wrong predictions
wrong_data = []
for key in exact_match_keys:
    pred_cid = str(pred_matched.loc[key, 'concept_id'])
    gold_cid = str(gold_matched.loc[key, 'concept_id'])
    if pred_cid != gold_cid:
        wrong_data.append({
            'key': key,
            'gold_cid': gold_cid,
            'concept_candidates': pred_matched.loc[key, 'concept_candidates']
        })

wrong_df = pd.DataFrame(wrong_data)
print(f"  Wrong concept predictions: {len(wrong_df):,}")

# Calculate exact rank of gold concept in candidates
def get_gold_rank(row):
    candidates = str(row['concept_candidates']).split('|')
    candidates = [c.replace('.0', '') for c in candidates]
    gold_cid = row['gold_cid']

    try:
        rank = candidates.index(gold_cid) + 1  # 1-indexed
        return rank
    except ValueError:
        return -1  # Not found

wrong_df['gold_rank'] = wrong_df.apply(get_gold_rank, axis=1)

# Categorize ranks
def categorize_rank(rank):
    if rank == 2:
        return '2'
    elif 3 <= rank <= 5:
        return '3-5'
    elif 6 <= rank <= 10:
        return '6-10'
    else:  # rank > 10 or not found (-1)
        return 'Not in\ntop-10'

wrong_df['rank_category'] = wrong_df['gold_rank'].apply(categorize_rank)

# Count by category
rank_order = ['2', '3-5', '6-10', 'Not in\ntop-10']
rank_counts = wrong_df['rank_category'].value_counts().reindex(rank_order).fillna(0).astype(int)
total_wrong = len(wrong_df)

# Calculate percentages
percentages = [count / total_wrong * 100 for count in rank_counts.values]

# Calculate recoverable (rank 2 + 3-5 + 6-10)
recoverable = rank_counts['2'] + rank_counts['3-5'] + rank_counts['6-10']
recoverable_pct = recoverable / total_wrong * 100

print(f"  Rank 2: {rank_counts['2']} ({percentages[0]:.1f}%)")
print(f"  Rank 3-5: {rank_counts['3-5']} ({percentages[1]:.1f}%)")
print(f"  Rank 6-10: {rank_counts['6-10']} ({percentages[2]:.1f}%)")
print(f"  Not in top-10: {rank_counts['Not in\ntop-10']} ({percentages[3]:.1f}%)")
print(f"  Recoverable: {recoverable} ({recoverable_pct:.1f}%)")

# Create figure (compact for paper - half height for side by side)
fig, ax = plt.subplots(figsize=(3.5, 3))

# Assign colors by percentage: darker = higher percentage
gray_shades = ['#3a3a3a', '#6a6a6a', '#9a9a9a', '#c5c5c5', '#e0e0e0']
# Sort percentages to assign shades (highest % gets darkest)
sorted_indices = np.argsort(percentages)[::-1]  # descending
colors_rank = [''] * len(percentages)
for shade_idx, pct_idx in enumerate(sorted_indices):
    colors_rank[pct_idx] = gray_shades[shade_idx]

# Create skinny bars with minimal spacing (1/3 of original spacing)
x_pos = np.arange(len(rank_order)) * 0.33
bars = ax.bar(x_pos, rank_counts.values, color=colors_rank, edgecolor='white', linewidth=1, width=0.25)

# Add percentage labels on bars
for i, (bar, pct) in enumerate(zip(bars, percentages)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15,
            f'{pct:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Labels and styling
ax.set_xticks(x_pos)
ax.set_xticklabels(rank_order, fontsize=9, fontweight='bold')
ax.set_xlabel('Gold Concept Rank', fontsize=10, fontweight='bold')
ax.set_ylabel('Number of Errors', fontsize=10, fontweight='bold')
ax.tick_params(axis='y', labelsize=8, labelleft=True)
ax.tick_params(axis='x', labelsize=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# Set y-axis range with 250 interval ticks
ax.set_ylim(0, 1000)
ax.set_yticks([0, 250, 500, 750, 1000])
# Bold y-axis tick labels
for label in ax.get_yticklabels():
    label.set_fontweight('bold')

plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'gold_concept_rank.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'gold_concept_rank.png'}")

# =============================================================================
# FIGURE 9: Concept Linking Errors by High-Level Category (Donut)
# =============================================================================
print("\n[9/9] Generating Errors by High-Level Category (Donut)...")

# Map semantic tags to high-level categories
def get_high_level_category(tag):
    if pd.isna(tag):
        return 'Other'
    tag_lower = str(tag).lower()
    if tag_lower in ['finding', 'disorder', 'clinical finding']:
        return 'Finding'
    elif tag_lower in ['procedure', 'regime/therapy']:
        return 'Procedure'
    elif tag_lower in ['body structure', 'cell structure', 'morphologic abnormality']:
        return 'Body Structure'
    else:
        return 'Other'

# Map gold concept IDs to semantic tags from terms.parquet
wrong_categories = []
for item in wrong_data:
    gold_cid = str(item['gold_cid'])
    # Look up semantic tag from semantic_df (derived from terms.parquet)
    tag_match = semantic_df[semantic_df['concept_id'] == gold_cid]['semantic_tag']
    if len(tag_match) > 0:
        tag = tag_match.iloc[0]
    else:
        tag = None
    category = get_high_level_category(tag)
    wrong_categories.append(category)

if wrong_categories:
    cat_counts = pd.Series(wrong_categories).value_counts()
    # Order: Finding, Body Structure, Procedure, Other
    cat_order = ['Finding', 'Body Structure', 'Procedure', 'Other']
    cat_counts = cat_counts.reindex([c for c in cat_order if c in cat_counts.index])

    total = sum(cat_counts.values)
    print(f"  Total errors with categories: {total}")
    for cat, count in cat_counts.items():
        print(f"    {cat}: {count} ({count/total*100:.1f}%)")

    # Create donut chart - same size as gold_concept_rank for side-by-side
    fig, ax = plt.subplots(figsize=(3.5, 3))

    # Grayscale colors by percentage (darker = higher %)
    gray_shades = ['#3a3a3a', '#6a6a6a', '#9a9a9a', '#c5c5c5', '#e0e0e0']
    cat_percentages = [count / total * 100 for count in cat_counts.values]
    sorted_indices = np.argsort(cat_percentages)[::-1]
    colors_cats = [''] * len(cat_percentages)
    for shade_idx, pct_idx in enumerate(sorted_indices):
        colors_cats[pct_idx] = gray_shades[shade_idx]

    # Create donut
    wedges, texts, autotexts = ax.pie(
        cat_counts.values,
        labels=cat_counts.index,
        colors=colors_cats,
        autopct=lambda pct: f'{pct:.1f}%',
        startangle=90,
        textprops={'fontsize': 8, 'fontweight': 'bold'},
        pctdistance=0.75,
        wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2)
    )

    # Style percentages
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontsize(9)
        autotext.set_fontweight('bold')

    # Center text
    ax.text(0, 0, f'{total:,}\nErrors', ha='center', va='center',
            fontsize=10, fontweight='bold', color='#333333')

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'errors_by_category.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'errors_by_category.png'}")
else:
    print("  Skipped - no category data available")

# =============================================================================
# FIGURE 10: Score Distribution (Correct vs Wrong)
# =============================================================================
print("\n[10/10] Generating Score Distribution...")

if 'score' in pred.columns:
    correct_scores = []
    wrong_scores = []
    for key in exact_match_keys:
        pred_row = pred_matched.loc[key]
        gold_row = gold_matched.loc[key]
        score = pred_row['score'] if 'score' in pred_row else None
        if score is not None and not pd.isna(score):
            if str(pred_row['concept_id']) == str(gold_row['concept_id']):
                correct_scores.append(float(score))
            else:
                wrong_scores.append(float(score))

    print(f"  Correct: {len(correct_scores):,} (mean={np.mean(correct_scores):.4f})")
    print(f"  Wrong: {len(wrong_scores):,} (mean={np.mean(wrong_scores):.4f})")

    fig, ax = plt.subplots(figsize=(3.5, 3))

    bins = np.linspace(0.93, 1.0, 30)
    ax.hist(correct_scores, bins=bins, color=COLORS['tertiary'], alpha=0.7,
            label=f'Correct (n={len(correct_scores):,})', edgecolor='white', linewidth=0.5)
    ax.hist(wrong_scores, bins=bins, color=COLORS['primary'], alpha=0.7,
            label=f'Wrong (n={len(wrong_scores):,})', edgecolor='white', linewidth=0.5)

    ax.set_xlabel('Cosine Similarity', fontsize=10, fontweight='bold')
    ax.set_ylabel('Count', fontsize=10, fontweight='bold')
    ax.tick_params(axis='both', labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=7, loc='upper left')

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'score_distribution.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'score_distribution.png'}")
else:
    print("  Skipped - no score column in predictions")

# =============================================================================
print("\n" + "="*50)
print(f"DONE! All figures saved to: {OUTPUT_DIR.resolve()}")
print("="*50)
print("\nFiles generated:")
for f in sorted(OUTPUT_DIR.glob('*.png')):
    print(f"  - {f.name}")
