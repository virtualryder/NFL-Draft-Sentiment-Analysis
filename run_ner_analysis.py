# =============================================================================
# ENHANCED NER ANALYSIS USING NLTK AND REGEX
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import re
from collections import Counter
import json
import warnings
warnings.filterwarnings('ignore')

import nltk
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('maxent_ne_chunker', quiet=True)
nltk.download('maxent_ne_chunker_tab', quiet=True)
nltk.download('words', quiet=True)

print("="*70)
print("ENHANCED NER ANALYSIS")
print("="*70)

# Load data
df = pd.read_csv('full_sentiment_analysis.csv')
print(f"Loaded {len(df)} comments")

# Known NFL entities
nfl_teams = {
    'Patriots': 'New England', 'Bills': 'Buffalo', 'Dolphins': 'Miami', 'Jets': 'New York',
    'Ravens': 'Baltimore', 'Bengals': 'Cincinnati', 'Browns': 'Cleveland', 'Steelers': 'Pittsburgh',
    'Texans': 'Houston', 'Colts': 'Indianapolis', 'Jaguars': 'Jacksonville', 'Titans': 'Tennessee',
    'Broncos': 'Denver', 'Chiefs': 'Kansas City', 'Raiders': 'Las Vegas', 'Chargers': 'Los Angeles',
    'Cowboys': 'Dallas', 'Giants': 'New York', 'Eagles': 'Philadelphia', 'Commanders': 'Washington',
    'Bears': 'Chicago', 'Lions': 'Detroit', 'Packers': 'Green Bay', 'Vikings': 'Minnesota',
    'Falcons': 'Atlanta', 'Panthers': 'Carolina', 'Saints': 'New Orleans', 'Buccaneers': 'Tampa Bay',
    '49ers': 'San Francisco', 'Cardinals': 'Arizona', 'Rams': 'Los Angeles', 'Seahawks': 'Seattle'
}

# Player names from dataset
player_names = df['player'].unique().tolist()
player_first_names = [name.split()[0] for name in player_names]
player_last_names = [name.split()[-1] for name in player_names]

# Common NFL-related terms
nfl_positions = ['QB', 'RB', 'WR', 'TE', 'OL', 'OT', 'OG', 'DL', 'DE', 'DT', 'LB', 'CB', 'DB']
colleges = ['Alabama', 'Ohio State', 'Clemson', 'LSU', 'Georgia', 'Oklahoma', 'Notre Dame',
            'Penn State', 'Michigan', 'Florida', 'Texas', 'Oregon', 'USC', 'Auburn', 'Bama']

def extract_teams(text):
    """Extract NFL team mentions."""
    if pd.isna(text):
        return []
    text = str(text)
    found = []
    for team in nfl_teams.keys():
        pattern = rf'\b{re.escape(team)}\b'
        if re.search(pattern, text, re.IGNORECASE):
            found.append(team)
    return found

def extract_player_mentions(text, player_names, last_names):
    """Extract player name mentions."""
    if pd.isna(text):
        return []
    text_lower = str(text).lower()
    found = []
    # Check last names (more common in discussions)
    for i, last_name in enumerate(last_names):
        if len(last_name) > 3:
            pattern = rf'\b{re.escape(last_name.lower())}\b'
            if re.search(pattern, text_lower):
                if player_names[i] not in found:
                    found.append(player_names[i])
    return found

def extract_positions(text):
    """Extract position mentions."""
    if pd.isna(text):
        return []
    text_upper = str(text).upper()
    found = []
    for pos in nfl_positions:
        pattern = rf'\b{pos}\b'
        if re.search(pattern, text_upper):
            found.append(pos)
    return found

def extract_colleges(text):
    """Extract college mentions."""
    if pd.isna(text):
        return []
    text = str(text)
    found = []
    for college in colleges:
        pattern = rf'\b{re.escape(college)}\b'
        if re.search(pattern, text, re.IGNORECASE):
            found.append(college)
    return found

# Use NLTK for general NER
def nltk_ner(text):
    """Extract named entities using NLTK."""
    if pd.isna(text) or not text:
        return [], []
    try:
        text = str(text)
        tokens = nltk.word_tokenize(text)
        tagged = nltk.pos_tag(tokens)
        chunks = nltk.ne_chunk(tagged)

        persons = []
        orgs = []

        for chunk in chunks:
            if hasattr(chunk, 'label'):
                entity = ' '.join(c[0] for c in chunk)
                if chunk.label() == 'PERSON':
                    persons.append(entity)
                elif chunk.label() == 'ORGANIZATION':
                    orgs.append(entity)
        return persons, orgs
    except:
        return [], []

# Process all comments
print("\nExtracting entities from all comments...")

all_teams = []
all_players = []
all_positions = []
all_colleges = []
all_persons_nltk = []
all_orgs_nltk = []

for i, row in df.iterrows():
    if i % 1000 == 0:
        print(f"  Processing {i}/{len(df)}...")

    text = row['comment']

    teams = extract_teams(text)
    players = extract_player_mentions(text, player_names, player_last_names)
    positions = extract_positions(text)
    college_mentions = extract_colleges(text)

    all_teams.extend(teams)
    all_players.extend(players)
    all_positions.extend(positions)
    all_colleges.extend(college_mentions)

# NLTK NER on sample (slower)
print("\nRunning NLTK NER on sample...")
np.random.seed(42)
sample_indices = np.random.choice(len(df), size=min(1000, len(df)), replace=False)
for idx in sample_indices:
    persons, orgs = nltk_ner(df.iloc[idx]['comment'])
    all_persons_nltk.extend(persons)
    all_orgs_nltk.extend(orgs)

# Count entities
team_counts = Counter(all_teams)
player_mention_counts = Counter(all_players)
position_counts = Counter(all_positions)
college_counts = Counter(all_colleges)
person_counts_nltk = Counter(all_persons_nltk)
org_counts_nltk = Counter(all_orgs_nltk)

print("\n" + "="*70)
print("NER RESULTS")
print("="*70)

print(f"\nTotal entities extracted:")
print(f"  - Team mentions: {len(all_teams)}")
print(f"  - Player cross-references: {len(all_players)}")
print(f"  - Position mentions: {len(all_positions)}")
print(f"  - College mentions: {len(all_colleges)}")
print(f"  - NLTK Person entities: {len(all_persons_nltk)}")
print(f"  - NLTK Organization entities: {len(all_orgs_nltk)}")

print("\nTop 15 Team Mentions:")
for team, count in team_counts.most_common(15):
    print(f"  {team}: {count}")

print("\nTop 15 Player Cross-References:")
for player, count in player_mention_counts.most_common(15):
    print(f"  {player}: {count}")

print("\nTop 10 Position Mentions:")
for pos, count in position_counts.most_common(10):
    print(f"  {pos}: {count}")

print("\nTop 10 College Mentions:")
for college, count in college_counts.most_common(10):
    print(f"  {college}: {count}")

# Save NER summary
ner_summary = {
    'team_mentions': dict(team_counts.most_common(32)),
    'player_cross_references': dict(player_mention_counts.most_common(30)),
    'position_mentions': dict(position_counts.most_common(16)),
    'college_mentions': dict(college_counts.most_common(20)),
    'nltk_persons': dict(person_counts_nltk.most_common(20)),
    'nltk_organizations': dict(org_counts_nltk.most_common(20)),
    'total_counts': {
        'teams': len(all_teams),
        'players': len(all_players),
        'positions': len(all_positions),
        'colleges': len(all_colleges)
    }
}

with open('ner_summary.json', 'w') as f:
    json.dump(ner_summary, f, indent=2)
print("\nSaved: ner_summary.json")

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# Team mentions
ax1 = axes[0, 0]
top_teams = team_counts.most_common(20)
if top_teams:
    teams, counts = zip(*top_teams)
    colors = plt.cm.tab20(np.linspace(0, 1, len(teams)))
    bars = ax1.barh(range(len(teams)), counts, color=colors)
    ax1.set_yticks(range(len(teams)))
    ax1.set_yticklabels(teams)
    ax1.set_xlabel('Mention Count')
    ax1.set_title('Top 20 NFL Team Mentions in Comments', fontweight='bold')
    ax1.invert_yaxis()
    for bar, count in zip(bars, counts):
        ax1.text(count + 5, bar.get_y() + bar.get_height()/2, str(count), va='center', fontsize=8)

# Player cross-references
ax2 = axes[0, 1]
top_players = player_mention_counts.most_common(20)
if top_players:
    players, counts = zip(*top_players)
    colors = plt.cm.viridis(np.linspace(0, 1, len(players)))
    bars = ax2.barh(range(len(players)), counts, color=colors)
    ax2.set_yticks(range(len(players)))
    ax2.set_yticklabels(players)
    ax2.set_xlabel('Cross-Reference Count')
    ax2.set_title('Top 20 Player Cross-References\n(Players mentioned in other discussions)', fontweight='bold')
    ax2.invert_yaxis()
    for bar, count in zip(bars, counts):
        ax2.text(count + 2, bar.get_y() + bar.get_height()/2, str(count), va='center', fontsize=8)

# Position mentions
ax3 = axes[1, 0]
top_positions = position_counts.most_common(13)
if top_positions:
    positions, counts = zip(*top_positions)
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(positions)))
    bars = ax3.barh(range(len(positions)), counts, color=colors)
    ax3.set_yticks(range(len(positions)))
    ax3.set_yticklabels(positions)
    ax3.set_xlabel('Mention Count')
    ax3.set_title('Position Mentions in Comments', fontweight='bold')
    ax3.invert_yaxis()

# College mentions
ax4 = axes[1, 1]
top_colleges = college_counts.most_common(12)
if top_colleges:
    college_list, counts = zip(*top_colleges)
    colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(college_list)))
    bars = ax4.barh(range(len(college_list)), counts, color=colors)
    ax4.set_yticks(range(len(college_list)))
    ax4.set_yticklabels(college_list)
    ax4.set_xlabel('Mention Count')
    ax4.set_title('College/University Mentions', fontweight='bold')
    ax4.invert_yaxis()

plt.tight_layout()
plt.savefig('ner_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ner_analysis.png")

print("\n" + "="*70)
print("NER ANALYSIS COMPLETE")
print("="*70)
