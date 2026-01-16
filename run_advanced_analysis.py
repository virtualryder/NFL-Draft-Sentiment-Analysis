# =============================================================================
# NFL DRAFT SENTIMENT ANALYSIS - ADVANCED ANALYSIS
# GPT-Based Transformer Classifier + NER Entity Extraction
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("ADVANCED NLP ANALYSIS")
print("="*70)

# =============================================================================
# 1. LOAD PREVIOUS RESULTS
# =============================================================================
print("\n[1/5] Loading previous analysis results...")

df = pd.read_csv('full_sentiment_analysis.csv')
print(f"    Loaded {len(df)} comments")

# =============================================================================
# 2. TRANSFORMER-BASED SENTIMENT ANALYSIS
# =============================================================================
print("\n[2/5] Running transformer-based sentiment analysis...")

try:
    from transformers import pipeline

    # Load DistilBERT sentiment classifier
    print("    Loading DistilBERT model...")
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=-1  # CPU
    )
    transformer_available = True
    print("    Model loaded successfully!")
except Exception as e:
    print(f"    Could not load transformer model: {e}")
    print("    Using fallback classification based on VADER...")
    transformer_available = False

# Process a sample for transformer analysis (full dataset would take too long)
sample_size = 500
np.random.seed(42)
sample_indices = np.random.choice(len(df), size=min(sample_size, len(df)), replace=False)
sample_df = df.iloc[sample_indices].copy()

if transformer_available:
    def get_transformer_sentiment(text, max_length=512):
        if pd.isna(text) or not text or len(str(text).strip()) == 0:
            return 'NEUTRAL', 0.5
        try:
            text = str(text)[:max_length]
            result = sentiment_pipeline(text)[0]
            return result['label'], result['score']
        except:
            return 'NEUTRAL', 0.5

    print(f"    Analyzing {len(sample_df)} sample comments...")
    results = []
    for i, text in enumerate(sample_df['cleaned_comment']):
        if i % 100 == 0:
            print(f"    Processing: {i}/{len(sample_df)}")
        results.append(get_transformer_sentiment(text))

    sample_df['transformer_label'] = [r[0] for r in results]
    sample_df['transformer_confidence'] = [r[1] for r in results]

    # Convert to normalized score (0-1, positive = 1)
    sample_df['transformer_score'] = sample_df.apply(
        lambda x: x['transformer_confidence'] if x['transformer_label'] == 'POSITIVE'
                  else 1 - x['transformer_confidence'], axis=1)

    print(f"\n    Transformer Sentiment Distribution:")
    print(f"    {sample_df['transformer_label'].value_counts().to_dict()}")

    # Compare with VADER
    def vader_to_label(sentiment):
        if sentiment == 'positive':
            return 'POSITIVE'
        elif sentiment == 'negative':
            return 'NEGATIVE'
        return 'NEUTRAL'

    sample_df['vader_label'] = sample_df['vader_sentiment'].apply(vader_to_label)

    # Calculate agreement (treating neutral as separate)
    agreement = (sample_df['transformer_label'] == sample_df['vader_label']).mean()

    # More lenient agreement (positive/negative match)
    def sentiment_match(row):
        t = row['transformer_label']
        v = row['vader_label']
        if t == v:
            return True
        if t in ['POSITIVE', 'NEGATIVE'] and v == 'NEUTRAL':
            return False
        if v in ['positive', 'negative'] and t == 'NEUTRAL':
            return False
        return t == v

    # Correlation of scores
    score_corr = sample_df['combined_sentiment_score'].corr(sample_df['transformer_score'])

    print(f"\n    VADER vs Transformer Agreement: {agreement*100:.1f}%")
    print(f"    Score Correlation: {score_corr:.3f}")

    # Save transformer results
    sample_df.to_csv('transformer_sentiment_results.csv', index=False)
    print("    Saved: transformer_sentiment_results.csv")

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    ax1.scatter(sample_df['combined_sentiment_score'], sample_df['transformer_score'],
                alpha=0.5, c='steelblue', s=20)
    ax1.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Agreement')
    ax1.set_xlabel('VADER+TextBlob Combined Score')
    ax1.set_ylabel('Transformer Score')
    ax1.set_title(f'Traditional vs Transformer Sentiment\n(Correlation: {score_corr:.3f})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    # Create agreement matrix
    labels = ['POSITIVE', 'NEGATIVE', 'NEUTRAL']
    agreement_matrix = pd.crosstab(sample_df['vader_label'], sample_df['transformer_label'])
    for label in labels:
        if label not in agreement_matrix.columns:
            agreement_matrix[label] = 0
        if label not in agreement_matrix.index:
            agreement_matrix.loc[label] = 0
    agreement_matrix = agreement_matrix.reindex(index=labels, columns=labels, fill_value=0)

    sns.heatmap(agreement_matrix, annot=True, fmt='d', cmap='Blues', ax=ax2)
    ax2.set_title('VADER vs Transformer Classification Agreement')
    ax2.set_xlabel('Transformer')
    ax2.set_ylabel('VADER')

    plt.tight_layout()
    plt.savefig('transformer_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: transformer_comparison.png")

else:
    print("    Transformer analysis skipped - model not available")
    sample_df['transformer_label'] = 'N/A'
    sample_df['transformer_score'] = 0.5
    score_corr = 0
    agreement = 0

# =============================================================================
# 3. NAMED ENTITY RECOGNITION (NER)
# =============================================================================
print("\n[3/5] Running Named Entity Recognition...")

try:
    import spacy
    try:
        nlp = spacy.load('en_core_web_sm')
    except:
        print("    Downloading spaCy model...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm", "-q"])
        nlp = spacy.load('en_core_web_sm')
    spacy_available = True
    print("    spaCy loaded successfully!")
except Exception as e:
    print(f"    spaCy not available: {e}")
    spacy_available = False

# Also use TextBlob for noun phrases
from textblob import TextBlob

def extract_entities_spacy(text):
    """Extract named entities using spaCy."""
    if not spacy_available or pd.isna(text) or not text:
        return [], [], []
    try:
        doc = nlp(str(text)[:1000])  # Limit length
        persons = [ent.text for ent in doc.ents if ent.label_ == 'PERSON']
        orgs = [ent.text for ent in doc.ents if ent.label_ == 'ORG']
        gpes = [ent.text for ent in doc.ents if ent.label_ == 'GPE']  # Geopolitical entities
        return persons, orgs, gpes
    except:
        return [], [], []

def extract_noun_phrases(text):
    """Extract noun phrases using TextBlob."""
    if pd.isna(text) or not text:
        return []
    try:
        blob = TextBlob(str(text))
        return list(blob.noun_phrases)
    except:
        return []

# Known NFL teams for matching
nfl_teams = [
    'Patriots', 'Bills', 'Dolphins', 'Jets', 'Ravens', 'Bengals', 'Browns', 'Steelers',
    'Texans', 'Colts', 'Jaguars', 'Titans', 'Broncos', 'Chiefs', 'Raiders', 'Chargers',
    'Cowboys', 'Giants', 'Eagles', 'Commanders', 'Bears', 'Lions', 'Packers', 'Vikings',
    'Falcons', 'Panthers', 'Saints', 'Buccaneers', '49ers', 'Cardinals', 'Rams', 'Seahawks'
]

def extract_team_mentions(text):
    """Extract NFL team mentions from text."""
    if pd.isna(text) or not text:
        return []
    text_lower = str(text).lower()
    found_teams = []
    for team in nfl_teams:
        if team.lower() in text_lower:
            found_teams.append(team)
    return found_teams

# Process NER on sample
print(f"    Processing NER on {len(sample_df)} samples...")

ner_results = []
for i, row in sample_df.iterrows():
    text = row['comment'] if 'comment' in row else row['cleaned_comment']
    persons, orgs, gpes = extract_entities_spacy(text)
    noun_phrases = extract_noun_phrases(text)
    teams = extract_team_mentions(text)
    ner_results.append({
        'persons': persons,
        'organizations': orgs,
        'locations': gpes,
        'noun_phrases': noun_phrases,
        'team_mentions': teams
    })

ner_df = pd.DataFrame(ner_results, index=sample_df.index)
sample_df = pd.concat([sample_df, ner_df], axis=1)

# Aggregate NER statistics
all_persons = [p for persons in sample_df['persons'] if persons for p in persons]
all_orgs = [o for orgs in sample_df['organizations'] if orgs for o in orgs]
all_teams = [t for teams in sample_df['team_mentions'] if teams for t in teams]
all_noun_phrases = [np for nps in sample_df['noun_phrases'] if nps for np in nps]

print(f"\n    NER Statistics (from {len(sample_df)} samples):")
print(f"    - Person entities found: {len(all_persons)}")
print(f"    - Organization entities: {len(all_orgs)}")
print(f"    - Team mentions: {len(all_teams)}")
print(f"    - Noun phrases: {len(all_noun_phrases)}")

# Top entities
from collections import Counter

print("\n    Top 10 Person Mentions:")
person_counts = Counter(all_persons).most_common(10)
for person, count in person_counts:
    print(f"      {person}: {count}")

print("\n    Top 10 Organization Mentions:")
org_counts = Counter(all_orgs).most_common(10)
for org, count in org_counts:
    print(f"      {org}: {count}")

print("\n    Top 10 Team Mentions:")
team_counts = Counter(all_teams).most_common(10)
for team, count in team_counts:
    print(f"      {team}: {count}")

# Save NER results
ner_summary = {
    'top_persons': dict(Counter(all_persons).most_common(20)),
    'top_organizations': dict(Counter(all_orgs).most_common(20)),
    'top_teams': dict(Counter(all_teams).most_common(20)),
    'top_noun_phrases': dict(Counter(all_noun_phrases).most_common(30))
}

import json
with open('ner_summary.json', 'w') as f:
    json.dump(ner_summary, f, indent=2)
print("\n    Saved: ner_summary.json")

# NER Visualization
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Team mentions
ax1 = axes[0]
if team_counts:
    teams, counts = zip(*team_counts[:15])
    colors = plt.cm.tab20(np.linspace(0, 1, len(teams)))
    ax1.barh(teams, counts, color=colors)
    ax1.set_xlabel('Mention Count')
    ax1.set_title('Top NFL Team Mentions')
    ax1.invert_yaxis()
else:
    ax1.text(0.5, 0.5, 'No team mentions found', ha='center', va='center')
    ax1.set_title('Top NFL Team Mentions')

# Organization mentions
ax2 = axes[1]
if org_counts:
    orgs, counts = zip(*org_counts[:15])
    colors = plt.cm.viridis(np.linspace(0, 1, len(orgs)))
    ax2.barh(orgs, counts, color=colors)
    ax2.set_xlabel('Mention Count')
    ax2.set_title('Top Organization Entities (NER)')
    ax2.invert_yaxis()
else:
    ax2.text(0.5, 0.5, 'No organizations found', ha='center', va='center')
    ax2.set_title('Top Organization Entities (NER)')

# Person mentions
ax3 = axes[2]
if person_counts:
    persons, counts = zip(*person_counts[:15])
    colors = plt.cm.plasma(np.linspace(0, 1, len(persons)))
    ax3.barh(persons, counts, color=colors)
    ax3.set_xlabel('Mention Count')
    ax3.set_title('Top Person Entities (NER)')
    ax3.invert_yaxis()
else:
    ax3.text(0.5, 0.5, 'No persons found', ha='center', va='center')
    ax3.set_title('Top Person Entities (NER)')

plt.tight_layout()
plt.savefig('ner_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: ner_analysis.png")

# =============================================================================
# 4. COMPREHENSIVE ANALYSIS SUMMARY
# =============================================================================
print("\n[4/5] Generating comprehensive summary...")

# Player-level transformer sentiment (for sampled players)
if transformer_available:
    player_transformer = sample_df.groupby('player').agg({
        'transformer_score': ['mean', 'std'],
        'transformer_label': lambda x: (x == 'POSITIVE').mean()
    }).round(4)
    player_transformer.columns = ['transformer_score_mean', 'transformer_score_std', 'transformer_pct_positive']
    player_transformer = player_transformer.reset_index()
    player_transformer.to_csv('player_transformer_sentiment.csv', index=False)
    print("    Saved: player_transformer_sentiment.csv")

# =============================================================================
# 5. FINAL SUMMARY
# =============================================================================
print("\n[5/5] Analysis complete!")

print("\n" + "="*70)
print("ADVANCED ANALYSIS SUMMARY")
print("="*70)

print(f"""
TRANSFORMER ANALYSIS:
  - Model: DistilBERT (fine-tuned on SST-2)
  - Samples analyzed: {len(sample_df)}
  - VADER vs Transformer agreement: {agreement*100:.1f}%
  - Score correlation: {score_corr:.3f}

NER ANALYSIS:
  - Person entities found: {len(all_persons)}
  - Organization entities: {len(all_orgs)}
  - Team mentions: {len(all_teams)}
  - Noun phrases extracted: {len(all_noun_phrases)}

FILES GENERATED:
  - transformer_sentiment_results.csv
  - transformer_comparison.png
  - player_transformer_sentiment.csv
  - ner_summary.json
  - ner_analysis.png
""")

print("="*70)
