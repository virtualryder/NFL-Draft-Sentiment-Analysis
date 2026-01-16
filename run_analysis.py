# =============================================================================
# NFL DRAFT SENTIMENT ANALYSIS - FULL EXECUTION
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

# NLP imports
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
from wordcloud import WordCloud

# Download NLTK data
nltk.download('vader_lexicon', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

print("="*70)
print("NFL DRAFT 2021 SENTIMENT ANALYSIS")
print("="*70)

# =============================================================================
# 1. DATA LOADING
# =============================================================================
print("\n[1/8] Loading data...")
df_raw = pd.read_csv('NFL_reddit_data_2021.csv')
print(f"    Raw dataset: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")

# =============================================================================
# 2. DATA PARSING
# =============================================================================
print("\n[2/8] Parsing text column...")

def parse_text_column(text):
    if pd.isna(text) or text == 'body,score,controversiality':
        return None, None, None, None
    try:
        comment_match = re.search(r"'\[(.+?)\]'", text)
        comment = comment_match.group(1) if comment_match else text
        parts = text.split("',")
        if len(parts) > 1:
            remaining = parts[1]
            numbers = re.findall(r'-?\d+', remaining)
            score = int(numbers[0]) if numbers else 0
            controversiality = int(numbers[1]) if len(numbers) > 1 else 0
        else:
            score = 0
            controversiality = 0
        team_match = re.findall(r':([A-Za-z0-9]+):', text)
        team_flair = team_match[0] if team_match else None
        return comment, score, controversiality, team_flair
    except:
        return text, 0, 0, None

parsed_data = df_raw['text'].apply(parse_text_column)
df_raw['comment'] = parsed_data.apply(lambda x: x[0])
df_raw['reddit_score'] = parsed_data.apply(lambda x: x[1])
df_raw['controversiality'] = parsed_data.apply(lambda x: x[2])
df_raw['team_flair'] = parsed_data.apply(lambda x: x[3])

# Clean data
df = df_raw[df_raw['comment'].notna()].copy()
df = df[df['comment'] != 'body,score,controversiality']
df = df[df['comment'] != 'body']
df = df.reset_index(drop=True)

print(f"    Cleaned dataset: {len(df)} comments")
print(f"    Unique players: {df['player'].nunique()}")

# =============================================================================
# 3. TEXT PREPROCESSING
# =============================================================================
print("\n[3/8] Preprocessing text...")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
custom_stop_words = {'like', 'would', 'could', 'get', 'got', 'go', 'going',
                     'one', 'think', 'guy', 'pick', 'draft', 'round', 'take',
                     'want', 'know', 'really', 'say', 'said', 'make', 'made'}
stop_words = stop_words.union(custom_stop_words)

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['cleaned_comment'] = df['comment'].apply(clean_text)
print(f"    Text cleaned successfully")

# =============================================================================
# 4. VADER SENTIMENT ANALYSIS
# =============================================================================
print("\n[4/8] Running VADER sentiment analysis...")

sia = SentimentIntensityAnalyzer()

def get_vader_sentiment(text):
    if pd.isna(text) or not text:
        return {'neg': 0, 'neu': 0, 'pos': 0, 'compound': 0}
    return sia.polarity_scores(str(text))

vader_scores = df['comment'].apply(get_vader_sentiment)
df['vader_neg'] = vader_scores.apply(lambda x: x['neg'])
df['vader_neu'] = vader_scores.apply(lambda x: x['neu'])
df['vader_pos'] = vader_scores.apply(lambda x: x['pos'])
df['vader_compound'] = vader_scores.apply(lambda x: x['compound'])
df['sentiment_score_normalized'] = (df['vader_compound'] + 1) / 2

def classify_sentiment(compound):
    if compound >= 0.05:
        return 'positive'
    elif compound <= -0.05:
        return 'negative'
    else:
        return 'neutral'

df['vader_sentiment'] = df['vader_compound'].apply(classify_sentiment)

print(f"    VADER analysis complete")
print(f"    Sentiment distribution:")
for sent, count in df['vader_sentiment'].value_counts().items():
    pct = count / len(df) * 100
    print(f"      - {sent}: {count} ({pct:.1f}%)")

# =============================================================================
# 5. TEXTBLOB SENTIMENT ANALYSIS
# =============================================================================
print("\n[5/8] Running TextBlob sentiment analysis...")

def get_textblob_sentiment(text):
    if pd.isna(text) or not text:
        return 0, 0
    blob = TextBlob(str(text))
    return blob.sentiment.polarity, blob.sentiment.subjectivity

textblob_scores = df['comment'].apply(get_textblob_sentiment)
df['textblob_polarity'] = textblob_scores.apply(lambda x: x[0])
df['textblob_subjectivity'] = textblob_scores.apply(lambda x: x[1])
df['textblob_normalized'] = (df['textblob_polarity'] + 1) / 2

# Combined score
df['combined_sentiment_score'] = (df['sentiment_score_normalized'] + df['textblob_normalized']) / 2

print(f"    TextBlob analysis complete")
print(f"    Average polarity: {df['textblob_polarity'].mean():.3f}")
print(f"    Average subjectivity: {df['textblob_subjectivity'].mean():.3f}")

# Correlation between methods
corr = df['vader_compound'].corr(df['textblob_polarity'])
print(f"    VADER-TextBlob correlation: {corr:.3f}")

# =============================================================================
# 6. PLAYER RANKINGS
# =============================================================================
print("\n[6/8] Calculating player rankings...")

player_sentiment = df.groupby('player').agg({
    'vader_compound': ['mean', 'std', 'count'],
    'sentiment_score_normalized': 'mean',
    'textblob_polarity': 'mean',
    'combined_sentiment_score': 'mean',
    'vader_pos': 'mean',
    'vader_neg': 'mean',
    'vader_neu': 'mean',
    'reddit_score': 'mean'
}).round(4)

player_sentiment.columns = ['_'.join(col).strip() for col in player_sentiment.columns.values]
player_sentiment = player_sentiment.reset_index()
player_sentiment.columns = ['player', 'avg_vader_compound', 'vader_std', 'comment_count',
                            'avg_sentiment_normalized', 'avg_textblob_polarity',
                            'avg_combined_score', 'avg_positive_ratio', 'avg_negative_ratio',
                            'avg_neutral_ratio', 'avg_reddit_score']

# Calculate percentages
sentiment_counts = df.groupby(['player', 'vader_sentiment']).size().unstack(fill_value=0)
sentiment_pct = sentiment_counts.div(sentiment_counts.sum(axis=1), axis=0) * 100

for col in ['positive', 'negative', 'neutral']:
    if col not in sentiment_pct.columns:
        sentiment_pct[col] = 0

sentiment_pct = sentiment_pct.reset_index()
sentiment_pct.columns = ['player', 'percent_negative', 'percent_neutral', 'percent_positive']
player_sentiment = player_sentiment.merge(sentiment_pct, on='player')

# Overall sentiment score
player_sentiment['overall_sentiment_score'] = (
    player_sentiment['avg_combined_score'] * 0.5 +
    player_sentiment['percent_positive'] / 100 * 0.3 +
    (1 - player_sentiment['percent_negative'] / 100) * 0.2
).round(4)

print(f"    Player rankings calculated for {len(player_sentiment)} players")

# =============================================================================
# 7. GENERATE VISUALIZATIONS
# =============================================================================
print("\n[7/8] Generating visualizations...")

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Figure 1: Sentiment Distribution
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

ax1 = axes[0]
ax1.hist(df['vader_compound'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral')
ax1.axvline(x=df['vader_compound'].mean(), color='green', linestyle='-', linewidth=2,
            label=f'Mean: {df["vader_compound"].mean():.3f}')
ax1.set_xlabel('VADER Compound Score')
ax1.set_ylabel('Frequency')
ax1.set_title('Distribution of VADER Compound Scores')
ax1.legend()

ax2 = axes[1]
ax2.hist(df['combined_sentiment_score'], bins=50, edgecolor='black', alpha=0.7, color='darkorange')
ax2.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Neutral (0.5)')
ax2.axvline(x=df['combined_sentiment_score'].mean(), color='green', linestyle='-', linewidth=2,
            label=f'Mean: {df["combined_sentiment_score"].mean():.3f}')
ax2.set_xlabel('Combined Sentiment Score (0=Negative, 1=Positive)')
ax2.set_ylabel('Frequency')
ax2.set_title('Distribution of Combined Sentiment Scores')
ax2.legend()

ax3 = axes[2]
sentiment_counts_overall = df['vader_sentiment'].value_counts()
colors_pie = {'positive': '#2ecc71', 'neutral': '#95a5a6', 'negative': '#e74c3c'}
ax3.pie(sentiment_counts_overall.values, labels=sentiment_counts_overall.index,
        autopct='%1.1f%%', colors=[colors_pie.get(x, 'gray') for x in sentiment_counts_overall.index],
        startangle=90, explode=[0.05, 0, 0.05])
ax3.set_title('Overall Sentiment Distribution')

plt.tight_layout()
plt.savefig('sentiment_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("    - sentiment_distribution.png")

# Figure 2: Player Sentiment Comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 10))

ax1 = axes[0]
sorted_players = player_sentiment.sort_values('avg_combined_score', ascending=True)
colors = plt.cm.RdYlGn((sorted_players['avg_combined_score'] - 0.3) / 0.4)
bars = ax1.barh(sorted_players['player'], sorted_players['avg_combined_score'], color=colors)
ax1.axvline(x=0.5, color='black', linestyle='--', linewidth=1, label='Neutral')
ax1.set_xlabel('Average Combined Sentiment Score')
ax1.set_ylabel('Player')
ax1.set_title('Average Sentiment Score by Player')
ax1.set_xlim(0.35, 0.65)
ax1.legend()

ax2 = axes[1]
sorted_by_positive = player_sentiment.sort_values('percent_positive', ascending=True)
y_pos = np.arange(len(sorted_by_positive))

ax2.barh(y_pos, sorted_by_positive['percent_positive'], 0.8, label='Positive', color='#2ecc71')
ax2.barh(y_pos, sorted_by_positive['percent_neutral'], 0.8,
         left=sorted_by_positive['percent_positive'], label='Neutral', color='#95a5a6')
ax2.barh(y_pos, sorted_by_positive['percent_negative'], 0.8,
         left=sorted_by_positive['percent_positive'] + sorted_by_positive['percent_neutral'],
         label='Negative', color='#e74c3c')

ax2.set_yticks(y_pos)
ax2.set_yticklabels(sorted_by_positive['player'])
ax2.set_xlabel('Percentage')
ax2.set_ylabel('Player')
ax2.set_title('Sentiment Distribution by Player (%)')
ax2.legend(loc='lower right')

plt.tight_layout()
plt.savefig('player_sentiment_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("    - player_sentiment_comparison.png")

# Figure 3: Top 20 Players Dashboard
fig, ax = plt.subplots(figsize=(14, 10))

top_20 = player_sentiment.nlargest(20, 'overall_sentiment_score').sort_values('overall_sentiment_score', ascending=True)
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top_20)))
bars = ax.barh(top_20['player'], top_20['overall_sentiment_score'], color=colors, edgecolor='black')

ax.set_xlabel('Overall Sentiment Score', fontsize=12)
ax.set_ylabel('Player', fontsize=12)
ax.set_title('Top 20 NFL Draft Prospects by Overall Sentiment Score\n(Score closer to 1.0 = More Positive)', fontsize=14, fontweight='bold')
ax.axvline(x=0.5, color='black', linestyle='--', alpha=0.5, label='Neutral')

for bar, (_, row) in zip(bars, top_20.iterrows()):
    ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
            f'{row["overall_sentiment_score"]:.3f} ({row["percent_positive"]:.0f}% pos)',
            va='center', fontsize=9)

ax.set_xlim(0.5, 0.68)
plt.tight_layout()
plt.savefig('top_20_players.png', dpi=150, bbox_inches='tight')
plt.close()
print("    - top_20_players.png")

# Figure 4: Word Cloud
all_text = ' '.join(df['cleaned_comment'].dropna())
wordcloud = WordCloud(width=1200, height=600, background_color='white',
                      colormap='viridis', max_words=150).generate(all_text)

fig, ax = plt.subplots(figsize=(14, 7))
ax.imshow(wordcloud, interpolation='bilinear')
ax.axis('off')
ax.set_title('Most Frequent Words in NFL Draft Reddit Comments', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('wordcloud.png', dpi=150, bbox_inches='tight')
plt.close()
print("    - wordcloud.png")

# Figure 5: VADER vs TextBlob
fig, ax = plt.subplots(figsize=(10, 8))
scatter = ax.scatter(df['vader_compound'], df['textblob_polarity'],
                     c=df['combined_sentiment_score'], cmap='RdYlGn',
                     alpha=0.4, s=15)
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('VADER Compound Score')
ax.set_ylabel('TextBlob Polarity')
ax.set_title('VADER vs TextBlob Sentiment Comparison')
plt.colorbar(scatter, label='Combined Score')
ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax.transAxes,
        fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat'))
plt.tight_layout()
plt.savefig('vader_vs_textblob.png', dpi=150, bbox_inches='tight')
plt.close()
print("    - vader_vs_textblob.png")

# Figure 6: Comments per Player
fig, ax = plt.subplots(figsize=(12, 10))
player_counts = df['player'].value_counts().sort_values(ascending=True)
colors = plt.cm.viridis(np.linspace(0, 1, len(player_counts)))
ax.barh(player_counts.index, player_counts.values, color=colors)
ax.set_xlabel('Number of Comments')
ax.set_ylabel('Player')
ax.set_title('Number of Reddit Comments per Player')
plt.tight_layout()
plt.savefig('comments_per_player.png', dpi=150, bbox_inches='tight')
plt.close()
print("    - comments_per_player.png")

# =============================================================================
# 8. EXPORT RESULTS
# =============================================================================
print("\n[8/8] Exporting results...")

player_sentiment.to_csv('player_sentiment_summary.csv', index=False)
print("    - player_sentiment_summary.csv")

export_cols = ['player', 'comment', 'cleaned_comment', 'reddit_score', 'team_flair',
               'vader_compound', 'vader_sentiment', 'sentiment_score_normalized',
               'textblob_polarity', 'combined_sentiment_score']
df[export_cols].to_csv('full_sentiment_analysis.csv', index=False)
print("    - full_sentiment_analysis.csv")

top_20_export = player_sentiment.nlargest(20, 'overall_sentiment_score')
top_20_export.to_csv('top_20_players_sentiment.csv', index=False)
print("    - top_20_players_sentiment.csv")

# =============================================================================
# FINAL RESULTS
# =============================================================================
print("\n" + "="*70)
print("ANALYSIS COMPLETE - RESULTS SUMMARY")
print("="*70)

print(f"\nDATASET STATISTICS:")
print(f"  Total comments analyzed: {len(df):,}")
print(f"  Unique players: {df['player'].nunique()}")
print(f"  Unique team flairs: {df['team_flair'].nunique()}")

print(f"\nSENTIMENT OVERVIEW:")
print(f"  Positive comments: {(df['vader_sentiment']=='positive').sum():,} ({(df['vader_sentiment']=='positive').mean()*100:.1f}%)")
print(f"  Neutral comments:  {(df['vader_sentiment']=='neutral').sum():,} ({(df['vader_sentiment']=='neutral').mean()*100:.1f}%)")
print(f"  Negative comments: {(df['vader_sentiment']=='negative').sum():,} ({(df['vader_sentiment']=='negative').mean()*100:.1f}%)")

print(f"\nAVERAGE SCORES:")
print(f"  VADER Compound:     {df['vader_compound'].mean():.3f}")
print(f"  TextBlob Polarity:  {df['textblob_polarity'].mean():.3f}")
print(f"  Combined Score:     {df['combined_sentiment_score'].mean():.3f}")

print("\n" + "="*70)
print("TOP 20 PLAYERS BY OVERALL SENTIMENT SCORE")
print("="*70)
print(f"{'Rank':<5} {'Player':<25} {'Score':<8} {'% Pos':<8} {'% Neg':<8} {'Comments':<8}")
print("-"*70)

final_rankings = player_sentiment.nlargest(20, 'overall_sentiment_score')
for i, (_, row) in enumerate(final_rankings.iterrows(), 1):
    print(f"{i:<5} {row['player']:<25} {row['overall_sentiment_score']:<8.3f} {row['percent_positive']:<8.1f} {row['percent_negative']:<8.1f} {int(row['comment_count']):<8}")

print("\n" + "="*70)
print("FILES GENERATED:")
print("="*70)
print("  CSV Files:")
print("    - player_sentiment_summary.csv")
print("    - full_sentiment_analysis.csv")
print("    - top_20_players_sentiment.csv")
print("  Visualizations:")
print("    - sentiment_distribution.png")
print("    - player_sentiment_comparison.png")
print("    - top_20_players.png")
print("    - wordcloud.png")
print("    - vader_vs_textblob.png")
print("    - comments_per_player.png")
print("="*70)
