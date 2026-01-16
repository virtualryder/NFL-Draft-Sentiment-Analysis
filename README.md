# NFL Draft 2021 Sentiment Analysis

## Overview

This project performs comprehensive **Natural Language Processing (NLP)** sentiment analysis on Reddit discussions about NFL Draft prospects from 2021. The analysis helps NFL team managers, fantasy football enthusiasts, and sports bettors make informed decisions by analyzing player sentiment from fan discussions.

## Key Features

- **Multi-Method Sentiment Analysis**: VADER, TextBlob, and Transformer-based (DistilBERT) classification
- **Named Entity Recognition (NER)**: Extracts player mentions, positions, and college references
- **Player Rankings**: Ranks players by overall sentiment score (0-1 scale, higher = more positive)
- **Comprehensive Visualizations**: Word clouds, sentiment distributions, player comparisons

## Results Summary

### Dataset Statistics
- **Total comments analyzed**: 8,287
- **Unique players**: 64
- **Sentiment distribution**: 36.6% Positive, 38.5% Neutral, 24.9% Negative

### Top 5 Players by Sentiment Score

| Rank | Player | Score | % Positive | % Negative |
|------|--------|-------|------------|------------|
| 1 | Kadarius Toney | 0.608 | 51.3% | 18.3% |
| 2 | Dillon Radunz | 0.603 | 52.9% | 21.6% |
| 3 | Greg Newsome II | 0.586 | 43.8% | 16.2% |
| 4 | Liam Eichenberg | 0.585 | 46.1% | 18.0% |
| 5 | Greg Rousseau | 0.584 | 45.1% | 15.9% |

### NER Analysis Highlights
- **Most Cross-Referenced Player**: Zach Wilson (84 mentions)
- **Most Discussed Position**: QB (172 mentions)
- **Top College Program**: Alabama (53 mentions)

## Methodology

### 1. Data Preparation
- Cleaned and parsed Reddit comments
- Applied tokenization, stop word removal, and lemmatization
- Handled missing data and formatting issues

### 2. Sentiment Analysis
- **VADER**: Lexicon-based sentiment scoring
- **TextBlob**: Pattern-based polarity and subjectivity analysis
- **Combined Score**: Normalized 0-1 scale (average of both methods)

### 3. Transformer Classification
- **Model**: DistilBERT fine-tuned on SST-2
- **VADER-Transformer Correlation**: 0.476
- Provides secondary validation of sentiment classifications

### 4. Named Entity Recognition
- Player cross-reference detection
- NFL position mention extraction
- College/university identification

## Files

### Jupyter Notebook
- `NFL-Draft-Week5-Analysis.ipynb` - Main analysis notebook

### Data Files
- `NFL_reddit_data_2021.csv` - Raw Reddit comments dataset
- `full_sentiment_analysis.csv` - Complete analysis with all scores
- `player_sentiment_summary.csv` - Player-level aggregated metrics
- `top_20_players_sentiment.csv` - Top 20 ranked players
- `transformer_sentiment_results.csv` - Transformer model results
- `ner_summary.json` - NER extraction summary

### Visualizations
- `top_20_players.png` - Top 20 player sentiment ranking
- `sentiment_distribution.png` - Overall sentiment distribution
- `player_sentiment_comparison.png` - All players comparison
- `wordcloud.png` - Most frequent words
- `vader_vs_textblob.png` - Method comparison
- `transformer_comparison.png` - Traditional vs Transformer sentiment
- `ner_analysis.png` - NER extraction results

## Applications

### Fantasy Football
- Identify players with positive fan sentiment for potential breakout value
- Monitor sentiment trends for sleeper picks

### Sports Betting
- Use public sentiment to understand betting market trends
- Combine sentiment with performance metrics for informed wagers

### Professional Scouting
- Supplement traditional scouting with public perception data
- Assess player marketability and fan base potential

## Technologies Used

- **Python 3.x**
- **pandas, numpy** - Data manipulation
- **NLTK** - Natural language processing
- **VADER** - Sentiment analysis
- **TextBlob** - Sentiment and NER
- **Transformers (Hugging Face)** - DistilBERT classification
- **matplotlib, seaborn** - Visualization
- **WordCloud** - Text visualization

## How to Run

1. Install required packages:
```bash
pip install pandas numpy matplotlib seaborn nltk textblob wordcloud transformers torch
```

2. Download NLTK data:
```python
import nltk
nltk.download('vader_lexicon')
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

3. Open and run `NFL-Draft-Week5-Analysis.ipynb` in Jupyter Notebook or VS Code

## Author

**DRyder**
January 2026

## License

This project is for educational purposes as part of coursework.
