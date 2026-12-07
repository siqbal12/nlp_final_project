# NLP Final Project (Isabella, Yen, Mike, and Suhaib)

This is the codebase for our NLP Final Project, which focuses on identifying if daily news headlines from Benzinga can help predict the sign of the next week return for a set of 50 stocks. The code is organized in 5 folders (representing the consecutive work of the 4 team members with Isabella doing Stage 0 & 1, which is how we split the work), which are explained at a high-level below. We have added additional markdown files within each of the folders for a more in-depth review of each person's work.

### Stage 1 (Initial Data Processing)

- Inputs:
  - CRSP data via WRDS (December 2020 market capitalization and company identifiers)
  - Yahoo Finance (historical adjusted stock and SPY prices)
  - Alpaca Historical News API (financial-news headlines and associated stock symbols)

- Main IPYNB: Data_Download_and_Preparation_Updated.ipynb
  - This notebook selects a fixed universe of 50 large U.S. companies using December 2020 market capitalizations, retrieves historical stock prices and financial-news headlines, and performs data cleaning, ticker mapping, and duplicate removal. News is aligned to weekly prediction cutoffs to prevent look-ahead bias. The notebook then constructs weekly stock returns, news-activity features, and three binary next-week return targets: absolute return, SPY-relative return, and equal-weighted universe-relative return.

- Shared Utilities: helper_utils.py
  - Provides `get_quarterly_splits()` for quarterly expanding-window training, validation, and testing, and `evaluate_predictions()` for standardized classification metrics. The file is also available at the repository root for use by other team members.

- Outputs:
  - company_universe_top50_2020.csv
  - weekly_stock_panel.csv
  - article_news.csv.gz

The final dataset contains 50 companies, 299 feature weeks, and 14,950 company-week observations, linked to 257,939 company–article associations. Additional implementation details and reproduction instructions are provided in the Member 1 folder's README.


### Stage 2 (Additional Data and FinBERT)
- Inputs:
  - weekly_stock_panel.csv (From Stage 1)
  - article_news.csv.gz (From Stage 1)
  - ff3_weekly.csv (Downloaded from Ken French Data Library)
      - https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
 
- Main IPYNB: project_m2.ipynb
  - Given the article headlines from Stage 1, this notebook uses FinBERT to extract the positive, neutral, and negative sentiment probabilities. It then aggregates on a (stock, weekly) level to create sentiment features from FinBERT. It also finds features related to 3 Fama French factors (Market, Size, Value) on a weekly level as well. Additionally, it builds a naive baseline prediction via a Logistic Regression model that only uses these 3 Fama French factors
 
- Outputs:
  - weekly_sentiment_ff3.csv
  - baseline_predictions.csv

### Stage 3 (Topic Modeling)
- Inputs:
  - company_universe_top50_2020.csv (From Stage 1)
  - weekly_stock_panel.csv (From Stage 1)
  - article_news.csv.gz (From Stage 1)

- Main IPYNB: m3_topic_research.ipynb
  - This notebook creates topic models based on NMF, LDA, and Spherical KMeans. For each algorithm, the number of topics is selected after evaluating the mean pairwise NPMI for the top 10 terms per topic. After aggregating to a (stock, weekly) level, we are able identify each stock's topic weight over that time period. The reason we perform this 3 times is that in Stage 4, we will compare how each of these topic models perform in our final prediction phase.
 
- Outputs:
  - weekly_topics_lda.csv
  - weekly_topics_nmf.csv
  - weekly_topics_spherical_kmeans.csv

### Stage 4 (Final Predictions)
- Inputs:
  - weekly_stock_panel.csv (From Stage 1)
  - weekly_sentiment_ff3.csv (From Stage 2)
  - baseline_predictions.csv (From Stage 2)
  - weekly_topics_lda.csv (From Stage 3)
  - weekly_topics_nmf.csv (From Stage 3)
  - weekly_topics_spherical_kmeans.csv (From Stage 3)

- Main IPYNB: M4.ipynb
  - This notebook merges the main outputs from the 3 previous stages, and tries the final prediction task by comparing Logistic Regression and Random Forest with different subsets of our features. It also reports common binary classification metrics (ex: AUC, Precision, Recall) on the test data, and finds that all of our models are pretty similar to a random guess.
 
- Outputs:
  - validation_comparison.csv
  - validation_metrics_by_quarter.csv
  - test_metrics_pooled.csv
  - test_predictions.csv
  - test_metrics_by_quarter.csv
