# Team Member 1 — Data Preparation and Shared Utilities

**Author:** Yuhan Jin | 46-924 NLP in Finance, Fall 2026.

## Scope / contributions

1. Select a **fixed 50-company CRSP/WRDS universe using December 2020 market capitalizations** (PERMCO-level aggregation and historical ticker mapping).
2. Download **adjusted stock and SPY prices** via Yahoo Finance and **headline articles** via Alpaca Historical News API. Align all publication timestamps to `America/New_York`, assign news to the earliest eligible prediction week using a **4:15 p.m. ET final-trading-day cutoff**, deduplicate article associations and same-company/date normalized duplicate headlines, and apply Berkshire Hathaway ticker-alias corrections.
3. Generate company-week features and three next-week binary targets (absolute stock sign, SPY-relative sign, and equal-weighted 50-stock-relative sign). Keep **company-weeks without news** in the balanced panel.
4. Provide team-wide **quarterly expanding-window splits** and **classification evaluation metrics** shared by the M2/M4 experiments.

## AI Assistance and Verification
After developing the core data preparation code, I used OpenAI ChatGPT to help organize it into a structured Jupyter notebook and add explanatory Markdown notes to improve readability and reproducibility. AI assistance was also used to prepare the README documentation and requirements file to facilitate collaboration and help other team members understand and run the code.

All AI-assisted content, including code organization, documentation, and dependency specifications, was manually reviewed and verified for accuracy and consistency with the original implementation. I retain full responsibility for the final code and documentation.

## Code files

| File | Purpose |
| --- | --- |
| `Data_Download_and_Preparation_Updated.ipynb` | **Final M1 notebook.** Contains complete data download, processing, Berkshire-alias correction, duplicate handling, label construction and CSV export. This supersedes earlier notebook/pipeline drafts. |
| `helper_utils.py` | Shared functions `get_quarterly_splits(panel)` and `evaluate_predictions(y_true, y_prob, threshold=0.5)` (six binary metrics). |
| `M1_Shared_Utilities_Usage_Example.ipynb` | Example of consuming M1 handoff files and shared split/metric functions; instructional example, **not** part of M4's final model results. |
| `requirements.txt` | Package requirements for Member 1 and shared metric functions. |

**Import compatibility:** M4 originally uses `from helper_utils import ...`. For notebooks executed from the **repository root**, an identical `helper_utils.py` is also supplied at the repository root in the upload package. If executing from a member-specific subfolder, add the repository root to Python's import path or copy the helper there.

## Generated datasets and schemas

Running the final M1 notebook generates the following files under its working directory's `outputs/` folder:

| File | Unit / columns | Role |
| --- | --- | --- |
| `company_universe_top50_2020.csv` | One row per PERMCO-selected company (50) | Universe definition and audit |
| `weekly_stock_panel.csv` | Company-week: 50 companies × 299 feature weeks = **14,950 observations**, 11 columns | M2/M4 return targets and common calendar |
| `article_news.csv.gz` | Company–article association, 7 columns | M2 FinBERT/M3 topic input |

The final data snapshot accompanying this project's report has **179,593 unique source articles**, **257,939 company–article associations**, and **538 no-news company-weeks** (3.60%). The revised notebook includes the Berkshire Hathaway news-query alias fix that yields these counts. External APIs and revised historical records can change outputs on a fresh re-download.

### Weekly panel columns

`permco`, `week_end`, `quarter`, `weekly_sign`, `next_week_sign`, `weekly_spy_excess_sign`, `next_week_spy_excess_sign`, `weekly_ew50_excess_sign`, `next_week_ew50_excess_sign`, `news_count`, `has_news`.

### Article table columns

`permco`, `article_id`, `created_at`, `signal_date`, `week_end`, `quarter`, `headline`.

## How to run

1. Create a Python 3.11+ environment and install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Have a WRDS account with CRSP permissions and Alpaca historical-news API credentials. For Alpaca, configure `ALPACA_API_KEY_ID` and `ALPACA_SECRET_KEY` as environment variables, or enter them privately when prompted. **Do not commit keys, `.env` files, caches or account credentials.**
3. Start Jupyter with the Member 1 folder as the working directory. Execute `Data_Download_and_Preparation_Updated.ipynb` top to bottom. The notebook creates `outputs/` and `.cache/` as needed. For an interrupted run, reuse its cache; `REFRESH_*` flags control redownloads.
4. To check shared calendar/metric interfaces, run `M1_Shared_Utilities_Usage_Example.ipynb` after the handoff files exist. For M4 code executed from the repository root, copy `weekly_stock_panel.csv` from Member 1 `outputs/` to the shared path expected by M4, or adjust M4's relative input path.

## Shared time-split and metric usage

```python
import pandas as pd
from helper_utils import get_quarterly_splits, evaluate_predictions
panel = pd.read_csv('outputs/weekly_stock_panel.csv', parse_dates=['week_end'])
splits = get_quarterly_splits(panel)
q1_2025 = splits['2025Q1']
train = panel[panel['week_end'].isin(q1_2025['train_weeks'])]
evaluation = panel[panel['week_end'].isin(q1_2025['eval_weeks'])]
```

`get_quarterly_splits` yields the four validation quarters of 2024 and seven test quarters of 2025–2026 Q3; train weeks always precede the first feature-week cutoff of their evaluation quarter. `evaluate_predictions` returns accuracy, ROC-AUC, precision, recall, F1 and log loss from binary ground truth and predicted class-1 probabilities.

## Data availability, limitations and attribution

- WRDS/CRSP, Yahoo Finance and Alpaca news data are subject to their respective access terms. **Source datasets, article headlines, and credentials are not bundled in this public code package**; eligible users should obtain them using their own authorized access. Check the providers' redistribution terms before uploading the final CSVs to a public repository.
- Weekly Fama–French features are generated in M2, not in this M1 notebook. Historical factor release lags may affect point-in-time interpretations, as described in the main report.
- Large-cap selection as of December 2020 is fixed; this is not a dynamically rebalanced stock universe.
- Code development included AI-assisted programming/debugging support. All submitted code and documented outputs should be reviewed and verified by team members; see the team's report and repository acknowledgments.
