# NBA All-Star Prediction Model

## Quickstart

**Just want to see it work?** With Python 3.8+ installed, run this:

```bash
# Install dependencies
pip install -r requirements.txt

# Run entire pipeline
python run_all.py
```

This will:
1. Clean the data
2. Generate exploratory analysis visualizations
3. Train a logistic regression model
4. Display performance metrics and plots

---

## Project Overview

This project creates a logistic regression model to predict if an NBA player is likely to be an All-Star based on advanced statistics from the 2024-25 season.

**Data Source:** https://www.basketball-reference.com/leagues/NBA_2025_advanced.html

**Current Status:** ✅ Data cleaning, EDA, and logistic regression model completed

## Setup Instructions

### 0. Python Version
**Required:** Python 3.8 or higher

Check your Python version:
```bash
python --version
# or py --version on Windows if python command not found
```

### 1. (Optional) Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
# or venv\Scripts\activate on Windows
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify Data Structure
Your data file should be located at: `data/raw-nba-24-25-advanced-stats.csv`

**Data Source:** https://www.basketball-reference.com/leagues/NBA_2025_advanced.html

## Running the Project

### Option 1: Run Complete Pipeline
```bash
python run_all.py
```
Executes all steps in sequence: data cleaning → EDA → model training

### Option 2: Run Individual Steps

**Step 1: Data Cleaning**
```bash
python 1_data_cleaning.py
```

**Step 2: Exploratory Data Analysis**
```bash
python 2_exploratory_analysis.py
```

**Step 3: Logistic Regression Model**
```bash
# Default features (PER, MPG, DWS, OWS)
python 3_logistic_regression.py

# Custom features
python 3_logistic_regression.py --features G MPG PER TS% OWS DWS
```

## Project Structure

```
all-star-predictor/
├── data/
│   ├── raw-nba-24-25-advanced-stats.csv    # Raw NBA data
│   └── cleaned-24-25-advanced-stats.csv    # Cleaned data (generated)
├── graphs/
│   ├── eda_boxplot_comparison.png          # EDA visualizations (generated)
│   └── logistic_regression_results_*.png   # Model results (generated)
├── 1_data_cleaning.py                      # Data cleaning script
├── 2_exploratory_analysis.py               # EDA script
├── 3_logistic_regression.py                # Model training script
├── run_all.py                              # Pipeline wrapper script
├── requirements.txt                        # Python dependencies
├── README.md                               # This file
└── session_summary.md                      # Development progress log
```

## Data Cleaning Details

**File:** `1_data_cleaning.py`

**Process:**
- Loads raw NBA advanced statistics
- Creates All-Star flag from Awards column (looks for 'AS' indicator)
- Handles duplicate players (keeps row with highest minutes played)
- Applies filters:
  - Minimum 41 games played (50% of NBA season)
  - Minimum 20 minutes per game
- Selects key features: Player, MP, G, MPG, PER, TS%, OWS, DWS, All_Star
- Handles missing values with median imputation

**Output:** ~200 players, ~10-15% All-Stars

## Exploratory Data Analysis

**File:** `2_exploratory_analysis.py`

**Features:**
- Statistical comparison between All-Stars and Non All-Stars
- Box plot visualizations for key features
- Default features analyzed: G, MPG, PER, TS%, OWS, DWS

**Output:** Box plots saved to `graphs/eda_boxplot_comparison.png`

## Logistic Regression Model

**File:** `3_logistic_regression.py`

**Features:**
- 75/25 train-test split with stratification
- StandardScaler for feature normalization
- Default features: PER, MPG, DWS, OWS
- Customizable features via command line arguments
- Random state: 33 (for reproducibility)

**Metrics:**
- Training/Testing Accuracy
- ROC AUC Score
- Confusion Matrix
- Classification Report (Precision, Recall, F1-Score)
- Feature Coefficients

**Output:**
- Performance metrics printed to console
- Visualizations saved to `graphs/logistic_regression_results_[features].png`

## Model Performance

**Expected Results:**
- Testing Accuracy: ~90-95%
- ROC AUC Score: ~93-97%
- High precision and recall for All-Star predictions

## Key Features Used

**Default Model Features:**
- **PER** (Player Efficiency Rating)
- **MPG** (Minutes Per Game)
- **OWS** (Offensive Win Shares)
- **DWS** (Defensive Win Shares)

**Available Features:**
- G (Games Played)
- TS% (True Shooting Percentage)
- And all other advanced statistics in the dataset

## Customization

### Change Features
```bash
python 3_logistic_regression.py --features PER OWS DWS TS%
```

### Modify Train-Test Split
Edit `test_size` parameter in `3_logistic_regression.py` (default: 0.25)

### Change Random Seed
Edit `random_state` parameter in `3_logistic_regression.py` (default: 33)

## Technical Notes

- **Class Imbalance:** Dataset has ~10% All-Stars, handled via stratified splitting
- **Feature Scaling:** StandardScaler applied to all features before training
- **Reproducibility:** Fixed random_state ensures consistent results
- **Traded Players:** Players traded mid-season have multiple rows; we keep the one with most minutes
- **Missing Values:** Handled with median imputation

## Dependencies

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

See `requirements.txt` for specific versions.
