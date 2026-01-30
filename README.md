# NBA All-Star Prediction Model - Step-by-Step Guide

## Project Overview
This project creates a regression model to predict if an NBA player is likely to be an All-Star based on advanced statistics from the 2024-25 season.

## Setup Instructions

### 1. Create Virtual Environment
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

## Step-by-Step Process

### Step 1: Data Cleaning and Preparation
**File: `data_cleaning.py`**

**What it does:**
- Loads the CSV file
- Confirms column names (MP, G, MPG, PER, TS%, OWS, DWS, etc.)
- Creates All-Star flag from Awards column (looks for 'AS' indicator)
- Handles duplicate players (keeps row with highest minutes played)
- Applies filters:
  - Minimum 20 games played
  - Minimum 15 minutes per game
- Selects relevant features for modeling
- Handles missing values

**Run:**
```bash
python data_cleaning.py
```

**Expected Output:**
- Cleaned dataset with ~200-300 players
- All-Star percentage around 10-15%
- No missing values in key features

### Step 2: Exploratory Data Analysis
**File: `exploratory_analysis.py`** (Next step)

**What it will do:**
- Analyze distribution of All-Stars vs Non All-Stars
- Create visualizations of key statistics
- Identify most important features
- Check for correlations between variables
- Analyze class imbalance

### Step 3: Feature Engineering
**File: `feature_engineering.py`** (Next step)

**What it will do:**
- Create composite features (e.g., Total Impact = BPM + VORP)
- Scale/normalize features
- Handle categorical variables (Position, Team)
- Create interaction features if needed

### Step 4: Model Development
**File: `model_training.py`** (Next step)

**What it will do:**
- Split data into train/validation/test sets
- Handle class imbalance (SMOTE, class weights)
- Train multiple models:
  - Logistic Regression (baseline)
  - Random Forest
  - XGBoost
  - LightGBM
- Perform hyperparameter tuning
- Cross-validation

### Step 5: Model Evaluation
**File: `model_evaluation.py`** (Next step)

**What it will do:**
- Compare model performance
- Generate confusion matrices
- Calculate precision, recall, F1-score
- ROC curves and AUC scores
- Feature importance analysis
- SHAP values for interpretability

### Step 6: Model Deployment
**File: `predict_allstars.py`** (Next step)

**What it will do:**
- Load best performing model
- Make predictions on new data
- Generate probability scores
- Create rankings of likely All-Stars

## Key Features for All-Star Prediction

Based on the data, these are the most important features:

### Advanced Metrics:
- **PER** (Player Efficiency Rating)
- **BPM** (Box Plus/Minus)
- **VORP** (Value Over Replacement Player)
- **WS/48** (Win Shares per 48 minutes)

### Traditional Stats:
- **USG%** (Usage Rate)
- **TS%** (True Shooting Percentage)
- **Minutes Played** (MP)
- **Games Started** (GS)

### Impact Metrics:
- **OWS** (Offensive Win Shares)
- **DWS** (Defensive Win Shares)
- **AST%** (Assist Percentage)
- **TRB%** (Total Rebound Percentage)

## Expected Results

### Data After Cleaning:
- **Total Players**: ~250-300 (after filters)
- **All-Stars**: ~25-35 players
- **Features**: 20+ advanced statistics
- **Class Balance**: Imbalanced (need to address)

### Model Performance Targets:
- **Precision**: >80% (minimize false positives)
- **Recall**: >70% (catch most All-Stars)
- **F1-Score**: >75%
- **AUC**: >0.85

## Next Steps

1. **Run the data cleaning script** to confirm data structure
2. **Review the cleaned data** to understand the dataset
3. **Proceed with exploratory analysis** to identify patterns
4. **Build and compare multiple models**
5. **Select best model for deployment**

## Files Structure
```
all-star-predictor/
├── data/
│   ├── raw-nba-24-25-advanced-stats.csv
│   └── cleaned-24-25-advanced-stats.csv
├── data_cleaning.py
├── requirements.txt
├── README.md (this file)
└── [additional scripts to be created]
```

## Notes
- The Awards column contains various awards (MVP, AS, DPOY, etc.)
- Players traded mid-season have multiple rows - we keep the one with most minutes
- Some players may have missing advanced stats - we handle this with median imputation
- Class imbalance is expected and will be addressed in modeling phase