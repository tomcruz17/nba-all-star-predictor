# NBA All-Star Prediction - Session 1 Summary

## What We Built:
- `data_cleaning.py` - Main data processing script
- `requirements.txt` - Python dependencies
- `README.md` - Project documentation
- `.gitignore` - Git ignore file

## Key Decisions Made:
- **Data source**: `data/raw-nba-24-25-advanced-stats.csv`
- **Output**: `data/cleaned-24-25-advanced-stats.csv`
- **Features selected**: Player, MP, G, MPG, PER, TS%, OWS, DWS, All_Star
- **All-Star detection**: Look for 'AS' in Awards column
- **Filters**: Min 20 games, Min 20 MPG
- **Data types**: MP/G as integers, others rounded to 3 decimals

## Issues Solved:
- Fixed duplicate players (traded players) - keep highest MP
- Fixed NaN error in groupby operation
- Formatted data types and precision

## Next Steps:
1. Run `python data_cleaning.py` to process data
2. Create exploratory analysis script
3. Build and compare ML models
4. Evaluate model performance

## Quick Commands:
```bash
source venv/bin/activate
pip install -r requirements.txt
python data_cleaning.py
```