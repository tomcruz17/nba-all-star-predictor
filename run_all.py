#!/usr/bin/env python3
"""
Wrapper script to run all NBA All-Star prediction analysis steps in order
"""

import subprocess
import sys

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print("\n" + "="*70)
    print(f"Running: {description}")
    print("="*70 + "\n")
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False
        )
        print(f"\n✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error running {script_name}: {e}")
        return False

def main():
    """Run all analysis scripts in sequence"""
    
    print("="*70)
    print("NBA ALL-STAR PREDICTION - FULL PIPELINE")
    print("="*70)
    
    scripts = [
        ("1_data_cleaning.py", "Step 1: Data Cleaning"),
        ("2_exploratory_analysis.py", "Step 2: Exploratory Data Analysis"),
        ("3_logistic_regression.py", "Step 3: Logistic Regression Model")
    ]
    
    for script, description in scripts:
        success = run_script(script, description)
        if not success:
            print(f"\n✗ Pipeline stopped due to error in {script}")
            sys.exit(1)
    
    print("\n" + "="*70)
    print("✓ ALL STEPS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nGenerated outputs:")
    print("  - data/cleaned-24-25-advanced-stats.csv")
    print("  - graphs/eda_boxplot_comparison.png")
    print("  - graphs/logistic_regression_results_*.png")

if __name__ == "__main__":
    main()
