import pandas as pd
import matplotlib.pyplot as plt
import os

def perform_eda(data, features=None):
    """
    Perform exploratory data analysis on NBA All-Star data
    
    Args:
        data (pd.DataFrame): Cleaned NBA data with All_Star column
        features (list): List of features to analyze. If None, uses default set.
    
    Returns:
        None: Generates plots and prints statistics
    """
    
    if features is None:
        features = ['G', 'MPG', 'PER', 'TS%', 'OWS', 'DWS']
    
    # Ensure we have the required columns
    available_features = [f for f in features if f in data.columns]
    if len(available_features) != len(features):
        missing = set(features) - set(available_features)
        print(f"Warning: Missing features {missing}. Using available features: {available_features}")
        features = available_features
    
    # Create graphs directory
    os.makedirs('graphs', exist_ok=True)
    
    # Separate All-Stars and Non All-Stars
    all_stars = data[data['All_Star'] == 1]
    non_all_stars = data[data['All_Star'] == 0]
    
    print("="*60)
    print("EXPLORATORY DATA ANALYSIS - NBA ALL-STAR PREDICTION")
    print("="*60)
    
    print(f"\nDataset Overview:")
    print(f"Total players: {len(data)}")
    print(f"All-Stars: {len(all_stars)} ({len(all_stars)/len(data):.1%})")
    print(f"Non All-Stars: {len(non_all_stars)} ({len(non_all_stars)/len(data):.1%})")
    
    # Basic statistics comparison
    print(f"\nFeature Statistics Comparison:")
    print("-" * 40)
    
    for feature in features:
        as_mean = all_stars[feature].mean()
        nas_mean = non_all_stars[feature].mean()
        diff = as_mean - nas_mean
        pct_diff = (diff / nas_mean * 100) if nas_mean != 0 else 0
        
        print(f"{feature:>6}: AS={as_mean:6.2f}, Non-AS={nas_mean:6.2f}, Diff={diff:+6.2f} ({pct_diff:+5.1f}%)")
    
    # Generate box plots
    print(f"\nGenerating box plots for {len(features)} features...")
    
    rows = (len(features) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(15, 5*rows))
    fig.suptitle('All-Stars vs Non All-Stars: Feature Comparison', fontsize=16)
    
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, feature in enumerate(features):
        row = i // 3
        col = i % 3
        
        box_data = [non_all_stars[feature], all_stars[feature]]
        axes[row, col].boxplot(box_data, tick_labels=['Non All-Stars', 'All-Stars'])
        axes[row, col].set_title(f'{feature} Distribution')
        axes[row, col].set_ylabel(feature)
        axes[row, col].grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(len(features), rows * 3):
        row = i // 3
        col = i % 3
        axes[row, col].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('graphs/eda_boxplot_comparison.png', dpi=300, bbox_inches='tight')
    plt.show(block=False)
    
    print("Box plots saved as 'graphs/eda_boxplot_comparison.png'")

if __name__ == "__main__":
    # Load cleaned data
    try:
        data = pd.read_csv("data/cleaned-24-25-advanced-stats.csv")
        print("Loaded cleaned data successfully")
    except FileNotFoundError:
        print("Cleaned data not found. Please run data_cleaning.py first.")
        exit(1)
    
    # Check if we need to add GS from raw data
    if 'GS' not in data.columns:
        print("Adding GS (Games Started) from raw data...")
        raw_data = pd.read_csv("data/raw-nba-24-25-advanced-stats.csv")
        
        # Create mapping of Player to GS from raw data
        raw_data['All_Star'] = raw_data['Awards'].str.contains('AS', na=False).astype(int)
        raw_clean = raw_data.dropna(subset=['MP'])
        raw_dedup = raw_clean.loc[raw_clean.groupby('Player')['MP'].idxmax()]
        
        gs_mapping = dict(zip(raw_dedup['Player'], raw_dedup['GS']))
        data['GS'] = data['Player'].map(gs_mapping)
        
        # Save updated data
        data.to_csv("data/cleaned-24-25-advanced-stats.csv", index=False)
        print("Updated cleaned data with GS column")
    
    # Perform EDA
    perform_eda(data)