import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_and_clean_data(file_path):
    """
    Load and clean NBA advanced statistics data for All-Star prediction

    Args:
        file_path (str): Path to the CSV file

    Returns:
        pd.DataFrame: Cleaned dataset ready for modeling
    """

    # Step 1: Load the CSV
    print("Step 1: Loading CSV data...")
    df = pd.read_csv(file_path)
    print(f"Original dataset shape: {df.shape}")

    # Step 2: Confirm exact column names
    print("\nStep 2: Column names in dataset:")
    print(df.columns.tolist())

    # Step 3: Create All-Star flag from Awards column
    print("\nStep 3: Creating All-Star flag...")
    df['All_Star'] = df['Awards'].str.contains('AS', na=False).astype(int)
    print(f"All-Stars identified: {df['All_Star'].sum()}")

    # Step 4: Handle duplicate players (traded players have multiple rows)
    print("\nStep 4: Handling duplicate players...")
    print(f"Total rows before deduplication: {len(df)}")

    # For players with multiple team entries, keep the row with highest minutes played
    # First remove rows with missing MP values to avoid NaN in idxmax()
    df_clean_mp = df.dropna(subset=['MP'])
    df_deduplicated = df_clean_mp.loc[df_clean_mp.groupby('Player')['MP'].idxmax()]
    print(f"Rows after deduplication: {len(df_deduplicated)}")

    # Step 5: Apply filters for meaningful sample
    print("\nStep 5: Applying filters...")

    # Filter 1: Minimum games played (at least 20 games)
    df_filtered = df_deduplicated[df_deduplicated['G'] >= 20].copy()
    print(f"After games filter (G >= 20): {len(df_filtered)} players")

    # Filter 2: Minimum minutes per game (at least 20 MPG)
    df_filtered['MPG'] = df_filtered['MP'] / df_filtered['G']
    df_filtered = df_filtered[df_filtered['MPG'] >= 20].copy()
    print(f"After minutes filter (MPG >= 20): {len(df_filtered)} players")

    # Step 6: Select relevant features for modeling
    print("\nStep 6: Selecting features...")

    # Key advanced statistics for All-Star prediction
    feature_columns = [
        'Player', 'MP', 'G', 'MPG', 'PER', 'TS%', 'OWS', 'DWS', 'All_Star'
    ]

    df_final = df_filtered[feature_columns].copy()

    # Step 7: Handle missing values
    print("\nStep 7: Handling missing values...")
    print("Missing values per column:")
    print(df_final.isnull().sum())

    # Fill missing values with median for numeric columns
    numeric_columns = df_final.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if col != 'All_Star':  # Don't fill target variable
            df_final[col] = df_final[col].fillna(df_final[col].median())

    # Step 7.5: Format data types and precision
    print("\nStep 7.5: Formatting data types...")
    # MP and G should be integers (discrete)
    df_final['MP'] = df_final['MP'].astype(int)
    df_final['G'] = df_final['G'].astype(int)

    # Round continuous fields to 3 decimal places
    continuous_cols = ['MPG', 'PER', 'TS%', 'OWS', 'DWS']
    for col in continuous_cols:
        df_final[col] = df_final[col].round(3)

    # Step 8: Final dataset summary
    print("\nStep 8: Final dataset summary:")
    print(f"Final dataset shape: {df_final.shape}")
    print(f"All-Stars in final dataset: {df_final['All_Star'].sum()}")
    print(f"Non All-Stars: {len(df_final) - df_final['All_Star'].sum()}")
    print(f"All-Star percentage: {df_final['All_Star'].mean():.2%}")

    return df_final

if __name__ == "__main__":
    # Load and clean the data
    file_path = "data/raw-nba-24-25-advanced-stats.csv"
    cleaned_data = load_and_clean_data(file_path)

    # Save cleaned data
    cleaned_data.to_csv("data/cleaned-24-25-advanced-stats.csv", index=False)
    print("\nCleaned data saved to 'data/cleaned-24-25-advanced-stats.csv'")

    # Display first few rows
    print("\nFirst 5 rows of cleaned data:")
    print(cleaned_data.head())

    # Display basic statistics
    print("\nBasic Descriptive Statistics for key features:")
    key_stats = ['G','MPG', 'PER', 'TS%', 'OWS', 'DWS']
    stats_df = cleaned_data[key_stats].describe()
    # Round statistics to 3 decimal places
    stats_df = stats_df.round(3)
    print(stats_df)

    # Group comparison: All-Stars vs Non All-Stars
    print("\n" + "="*50)
    print("ALL-STAR vs NON ALL-STAR COMPARISON")
    print("="*50)

    all_stars = cleaned_data[cleaned_data['All_Star'] == 1]
    non_all_stars = cleaned_data[cleaned_data['All_Star'] == 0]

    print(f"\nAll-Stars: {len(all_stars)} players")
    print(f"Non All-Stars: {len(non_all_stars)} players")

    print("\nALL-STARS Statistics:")
    all_star_stats = all_stars[key_stats].describe().round(3)
    print(all_star_stats)

    print("\nNON ALL-STARS Statistics:")
    non_all_star_stats = non_all_stars[key_stats].describe().round(3)
    print(non_all_star_stats)

    print("\nCOMPARISON TABLE (All-Stars vs Non All-Stars):")
    mean_diff = (all_stars[key_stats].mean() - non_all_stars[key_stats].mean()).round(3)
    pct_diff = ((all_stars[key_stats].mean() - non_all_stars[key_stats].mean()) / non_all_stars[key_stats].mean() * 100).round(1)

    comparison_df = pd.DataFrame({
        'Raw_Difference': mean_diff,
        'Percent_Difference': pct_diff.astype(str) + '%'
    })
    print(comparison_df)
    
    # Distribution plots for key statistics
    print("\nGenerating distribution plots...")
    
    # Create graphs folder if it doesn't exist
    import os
    os.makedirs('graphs', exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Distribution of Key Statistics', fontsize=16)
    
    for i, stat in enumerate(key_stats):
        row = i // 3
        col = i % 3
        
        # Create histogram
        axes[row, col].hist(cleaned_data[stat], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        
        # Add vertical lines for mean and median
        mean_val = cleaned_data[stat].mean()
        median_val = cleaned_data[stat].median()
        
        axes[row, col].axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
        axes[row, col].axvline(median_val, color='orange', linestyle='-', linewidth=2, label=f'Median: {median_val:.2f}')
        
        axes[row, col].set_title(f'{stat} Distribution')
        axes[row, col].set_xlabel(stat)
        axes[row, col].set_ylabel('Frequency')
        axes[row, col].legend()
        axes[row, col].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('graphs/distribution_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Distribution plots saved as 'graphs/distribution_plots.png'")
