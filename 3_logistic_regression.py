import pandas as pd
import numpy as np
import argparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import os


def train_logistic_regression(data, features=None, test_size=0.25, random_state=33):
    """
    Train logistic regression model for All-Star prediction

    Args:
        data (pd.DataFrame): Cleaned NBA data with All_Star column
        features (list): List of features to use. If None, uses default set.
        test_size (float): Proportion of data for testing
        random_state (int): Random seed for reproducibility

    Returns:
        dict: Model results including trained model, predictions, and metrics
    """

    if features is None:
        features = ['PER', 'MPG', 'DWS', 'OWS']

    # Prepare data
    X = data[features]
    y = data['All_Star']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train logistic regression
    model = LogisticRegression(random_state=random_state, max_iter=3000)
    model.fit(X_train_scaled, y_train)

    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    # Metrics
    results = {
        'model': model,
        'scaler': scaler,
        'features': features,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'train_score': model.score(X_train_scaled, y_train),
        'test_score': model.score(X_test_scaled, y_test),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }

    return results


def print_model_summary(results):
    """Print model performance summary"""

    print("="*60)
    print("LOGISTIC REGRESSION MODEL - ALL-STAR PREDICTION")
    print("="*60)

    print(f"\nFeatures used: {', '.join(results['features'])}")
    print(
        f"Training samples: {len(results['y_train'])} (All-Stars: {results['y_train'].sum()}, Non All-Stars: {len(results['y_train']) - results['y_train'].sum()})")
    print(
        f"Testing samples: {len(results['y_test'])} (All-Stars: {results['y_test'].sum()}, Non All-Stars: {len(results['y_test']) - results['y_test'].sum()})")

    print(f"\nModel Performance:")
    print(f"  Training Accuracy: {results['train_score']:.3f}")
    print(f"  Testing Accuracy:  {results['test_score']:.3f}")
    print(f"  ROC AUC Score:     {results['roc_auc']:.3f}")

    print(f"\nClassification Report:")
    print(classification_report(results['y_test'], results['y_pred'],
                                target_names=['Non All-Star', 'All-Star']))

    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(results['y_test'], results['y_pred'])
    print(cm)
    print(f"  TN: {cm[0,0]}, FP: {cm[0,1]}")
    print(f"  FN: {cm[1,0]}, TP: {cm[1,1]}")

    print(f"\nFeature Coefficients:")
    coef_df = pd.DataFrame({
        'Feature': results['features'],
        'Coefficient': results['model'].coef_[0]
    }).sort_values('Coefficient', ascending=False)
    print(coef_df.to_string(index=False))


def plot_model_results(results):
    """Generate visualizations for model results"""

    os.makedirs('graphs', exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Confusion Matrix
    cm = confusion_matrix(results['y_test'], results['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Non All-Star', 'All-Star'],
                yticklabels=['Non All-Star', 'All-Star'])
    axes[0].set_title('Confusion Matrix')
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')

    # ROC Curve
    fpr, tpr, _ = roc_curve(results['y_test'], results['y_pred_proba'])
    axes[1].plot(fpr, tpr, label=f'ROC Curve (AUC = {results["roc_auc"]:.3f})')
    axes[1].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    
    # Create filename with sorted features
    features_str = '_'.join(sorted(results['features']))
    filename = f'graphs/logistic_regression_results_{features_str}.png'
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show(block=False)

    print(f"\nVisualization saved as '{filename}'")


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train logistic regression model for All-Star prediction')
    parser.add_argument('--features', nargs='+', 
                        help='Features to use (e.g., --features G MPG PER OWS DWS)')
    args = parser.parse_args()
    
    # Load cleaned data
    data = pd.read_csv("data/cleaned-24-25-advanced-stats.csv")
    print(f"Loaded {len(data)} players")
    print(f"All-Stars: {data['All_Star'].sum()} ({data['All_Star'].mean():.1%})")
    
    # Train model with specified or default features
    if args.features:
        print(f"\nUsing custom features: {args.features}")
        results = train_logistic_regression(data, features=args.features)
    else:
        results = train_logistic_regression(data)
    
    # Print summary
    print_model_summary(results)
    
    # Plot results
    plot_model_results(results)
    
    # Keep plots open
    plt.show()
