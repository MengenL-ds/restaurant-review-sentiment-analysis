"""
Visualization functions for sentiment analysis models.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(y_test, y_pred, model_name, test_acc, test_r2, figsize=(12, 10)):
    """
    Plot confusion matrix for model predictions.
    
    Parameters:
    -----------
    y_test : array-like
        True ratings
    y_pred : array-like
        Predicted ratings (already rounded to half stars)
    model_name : str
        Name of the model for the title
    test_acc : float
        Test accuracy score
    test_r2 : float
        Test R² score
    figsize : tuple, default=(12, 10)
        Figure size
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The confusion matrix figure
    """
    # Map half-stars to integers for visualization: 1.0→1, 1.5→2, 2.0→3, 2.5→4, ..., 5.0→9
    y_test_mapped = ((y_test - 1) * 2 + 1).astype(int)
    y_pred_mapped = ((y_pred - 1) * 2 + 1).astype(int)
    
    cm = confusion_matrix(y_test_mapped, y_pred_mapped)
    
    # Get unique ratings for display (original scale)
    unique_ratings = sorted(y_test.unique())
    rating_labels = [f"{r:.1f}" for r in unique_ratings]
    
    fig = plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn', 
                xticklabels=rating_labels, yticklabels=rating_labels)
    plt.xlabel('Predicted Rating', fontsize=12)
    plt.ylabel('Actual Rating', fontsize=12)
    plt.title(f'{model_name} - Confusion Matrix\nTest Accuracy: {test_acc:.2%} | Test R²: {test_r2:.4f}', 
              fontsize=14)
    plt.tight_layout()
    
    return fig


def print_per_rating_performance(y_test, y_pred):
    """
    Print per-rating accuracy performance.
    
    Parameters:
    -----------
    y_test : array-like
        True ratings
    y_pred : array-like
        Predicted ratings
    """
    unique_ratings = sorted(y_test.unique())
    
    print("\nPer-Rating Performance:")
    print("="*60)
    for rating in unique_ratings:
        mask = y_test == rating
        if mask.sum() > 0:
            rating_acc = (y_pred[mask] == rating).sum() / mask.sum()
            print(f"Rating {rating}: {mask.sum():4d} samples | Accuracy: {rating_acc:.2%}")


def plot_feature_importance(coefficients, feature_names, top_n=15, figsize=(16, 8)):
    """
    Plot top positive and negative features (coefficients) side by side.
    
    Parameters:
    -----------
    coefficients : array-like
        Model coefficients
    feature_names : array-like
        Feature names corresponding to coefficients
    top_n : int, default=15
        Number of top features to display
    figsize : tuple, default=(16, 8)
        Figure size
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The feature importance figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Top positive features (increase rating)
    positive_idx = np.argsort(coefficients)[-top_n:]
    positive_words = [feature_names[i] for i in positive_idx]
    positive_coefs = [coefficients[i] for i in positive_idx]
    
    axes[0].barh(range(len(positive_words)), positive_coefs, color='green', alpha=0.7)
    axes[0].set_yticks(range(len(positive_words)))
    axes[0].set_yticklabels(positive_words)
    axes[0].set_xlabel('Coefficient Value', fontsize=12)
    axes[0].set_title(f'Top {top_n} Positive Features\n(Predict Higher Ratings)', fontsize=14)
    axes[0].invert_yaxis()
    
    # Top negative features (decrease rating)
    negative_idx = np.argsort(coefficients)[:top_n]
    negative_words = [feature_names[i] for i in negative_idx]
    negative_coefs = [coefficients[i] for i in negative_idx]
    
    axes[1].barh(range(len(negative_words)), negative_coefs, color='red', alpha=0.7)
    axes[1].set_yticks(range(len(negative_words)))
    axes[1].set_yticklabels(negative_words)
    axes[1].set_xlabel('Coefficient Value', fontsize=12)
    axes[1].set_title(f'Top {top_n} Negative Features\n(Predict Lower Ratings)', fontsize=14)
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    
    return fig