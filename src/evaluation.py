
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from utils import round_to_half_and_clip
from prediction import predict_rating

def eval_performace(y_train, y_test, y_pred_train_rounded, y_pred_test_rounded):
    # Evaluate  Regression performance
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train_rounded))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test_rounded))

    train_mae = mean_absolute_error(y_train, y_pred_train_rounded)
    test_mae = mean_absolute_error(y_test, y_pred_test_rounded)

    train_acc = (y_train == y_pred_train_rounded).mean()
    test_acc = (y_test == y_pred_test_rounded).mean()

    train_r2 = r2_score(y_train, y_pred_train_rounded)
    test_r2 = r2_score(y_test, y_pred_test_rounded)

    return train_rmse, test_rmse, train_mae, test_mae, train_acc, test_acc, train_r2, test_r2

import pandas as pd

def eval_performance_df(train_rmse, test_rmse, train_mae, test_mae, train_acc, test_acc,train_r2, test_r2,title):
    data = {
        "Split": ["Train", "Test", "Gap (Train − Test)"],
        "RMSE": [
            train_rmse,
            test_rmse,
            train_rmse - test_rmse
        ],
        "MAE": [
            train_mae,
            test_mae,
            train_mae - test_mae
        ],
        "Accuracy": [
            train_acc,
            test_acc,
            train_acc - test_acc
        ],
        "R^2": [
            train_r2,
            test_r2,
            train_r2 - test_r2
        ]
    }

    df = pd.DataFrame(data).set_index("Split")
    return df

def test_on_sample(best_model, vectorizer=None):
    test_reviews = [
        "The food was absolutely amazing and tasty! Best restaurant ever!",
        "Terrible service and the food was cold. Never going back.",
        "It was okay, nothing special but not bad either.",
        "Great atmosphere and delicious meals. Highly recommend!",
        "Worst experience. Overpriced and tasteless food, will not come back.",
        "Food is mediocre, if they improve service, I might come back"
    ]

    # Case 1: model is a Pipeline (vectorizer inside)
    if vectorizer is None:
        predictions = best_model.predict(test_reviews)

    # Case 2: external vectorizer
    else:
        test_vectors = vectorizer.transform(test_reviews)
        predictions = best_model.predict(test_vectors)

    predictions = round_to_half_and_clip(predictions)

    print("Sample Review Predictions:")
    for review, pred in zip(test_reviews, predictions):
        print("\nReview:", review)
        print(f"Predicted Rating: {pred:.1f} stars")