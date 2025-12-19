import pandas as pd
import numpy as np
from scipy.special import softmax

def vader_to_stars(scores):
    c = scores["compound"]

    if c <= -0.6:
        return 1.0
    elif c <= -0.4:
        return 1.5
    elif c <= -0.2:
        return 2.0
    elif c <= -0.05:
        return 2.5
    elif c < 0.05:
        return 3.0
    elif c < 0.2:
        return 3.5
    elif c < 0.4:
        return 4.0
    elif c < 0.6:
        return 4.5
    else:
        return 5.0

def vander_predict(df):
    output = {}

    for id, row in df.iterrows():
        output[id] = vader_to_stars(row)

    output = pd.Series(output)

    return output

def predict_rating(model, tokenizer, text):
    # Move model to MPS device if available
    device = "mps"
    model.to(device)
    
    encoded_input = tokenizer(text, return_tensors='pt', truncation=True)
    # Move input tensors to the same device as model
    encoded_input = {k: v.to(device) for k, v in encoded_input.items()}
    
    output = model(**encoded_input)
    scores = output[0][0].detach().cpu().numpy()
    scores = softmax(scores)

    probs = {
        '1.0': float(scores[0]),
        '1.5': float(scores[1]),
        '2.0': float(scores[2]),
        '2.5': float(scores[3]),
        '3.0': float(scores[4]),
        '3.5': float(scores[5]),
        '4.0': float(scores[6]),
        '4.5': float(scores[7]),
        '5.0': float(scores[8])
    }

    print(probs)
    
    # Since we have 9 labels (ratings 1.0-5.0 in 0.5 increments), show predicted rating
    predicted_label = int(np.argmax(scores))
    predicted_rating = (predicted_label / 2) + 1.0  # Convert back to rating scale
    
    scores_example = {
        'predicted_rating': predicted_rating,
        'confidence': float(scores[predicted_label])
    }
    return scores_example