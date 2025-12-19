from langdetect import detect, LangDetectException
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob

# Initialize NLP tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def detect_language(text):
    """Detect the language of the given text."""
    try:
        if not text or str(text).strip() == '':
            return 'unknown'
        return detect(str(text))
    except LangDetectException:
        return 'unknown'

def lemmatize_text(text):
    """Lemmatize each word in the text."""
    words = str(text).split()
    lemmatized_words = [lemmatizer.lemmatize(word) for word in words]
    return ' '.join(lemmatized_words)

def remove_stopwords(text):
    """Remove stopwords from text."""
    words = str(text).split()
    filtered_words = [word for word in words if word.lower() not in stop_words]
    return ' '.join(filtered_words)

def correct_spelling(text):
    """Correct spelling using TextBlob."""
    return str(TextBlob(text).correct())

def print_examples(og_df, curr_df, num_examples=3):
    """Print example comparisons between previous and current text series."""
    print(f"Examples:")
    for i in range(num_examples):
        print("\n")
        print(f"Original: {og_df.iloc[i]}")
        print(f"   Final: {curr_df.iloc[i]}")