# Fake-News-Detection-System-Using-ML
# I have made this ml model during my data science internship period at Pinnacle Labs.

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier


# FIX: Use relative paths. Ensure 'Fake.csv.zip' and 'True.csv.zip'
# are in the same folder as this script, or update the paths below.
try:
    data_fake = pd.read_csv("/content/drive/MyDrive/Fake.csv.zip")
    data_true = pd.read_csv("/content/drive/MyDrive/True.csv.zip")
    print("Data loaded successfully.") # Add a success message for clarity
except Exception as e:
    # Catch any error during reading, including FileNotFoundError
    print(f"Error loading data: {e}")
    print("\nAction Required:")
    print("1. Ensure you have the 'Fake.csv.zip' and 'True.csv.zip' files.")
    print("2. Verify that the files are in the same folder as this script, or update the file paths above.")
    exit() # Stop execution if data loading fails

# Insert a column 'class' to distinguish fake (0) and true (1) news
data_fake['class'] = 0
data_true['class'] = 1
# ... and the rest of your code

# -----------------------------------------------------------------------------
# 3. Manual Testing Setup (as shown in the video)
# -----------------------------------------------------------------------------

# Take the last 10 rows from each dataset for manual testing
data_fake_manual_testing = data_fake.tail(10)
data_true_manual_testing = data_true.tail(10)

# Drop the last 10 rows from the main datasets
# The video uses an inefficient loop for dropping rows.
# We use .iloc to correctly drop the last 10 rows for efficiency and robustness.
data_fake = data_fake.iloc[0:-10]
data_true = data_true.iloc[0:-10]

# -----------------------------------------------------------------------------
# 4. Merging DataFrames
# -----------------------------------------------------------------------------

# Concatenate the fake and true datasets
data_merge = pd.concat([data_fake, data_true], axis=0)

# Drop unnecessary columns: 'title', 'subject', 'date'
data = data_merge.drop(['title', 'subject', 'date'], axis=1)

# Check for null values (video shows no nulls)
# print("Null values check:\n", data.isnull().sum())

# -----------------------------------------------------------------------------
# 5. Data Shuffling and Index Reset
# -----------------------------------------------------------------------------

# Randomly shuffle the data
data = data.sample(frac=1).reset_index(drop=True)

# -----------------------------------------------------------------------------
# 6. Text Pre-processing Function (wordopt)
# -----------------------------------------------------------------------------

def wordopt(text):
    """
    Cleans the input text by:
    1. Converting to lowercase.
    2. Removing square brackets.
    3. Removing website URLs (starting with http:// or https://).
    4. Removing www URLs.
    5. Removing single-letter prefixes (like 'a ', 'b ', etc.).
    6. Removing punctuation.
    7. Removing characters like '  ' (multiple spaces).

    The implementation exactly matches the video's function, including multiple
    redundant/similar regex replacements (e.g., URL removal patterns).
    """
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W", " ", text) # Replaces non-alphanumeric/non-whitespace with a space
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text) # Removes words containing numbers


    return text

# Apply the text cleaning function
data['text'] = data['text'].apply(wordopt)

# -----------------------------------------------------------------------------
# 7. Model Preparation: Splitting and Vectorization
# -----------------------------------------------------------------------------

# Define dependent (Y) and independent (X) variables
X = data['text']
Y = data['class']

# Split training and testing data (75% train, 25% test)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42)

# Initialize TF-IDF Vectorizer
# This converts text data into numerical features
vectorization = TfidfVectorizer()

# Fit and transform the training data, then transform the test data
XV_train = vectorization.fit_transform(X_train)
XV_test = vectorization.transform(X_test)

# -----------------------------------------------------------------------------
# 8. Model Training and Evaluation
# -----------------------------------------------------------------------------

# --- Model 1: Logistic Regression ---
print("\n--- Model 1: Logistic Regression ---")
LR = LogisticRegression()
LR.fit(XV_train, Y_train)
pred_lr = LR.predict(XV_test)
print(f"Logistic Regression Accuracy: {LR.score(XV_test, Y_test):.4f}")
print("Classification Report:\n", classification_report(Y_test, pred_lr))

# --- Model 2: Decision Tree Classifier ---
print("\n--- Model 2: Decision Tree Classifier ---")
DT = DecisionTreeClassifier()
DT.fit(XV_train, Y_train)
pred_dt = DT.predict(XV_test)
print(f"Decision Tree Accuracy: {DT.score(XV_test, Y_test):.4f}")
print("Classification Report:\n", classification_report(Y_test, pred_dt))

# --- Model 3: Gradient Boosting Classifier ---
print("\n--- Model 3: Gradient Boosting Classifier ---")
GB = GradientBoostingClassifier(random_state=0)
GB.fit(XV_train, Y_train)
pred_gb = GB.predict(XV_test)
print(f"Gradient Boosting Accuracy: {GB.score(XV_test, Y_test):.4f}")
print("Classification Report:\n", classification_report(Y_test, pred_gb))

# --- Model 4: Random Forest Classifier ---
print("\n--- Model 4: Random Forest Classifier ---")
RF = RandomForestClassifier(random_state=0)
RF.fit(XV_train, Y_train)
pred_rf = RF.predict(XV_test)
print(f"Random Forest Accuracy: {RF.score(XV_test, Y_test):.4f}")
print("Classification Report:\n", classification_report(Y_test, pred_rf))

# -----------------------------------------------------------------------------
# 9. Manual Testing Function
# -----------------------------------------------------------------------------

def output_label(n):
    """
    Helper function to convert class (0 or 1) to a readable label (Fake or Not Fake).
    """
    if n == 0:
        return "Fake News"
    elif n == 1:
        return "Not Fake News"
    else:
        return "Unknown"

def manual_testing(news):
    """
    Takes a single news article, processes it, and predicts its class using
    the four trained models.
    """
    testing_news = {"text": [news]}
    new_def_test = pd.DataFrame(testing_news)
    new_def_test["text"] = new_def_test["text"].apply(wordopt)
    new_x_test = new_def_test["text"]
    new_xv_test = vectorization.transform(new_x_test)

    # Predictions
    pred_LR = LR.predict(new_xv_test)
    pred_DT = DT.predict(new_xv_test)
    pred_GB = GB.predict(new_xv_test)
    pred_RF = RF.predict(new_xv_test)

    # Output Results
    print("\n--------------------------------------------------------------------")
    print(f"--- Manual Testing Results ---")
    print("--------------------------------------------------------------------")
    print("News Article:\n", news)
    print("--------------------------------------------------------------------")
    print(f"Logistic Regression Prediction: {output_label(pred_LR[0])}")
    print(f"Decision Tree Prediction:       {output_label(pred_DT[0])}")
    print(f"Gradient Boosting Prediction:   {output_label(pred_GB[0])}")
    print(f"Random Forest Prediction:       {output_label(pred_RF[0])}")
    print("--------------------------------------------------------------------")

# -----------------------------------------------------------------------------
# 10. Example Execution
# -----------------------------------------------------------------------------

# Example of a 'Not Fake News' article (from the video's general tone)
news_article_true = """
WASHINGTON (Reuters) - Federal Reserve Vice Chairman Stanley Fischer resigned on Wednesday
due to personal reasons, the central bank said in a statement. Fischer, whose term as vice chairman
was set to expire in mid-2018, cited health issues for his early departure.
"""

# Example of a 'Fake News' article (from the video's general tone)
news_article_fake = """
Hillary Clinton is leaving the country and running away from her crimes!
A private plane was seen leaving her compound in the dead of night, sources say.
The FBI has refused to comment, fueling speculation that a massive cover-up is underway.
"""

# Run the manual testing function with the examples
manual_testing(news_article_true)
manual_testing(news_article_fake)

# You can add your own news article to test here:
# my_news = "Paste the text of a news article here."
# manual_testing(my_news)
