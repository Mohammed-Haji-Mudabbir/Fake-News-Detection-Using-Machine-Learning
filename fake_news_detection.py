# Step 1: Importing Libraries
import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample  # Import resampling for balancing

# Step 2: Importing the Dataset
data_fake = pd.read_csv('Dataset/Fake.csv')
data_true = pd.read_csv('Dataset/True.csv')

# Step 3: Assigning Classes to the Dataset
data_fake["class"] = 0
data_true["class"] = 1

# Step 4: Removing Last 10 Rows for Manual Testing
data_fake_manual_testing = data_fake.tail(10)
data_true_manual_testing = data_true.tail(10)
data_fake = data_fake.iloc[:-10]
data_true = data_true.iloc[:-10]

# Step 5: Assigning Classes to the Manual Testing Data
data_fake_manual_testing["class"] = 0
data_true_manual_testing["class"] = 1

# Step 6: Balancing the Dataset Using Downsampling
min_count = min(len(data_fake), len(data_true))  # Find the smaller dataset size

data_fake_downsampled = resample(data_fake, 
                                 replace=False,  
                                 n_samples=min_count,  
                                 random_state=42)

data_true_downsampled = resample(data_true, 
                                 replace=False,  
                                 n_samples=min_count,  
                                 random_state=42)

# Merge balanced dataset
data_balanced = pd.concat([data_fake_downsampled, data_true_downsampled])

# Shuffle the dataset
data_balanced = data_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Step 7: Dropping Unwanted Columns
data = data_balanced.drop(["title", "subject", "date"], axis=1)

# Step 8: Create a Function to Clean Text
def wordopt(text):
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W", " ", text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)
    return text

# Step 9: Applying Function to Text Column and Assigning X and Y
data['text'] = data['text'].apply(wordopt)
x = data['text']
y = data['class']

# Step 10: Splitting Data into Training and Testing Sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

# Step 11: Converting Raw Data Into Matrix for Further Processing
vectorization = TfidfVectorizer()
xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)

# Step 12: Creating and Training Models
LR = LogisticRegression()
LR.fit(xv_train, y_train)

DT = DecisionTreeClassifier()
DT.fit(xv_train, y_train)

# Step 13: Function to Check Fake News
def output_label(n):
    return "Fake News" if n == 0 else "Not A Fake News"

def manual_testing(news):
    testing_news = {"text": [news]}
    new_test = pd.DataFrame(testing_news)
    new_test["text"] = new_test["text"].apply(wordopt)
    new_x_test = vectorization.transform(new_test["text"])
    pred_LR = LR.predict(new_x_test)
    pred_DT = DT.predict(new_x_test)

    print("\nLR Prediction:", output_label(pred_LR[0]))
    print("DT Prediction:", output_label(pred_DT[0]))

# Step 14: Running the Program to Allow User Input
if __name__ == "__main__":
    while True:
        news = input("\nEnter news text (or type 'exit' to stop): ")
        if news.lower() == "exit":
            print("Exiting program...")
            break
        manual_testing(news)

# print(data['class'].value_counts())  # Print the new balanced dataset count
