
# Step 1: Import libraries
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Step 2: Sample dataset
texts = [
"I love this movie", # positive
"This film is amazing", # positive
"I am very happy with it", # positive
"I hate this movie", # negative
"This film is terrible", # negative
"I am sad and disappointed" # negative
]

labels = ['positive', 'positive', 'positive', 'negative', 'negative', 'negative']

# Step 3: Convert text to numerical features (Bag of Words)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

# Step 4: Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.33, random_state=42)

# Step 5: Train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 6: Make predictions
y_pred = model.predict(X_test)

# Step 7: Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 8: Test on a new sentence
new_text = ["I am extremely happy with this film"]
new_vector = vectorizer.transform(new_text)
prediction = model.predict(new_vector)
print("\nPrediction for new text:", prediction[0])