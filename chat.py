import json
import random
import nltk
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neural_network import MLPClassifier
import numpy as np

nltk.download('punkt_tab')

with open("intents.json", "r", encoding="utf-8") as file:
    intents = json.load(file)

stemmer = PorterStemmer()
all_patterns = []
all_tags = []
responses_dict = {}

for intent in intents["intents"]:
    tag = intent["tag"]
    responses_dict[tag] = intent["responses"]
    for pattern in intent["patterns"]:
        all_patterns.append(pattern)
        all_tags.append(tag)

def tokenize_and_stem(sentence):
    tokens = nltk.word_tokenize(sentence.lower())
    return [stemmer.stem(t) for t in tokens]

vectorizer = CountVectorizer(tokenizer=tokenize_and_stem)
X = vectorizer.fit_transform(all_patterns)

unique_tags = list(set(all_tags))
tag_to_idx = {tag: idx for idx, tag in enumerate(unique_tags)}
idx_to_tag = {idx: tag for tag, idx in tag_to_idx.items()}
y = np.array([tag_to_idx[tag] for tag in all_tags])

model = MLPClassifier(hidden_layer_sizes=(10,), max_iter=500)
model.fit(X, y)

def add_new_qa():
    new_pattern = input("Yangi savolni kiriting: ")
    new_tag = input("Yangi tegni kiriting: ")
    new_responses = input("Yangi javoblarni vergul bilan ajratib kiriting: ").split(',')

    new_intent = {
        "tag": new_tag,
        "patterns": [new_pattern],
        "responses": [resp.strip() for resp in new_responses]
    }
    intents["intents"].append(new_intent)
    with open("intents.json", "w", encoding="utf-8") as f:
        json.dump(intents, f, ensure_ascii=False, indent=2)

    all_patterns.append(new_pattern)
    all_tags.append(new_tag)
    if new_tag in responses_dict:
        responses_dict[new_tag].extend([resp.strip() for resp in new_responses])
    else:
        responses_dict[new_tag] = [resp.strip() for resp in new_responses]

    global vectorizer, model, tag_to_idx, idx_to_tag

    vectorizer = CountVectorizer(tokenizer=tokenize_and_stem)
    X_new = vectorizer.fit_transform(all_patterns)

    unique_tags_new = list(set(all_tags))
    tag_to_idx_new = {tag: idx for idx, tag in enumerate(unique_tags_new)}
    y_new = np.array([tag_to_idx_new[tag] for tag in all_tags])

    model = MLPClassifier(hidden_layer_sizes=(10,), max_iter=500)
    model.fit(X_new, y_new)

    tag_to_idx = tag_to_idx_new
    idx_to_tag = {idx: tag for tag, idx in tag_to_idx.items()}

    print("Yangi savol-javob qo'shildi va model yangilandi! ✅")

def chat():
    print("Chatbot ishga tushdi! (chiqish uchun 'quit', yangi savol uchun 'add')")
    while True:
        inp = input("Siz: ")
        if inp.lower() == "quit":
            print("Chat tugadi. Xayr!")
            break
        if inp.lower() == "add":
            add_new_qa()
            continue
        vec = vectorizer.transform([inp])
        pred_idx = model.predict(vec)[0]
        pred_tag = idx_to_tag[pred_idx]
        response = random.choice(responses_dict[pred_tag])
        print("Bot:", response)

if __name__ == "__main__":
    chat()
