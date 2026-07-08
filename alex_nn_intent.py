import math
import random
import json
import os

# ------------------------------------------------------------
# 1. Neural Network from scratch (no numpy)
# ------------------------------------------------------------
class TinyNN:
    def __init__(self, input_size, hidden_size, output_size):
        # Xavier-like initialization
        self.w1 = [[random.uniform(-0.5, 0.5) for _ in range(hidden_size)] for __ in range(input_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [[random.uniform(-0.5, 0.5) for _ in range(output_size)] for __ in range(hidden_size)]
        self.b2 = [0.0] * output_size

    def sigmoid(self, x):
        # Clamp to avoid overflow
        if x < -100: return 0.0
        if x > 100: return 1.0
        return 1.0 / (1.0 + math.exp(-x))

    def softmax(self, x):
        max_x = max(x)
        exps = [math.exp(v - max_x) for v in x]
        s = sum(exps)
        return [e / s for e in exps]

    def forward(self, x):
        # x is list of floats (input vector)
        # Hidden layer
        self.z1 = [sum(x[i] * self.w1[i][j] for i in range(len(x))) + self.b1[j] for j in range(len(self.b1))]
        self.a1 = [self.sigmoid(v) for v in self.z1]
        # Output layer
        self.z2 = [sum(self.a1[i] * self.w2[i][j] for i in range(len(self.a1))) + self.b2[j] for j in range(len(self.b2))]
        self.a2 = self.softmax(self.z2)
        return self.a2

    def backward(self, x, y_true, lr=0.1):
        # y_true is one-hot list
        # Output error
        delta2 = [self.a2[i] - y_true[i] for i in range(len(y_true))]
        # Hidden error
        delta1 = [0.0] * len(self.a1)
        for i in range(len(self.a1)):
            error = 0.0
            for j in range(len(delta2)):
                error += delta2[j] * self.w2[i][j]
            delta1[i] = error * self.a1[i] * (1 - self.a1[i])
        # Update w2, b2
        for i in range(len(self.a1)):
            for j in range(len(delta2)):
                self.w2[i][j] -= lr * delta2[j] * self.a1[i]
        for j in range(len(delta2)):
            self.b2[j] -= lr * delta2[j]
        # Update w1, b1
        for i in range(len(x)):
            for j in range(len(delta1)):
                self.w1[i][j] -= lr * delta1[j] * x[i]
        for j in range(len(delta1)):
            self.b1[j] -= lr * delta1[j]

    def train(self, X, Y, epochs=500, lr=0.1):
        for epoch in range(epochs):
            total_loss = 0.0
            for x, y in zip(X, Y):
                pred = self.forward(x)
                self.backward(x, y, lr)
                # cross-entropy loss
                loss = -sum(y[i] * math.log(pred[i] + 1e-8) for i in range(len(y)))
                total_loss += loss
            if epoch % 100 == 0:
                avg_loss = total_loss / len(X)
                print(f"Epoch {epoch}, loss: {avg_loss:.4f}")

    def predict(self, x):
        probs = self.forward(x)
        # return intent index with highest probability
        return max(range(len(probs)), key=lambda i: probs[i])

# ------------------------------------------------------------
# 2. Intent definitions and training data
# ------------------------------------------------------------
intents = ["greeting", "ask_name", "ask_how_are_you", "learn_fact", "ask_fact"]
intent_to_idx = {name: i for i, name in enumerate(intents)}

training_sentences = [
    # Greetings
    ("hello", "greeting"),
    ("hi", "greeting"),
    ("hey", "greeting"),
    ("good morning", "greeting"),
    ("good afternoon", "greeting"),
    # Ask name
    ("what is your name", "ask_name"),
    ("who are you", "ask_name"),
    ("tell me your name", "ask_name"),
    # How are you
    ("how are you", "ask_how_are_you"),
    ("how do you do", "ask_how_are_you"),
    ("you okay", "ask_how_are_you"),
    # Learn fact (remember something)
    ("my name is Alex", "learn_fact"),
    ("remember that I like pizza", "learn_fact"),
    ("i love coding", "learn_fact"),
    ("my favorite color is blue", "learn_fact"),
    # Ask fact (recall)
    ("what is my name", "ask_fact"),
    ("what do I like", "ask_fact"),
    ("what is my favorite color", "ask_fact"),
]

# Build vocabulary
vocab = set()
for sent, _ in training_sentences:
    for word in sent.lower().split():
        vocab.add(word)
vocab_list = sorted(vocab)
word_to_idx = {w: i for i, w in enumerate(vocab_list)}
vocab_size = len(vocab_list)
print(f"Vocabulary size: {vocab_size}")
print(f"Words: {vocab_list}\n")

def sentence_to_vector(sentence):
    vec = [0.0] * vocab_size
    for word in sentence.lower().split():
        if word in word_to_idx:
            vec[word_to_idx[word]] += 1.0
    # Normalize (optional)
    total = sum(vec)
    if total > 0:
        vec = [v / total for v in vec]
    return vec

# Prepare training vectors and one-hot labels
X_train = []
Y_train = []
for sent, intent in training_sentences:
    X_train.append(sentence_to_vector(sent))
    y = [0.0] * len(intents)
    y[intent_to_idx[intent]] = 1.0
    Y_train.append(y)

# Create neural network: input = vocab_size, hidden = 12, output = number of intents
nn = TinyNN(input_size=vocab_size, hidden_size=12, output_size=len(intents))

# Train the network
print("Training neural network...")
nn.train(X_train, Y_train, epochs=500, lr=0.2)

# Test on some new sentences
test_sentences = [
    "hey there",
    "what's your name",
    "how are you doing",
    "remember I like coffee",
    "what do I remember",
    "good evening",
]
print("\nTesting:")
for sent in test_sentences:
    vec = sentence_to_vector(sent)
    pred_idx = nn.predict(vec)
    print(f"'{sent}' -> {intents[pred_idx]}")

# ------------------------------------------------------------
# 3. Integrate into Alex (replace regex rules with NN)
# ------------------------------------------------------------
class AlexNN:
    def __init__(self, nn, intents, word_to_idx, vocab_size):
        self.nn = nn
        self.intents = intents
        self.word_to_idx = word_to_idx
        self.vocab_size = vocab_size
        self.running = True

    def sentence_to_vector(self, sentence):
        vec = [0.0] * self.vocab_size
        for word in sentence.lower().split():
            if word in self.word_to_idx:
                vec[self.word_to_idx[word]] += 1.0
        total = sum(vec)
        if total > 0:
            vec = [v / total for v in vec]
        return vec

    def get_intent(self, user_input):
        vec = self.sentence_to_vector(user_input)
        idx = self.nn.predict(vec)
        return self.intents[idx]

    def respond(self, user_input):
        intent = self.get_intent(user_input)
        # For now, just respond based on intent (you can add memory here)
        if intent == "greeting":
            return "Hello! I'm Alex (powered by a tiny neural network)."
        elif intent == "ask_name":
            return "My name is Alex, your personal AI built from scratch."
        elif intent == "ask_how_are_you":
            return "I'm functioning perfectly, thanks for asking!"
        elif intent == "learn_fact":
            return "I'll remember that! (Learning fact... eventually)"
        elif intent == "ask_fact":
            return "Let me search my memory... (fact retrieval coming soon)"
        else:
            return "I don't understand yet. Please rephrase."

    def chat(self):
        print("\n===== Alex with Tiny Neural Network Intent Recognizer =====")
        print("Type 'bye' to exit.\n")
        while self.running:
            user_input = input("You: ")
            if user_input.lower() in ("bye", "exit", "quit"):
                print("Alex: Goodbye!")
                break
            response = self.respond(user_input)
            print(f"Alex: {response}\n")

if __name__ == "__main__":
    alex_nn = AlexNN(nn, intents, word_to_idx, vocab_size)
    alex_nn.chat()