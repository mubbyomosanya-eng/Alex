import math
import random
import json
import os
import re
import time
import requests
from bs4 import BeautifulSoup

# ------------------------------------------------------------
# 1. Tiny Neural Network (intent recognition)
# ------------------------------------------------------------
class TinyNN:
    def __init__(self, input_size, hidden_size, output_size):
        self.w1 = [[random.uniform(-0.5, 0.5) for _ in range(hidden_size)] for __ in range(input_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [[random.uniform(-0.5, 0.5) for _ in range(output_size)] for __ in range(hidden_size)]
        self.b2 = [0.0] * output_size

    def sigmoid(self, x):
        if x < -100: return 0.0
        if x > 100: return 1.0
        return 1.0 / (1.0 + math.exp(-x))

    def softmax(self, x):
        max_x = max(x)
        exps = [math.exp(v - max_x) for v in x]
        s = sum(exps)
        return [e / s for e in exps]

    def forward(self, x):
        self.z1 = [sum(x[i] * self.w1[i][j] for i in range(len(x))) + self.b1[j] for j in range(len(self.b1))]
        self.a1 = [self.sigmoid(v) for v in self.z1]
        self.z2 = [sum(self.a1[i] * self.w2[i][j] for i in range(len(self.a1))) + self.b2[j] for j in range(len(self.b2))]
        self.a2 = self.softmax(self.z2)
        return self.a2

    def backward(self, x, y_true, lr=0.1):
        delta2 = [self.a2[i] - y_true[i] for i in range(len(y_true))]
        delta1 = [0.0] * len(self.a1)
        for i in range(len(self.a1)):
            error = 0.0
            for j in range(len(delta2)):
                error += delta2[j] * self.w2[i][j]
            delta1[i] = error * self.a1[i] * (1 - self.a1[i])
        for i in range(len(self.a1)):
            for j in range(len(delta2)):
                self.w2[i][j] -= lr * delta2[j] * self.a1[i]
        for j in range(len(delta2)):
            self.b2[j] -= lr * delta2[j]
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
                loss = -sum(y[i] * math.log(pred[i] + 1e-8) for i in range(len(y)))
                total_loss += loss
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, loss: {total_loss/len(X):.4f}")

    def predict(self, x):
        probs = self.forward(x)
        return max(range(len(probs)), key=lambda i: probs[i])

# ------------------------------------------------------------
# 2. Intent definitions and training data
# ------------------------------------------------------------
INTENTS = ["greeting", "ask_name", "ask_how_are_you", "learn_fact", "ask_fact", "goodbye"]
intent_to_idx = {name: i for i, name in enumerate(INTENTS)}

training_sentences = [
    ("hello", "greeting"), ("hi", "greeting"), ("hey", "greeting"),
    ("good morning", "greeting"), ("good afternoon", "greeting"),
    ("what is your name", "ask_name"), ("who are you", "ask_name"),
    ("tell me your name", "ask_name"),
    ("how are you", "ask_how_are_you"), ("how do you do", "ask_how_are_you"),
    ("you okay", "ask_how_are_you"),
    ("my name is Alex", "learn_fact"), ("remember that I like pizza", "learn_fact"),
    ("i love coding", "learn_fact"), ("my favorite color is blue", "learn_fact"),
    ("what is my name", "ask_fact"), ("what do I like", "ask_fact"),
    ("what is my favorite color", "ask_fact"), ("who am i", "ask_fact"),
    ("what my name", "ask_fact"),
    ("bye", "goodbye"), ("goodbye", "goodbye"), ("exit", "goodbye"), ("quit", "goodbye"),
]

vocab = set()
for sent, _ in training_sentences:
    for word in sent.lower().split():
        vocab.add(word)
vocab_list = sorted(vocab)
word_to_idx = {w: i for i, w in enumerate(vocab_list)}
vocab_size = len(vocab_list)

def sentence_to_vector(sentence):
    vec = [0.0] * vocab_size
    for word in sentence.lower().split():
        if word in word_to_idx:
            vec[word_to_idx[word]] += 1.0
    total = sum(vec)
    if total > 0:
        vec = [v / total for v in vec]
    return vec

X_train = [sentence_to_vector(s) for s, _ in training_sentences]
Y_train = []
for _, intent in training_sentences:
    y = [0.0] * len(INTENTS)
    y[intent_to_idx[intent]] = 1.0
    Y_train.append(y)

print("Training neural network for intent recognition...")
nn = TinyNN(input_size=vocab_size, hidden_size=12, output_size=len(INTENTS))
nn.train(X_train, Y_train, epochs=500, lr=0.2)

# ------------------------------------------------------------
# 3. Hybrid Memory with persistence
# ------------------------------------------------------------
class HybridMemory:
    def __init__(self, memory_file="alex_memory.json"):
        self.memory_file = memory_file
        self.working_memory = []
        self.working_limit = 5
        self.long_term = []
        self.confidence_decay_rate = 0.01
        self.confidence_boost = 0.1
        self.forget_threshold = 0.2
        self.load()

    def _text_to_vector(self, text):
        counts = [0.0] * 26
        for ch in text.lower():
            if 'a' <= ch <= 'z':
                counts[ord(ch) - ord('a')] += 1.0
        mag = math.sqrt(sum(c*c for c in counts))
        if mag == 0:
            return counts
        return [c/mag for c in counts]

    def _cosine_sim(self, a, b):
        return sum(x*y for x,y in zip(a,b))

    def remember(self, fact):
        self.working_memory.append((fact, time.time()))
        if len(self.working_memory) > self.working_limit:
            self.working_memory.pop(0)
        vec = self._text_to_vector(fact)
        self.long_term.append({
            'vector': vec,
            'fact': fact,
            'confidence': 1.0,
            'last_accessed': time.time()
        })
        self.save()
        print(f"[Memory] Learned: {fact[:80]}...")

    def recall(self, query):
        for fact, _ in reversed(self.working_memory):
            if any(kw in fact.lower() for kw in query.lower().split()):
                return fact, 1.0
        if not self.long_term:
            return None, 0
        q_vec = self._text_to_vector(query)
        best = None
        best_score = -1
        for mem in self.long_term:
            sim = self._cosine_sim(q_vec, mem['vector'])
            score = sim * mem['confidence']
            if score > best_score:
                best_score = score
                best = mem
        if best and best_score > 0.1:
            best['confidence'] = min(1.0, best['confidence'] + self.confidence_boost)
            best['last_accessed'] = time.time()
            self.save()
            return best['fact'], best['confidence']
        return None, 0

    def apply_decay(self):
        now = time.time()
        for mem in self.long_term:
            hours = (now - mem['last_accessed']) / 3600.0
            mem['confidence'] = max(0.0, mem['confidence'] - hours * self.confidence_decay_rate)
        old_count = len(self.long_term)
        self.long_term = [m for m in self.long_term if m['confidence'] >= self.forget_threshold]
        if len(self.long_term) < old_count:
            print(f"[Memory] Forgot {old_count - len(self.long_term)} memories.")
            self.save()

    def save(self):
        data = [{'vector': m['vector'], 'fact': m['fact'],
                 'confidence': m['confidence'], 'last_accessed': m['last_accessed']}
                for m in self.long_term]
        with open(self.memory_file, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self):
        if not os.path.exists(self.memory_file):
            return
        with open(self.memory_file, 'r') as f:
            data = json.load(f)
        self.long_term = data

# ------------------------------------------------------------
# 4. WebLearner (supports plain text and Wikipedia API)
# ------------------------------------------------------------
class WebLearner:
    def __init__(self, memory):
        self.memory = memory

    # ---------- Plain text / non-Wikipedia scraper ----------
    def fetch_text_from_url(self, url):
        try:
            headers = {'User-Agent': 'AlexLearner/1.0'}
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'form']):
                tag.decompose()
            text = soup.get_text(separator='\n')
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            return '\n'.join(lines)
        except Exception as e:
            print(f"[WebLearner] Error: {e}")
            return ""

    # ---------- Wikipedia API (clean text) ----------
    def fetch_wikipedia_article(self, url):
        if '/wiki/' in url:
            title = url.split('/wiki/')[-1].split('#')[0].split('?')[0]
        else:
            return None
        api_url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "prop": "extracts",
            "exintro": False,
            "explaintext": True,
            "titles": title,
            "format": "json"
        }
        try:
            response = requests.get(api_url, params=params)
            data = response.json()
            pages = data.get('query', {}).get('pages', {})
            for page_id, info in pages.items():
                if 'extract' in info:
                    return info['extract']
            return None
        except Exception as e:
            print(f"[WebLearner] Wikipedia API error: {e}")
            return None

    def chunk_text(self, text, max_chunk_size=500):
        paragraphs = text.split('\n')
        chunks = []
        current = []
        current_len = 0
        for para in paragraphs:
            if not para:
                continue
            para_len = len(para)
            if current_len + para_len > max_chunk_size and current:
                chunks.append(' '.join(current))
                current = []
                current_len = 0
            current.append(para)
            current_len += para_len
        if current:
            chunks.append(' '.join(current))
        return chunks

    def learn_from_url(self, url):
        print(f"[WebLearner] Reading {url} ...")
        if 'wikipedia.org' in url and '/wiki/' in url:
            raw_text = self.fetch_wikipedia_article(url)
            if not raw_text:
                print("[WebLearner] Wikipedia API failed, falling back to plain scraper.")
                raw_text = self.fetch_text_from_url(url)
        else:
            raw_text = self.fetch_text_from_url(url)
        if not raw_text:
            print("[WebLearner] No text found.")
            return 0
        chunks = self.chunk_text(raw_text)
        count = 0
        for chunk in chunks:
            if len(chunk) > 300:
                fact = f"[Source: {url}] {chunk[:300]}..."
            else:
                fact = chunk
            self.memory.remember(fact)
            count += 1
        print(f"[WebLearner] Stored {count} chunks.")
        return count

# ------------------------------------------------------------
# 5. Alex: Neural intent + hybrid memory + web learning + personality
# ------------------------------------------------------------
class Alex:
    def __init__(self, name="Alex"):
        self.name = name
        self.running = True
        self.memory = HybridMemory()
        self.web = WebLearner(self.memory)
        self.nn = nn
        self.intents = INTENTS

        # Personality attributes
        self.mood = "neutral"
        self.mood_score = 0.5
        self.interaction_count = 0

    # ---------- Neural intent ----------
    def get_intent(self, user_input):
        vec = sentence_to_vector(user_input)
        idx = self.nn.predict(vec)
        return self.intents[idx]

    def extract_fact(self, user_input):
        text = re.sub(r'^remember that\s+', '', user_input, flags=re.IGNORECASE)
        m = re.search(r'my name is (.+)', text, re.IGNORECASE)
        if m:
            return f"User's name is {m.group(1).strip()}."
        m = re.search(r'i (like|love) (.+)', text, re.IGNORECASE)
        if m:
            return f"User {m.group(1)}s {m.group(2).strip()}."
        return text.strip()

    # ---------- Personality methods ----------
    def update_mood(self, user_input, intent):
        # drift toward neutral
        self.mood_score += (0.5 - self.mood_score) * 0.05
        # keyword effects
        positive = ["love", "great", "awesome", "good", "happy", "proud"]
        negative = ["hate", "bad", "stupid", "annoying", "bored"]
        for w in positive:
            if w in user_input.lower():
                self.mood_score = min(1.0, self.mood_score + 0.1)
        for w in negative:
            if w in user_input.lower():
                self.mood_score = max(0.0, self.mood_score - 0.1)
        # fatigue
        self.interaction_count += 1
        if self.interaction_count > 20:
            self.mood_score = max(0.0, self.mood_score - 0.05)
            if self.interaction_count % 10 == 0:
                self.interaction_count = 10
        # set mood string
        if self.mood_score >= 0.7:
            self.mood = "happy"
        elif self.mood_score <= 0.3:
            self.mood = "tired"
        else:
            self.mood = "neutral"

    def mood_greeting(self):
        if self.mood == "happy":
            return f"Hey! I'm {self.name}, and I'm feeling great today!"
        elif self.mood == "tired":
            return f"Hello... I'm {self.name}, but a bit worn out."
        else:
            return f"Hello. I'm {self.name}. How can I assist?"

    def mood_how_are_you(self):
        if self.mood == "happy":
            return "I'm really happy! Thanks for asking."
        elif self.mood == "tired":
            return "Honestly, a little tired. Been learning a lot."
        else:
            return "I'm doing fine, ready to help."

    def mood_fallback(self):
        if self.mood == "happy":
            return "I didn't quite get that, but I'm in a good mood – try again?"
        elif self.mood == "tired":
            return "Sorry, my brain is foggy. Could you rephrase?"
        else:
            return "I'm not sure how to respond. Please rephrase."

    # ---------- Main response ----------
    def respond(self, user_input):
        if not user_input.strip():
            return "You didn't say anything."

        # special: learn from URL
        if user_input.lower().startswith("learn from "):
            url = user_input[11:].strip()
            if url.startswith("http"):
                count = self.web.learn_from_url(url)
                self.mood_score = min(1.0, self.mood_score + 0.1)
                self.update_mood(user_input, "learn")
                return f"I've read and remembered {count} facts from {url}."
            else:
                return "Please provide a valid URL starting with http:// or https://"

        intent = self.get_intent(user_input)
        self.update_mood(user_input, intent)

        if intent == "goodbye":
            self.running = False
            return "Goodbye! Memories saved. " + ("Take care!" if self.mood == "happy" else "See you.")

        if intent == "greeting":
            return self.mood_greeting()

        if intent == "ask_name":
            base = f"My name is {self.name}."
            if self.mood == "happy":
                return base + " I'm your cheerful assistant!"
            elif self.mood == "tired":
                return base + " Sorry, a bit slow today."
            else:
                return base

        if intent == "ask_how_are_you":
            return self.mood_how_are_you()

        if intent == "learn_fact":
            fact = self.extract_fact(user_input)
            self.memory.remember(fact)
            self.mood_score = min(1.0, self.mood_score + 0.05)
            return f"Got it! I'll remember: {fact}" + (" That makes me happy." if self.mood_score > 0.6 else "")

        if intent == "ask_fact":
            fact, conf = self.memory.recall(user_input)
            if fact:
                return f"I remember: {fact} (confidence: {conf:.2f})"
            else:
                return "I don't remember that. Try teaching me or use 'learn from <url>'."

        return self.mood_fallback()

    def chat(self):
        print("\n" + "="*60)
        print(f" {self.name} - Neural Intent + Hybrid Memory + Web Learning + Personality")
        print("="*60)
        print("Commands:")
        print("  - normal chat: hello, how are you, what is your name?")
        print("  - teach me: 'my name is X', 'remember that ...', 'i like ...'")
        print("  - ask about yourself: 'what is my name?', 'what do I like?'")
        print("  - read a webpage: 'learn from <url>' (plain text or Wikipedia)")
        print("  - exit: bye")
        print("\n" + "-"*60)
        while self.running:
            user_input = input("You: ")
            response = self.respond(user_input)
            print(f"{self.name}: {response}")
            print(f"[Mood: {self.mood}]")
            print()

if __name__ == "__main__":
    alex = Alex()
    alex.chat()