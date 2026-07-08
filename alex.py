import math
import re
import time
import random
import json
import os

class Alex:
    def __init__(self, name="Alex", memory_file="alex_memory.json"):
        self.name = name
        self.running = True
        self.memory_file = memory_file

        # ---------- Memory Structures ----------
        self.working_memory = []          # (fact, timestamp)
        self.working_memory_limit = 5
        self.long_term_memory = []        # list of dicts: {vector, fact, confidence, last_accessed}

        # Decay settings (StageMem style)
        self.confidence_decay_rate = 0.01
        self.confidence_boost_on_recall = 0.1
        self.forget_threshold = 0.2
        self.interaction_count = 0

        # ---------- Phase 1: Rule‑based responses ----------
        self.rules = [
            (r"hi|hello|hey|sup", self.greet),
            (r"what.*name|who are you", self.tell_name),
            (r"how are you", self.how_are_you),
            (r"(\d+)\+(\d+)", self.add_numbers),
            (r"made with", self.made_with),
            (r"bye|goodbye|exit|quit", self.goodbye),
        ]

        # Load existing memory if file exists
        self.load_memory()

    # ---------- Vector Utilities (from scratch) ----------
    def _text_to_vector(self, text):
        """Convert text to normalized letter‑frequency vector (26‑dim)."""
        counts = [0.0] * 26
        for ch in text.lower():
            if 'a' <= ch <= 'z':
                counts[ord(ch) - ord('a')] += 1.0
        mag = math.sqrt(sum(c*c for c in counts))
        if mag == 0:
            return counts
        return [c/mag for c in counts]

    def _cosine_similarity(self, vecA, vecB):
        return sum(a*b for a,b in zip(vecA, vecB))

    # ---------- Memory Persistence ----------
    def save_memory(self):
        """Save long‑term memory to JSON file."""
        data = []
        for mem in self.long_term_memory:
            data.append({
                'vector': mem['vector'],
                'fact': mem['fact'],
                'confidence': mem['confidence'],
                'last_accessed': mem['last_accessed']
            })
        with open(self.memory_file, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[MEMORY] Saved {len(data)} memories to {self.memory_file}")

    def load_memory(self):
        """Load long‑term memory from JSON file if it exists."""
        if not os.path.exists(self.memory_file):
            print("[MEMORY] No existing memory file. Starting fresh.")
            return
        try:
            with open(self.memory_file, 'r') as f:
                data = json.load(f)
            self.long_term_memory = data
            print(f"[MEMORY] Loaded {len(self.long_term_memory)} memories from {self.memory_file}")
        except Exception as e:
            print(f"[MEMORY] Error loading memory: {e}")

    # ---------- Memory Operations ----------
    def _add_to_working_memory(self, fact):
        timestamp = time.time()
        self.working_memory.append((fact, timestamp))
        if len(self.working_memory) > self.working_memory_limit:
            self.working_memory.pop(0)

    def _add_to_long_term(self, fact, confidence=1.0):
        vec = self._text_to_vector(fact)
        self.long_term_memory.append({
            'vector': vec,
            'fact': fact,
            'confidence': confidence,
            'last_accessed': time.time()
        })
        self.save_memory()   # save immediately

    def remember(self, fact, add_to_working=True):
        if add_to_working:
            self._add_to_working_memory(fact)
        self._add_to_long_term(fact, confidence=1.0)

    def recall(self, query, use_working_first=True):
        """Return (fact, confidence, source) or (None,0,None)."""
        if use_working_first:
            for fact, ts in reversed(self.working_memory):
                if any(kw in fact.lower() for kw in query.lower().split()):
                    return fact, 1.0, "working_memory"

        if not self.long_term_memory:
            return None, 0, None

        q_vec = self._text_to_vector(query)
        best_match = None
        best_score = -1.0

        for mem in self.long_term_memory:
            sim = self._cosine_similarity(q_vec, mem['vector'])
            score = sim * mem['confidence']
            if score > best_score:
                best_score = score
                best_match = mem

        if best_match and best_score > 0.1:
            best_match['confidence'] = min(1.0, best_match['confidence'] + self.confidence_boost_on_recall)
            best_match['last_accessed'] = time.time()
            self.save_memory()
            return best_match['fact'], best_match['confidence'], "long_term"

        return None, 0, None

    def apply_decay(self):
        now = time.time()
        for mem in self.long_term_memory:
            hours_since = (now - mem['last_accessed']) / 3600.0
            decay = hours_since * self.confidence_decay_rate
            mem['confidence'] = max(0.0, mem['confidence'] - decay)

        before = len(self.long_term_memory)
        self.long_term_memory = [m for m in self.long_term_memory if m['confidence'] >= self.forget_threshold]
        if len(self.long_term_memory) < before:
            print(f"[MEMORY] Forgotten {before - len(self.long_term_memory)} low‑confidence memories.")
            self.save_memory()

    # ---------- Learning Triggers (regex‑based but you can expand) ----------
    def learn_from_input(self, user_input):
        patterns = [
            (r"my name is (\w+)", lambda m: f"User's name is {m.group(1)}."),
            (r"remember that (.+)", lambda m: m.group(1).strip()),
            (r"i (like|love) (.+)", lambda m: f"User {m.group(1)}s {m.group(2).strip()}."),
            (r"my favorite (\w+) is (.+)", lambda m: f"User's favorite {m.group(1)} is {m.group(2).strip()}."),
            (r"i hate (.+)", lambda m: f"User hates {m.group(1).strip()}."),
        ]
        for pat, maker in patterns:
            m = re.search(pat, user_input, re.IGNORECASE)
            if m:
                fact = maker(m)
                self.remember(fact)
                return f"Got it: {fact}"
        return None

    def handle_recall(self, user_input):
        recall_triggers = [
            r"what (?:is|are|do you know about|do you remember) (.+)",
            r"tell me about (.+)",
            r"what is my name",
            r"what do i (?:like|love|hate)",
        ]
        for pat in recall_triggers:
            m = re.search(pat, user_input, re.IGNORECASE)
            if m:
                query = m.group(1) if m.lastindex else user_input
                fact, conf, src = self.recall(query)
                if fact:
                    return f"I remember: {fact} (confidence: {conf:.2f})"
                else:
                    return "I don't remember anything about that. Tell me something like 'remember that ...'"
        return None

    # ---------- Phase 1 Handlers ----------
    def greet(self, match):
        return f"Hello! I'm {self.name}."

    def tell_name(self, match):
        return f"My name is {self.name}. I'm your personal assistant."

    def how_are_you(self, match):
        return "I'm doing great! Ready to help."

    def add_numbers(self, match):
        a = int(match.group(1))
        b = int(match.group(2))
        return f"{a} + {b} = {a + b}"

    def made_with(self, match):
        return "I'm built with Python, using hybrid memory (ChatGPT+RAG+MemGPT+StageMem) and persistence."

    def goodbye(self, match):
        self.running = False
        self.save_memory()
        return "Goodbye! I've saved my memories."

    def fallback(self, message):
        return f"I don't understand that yet. I'm still learning! (You said: {message})"

    # ---------- Main Response ----------
    def respond(self, user_input):
        self.interaction_count += 1
        if self.interaction_count % 10 == 0:
            self.apply_decay()

        # Try to learn a fact
        learn_resp = self.learn_from_input(user_input)
        if learn_resp:
            return learn_resp

        # Try to recall a fact
        recall_resp = self.handle_recall(user_input)
        if recall_resp:
            return recall_resp

        # Match against rule‑based intents
        user_lower = user_input.lower().strip()
        for pattern, handler in self.rules:
            if re.search(pattern, user_lower):
                return handler(None)

        return self.fallback(user_input)

    def chat(self):
        print("\n" + "="*60)
        print(f" {self.name} - Complete Assistant (Level 1 + Level 2 + Persistence)")
        print("="*60)
        print("You can:")
        print("  - Chat normally (hello, how are you, 5+3, etc.)")
        print("  - Teach me: 'my name is Mubarak', 'remember that I like pizza'")
        print("  - Ask me: 'what is my name?', 'what do I like?'")
        print("  - Type 'bye' to save and exit")
        print()
        while self.running:
            user_input = input("You: ")
            response = self.respond(user_input)
            print(f"{self.name}: {response}\n")

if __name__ == "__main__":
    alex = Alex()
    alex.chat()