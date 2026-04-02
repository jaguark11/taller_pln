import re
from datetime import datetime, timezone
from sentence_transformers import util

class Bot:
    def __init__(self, sentences, sentence_embeddings, markov_model, embedder):
        self.sentences = sentences
        self.embeddings = sentence_embeddings
        self.markov = markov_model
        self.embedder = embedder
        self.history = []

    def _analyze_intent(self, user_input):
        text = user_input.lower()
        if re.search(r'\b(hola|saludos|buenas)\b', text): return 'saludo'
        if re.search(r'\b(adiós|salir|chao)\b', text): return 'despedida'
        if '?' in text or re.search(r'\b(qué|cómo|cuándo|por qué|dónde)\b', text): return 'pregunta'
        if re.search(r'\b(creo|opino|parece|pienso)\b', text): return 'opinión'
        if len(text.split()) > 10: return 'petición compleja'
        return 'general'

    def respond(self, user_input):
        intent = self._analyze_intent(user_input)
        timestamp = datetime.now(timezone.utc).isoformat()
        
        self.history.append({'time': timestamp, 'user': user_input, 'intent': intent})
        if len(self.history) > 3: self.history.pop(0)

        if intent == 'despedida': return 'Hasta entonces. Mantén la disciplina.'

        user_emb = self.embedder.encode(user_input)
        sims = util.cos_sim(user_emb, self.embeddings)[0].numpy()
        
        best_match = sorted([(-sim, idx) for idx, sim in enumerate(sims)])[0]
        max_sim = -best_match[0]
        best_idx = best_match[1]

        if max_sim >= 0.30:
            return f'[{intent.upper()}] Basado en el texto: {self.sentences[best_idx]}'
        else:
            gen = self.markov.generate_valid_sentence()
            return f'[{intent.upper()}] Generado: {gen}'
