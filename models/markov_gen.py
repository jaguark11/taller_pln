import markovify

class ThematicMarkov:
    def __init__(self, text, valid_entities):
        self.model = markovify.Text(text)
        self.entities = valid_entities
        self.generated_history = set()

    def generate_valid_sentence(self):
        attempts = 0
        while attempts < 100:
            sentence = self.model.make_sentence()
            if sentence and 30 < len(sentence) < 140:
                if sentence not in self.generated_history:
                    if not self.entities or any(e.lower() in sentence.lower() for e in self.entities):
                        self.generated_history.add(sentence)
                        return sentence
            attempts += 1
        return 'El modelo requiere más datos para inferir una respuesta coherente.'
