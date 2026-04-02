import re
import spacy

nlp = spacy.load('es_core_news_md')

def deep_clean(raw_text):
    text = raw_text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-záéíóúñü \n]', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def lemmatize_and_remove_stopwords(clean_text):
    doc = nlp(clean_text)
    lemmas = [t.lemma_ for t in doc if not t.is_stop and not t.is_punct and t.text.strip()]
    return ' '.join(lemmas), doc
