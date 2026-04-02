import nltk
from collections import Counter

def calculate_stats(doc, original_sentences):
    tokens = [t.text for t in doc if not t.is_stop and not t.is_punct and t.text.strip()]
    if not tokens: return {}
    
    freq_dist = Counter(tokens)
    top_20 = sorted(freq_dist.items(), key=lambda x: (-x[1], x[0]))[:20]
    
    avg_word_len = sum(len(t) for t in tokens) / len(tokens)
    avg_sentence_len = len(tokens) / len(original_sentences) if original_sentences else 0
    ttr = len(set(tokens)) / len(tokens)
    bigrams = list(nltk.ngrams(tokens, 2))
    
    return {
        'top_20': top_20,
        'avg_word_len': avg_word_len,
        'avg_sentence_len': avg_sentence_len,
        'ttr': ttr,
        'bigrams_sample': bigrams[:5]
    }
