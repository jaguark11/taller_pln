import numpy as np
from sentence_transformers import SentenceTransformer, util

embedder = SentenceTransformer('all-MiniLM-L6-v2')

def extract_ner(doc):
    entities = [{'entidad': ent.text, 'tipo': ent.label_} for ent in doc.ents]
    freq_map = {}
    for e in entities:
        key = (e['entidad'], e['tipo'])
        freq_map[key] = freq_map.get(key, 0) + 1
    sorted_ents = sorted(freq_map.items(), key=lambda x: (-x[1], x[0][0]))
    return [{'entidad': k[0], 'tipo': k[1], 'frecuencia': v} for k, v in sorted_ents]

def get_top_sentences(sentences):
    if not sentences: return [], None
    embeddings = embedder.encode(sentences)
    mean_vector = embeddings.mean(axis=0)
    similarities = util.cos_sim(mean_vector, embeddings)[0].numpy()
    sim_index_pairs = [(-sim, idx) for idx, sim in enumerate(similarities)]
    sim_index_pairs.sort()
    top_3_idx = [idx for _, idx in sim_index_pairs[:3]]
    return [sentences[i] for i in top_3_idx], embeddings
