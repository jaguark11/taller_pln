import os
import spacy
from nlp.clean import deep_clean, lemmatize_and_remove_stopwords
from nlp.tokenize import calculate_stats
from nlp.semantics import extract_ner, get_top_sentences, embedder
from models.markov_gen import ThematicMarkov
from bot.chatbot import Bot

SEED_TEXT = '''El universo es transformación; la vida es opinión. En el desarrollo de sistemas, la entropía es una fuerza constante que amenaza la estabilidad del código. Un ingeniero no debe lamentarse por los errores en tiempo de ejecución de un servidor en AWS, sino anticiparse a ellos mediante arquitecturas resilientes. La resiliencia no es la ausencia de fallos en Kubernetes, sino la capacidad de recuperación automática.
Marco Aurelio entendía que el control total es una ilusión. De manera análoga, en los sistemas distribuidos, la consistencia eventual nos enseña que la verdad absoluta de los datos tarda en propagarse. No podemos exigir sincronía inmediata en bases de datos a gran escala, pero podemos diseñar mecanismos de compensación. La frustración nace de esperar un comportamiento síncrono en un mundo inherentemente asíncrono.
Roma no se construyó en un día, y un monolito no se migra a microservicios en una semana. La paciencia y la iteración son virtudes fundamentales. Los despliegues continuos mediante pipelines CI/CD permiten que el progreso sea constante y medible. Cada commit es una pequeña victoria contra el caos, una afirmación de la voluntad humana sobre la máquina.
La observabilidad es la percepción estoica aplicada al software. Logs, métricas y trazas distribuidas son los sentidos del sistema. Sin ellos, operamos a ciegas, reaccionando emocionalmente a las caídas del sistema en lugar de investigar la causa raíz con frialdad y objetividad. Prometheus y Grafana no son simples herramientas, son instrumentos de claridad mental.
Finalmente, la verdadera maestría técnica reside en la humildad. Aceptar que el código legado escrito ayer por nosotros mismos es imperfecto es el primer paso hacia la refactorización. La deuda técnica es un peso que debemos cargar y reducir metódicamente, sin buscar excusas ni culpables, asumiendo la responsabilidad total de nuestra obra en producción.'''

def seed_data():
    os.makedirs('data', exist_ok=True)
    if not os.path.exists('data/texto_base.txt'):
        with open('data/texto_base.txt', 'w', encoding='utf-8') as f:
            f.write(SEED_TEXT)

def run_pipeline():
    seed_data()
    nlp_model = spacy.load('es_core_news_md')
    
    with open('data/texto_base.txt', 'r', encoding='utf-8') as f:
        raw_text = f.read()

    print('--- FASE 1: PREPROCESAMIENTO ---')
    clean_text = deep_clean(raw_text)
    lemmas, doc = lemmatize_and_remove_stopwords(clean_text)
    print(f'Original (100 char): {raw_text[:100]}...')
    print(f'Limpio (100 char): {clean_text[:100]}...')
    print(f'Tokens iniciales: {len(raw_text.split())} | Tokens finales: {len(lemmas.split())}')

    print('\n--- FASE 2: ESTADÍSTICAS ---')
    original_sentences = [str(s) for s in nlp_model(raw_text).sents]
    stats = calculate_stats(doc, original_sentences)
    print(f'TTR: {stats["ttr"]:.2f}')
    print(f'Top 5 palabras: {stats["top_20"][:5]}')

    print('\n--- FASE 3: SEMÁNTICA (NER) ---')
    entities = extract_ner(doc)
    for e in entities[:5]:
        print(f'{e["entidad"]} ({e["tipo"]}): {e["frecuencia"]}')

    print('\n--- FASE 4: EMBEDDINGS ---')
    top_3, embeddings = get_top_sentences(original_sentences)
    for i, s in enumerate(top_3):
        print(f'{i+1}. {s.strip()}')

    print('\n--- FASE 5 & 6: MODELO Y CHATBOT ---')
    entity_names = [e['entidad'] for e in entities if e['tipo'] in ['PER', 'ORG', 'LOC']]
    markov = ThematicMarkov(clean_text, entity_names)
    bot = Bot(original_sentences, embeddings, markov, embedder)

    while True:
        user = input('\nTú (escribe "salir"): ')
        if user.lower() == 'salir':
            print('Bot:', bot.respond(user))
            break
        print('Bot:', bot.respond(user))

if __name__ == '__main__':
    run_pipeline()
