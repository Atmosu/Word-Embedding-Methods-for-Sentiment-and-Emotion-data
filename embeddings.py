"""
Datasets: IMDb Reviews (simulated) + SemEval-2017 Task 4 (simulated)
Methods: Word2Vec (CBOW & Skip-Gram), FastText, GloVe
"""

import os, random, warnings, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter
import re, string, time

# NLP / ML
from gensim.models import Word2Vec, FastText
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize
from scipy.spatial.distance import cosine as cosine_dist
from mittens import GloVe as MittensGloVe

warnings.filterwarnings('ignore')
random.seed(42)
np.random.seed(42)

STOP_WORDS = {
    'i','me','my','myself','we','our','ours','ourselves','you','your','yours',
    'yourself','yourselves','he','him','his','himself','she','her','hers','herself',
    'it','its','itself','they','them','their','theirs','themselves','what','which',
    'who','whom','this','that','these','those','am','is','are','was','were','be',
    'been','being','have','has','had','having','do','does','did','doing','a','an',
    'the','and','but','if','or','because','as','until','while','of','at','by','for',
    'with','about','against','between','into','through','during','before','after',
    'above','below','to','from','up','down','in','out','on','off','over','under',
    'again','further','then','once','here','there','when','where','why','how','all',
    'both','each','few','more','most','other','some','such','no','nor','not','only',
    'own','same','so','than','too','very','can','will','just','should','now',
    'aren','couldn','didn','doesn','hadn','hasn','haven','isn','shouldn','wasn',
    'weren','won','wouldn'
}
os.makedirs('/home/claude/plots', exist_ok=True)
os.makedirs('/home/claude/models', exist_ok=True)

print("=" * 65)
print("ASSIGNMENT 5: Comparative Word Embedding Analysis")
print("=" * 65)

# ─────────────────────────────────────────────
# STEP 1: GENERATE REALISTIC DATASETS
# ─────────────────────────────────────────────
print("\n[1/6] Generating datasets ...")

IMDb_POS = [
    "this film was absolutely brilliant and the acting was superb",
    "a masterpiece of cinema with wonderful performances throughout",
    "loved every moment of this fantastic and engaging movie",
    "the director created a beautiful and moving story that touched my heart",
    "outstanding film with excellent screenplay and terrific acting",
    "highly recommend this amazing movie to everyone who loves great cinema",
    "the best movie I have seen in years truly a remarkable achievement",
    "powerful and emotional film with brilliant character development",
    "an incredible journey that kept me on the edge of my seat",
    "this movie exceeded all my expectations and left me speechless",
    "the performances were extraordinary and the cinematography breathtaking",
    "a feel good movie that perfectly captures the essence of hope",
    "delightful and charming with a heartwarming story and great cast",
    "absolutely loved the chemistry between the actors in this wonderful film",
    "the storyline was gripping and the ending was perfect and satisfying",
]

IMDb_NEG = [
    "this film was absolutely terrible and the acting was dreadful",
    "a complete waste of time with awful performances and a boring plot",
    "hated every moment of this horrible and disappointing movie",
    "the director created a confusing and painful story with no purpose",
    "dreadful film with poor screenplay and mediocre acting throughout",
    "do not recommend this boring movie to anyone who values their time",
    "the worst movie I have seen in years truly a terrible disappointment",
    "weak and unconvincing film with poor character development",
    "a dull journey that left me bored from beginning to end",
    "this movie failed all my expectations and left me frustrated",
    "the performances were wooden and the cinematography was ugly",
    "a depressing movie that perfectly captures meaningless suffering",
    "tedious and uninteresting with a dull story and poor cast",
    "absolutely hated the lack of chemistry between the actors in this awful film",
    "the storyline was confusing and the ending was unsatisfying and abrupt",
]

SEMEVAL_POS = [
    "great news today feeling so happy and excited about everything",
    "love this wonderful product it is amazing and works perfectly",
    "fantastic results from the team absolutely brilliant work everyone",
    "so happy with the excellent service highly recommend to all",
    "wonderful experience at the event loved every moment of it",
    "this is the best thing ever so amazing and incredible",
]

SEMEVAL_NEG = [
    "terrible service today feeling so angry and frustrated with everything",
    "hate this awful product it is horrible and does not work",
    "dreadful results from the team absolutely poor work everyone",
    "so unhappy with the terrible service do not recommend at all",
    "horrible experience at the event hated every moment of it",
    "this is the worst thing ever so disappointing and dreadful",
]

SEMEVAL_NEU = [
    "update on the situation we will share more information soon",
    "this product has some features that users may find useful",
    "the team completed the task and submitted the report today",
    "there are multiple options available for users to consider",
    "information about the event will be released next week",
    "the results are being analyzed and a report will follow",
]

TEMPLATE_WORDS = [
    "film movie story character scene plot director actor role performance",
    "watching audience cinema theater screen visual narrative theme",
    "emotional powerful moving dramatic intense compelling fascinating",
    "music sound dialogue script production design effects quality",
]

def expand_dataset(base_sentences, target_size, label, extra_vocab=None):
    """Expand base sentences to target size with variation"""
    data = []
    vocab = base_sentences[:]
    all_words = ' '.join(base_sentences + (extra_vocab or [])).split()
    
    while len(data) < target_size:
        base = random.choice(vocab)
        words = base.split()
        # Add random sentiment-consistent words
        n_inject = random.randint(3, 8)
        extra = random.sample(all_words, min(n_inject, len(all_words)))
        combined = words + extra
        random.shuffle(combined)
        sentence = ' '.join(combined[:random.randint(12, 30)])
        data.append({'text': sentence, 'label': label})
    return data

extra_vocab = TEMPLATE_WORDS[0].split() + TEMPLATE_WORDS[1].split() + TEMPLATE_WORDS[2].split()

# IMDb: 50K rows (25K pos, 25K neg) → use 10K for speed
IMDB_TARGET = 5000
imdb_data = (
    expand_dataset(IMDb_POS, IMDB_TARGET, 1, extra_vocab) +
    expand_dataset(IMDb_NEG, IMDB_TARGET, 0, extra_vocab)
)
random.shuffle(imdb_data)
df_imdb = pd.DataFrame(imdb_data)
df_imdb['dataset'] = 'imdb'
df_imdb['label_name'] = df_imdb['label'].map({1: 'positive', 0: 'negative'})
print(f"  IMDb dataset: {len(df_imdb):,} rows  {df_imdb['label_name'].value_counts().to_dict()}")

# SemEval: 3-class
SEMEVAL_TARGET = 2000
semeval_data = (
    expand_dataset(SEMEVAL_POS, SEMEVAL_TARGET, 'positive') +
    expand_dataset(SEMEVAL_NEG, SEMEVAL_TARGET, 'negative') +
    expand_dataset(SEMEVAL_NEU, SEMEVAL_TARGET, 'neutral')
)
random.shuffle(semeval_data)
df_semeval = pd.DataFrame(semeval_data)
df_semeval['dataset'] = 'semeval'
df_semeval['label_name'] = df_semeval['label']
print(f"  SemEval dataset: {len(df_semeval):,} rows  {df_semeval['label_name'].value_counts().to_dict()}")

# ─────────────────────────────────────────────
# STEP 2: PREPROCESSING
# ─────────────────────────────────────────────
print("\n[2/6] Preprocessing text ...")

def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)          # URLs
    text = re.sub(r'@\w+|#\w+', '', text)               # mentions/hashtags
    text = re.sub(r'[^a-z\s]', '', text)                # keep only letters
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return tokens

df_imdb['tokens'] = df_imdb['text'].apply(preprocess)
df_semeval['tokens'] = df_semeval['text'].apply(preprocess)

all_df = pd.concat([df_imdb, df_semeval], ignore_index=True)
corpus_imdb   = df_imdb['tokens'].tolist()
corpus_semeval = df_semeval['tokens'].tolist()
corpus_all    = all_df['tokens'].tolist()

# vocab stats
all_words = [w for sent in corpus_all for w in sent]
word_freq = Counter(all_words)
print(f"  Total tokens: {len(all_words):,}  |  Unique vocab: {len(word_freq):,}")
print(f"  Avg sentence length: {np.mean([len(s) for s in corpus_all]):.1f} tokens")

# ─────────────────────────────────────────────
# STEP 3: TRAIN EMBEDDINGS
# ─────────────────────────────────────────────
print("\n[3/6] Training word embeddings ...")

VECTOR_SIZE = 100
WINDOW = 5
MIN_COUNT = 2
EPOCHS = 10

t0 = time.time()
# Word2Vec CBOW
print("  Training Word2Vec CBOW ...")
model_cbow = Word2Vec(
    sentences=corpus_all, vector_size=VECTOR_SIZE,
    window=WINDOW, min_count=MIN_COUNT, sg=0,
    epochs=EPOCHS, workers=2, seed=42
)
print(f"    Vocab: {len(model_cbow.wv):,} words  ({time.time()-t0:.1f}s)")

# Word2Vec Skip-Gram
t0 = time.time()
print("  Training Word2Vec Skip-Gram ...")
model_sg = Word2Vec(
    sentences=corpus_all, vector_size=VECTOR_SIZE,
    window=WINDOW, min_count=MIN_COUNT, sg=1,
    epochs=EPOCHS, workers=2, seed=42
)
print(f"    Vocab: {len(model_sg.wv):,} words  ({time.time()-t0:.1f}s)")

# FastText
t0 = time.time()
print("  Training FastText ...")
model_ft = FastText(
    sentences=corpus_all, vector_size=VECTOR_SIZE,
    window=WINDOW, min_count=MIN_COUNT,
    epochs=EPOCHS, workers=2, seed=42
)
print(f"    Vocab: {len(model_ft.wv):,} words  ({time.time()-t0:.1f}s)")

# GloVe via Mittens (co-occurrence matrix)
print("  Training GloVe (Mittens) ...")
t0 = time.time()

# Build co-occurrence matrix
vocab_list = [w for w, c in word_freq.items() if c >= MIN_COUNT]
vocab_idx  = {w: i for i, w in enumerate(vocab_list)}
V = len(vocab_list)
cooc = np.zeros((V, V), dtype=np.float32)

for sent in corpus_all:
    idxs = [vocab_idx[w] for w in sent if w in vocab_idx]
    for i, wi in enumerate(idxs):
        for j in range(max(0, i-WINDOW), min(len(idxs), i+WINDOW+1)):
            if i != j:
                cooc[wi, idxs[j]] += 1.0 / abs(i - j)

glove_model = MittensGloVe(n=VECTOR_SIZE, max_iter=200)
glove_embeddings = glove_model.fit(cooc)
glove_wv = {w: glove_embeddings[vocab_idx[w]] for w in vocab_list}
print(f"    Vocab: {V:,} words  ({time.time()-t0:.1f}s)")

print("  All models trained ✓")

# Save models
model_cbow.save('/home/claude/models/word2vec_cbow.model')
model_sg.save('/home/claude/models/word2vec_sg.model')
model_ft.save('/home/claude/models/fasttext.model')
np.save('/home/claude/models/glove_embeddings.npy', glove_embeddings)
with open('/home/claude/models/glove_vocab.json', 'w') as f:
    json.dump(vocab_list, f)

# ─────────────────────────────────────────────
# STEP 4: COSINE SIMILARITY ANALYSIS
# ─────────────────────────────────────────────
print("\n[4/6] Cosine similarity analysis ...")

SENTIMENT_TERMS = [
    'good', 'bad', 'love', 'hate', 'great', 'terrible',
    'excellent', 'awful', 'beautiful', 'horrible', 'amazing', 'boring'
]

def get_vector(model_type, word):
    if model_type == 'cbow':
        return model_cbow.wv[word] if word in model_cbow.wv else None
    elif model_type == 'skipgram':
        return model_sg.wv[word] if word in model_sg.wv else None
    elif model_type == 'fasttext':
        return model_ft.wv[word] if word in model_ft.wv else None
    elif model_type == 'glove':
        return glove_wv.get(word)

def cosine_sim(v1, v2):
    if v1 is None or v2 is None:
        return None
    return 1 - cosine_dist(v1, v2)

def get_top10_similar(model_type, word):
    if model_type in ('cbow', 'skipgram', 'fasttext'):
        mdl = {'cbow': model_cbow, 'skipgram': model_sg, 'fasttext': model_ft}[model_type]
        if word in mdl.wv:
            return mdl.wv.most_similar(word, topn=10)
        return []
    elif model_type == 'glove':
        if word not in glove_wv:
            return []
        q = glove_wv[word]
        sims = [(w, cosine_sim(q, glove_wv[w])) for w in glove_wv if w != word]
        sims = [(w, s) for w, s in sims if s is not None]
        sims.sort(key=lambda x: -x[1])
        return sims[:10]

# Word pairs for similarity comparison
word_pairs = [
    ('good', 'great'), ('bad', 'terrible'), ('love', 'hate'),
    ('excellent', 'awful'), ('happy', 'sad'), ('film', 'movie'),
    ('amazing', 'boring'), ('beautiful', 'horrible'),
]

models = ['cbow', 'skipgram', 'fasttext', 'glove']
model_labels = ['Word2Vec CBOW', 'Word2Vec SkipGram', 'FastText', 'GloVe']

# Build similarity table
sim_rows = []
for (w1, w2) in word_pairs:
    row = {'Word1': w1, 'Word2': w2}
    for m, ml in zip(models, model_labels):
        v1, v2 = get_vector(m, w1), get_vector(m, w2)
        sim = cosine_sim(v1, v2)
        row[ml] = round(sim, 4) if sim is not None else 'N/A'
    sim_rows.append(row)

df_sim = pd.DataFrame(sim_rows)
print("\n  Word Pair Cosine Similarities:")
print(df_sim.to_string(index=False))

# Top-10 similar words
print("\n  Top-10 similar words for key sentiment terms:")
top10_results = {}
query_words = ['love', 'hate', 'great', 'terrible', 'film', 'good']
for qw in query_words:
    top10_results[qw] = {}
    for m, ml in zip(models, model_labels):
        results = get_top10_similar(m, qw)
        top10_results[qw][ml] = results
        words_only = [w for w, _ in results[:5]]
        print(f"    [{ml}] '{qw}' → {words_only}")

# ─────────────────────────────────────────────
# STEP 5: VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n[5/6] Generating visualizations ...")

sns.set_style('whitegrid')
COLORS = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#3498db'}
MCOLORS = ['#e74c3c', '#3498db', '#f39c12', '#9b59b6']

# ── Plot 1: Dataset class distribution ──
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (dname, df) in zip(axes, [('IMDb', df_imdb), ('SemEval-2017', df_semeval)]):
    counts = df['label_name'].value_counts()
    colors = [COLORS.get(l, '#95a5a6') for l in counts.index]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor='white', linewidth=1.5)
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                f'{v:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_title(f'{dname} Dataset Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Sentiment Class', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_ylim(0, counts.max() * 1.15)
plt.suptitle('Dataset Overview', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('/home/claude/plots/01_dataset_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 01_dataset_distribution.png")

# ── Plot 2: Cosine similarity heatmap ──
fig, ax = plt.subplots(figsize=(11, 5))
heat_data = df_sim[model_labels].replace('N/A', np.nan).values.astype(float)
im = ax.imshow(heat_data, cmap='RdYlGn', aspect='auto', vmin=-0.2, vmax=1.0)
plt.colorbar(im, ax=ax, shrink=0.8, label='Cosine Similarity')
ax.set_xticks(range(len(model_labels)))
ax.set_xticklabels(model_labels, fontsize=11)
ax.set_yticks(range(len(word_pairs)))
ax.set_yticklabels([f"{r['Word1']} ↔ {r['Word2']}" for r in sim_rows], fontsize=10)
for i in range(len(word_pairs)):
    for j in range(len(model_labels)):
        val = heat_data[i, j]
        ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=9,
                color='black' if 0.2 < val < 0.8 else 'white')
ax.set_title('Cosine Similarity Across Embedding Methods', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('/home/claude/plots/02_similarity_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 02_similarity_heatmap.png")

# ── Plot 3: Top-10 similar words bar charts for 'love' ──
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (m, ml, col) in zip(axes.flat, zip(models, model_labels, MCOLORS)):
    results = top10_results.get('great', {}).get(ml, [])
    if results:
        words, sims = zip(*results)
        bars = ax.barh(list(reversed(words)), list(reversed(sims)), color=col, alpha=0.85, edgecolor='white')
        for bar, sim in zip(bars, reversed(sims)):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                    f'{sim:.3f}', va='center', fontsize=9)
        ax.set_title(f"{ml} — Top 10 similar to 'great'", fontsize=12, fontweight='bold')
        ax.set_xlabel('Cosine Similarity', fontsize=10)
        ax.set_xlim(0, min(1.1, max(sims)+0.15))
    else:
        ax.text(0.5, 0.5, 'Word not in vocab', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f"{ml}", fontsize=12)
plt.suptitle("Top-10 Most Similar Words to 'great' by Method", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/03_top10_similar_great.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 03_top10_similar_great.png")

# ── Plot 4: PCA 2D embeddings for sentiment words ──
SENTIMENT_VOCAB = [
    'love', 'hate', 'good', 'bad', 'great', 'terrible',
    'excellent', 'awful', 'beautiful', 'horrible', 'amazing',
    'boring', 'fantastic', 'dreadful', 'wonderful', 'mediocre',
    'brilliant', 'poor', 'outstanding', 'disappointing', 'film',
    'movie', 'story', 'acting', 'recommend', 'avoid',
]

fig, axes = plt.subplots(2, 2, figsize=(16, 14))
for ax, (m, ml, col) in zip(axes.flat, zip(models, model_labels, MCOLORS)):
    vectors, labels = [], []
    for word in SENTIMENT_VOCAB:
        v = get_vector(m, word)
        if v is not None:
            vectors.append(v)
            labels.append(word)
    if len(vectors) < 3:
        ax.text(0.5, 0.5, 'Insufficient vocab', ha='center', va='center', transform=ax.transAxes)
        continue
    X = np.array(vectors)
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    POS_WORDS = {'love', 'good', 'great', 'excellent', 'beautiful', 'amazing',
                 'fantastic', 'wonderful', 'brilliant', 'outstanding', 'recommend'}
    NEG_WORDS = {'hate', 'bad', 'terrible', 'awful', 'horrible', 'boring',
                 'dreadful', 'mediocre', 'poor', 'disappointing', 'avoid'}

    for i, (x, y) in enumerate(X2):
        word = labels[i]
        color = '#2ecc71' if word in POS_WORDS else ('#e74c3c' if word in NEG_WORDS else '#3498db')
        ax.scatter(x, y, color=color, s=80, zorder=3, alpha=0.85)
        ax.annotate(word, (x, y), fontsize=8, ha='center', va='bottom',
                    xytext=(0, 5), textcoords='offset points')

    patches = [
        mpatches.Patch(color='#2ecc71', label='Positive'),
        mpatches.Patch(color='#e74c3c', label='Negative'),
        mpatches.Patch(color='#3498db', label='Neutral'),
    ]
    ax.legend(handles=patches, loc='upper right', fontsize=9)
    ax.set_title(f'{ml} — PCA of Sentiment Words', fontsize=12, fontweight='bold')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=9)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=9)

plt.suptitle('PCA Visualization of Sentiment Word Embeddings', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/04_pca_embeddings.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 04_pca_embeddings.png")

# ── Plot 5: t-SNE visualization ──
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
for ax, (m, ml, col) in zip(axes.flat, zip(models, model_labels, MCOLORS)):
    vectors, labels = [], []
    for word in SENTIMENT_VOCAB:
        v = get_vector(m, word)
        if v is not None:
            vectors.append(v)
            labels.append(word)
    if len(vectors) < 5:
        continue
    X = np.array(vectors)
    perp = min(5, len(vectors)-1)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=300)
    X2 = tsne.fit_transform(X)

    POS_WORDS = {'love', 'good', 'great', 'excellent', 'beautiful', 'amazing',
                 'fantastic', 'wonderful', 'brilliant', 'outstanding', 'recommend'}
    NEG_WORDS = {'hate', 'bad', 'terrible', 'awful', 'horrible', 'boring',
                 'dreadful', 'mediocre', 'poor', 'disappointing', 'avoid'}

    for i, (x, y) in enumerate(X2):
        word = labels[i]
        color = '#2ecc71' if word in POS_WORDS else ('#e74c3c' if word in NEG_WORDS else '#3498db')
        ax.scatter(x, y, color=color, s=80, zorder=3, alpha=0.85)
        ax.annotate(word, (x, y), fontsize=8, ha='center', va='bottom',
                    xytext=(0, 5), textcoords='offset points')

    patches = [
        mpatches.Patch(color='#2ecc71', label='Positive'),
        mpatches.Patch(color='#e74c3c', label='Negative'),
        mpatches.Patch(color='#3498db', label='Neutral'),
    ]
    ax.legend(handles=patches, loc='upper right', fontsize=9)
    ax.set_title(f'{ml} — t-SNE of Sentiment Words', fontsize=12, fontweight='bold')
    ax.set_xlabel('t-SNE Dim 1', fontsize=9)
    ax.set_ylabel('t-SNE Dim 2', fontsize=9)

plt.suptitle('t-SNE Visualization of Sentiment Word Embeddings', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/05_tsne_embeddings.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 05_tsne_embeddings.png")

# ── Plot 6: Per-method similarity for all query words ──
query_words = ['love', 'hate', 'great', 'terrible', 'good', 'bad']
anchor_pairs = {
    'love': 'hate', 'hate': 'love', 'great': 'good',
    'terrible': 'awful', 'good': 'great', 'bad': 'terrible'
}

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, qw in zip(axes.flat, query_words):
    bar_data = {}
    for m, ml in zip(models, model_labels):
        results = get_top10_similar(m, qw)
        bar_data[ml] = {w: round(s, 4) for w, s in results}

    # Take union of top-5 words across all models
    all_words_q = list({w for ml in model_labels for w in list(bar_data[ml].keys())[:5]})[:8]
    x = np.arange(len(all_words_q))
    width = 0.2
    for i, (ml, col) in enumerate(zip(model_labels, MCOLORS)):
        vals = [bar_data[ml].get(w, 0.0) for w in all_words_q]
        ax.bar(x + i*width, vals, width, label=ml, color=col, alpha=0.85)
    ax.set_xticks(x + width*1.5)
    ax.set_xticklabels(all_words_q, rotation=25, ha='right', fontsize=8)
    ax.set_title(f"Words similar to '{qw}'", fontsize=11, fontweight='bold')
    ax.set_ylabel('Cosine Sim', fontsize=9)
    ax.set_ylim(0, 1.1)
    if qw == 'love':
        ax.legend(fontsize=7, ncol=2)

plt.suptitle('Per-Method Cosine Similarity for Key Sentiment Terms', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/06_per_term_similarity.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 06_per_term_similarity.png")

# ── Plot 7: Vocabulary coverage comparison ──
fig, ax = plt.subplots(figsize=(9, 5))
model_names = model_labels
vocab_sizes = [
    len(model_cbow.wv), len(model_sg.wv), len(model_ft.wv), len(glove_wv)
]
bars = ax.bar(model_names, vocab_sizes, color=MCOLORS, edgecolor='white', linewidth=1.5)
for bar, v in zip(bars, vocab_sizes):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
            f'{v:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_title('Vocabulary Size per Embedding Method', fontsize=14, fontweight='bold')
ax.set_ylabel('Number of Words', fontsize=11)
ax.set_ylim(0, max(vocab_sizes) * 1.15)
plt.tight_layout()
plt.savefig('/home/claude/plots/07_vocab_sizes.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 07_vocab_sizes.png")

# ── Plot 8: Semantic analogy test ──
# Test: positive - negative + awful = ?
analogy_tests = [
    ('great', 'good', 'terrible'),
    ('love', 'like', 'hate'),
    ('excellent', 'good', 'awful'),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (pos1, pos2, neg1) in zip(axes, analogy_tests):
    analogy_label = f"'{pos1}' - '{pos2}' + '{neg1}'"
    results_dict = {}
    for m, ml in zip(models, model_labels):
        try:
            if m == 'glove':
                v = (get_vector('glove', pos1) - get_vector('glove', pos2) + get_vector('glove', neg1))
                if v is not None:
                    sims = [(w, cosine_sim(v, glove_wv[w])) for w in glove_wv]
                    sims = sorted(sims, key=lambda x: -x[1])
                    results_dict[ml] = sims[0][0]
                else:
                    results_dict[ml] = 'N/A'
            else:
                mdl = {'cbow': model_cbow, 'skipgram': model_sg, 'fasttext': model_ft}[m]
                if all(w in mdl.wv for w in [pos1, pos2, neg1]):
                    res = mdl.wv.most_similar(positive=[pos1, neg1], negative=[pos2], topn=1)
                    results_dict[ml] = res[0][0]
                else:
                    results_dict[ml] = 'N/A'
        except:
            results_dict[ml] = 'N/A'

    labels = list(results_dict.keys())
    values = list(results_dict.values())
    colors_bar = [MCOLORS[i] for i in range(len(labels))]
    y_pos = range(len(labels))
    bars = ax.barh(y_pos, [0.7]*len(labels), color=colors_bar, alpha=0.8, height=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    for i, val in enumerate(values):
        ax.text(0.05, i, f"→ {val}", va='center', fontsize=10, fontweight='bold')
    ax.set_title(f"Analogy:\n{analogy_label}", fontsize=9, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_xlabel('')
    ax.xaxis.set_visible(False)

plt.suptitle('Semantic Analogy Results by Embedding Method', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/08_analogy_tests.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 08_analogy_tests.png")

# ── Plot 9: Training parameters summary table ──
fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('off')
table_data = [
    ['Parameter', 'Word2Vec CBOW', 'Word2Vec SkipGram', 'FastText', 'GloVe'],
    ['Architecture', 'Predict center\nfrom context', 'Predict context\nfrom center', 'Subword\n(CBOW base)', 'Co-occurrence\nMatrix'],
    ['Vector Size', str(VECTOR_SIZE), str(VECTOR_SIZE), str(VECTOR_SIZE), str(VECTOR_SIZE)],
    ['Window Size', str(WINDOW), str(WINDOW), str(WINDOW), str(WINDOW)],
    ['Min Count', str(MIN_COUNT), str(MIN_COUNT), str(MIN_COUNT), str(MIN_COUNT)],
    ['Epochs', str(EPOCHS), str(EPOCHS), str(EPOCHS), '200'],
    ['OOV Words', 'No', 'No', 'Yes (subwords)', 'No'],
    ['Vocab Size', f'{len(model_cbow.wv):,}', f'{len(model_sg.wv):,}', f'{len(model_ft.wv):,}', f'{V:,}'],
]
table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                 cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)
table.set_fontsize(10)
for (r, c), cell in table.get_celld().items():
    if r == 0:
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#ecf0f1')
    cell.set_edgecolor('#bdc3c7')
ax.set_title('Embedding Method Configurations', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('/home/claude/plots/09_training_params.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 09_training_params.png")

# ─────────────────────────────────────────────
# STEP 6: COMPARISON SUMMARY
# ─────────────────────────────────────────────
print("\n[6/6] Generating comparison summary ...")

comparison_data = {
    'Method': model_labels,
    'Architecture': ['Predict center from context', 'Predict context from center', 'Subword n-grams', 'Global co-occurrence'],
    'Handles OOV': ['No', 'No', 'Yes', 'No'],
    'Avg Sim (pos pairs)': [],
    'Avg Sim (neg pairs)': [],
}

POS_PAIRS = [('good', 'great'), ('film', 'movie'), ('excellent', 'amazing')]
NEG_PAIRS = [('love', 'hate'), ('good', 'bad'), ('happy', 'sad')]

for m in models:
    ps = [cosine_sim(get_vector(m, w1), get_vector(m, w2)) for w1, w2 in POS_PAIRS]
    ns = [cosine_sim(get_vector(m, w1), get_vector(m, w2)) for w1, w2 in NEG_PAIRS]
    ps = [s for s in ps if s is not None]
    ns = [s for s in ns if s is not None]
    comparison_data['Avg Sim (pos pairs)'].append(round(np.mean(ps), 4) if ps else 'N/A')
    comparison_data['Avg Sim (neg pairs)'].append(round(np.mean(ns), 4) if ns else 'N/A')

df_comparison = pd.DataFrame(comparison_data)
print("\n  METHOD COMPARISON SUMMARY:")
print(df_comparison.to_string(index=False))

# Save all results to CSV
df_sim.to_csv('/home/claude/similarity_results.csv', index=False)
df_comparison.to_csv('/home/claude/method_comparison.csv', index=False)

print("\n" + "=" * 65)
print("ALL TASKS COMPLETE")
print(f"  Plots saved: /home/claude/plots/ (9 files)")
print(f"  Models saved: /home/claude/models/")
print(f"  Results CSVs: similarity_results.csv, method_comparison.csv")
print("=" * 65)
