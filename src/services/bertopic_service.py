from typing import Any
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from bertopic.representation import OpenAI as BERTopicOpenAI
import openai
from src.core.config import settings


def cluster_texts(
    texts: list[str],
    min_cluster_size: int | None = None,
    min_samples: int | None = None,
    n_neighbors: int | None = None,
    n_components: int | None = None,
    top_n_terms: int | None = None,
) -> dict[str, Any]:
    """Cluster a list of texts and return cluster assignments and cluster metadata.

    This function uses SentenceTransformers -> UMAP -> HDBSCAN pipeline and
    extracts top TF-IDF terms per cluster.
    """
    if min_cluster_size is None:
        min_cluster_size = 5
    if min_samples is None:
        min_samples = 1
    if n_neighbors is None:
        n_neighbors = 15
    if n_components is None:
        n_components = 5
    if top_n_terms is None:
        top_n_terms = 5

    if not texts:
        return {"n_docs": 0, "assignments": [], "clusters": {}}

    # Embeddings
    embedding_model = SentenceTransformer(settings.embed_model)
    embeddings = embedding_model.encode(texts, show_progress_bar=False)

    # UMAP
    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        metric="cosine",
        random_state=42,
    )

    # HDBSCAN
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    representation_model = None
    openai.api_key = settings.openai_api_key_value()
    client = openai.OpenAI()
    representation_model = BERTopicOpenAI(
        client, model=settings.openai_model, chat=True
    )

    # BERTopic model
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        representation_model=representation_model,
        top_n_words=top_n_terms,
        language="multilingual",
        calculate_probabilities=True,
    )

    topics, probs = topic_model.fit_transform(texts, embeddings)

    # Collect indices per topic
    clusters_idx: dict[int, list[int]] = defaultdict(list)
    for i, t in enumerate(topics):
        clusters_idx[int(t)].append(i)

    clusters: dict[str, Any] = {}
    unique_topics = sorted(clusters_idx.keys())
    for t in unique_topics:
        idxs = clusters_idx[t]
        size = len(idxs)

        clusters[str(t)] = {
            "indices": idxs,
            "size": size,
            "name": topic_model.get_topic(t),
        }

    return clusters
