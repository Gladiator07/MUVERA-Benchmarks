import argparse
import json
import logging
import os
import pickle
import sys
import time
from dataclasses import replace

try:
    import faiss
except ImportError:
    import faiss_gpu as faiss
import numpy as np
import wandb
from datasets import load_dataset
from tqdm import tqdm

from ragatouille import RAGPretrainedModel

sys.path.append("./muvera-py")


from fde_generator import (
    FixedDimensionalEncodingConfig,
    generate_document_fde_batch,
    generate_query_fde,
)

# Configure basic logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

WANDB_PROJECT = "muvera-benchmark"


# --- Utility Functions ---
def load_and_prepare_data(num_queries: int, debug: bool = False):
    """
    Loads SciDocs corpus, queries, and qrels from Hugging Face.
    In debug mode, creates a small, relevant subset of the corpus.
    """
    logger.info("--- Loading and Preparing Data ---")
    corpus_dataset = load_dataset("BeIR/scidocs", "corpus", split="corpus")
    queries_dataset = load_dataset("BeIR/scidocs", "queries", split="queries")
    qrels_dataset = load_dataset("BeIR/scidocs-qrels", split="test")

    full_corpus = {item["_id"]: item["text"] for item in corpus_dataset}
    queries = {item["_id"]: item["text"] for item in queries_dataset}

    ground_truth = {}
    for item in qrels_dataset:
        if item["score"] >= 1:
            ground_truth.setdefault(str(item["query-id"]), set()).add(
                str(item["corpus-id"])
            )

    str_keyed_queries = {str(k): v for k, v in queries.items()}
    sample_query_ids = [qid for qid in str_keyed_queries if qid in ground_truth][
        :num_queries
    ]

    if debug:
        logger.info(f"--- Running in DEBUG mode with {num_queries} queries ---")
        required_doc_ids = set()
        for qid in sample_query_ids:
            required_doc_ids.update(ground_truth.get(qid, set()))

        num_distractors = len(required_doc_ids) * 5
        all_doc_ids = list(full_corpus.keys())
        distractor_ids = set()

        while len(distractor_ids) < num_distractors:
            random_id = np.random.choice(all_doc_ids)
            if random_id not in required_doc_ids:
                distractor_ids.add(random_id)

        final_debug_doc_ids = required_doc_ids.union(distractor_ids)
        corpus = {doc_id: full_corpus[doc_id] for doc_id in final_debug_doc_ids}
        logger.info(
            f"Debug corpus created. Size: {len(corpus)} documents ({len(required_doc_ids)} relevant, {len(distractor_ids)} distractors)."
        )
    else:
        corpus = full_corpus

    logger.info(
        f"Data loaded. Corpus size: {len(corpus)}, Using {len(sample_query_ids)} queries for evaluation."
    )

    # Log sample data to wandb for visualization
    log_sample_data_to_wandb(corpus, str_keyed_queries, ground_truth, sample_query_ids)

    return corpus, str_keyed_queries, ground_truth, sample_query_ids


def log_sample_data_to_wandb(
    corpus, queries, ground_truth, sample_query_ids, num_samples=5
):
    """
    Logs sample data to wandb tables for visualization.
    Shows sample queries, documents, and their relationships.
    """
    logger.info(f"Logging {num_samples} sample data entries to wandb...")

    # Sample Queries Table
    queries_table = wandb.Table(columns=["Query ID", "Query Text", "Num Relevant Docs"])
    sample_queries = sample_query_ids[:num_samples]

    for qid in sample_queries:
        query_text = queries.get(qid, "")
        num_relevant = len(ground_truth.get(qid, set()))
        queries_table.add_data(str(qid), str(query_text), int(num_relevant))

    wandb.log({"sample_queries": queries_table})

    # Sample Documents Table
    docs_table = wandb.Table(columns=["Document ID", "Document Text"])
    sample_doc_ids = list(corpus.keys())[
        : num_samples * 2
    ]  # Show more docs than queries

    for doc_id in sample_doc_ids:
        doc_text = corpus[doc_id]
        docs_table.add_data(str(doc_id), str(doc_text))

    wandb.log({"sample_documents": docs_table})

    # Dataset Statistics Table
    stats_table = wandb.Table(columns=["Metric", "Value"])
    stats_table.add_data("Total Corpus Size", int(len(corpus)))
    stats_table.add_data("Total Queries", int(len(sample_query_ids)))
    stats_table.add_data(
        "Avg Query Length",
        float(np.mean([len(queries.get(qid, "")) for qid in sample_query_ids])),
    )
    stats_table.add_data(
        "Avg Doc Length", float(np.mean([len(doc) for doc in corpus.values()]))
    )
    stats_table.add_data(
        "Total Query-Doc Pairs",
        int(sum(len(ground_truth.get(qid, set())) for qid in sample_query_ids)),
    )
    stats_table.add_data(
        "Avg Relevant Docs per Query",
        float(np.mean([len(ground_truth.get(qid, set())) for qid in sample_query_ids])),
    )

    wandb.log({"dataset_statistics": stats_table})

    logger.info("Sample data logged to wandb successfully!")


def calculate_recall(retrieved_ids: list, relevant_ids: set, k_values: list):
    """Calculates Recall@k for multiple k values."""
    metrics = {}
    for k in k_values:
        hit = any(str(doc_id) in relevant_ids for doc_id in retrieved_ids[:k])
        metrics[f"recall@{k}"] = 1.0 if hit else 0.0
    return metrics


def calculate_maxsim(query_embeddings: np.ndarray, doc_embeddings: np.ndarray):
    """Calculates the exact Colbert MaxSim score."""
    if (
        not isinstance(query_embeddings, np.ndarray)
        or query_embeddings.ndim != 2
        or not isinstance(doc_embeddings, np.ndarray)
        or doc_embeddings.ndim != 2
    ):
        return 0.0

    if query_embeddings.shape[0] == 0 or doc_embeddings.shape[0] == 0:
        return 0.0

    similarity_matrix = np.dot(query_embeddings, doc_embeddings.T)
    max_sim_scores = np.max(similarity_matrix, axis=1)
    return np.sum(max_sim_scores)


# --- Core Logic Functions ---


def run_ragatouille_baseline(rag_model, index_name, queries, ground_truth, query_ids):
    """
    Runs search using a pre-loaded Ragatouille model and index.
    """
    logger.info("\n--- Running Ragatouille Baseline ---")

    latencies = []
    all_metrics = {"recall@10": [], "recall@100": []}

    for qid in tqdm(query_ids, desc="Searching with Ragatouille"):
        start_search_time = time.time()
        retrieved_docs = rag_model.search(
            query=queries[qid], k=100, index_name=index_name
        )
        latencies.append((time.time() - start_search_time) * 1000)

        retrieved_ids = [doc["document_id"] for doc in retrieved_docs]
        recall_metrics = calculate_recall(
            retrieved_ids, ground_truth.get(qid, set()), k_values=[10, 100]
        )
        for key, value in recall_metrics.items():
            all_metrics[key].append(value)

    avg_latency = np.mean(latencies) if latencies else 0
    final_metrics = {f"avg_{k}": np.mean(v) for k, v in all_metrics.items()}

    logger.info(
        f"Ragatouille Baseline: Avg Latency={avg_latency:.2f}ms, Recall@100={final_metrics.get('avg_recall@100', 0):.4f}"
    )

    return {
        "method": "Ragatouille (Colbert)",
        "latency_ms": avg_latency,
        "recall@100": final_metrics.get("avg_recall@100", 0),
    }


def run_muvera_pipeline(
    rag_model, corpus, queries, ground_truth, query_ids, fde_dimension, rerank_k
):
    """
    Runs the full two-stage MUVERA pipeline by encoding documents in-memory.
    """
    logger.info("\n--- Running MUVERA Pipeline ---")

    logger.info("Step 1/4: Encoding documents and queries for MUVERA pipeline...")

    rag_model.encode(
        documents=list(corpus.values()),
        document_metadatas=[{"doc_id": doc_id} for doc_id in corpus.keys()],
    )

    in_memory_embeddings = rag_model.model.in_memory_embed_docs.cpu().numpy()
    in_memory_metadata = rag_model.model.in_memory_metadata
    doc_embeddings_map = {
        meta["doc_id"]: emb
        for meta, emb in zip(in_memory_metadata, in_memory_embeddings)
    }

    query_embeddings_map = {}
    for qid in tqdm(query_ids, desc="Generating Query Embeddings"):
        # FIX: `queryFromText` returns a batch tensor. Extract the first element.
        q_emb_batch_tensor = rag_model.model.inference_ckpt.queryFromText(
            [queries[qid]]
        )
        if q_emb_batch_tensor is not None:
            query_embeddings_map[qid] = q_emb_batch_tensor[0].cpu().numpy()

    rag_model.clear_encoded_docs(force=True)

    logger.info("Step 2/4: Creating FDEs...")
    doc_ids_list = list(doc_embeddings_map.keys())
    doc_embeddings_list = [doc_embeddings_map[doc_id] for doc_id in doc_ids_list]
    query_embeddings_list = [
        query_embeddings_map[qid] for qid in query_ids if qid in query_embeddings_map
    ]

    fde_config = FixedDimensionalEncodingConfig(
        dimension=128,
        num_repetitions=20,
        num_simhash_projections=6,
        final_projection_dimension=fde_dimension,
        seed=42,
    )

    doc_fde_config = replace(fde_config, fill_empty_partitions=True)
    query_fde_config = replace(fde_config, fill_empty_partitions=False)

    logger.info("Generating Document FDEs (Batch)...")
    doc_fdes = generate_document_fde_batch(doc_embeddings_list, doc_fde_config)

    logger.info("Generating Query FDEs...")
    query_fdes = np.array(
        [
            generate_query_fde(q_emb, query_fde_config)
            for q_emb in tqdm(query_embeddings_list, desc="Query FDEs")
        ]
    )

    faiss.normalize_L2(doc_fdes)
    faiss.normalize_L2(query_fdes)

    logger.info(f"Step 3/4: Performing fast FDE candidate search (k={rerank_k})...")
    index = faiss.IndexFlatIP(doc_fdes.shape[1])
    index.add(doc_fdes)
    start_faiss_time = time.time()
    _, candidate_indices_matrix = index.search(query_fdes, rerank_k)
    faiss_search_time = (time.time() - start_faiss_time) * 1000

    fde_only_metrics = {"recall@10": [], "recall@100": []}
    for i, qid in enumerate(query_ids):
        candidate_doc_ids = [doc_ids_list[idx] for idx in candidate_indices_matrix[i]]
        recall_metrics = calculate_recall(
            candidate_doc_ids, ground_truth.get(qid, set()), k_values=[10, 100]
        )
        for key, value in recall_metrics.items():
            fde_only_metrics[key].append(value)

    avg_fde_latency = faiss_search_time / len(query_ids)
    avg_fde_recall_100 = (
        np.mean(fde_only_metrics["recall@100"]) if fde_only_metrics["recall@100"] else 0
    )
    logger.info(
        f"FDE-only Search: Avg Latency={avg_fde_latency:.4f}ms, Recall@100={avg_fde_recall_100:.4f}"
    )

    fde_only_results = {
        "method": "MUVERA (FDE-only)",
        "latency_ms": avg_fde_latency,
        "recall@100": avg_fde_recall_100,
    }

    logger.info(f"Step 4/4: Re-ranking top {rerank_k} candidates...")
    rerank_latencies = []
    reranked_metrics = {"recall@10": [], "recall@100": []}

    for i, qid in enumerate(tqdm(query_ids, desc="Re-ranking Candidates")):
        start_rerank_time = time.time()

        query_emb = query_embeddings_map.get(qid)
        if not isinstance(query_emb, np.ndarray):
            continue

        rerank_scores = []
        for doc_idx in candidate_indices_matrix[i]:
            doc_id = doc_ids_list[doc_idx]
            doc_emb = doc_embeddings_map.get(doc_id)
            if isinstance(doc_emb, np.ndarray):
                score = calculate_maxsim(query_emb, doc_emb)
                rerank_scores.append((score, doc_id))

        rerank_scores.sort(key=lambda x: x[0], reverse=True)
        rerank_latencies.append((time.time() - start_rerank_time) * 1000)

        final_retrieved_ids = [doc_id for score, doc_id in rerank_scores]
        recall_metrics = calculate_recall(
            final_retrieved_ids, ground_truth.get(qid, set()), k_values=[10, 100]
        )
        for key, value in recall_metrics.items():
            reranked_metrics[key].append(value)

    avg_rerank_latency = np.mean(rerank_latencies) if rerank_latencies else 0
    total_muvera_latency = avg_fde_latency + avg_rerank_latency
    avg_reranked_recall_100 = (
        np.mean(reranked_metrics["recall@100"]) if reranked_metrics["recall@100"] else 0
    )

    logger.info(
        f"MUVERA (FDE + Rerank): Total Avg Latency={total_muvera_latency:.2f}ms, Final Recall@100={avg_reranked_recall_100:.4f}"
    )

    full_muvera_results = {
        "method": "MUVERA (FDE + Rerank)",
        "latency_ms": total_muvera_latency,
        "recall@100": avg_reranked_recall_100,
    }

    return [fde_only_results, full_muvera_results]


# --- Main Orchestrator ---


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark MUVERA vs. Ragatouille (Colbert)."
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="full_benchmark",
        choices=["baseline", "muvera", "full_benchmark"],
    )
    parser.add_argument("--num_queries", type=int, default=50)
    parser.add_argument("--rerank_k", type=int, default=100)
    parser.add_argument("--fde_dimension", type=int, default=10240)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode with a small, relevant subset of data.",
    )
    parser.add_argument("--max_document_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    wandb.init(project=WANDB_PROJECT, config=args)

    corpus, queries, ground_truth, query_ids = load_and_prepare_data(
        args.num_queries, debug=args.debug
    )

    results_to_log, baseline_latency = [], None
    index_name = f"scidocs_index_{len(corpus)}"
    index_path = os.path.join(".ragatouille/colbert/indexes/", index_name)

    if not os.path.exists(index_path):
        logger.info(f"Index not found at '{index_path}'. Creating a new one...")
        rag_model = RAGPretrainedModel.from_pretrained("colbert-ir/colbertv2.0")
        doc_ids_as_str = [str(doc_id) for doc_id in corpus.keys()]
        rag_model.index(
            collection=list(corpus.values()),
            document_ids=doc_ids_as_str,
            index_name=index_name,
            max_document_length=args.max_document_length,
            bsize=args.batch_size,
        )
    else:
        logger.info(f"Loading model from existing index at '{index_path}'")
        rag_model = RAGPretrainedModel.from_index(index_path)

    if args.experiment in ["baseline", "full_benchmark"]:
        baseline_metrics = run_ragatouille_baseline(
            rag_model, index_name, queries, ground_truth, query_ids
        )
        results_to_log.append(baseline_metrics)
        baseline_latency = baseline_metrics["latency_ms"]

    if args.experiment in ["muvera", "full_benchmark"]:
        # For a fair comparison, MUVERA needs a fresh model instance for encoding
        muvera_rag_model = RAGPretrainedModel.from_pretrained("colbert-ir/colbertv2.0")
        muvera_metrics = run_muvera_pipeline(
            muvera_rag_model,
            corpus,
            queries,
            ground_truth,
            query_ids,
            args.fde_dimension,
            args.rerank_k,
        )
        results_to_log.extend(muvera_metrics)

    if results_to_log:
        logger.info("\n--- Final Results Summary ---")
        results_table = wandb.Table(
            columns=["Method", "Avg Latency (ms/query)", "Recall@100", "Speedup"]
        )

        if baseline_latency is None and results_to_log:
            for res in results_to_log:
                if res["method"] == "Ragatouille (Colbert)":
                    baseline_latency = res["latency_ms"]

        for res in results_to_log:
            speedup_str = "N/A"
            if baseline_latency and res["latency_ms"] > 0:
                speedup_str = f"{(baseline_latency / res['latency_ms']):.1f}x"

            results_table.add_data(
                res["method"], res["latency_ms"], res["recall@100"], speedup_str
            )
            logger.info(
                f"{res['method']:<25} | Latency: {res['latency_ms']:>7.2f}ms | Recall@100: {res['recall@100']:.4f} | Speedup: {speedup_str}"
            )

        wandb.log({"benchmark_summary": results_table})
        logger.info("\nBenchmark complete. Results logged to W&B.")

    wandb.finish()


if __name__ == "__main__":
    main()
