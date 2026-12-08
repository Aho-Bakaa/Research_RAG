"""Comprehensive tests for QASPER fixes, unified 39-paper + QASPER ScientificRAG,
6 context selection policies, explicit scientific dependency bundles, and decoupled
paragraph-level supporting evidence selection.
"""
from __future__ import annotations

import numpy as np

from bl_pipeline.rag.config import (
    RAGConfig,
    default_subword_token_counter,
    is_proxy_tokenizer,
)
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.hybrid_search import tokenize_scientific_text
from bl_pipeline.rag.parent_child import ParentChildRetriever
from bl_pipeline.rag.qdrant_store import QdrantMultiTrackStore
from bl_pipeline.rag.run_stage_wise_qasper import qasper_elements
from bl_pipeline.rag.stage_wise_benchmark import compute_paragraph_f1, context_metrics
from bl_pipeline.rag.structured_chunker import StructurePreservingChunker


class _DummyDenseModel:
    """Deterministic keyword-aware unit-norm embedder for fast offline testing."""

    VOCAB = [
        "abu-ghannam", "shaw", "163", "6.91", "re_theta", "tu", "onset",
        "mayle", "400", "turbomachinery", "table", "figure", "f1", "bleu",
        "dataset", "hyperparameters", "dropout", "learning", "rate", "alpha",
    ]

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True):
        vecs = []
        for t in texts:
            toks = set(tokenize_scientific_text(t))
            v = np.array([1.0 if term in toks else 0.05 for term in self.VOCAB], dtype=np.float32)
            if normalize_embeddings:
                n = np.linalg.norm(v)
                if n > 0:
                    v = v / n
            vecs.append(v)
        return np.asarray(vecs, dtype=np.float32)


class _DummyReranker:
    """Deterministic cross-encoder mock scoring query-document token overlap."""

    def predict(self, pairs):
        scores = []
        for q, doc in pairs:
            q_toks = set(tokenize_scientific_text(q))
            d_toks = set(tokenize_scientific_text(doc))
            overlap = len(q_toks & d_toks)
            scores.append(float(overlap * 1.5 - 1.0))
        return np.asarray(scores, dtype=np.float32)


def test_proxy_tokenizer_detection():
    # Encoder tokenizers must ALWAYS be flagged as proxy
    assert is_proxy_tokenizer("hf:BAAI/bge-small-en-v1.5") is True
    assert is_proxy_tokenizer("hf:BAAI/bge-small-en-v1.5", tokenizer_role="reader") is True
    assert is_proxy_tokenizer("hf:sentence-transformers/all-MiniLM-L6-v2") is True
    assert is_proxy_tokenizer("tiktoken:cl100k_base") is True
    # Generative reader tokenizer explicitly marked as reader for matching model
    assert is_proxy_tokenizer("hf:Qwen/Qwen2.5-7B-Instruct", tokenizer_role="reader", reader_model="qwen/qwen2.5-7b-instruct") is False
    print("PASS  test_proxy_tokenizer_detection")


def test_qasper_float_isolation_and_overlong_segmentation():
    overlong_para = " ".join(
        [f"Sentence {i} discusses the experimental setup and reports F1 score improvements on dev." for i in range(45)]
    )
    sample_paper = {
        "abstract": "We propose a scientific model for domain QA.",
        "full_text": [
            {
                "section_name": "1 Introduction",
                "paragraphs": [
                    "Short paragraph one introducing the task.",
                    "Short paragraph two with additional background.",
                    overlong_para,
                ],
            },
            {
                "section_name": "2 Results",
                "paragraphs": [
                    "As shown in Table 1, our model achieves 84.2 F1 on the dev benchmark using dropout 0.2.",
                    "In Equation (1), we define the scaling parameter alpha_t where alpha_t denotes the gate weight.",
                ],
            },
        ],
        "figures_and_tables": [
            {"caption": "Table 1: Main dev and test F1 results across models.", "file": "Table_1.png"},
            {"caption": "Figure 2: Ablation curve over context token budgets.", "file": "Fig_2.png"},
        ],
    }

    elements = qasper_elements("paper_qasper_1", sample_paper)
    chunker = StructurePreservingChunker(max_encoder_tokens=120, token_counter=default_subword_token_counter)
    chunks = chunker.chunk_elements(elements, paper_id="paper_qasper_1")

    fig_chunks = [c for c in chunks if c.element_type == "figure"]
    assert len(fig_chunks) == 2
    # Verify Figure 2 caption is NOT contaminated by Table 1 caption and vice versa
    assert "Figure 2" not in fig_chunks[0].content
    assert "Table 1" not in fig_chunks[1].content
    assert fig_chunks[0].metadata["source_evidence"] == ["FLOAT SELECTED: Table 1: Main dev and test F1 results across models."]
    assert fig_chunks[0].metadata["table_ref"] == "Table 1"
    assert fig_chunks[1].metadata["figure_ref"] == "Figure 2"

    # Verify overlong paragraph was segmented into multiple encoder-safe chunks while preserving full_source_text
    segmented = [c for c in chunks if c.metadata.get("segment_count", 1) > 1]
    assert len(segmented) >= 2, "Overlong paragraph (>120 tokens) must be split into encoder-safe sub-chunks"
    for sc in segmented:
        assert sc.metadata["source_evidence"] == [overlong_para]
        assert sc.metadata["full_source_text"] == overlong_para

    print("PASS  test_qasper_float_isolation_and_overlong_segmentation")


def test_context_selection_policies_and_evidence_selector():
    sample_paper = {
        "abstract": "We study boundary layer transition and NLP benchmarks.",
        "full_text": [
            {
                "section_name": "1 Methodology",
                "paragraphs": [
                    "Paragraph A: We use a transformer encoder with learning rate 3e-5.",
                    "Paragraph B: Unrelated implementation boilerplate about logging.",
                    "Paragraph C: Additional boilerplate about checkpointing intervals.",
                ],
            },
            {
                "section_name": "2 Results",
                "paragraphs": [
                    "As reported in Table 1, our system reaches an F1 score of 78.5 on the dataset.",
                    "Discussion of Table 1 confirms that dropout 0.1 prevents overfitting.",
                ],
            },
        ],
        "figures_and_tables": [
            {"caption": "Table 1: F1 score and BLEU comparison across baseline models.", "file": "table1.png"},
        ],
    }
    elements = qasper_elements("p1", sample_paper)
    dense = _DummyDenseModel()
    reranker = _DummyReranker()

    # 1. Test all 6 context policies under identical token ceiling
    for policy in (
        "focal_only",
        "parent_expansion",
        "query_ranked_parent",
        "reranked_pool_fill",
        "mmr_pool_fill",
        "dependency_bundle",
    ):
        cfg = RAGConfig(
            retrieval_k=10,
            rerank_k=10,
            evidence_k=2,
            context_budget=512,
            context_policy=policy,
            evidence_selection_policy="paragraph_calibrated",
            citation_top_k=2,
            citation_min_logit=-5.0,
        )
        rag = ScientificRAG(cfg, default_subword_token_counter, dense_model=dense, reranker=reranker)
        rag.index_elements(elements)
        trace = rag.retrieve("What F1 score is reported in Table 1 for the dataset?", paper_id="p1")
        assert trace["context_tokens"] <= 512
        assert trace["context_policy"] == policy
        assert len(trace["delivered_evidence"]) >= 1
        # Verify dependency_bundle attaches float_to_discussion link (Table 1 <-> prose discussing Table 1)
        if policy == "dependency_bundle":
            assert trace["dependency_diagnostics"] is not None
            assert "Table 1: F1 score and BLEU comparison across baseline models." in trace["context"]

    # 2. Verify paragraph_calibrated evidence selector produces higher precision than all_focal
    cfg_all = RAGConfig(
        retrieval_k=10, rerank_k=10, evidence_k=3, context_budget=1024,
        context_policy="reranked_pool_fill", evidence_selection_policy="all_focal",
    )
    cfg_cal = RAGConfig(
        retrieval_k=10, rerank_k=10, evidence_k=3, context_budget=1024,
        context_policy="reranked_pool_fill", evidence_selection_policy="paragraph_calibrated",
        citation_min_logit=-5.0, citation_margin=1.5, max_citation_paragraphs=2,
    )
    rag_all = ScientificRAG(cfg_all, default_subword_token_counter, dense_model=dense, reranker=reranker)
    rag_all.index_elements(elements)
    res_all = rag_all.retrieve("What F1 score is reported in Table 1?", paper_id="p1")

    rag_cal = ScientificRAG(cfg_cal, default_subword_token_counter, dense_model=dense, reranker=reranker)
    rag_cal.index_elements(elements)
    res_cal = rag_cal.retrieve("What F1 score is reported in Table 1?", paper_id="p1")

    gold_ev = [
        "As reported in Table 1, our system reaches an F1 score of 78.5 on the dataset.",
        "FLOAT SELECTED: Table 1: F1 score and BLEU comparison across baseline models.",
    ]
    f1_all, prec_all, _ = compute_paragraph_f1(res_all["delivered_evidence"], gold_ev)
    f1_cal, prec_cal, _ = compute_paragraph_f1(res_cal["delivered_evidence"], gold_ev)
    assert len(res_cal["delivered_evidence"]) <= len(res_all["delivered_evidence"])
    assert prec_cal >= prec_all
    assert f1_cal >= f1_all
    print("PASS  test_context_selection_policies_and_evidence_selector")


def test_unified_rag_on_39_paper_qdrant_store_and_parent_child():
    store = QdrantMultiTrackStore(location=":memory:", vector_size=len(_DummyDenseModel.VOCAB))
    dense = _DummyDenseModel()
    reranker = _DummyReranker()

    chunker = StructurePreservingChunker()
    from bl_pipeline.rag.schema import DocumentElement, ElementType
    els = [
        DocumentElement(
            element_type=ElementType.PARAGRAPH.value,
            paper_id="abu_ghannam_shaw_1980",
            page=4,
            section_path="3. Transition Onset",
            text="Abu-Ghannam and Shaw (1980) correlation for transition onset is Re_theta_t = 163 + exp(6.91 - Tu).",
        ),
        DocumentElement(
            element_type=ElementType.PARAGRAPH.value,
            paper_id="mayle_1991",
            page=6,
            section_path="2. Turbomachinery",
            text="Mayle (1991) proposed the onset correlation Re_theta_t = 400 * Tu^(-5/8) for turbomachinery flows.",
        ),
    ]
    chunks = chunker.chunk_elements(els)
    parents = [c for c in chunks if c.element_type == "parent"]
    children = [c for c in chunks if c.element_type != "parent"]

    store.upsert_chunks("parent", parents, dense.encode([c.content for c in parents]).tolist())
    store.upsert_chunks("text", children, dense.encode([c.content for c in children]).tolist())

    # 1. Verify ParentChildRetriever works without explicit token_counter
    pc = ParentChildRetriever(store.client, parent_collection="parent", token_budget=1024)
    hits = store.search("text", dense.encode(["Abu-Ghannam Shaw 163 6.91 Re_theta Tu"])[0].tolist(), limit=2)
    expanded = pc.expand_and_deduplicate(hits, max_parents=2)
    ctx_str = pc.format_llm_context_block(expanded, query="Abu-Ghannam Shaw correlation")
    assert "163" in ctx_str

    # 2. Verify ScientificRAG loads and retrieves across the multi-paper Qdrant store (open-corpus & paper-scoped)
    cfg = RAGConfig(retrieval_k=5, rerank_k=5, evidence_k=2, context_budget=1024, context_policy="reranked_pool_fill")
    rag = ScientificRAG(cfg, default_subword_token_counter, dense_model=dense, reranker=reranker)
    loaded_count = rag.load_from_qdrant(store)
    assert loaded_count == len(children)

    open_res = rag.retrieve("What is Abu-Ghannam and Shaw correlation 163 6.91 for Re_theta_t?", paper_id=None)
    assert "163" in open_res["context"]

    scoped_res = rag.retrieve("What is the onset correlation?", paper_id="mayle_1991")
    assert "400" in scoped_res["context"]
    assert "163" not in scoped_res["context"]
    print("PASS  test_unified_rag_on_39_paper_qdrant_store_and_parent_child")




def test_run_stage_wise_qasper_end_to_end():
    import argparse
    import json
    from pathlib import Path
    import tempfile
    from bl_pipeline.rag.run_stage_wise_qasper import run as run_qasper

    mock_qasper_dataset = {
        "1901.00001": {
            "title": "Boundary Layer and Scientific QA",
            "abstract": "We investigate transition onset and table-grounded question answering.",
            "full_text": [
                {
                    "section_name": "1 Introduction",
                    "paragraphs": [
                        "Abu-Ghannam and Shaw (1980) derived Re_theta_t = 163 + exp(6.91 - Tu) for transition onset.",
                        "Background paragraph on wind tunnel instrumentation.",
                    ],
                },
                {
                    "section_name": "2 Results",
                    "paragraphs": [
                        "As shown in Table 1, our model achieves 82.4 F1 using dropout 0.2.",
                    ],
                },
            ],
            "figures_and_tables": [
                {"caption": "Table 1: Dev F1 results across models.", "file": "Table1.png"},
            ],
            "qas": [
                {
                    "question_id": "q_answerable_1",
                    "question": "What F1 score is reported in Table 1?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": ["82.4 F1"],
                                "free_form_answer": "",
                                "yes_no": None,
                                "evidence": [
                                    "As shown in Table 1, our model achieves 82.4 F1 using dropout 0.2.",
                                    "FLOAT SELECTED: Table 1: Dev F1 results across models.",
                                ],
                            }
                        }
                    ],
                },
                {
                    "question_id": "q_unanswerable_2",
                    "question": "What is the hypersonic Mach 8 ablation rate?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": True,
                                "extractive_spans": [],
                                "free_form_answer": "",
                                "yes_no": None,
                                "evidence": [],
                            }
                        }
                    ],
                },
            ],
        }
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        dev_json = tmp / "qasper-dev-sample.json"
        dev_json.write_text(json.dumps(mock_qasper_dataset), encoding="utf-8")

        out_dir = tmp / "run_dep_bundle"
        args = argparse.Namespace(
            dev_path=str(dev_json),
            output_dir=str(out_dir),
            tokenizer="hf:BAAI/bge-small-en-v1.5",
            tokenizer_role="proxy",
            max_papers=0,
            max_gen_queries=0,
            seed=42,
            dense_model="BAAI/bge-small-en-v1.5",
            reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
            dense_revision=None,
            reranker_revision=None,
            retrieval_k=10,
            rerank_k=10,
            evidence_k=2,
            context_budget=512,
            gate_threshold=None,
            no_parent_expansion=False,
            context_policy="dependency_bundle",
            dependency_mode="automatic",
            evidence_selection_policy="paragraph_calibrated",
            citation_top_k=2,
            citation_min_logit=-5.0,
            citation_margin=2.0,
            max_citation_paragraphs=2,
            mmr_lambda=0.75,
            max_encoder_tokens=480,
            oracle_gold_evidence=False,
            llm_provider=None,
            llm_model=None,
            max_output_tokens=256,
            max_prompt_tokens=None,
            request_delay=0.0,
        )
        cfg = RAGConfig(
            retrieval_k=10, rerank_k=10, evidence_k=2, context_budget=512,
            context_policy="dependency_bundle", dependency_mode="automatic",
            evidence_selection_policy="paragraph_calibrated",
            citation_top_k=2, citation_min_logit=-5.0, citation_margin=2.0, max_citation_paragraphs=2,
        )
        pipeline = ScientificRAG(cfg, default_subword_token_counter, dense_model=_DummyDenseModel(), reranker=_DummyReranker())
        report = run_qasper(args, pipeline=pipeline, token_counter=default_subword_token_counter)
        assert report["questions"] == 2
        assert report["tokenizer_is_proxy"] is True
        assert report["context_policy"] == "dependency_bundle"
        assert report["evidence_selection_policy"] == "paragraph_calibrated"
        assert "30" in report["retrieval"]["reranked"]
        assert "trivial_baselines" in report
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["tokenizer_is_proxy"] is True
        assert manifest["tokenizer_role"] == "proxy"
    print("PASS  test_run_stage_wise_qasper_end_to_end")


if __name__ == "__main__":
    test_proxy_tokenizer_detection()
    test_qasper_float_isolation_and_overlong_segmentation()
    test_context_selection_policies_and_evidence_selector()
    test_unified_rag_on_39_paper_qdrant_store_and_parent_child()
    test_run_stage_wise_qasper_end_to_end()
    print("------------------------------------------------------------")
    print("All unified RAG & QASPER engineering tests passed!")
