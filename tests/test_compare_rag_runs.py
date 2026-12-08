from scripts.compare_rag_runs import paired_cluster_bootstrap


def record(paper, evidence, answer):
    refs = [{'answer': 'target', 'type': 'extractive', 'evidence': ['gold']}]
    rankings = {key: [{'chunk_id': 'x', 'evidence': evidence}] if evidence else []
                for key in ('dense', 'bm25', 'hybrid', 'reranked')}
    return {
        'paper_id': paper, 'references': refs, 'predicted_evidence': evidence,
        'predicted_answer': answer, 'generation': {'status': 'ok'},
        'retrieval': {'rankings': rankings, 'context': 'gold' if evidence else '',
                      'gate': {'abstain': False}},
    }


def test_paired_bootstrap_keeps_paper_clusters_and_reports_right_minus_left():
    left = {'q1': record('p1', [], ''), 'q2': record('p1', [], ''),
            'q3': record('p2', ['gold'], 'target')}
    right = {'q1': record('p1', ['gold'], 'target'), 'q2': record('p1', ['gold'], 'target'),
             'q3': record('p2', ['gold'], 'target')}
    result = paired_cluster_bootstrap(left, right, samples=200, seed=7)
    assert result['matched_questions'] == 3
    assert result['matched_papers'] == 2
    assert result['metrics']['answer_f1']['paired_difference_right_minus_left'] == 2/3
    assert result['metrics']['context.gold_evidence_recall']['paired_difference_right_minus_left'] == 2/3
