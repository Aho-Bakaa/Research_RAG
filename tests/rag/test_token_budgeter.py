"""Regression tests for budgeted evidence packing."""
from bl_pipeline.rag.token_budgeter import RetrievedFocalItem, SemanticTokenBudgeter

def test_semantic_token_budgeter_formatting():
    budgeter=SemanticTokenBudgeter(total_token_budget=1000,token_counter=lambda text:len(text.split()))
    item=RetrievedFocalItem(item_id='item_123',paper_id='paper',element_type='equation',
                           content=r'\frac{x}{y} = 3',page=4,section_path='Results',
                           parent_section_text='Supporting explanation.')
    context=budgeter.format_calibrated_context([item])
    assert r'\frac{x}{y} = 3' in context
    assert 'Supporting explanation.' in context
    assert 'page=4' in context
    assert budgeter.last_result.token_count<=1000

def test_semantic_token_budgeter_empty():
    budgeter=SemanticTokenBudgeter(token_counter=lambda text:len(text.split()))
    assert budgeter.format_calibrated_context([])==''
