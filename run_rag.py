"""Run standalone RAG over one or more typed PDF artifacts."""
import argparse,json
from dataclasses import asdict
from pathlib import Path
from bl_pipeline.rag.config import RAGConfig,load_token_counter
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.schema import DocumentElement
from bl_pipeline.rag.llm_client import make_client,generate,build_prompt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--documents',nargs='+',required=True)
    p.add_argument('--question',required=True); p.add_argument('--tokenizer',required=True)
    p.add_argument('--paper_id'); p.add_argument('--output',required=True)
    p.add_argument('--context_budget',type=int,default=2048)
    p.add_argument('--llm_provider'); p.add_argument('--llm_model')
    p.add_argument('--filter',action='append',default=[],metavar='KEY=VALUE[,VALUE]',
                   help='payload filter, e.g. element_type=equation or section_path=Method,Results (repeatable)')
    p.add_argument('--query_routing',action='store_true'); p.add_argument('--dedup_pool',action='store_true')
    p.add_argument('--parent_rrf_weight',type=float,default=0.0)
    p.add_argument('--qdrant_path',help="':memory:', a directory, or an http(s) URL: dense search runs inside Qdrant")
    p.add_argument('--domain_pack'); p.add_argument('--normalize_symbols',action='store_true')
    p.add_argument('--reranker_model',default=RAGConfig.reranker_model)
    p.add_argument('--answer_mode',choices=['benchmark','cited'],default='benchmark',
                   help='cited: every sentence cites [S#] sources and is checked against them (needs an LLM)')
    p.add_argument('--citation_checker',choices=['nli','llm','lexical'],default='nli',
                   help='nli: local NLI cross-encoder; llm: the answering model as judge; lexical: word overlap (weak)')
    p.add_argument('--nli_model',default='cross-encoder/nli-deberta-v3-base')
    p.add_argument('--support_threshold',type=float,default=0.5)
    p.add_argument('--max_regenerations',type=int,default=1)
    p.add_argument('--on_unsupported',choices=['flag','drop'],default='flag')
    p.add_argument('--max_output_tokens',type=int,default=1024)
    a=p.parse_args()
    if bool(a.llm_provider)!=bool(a.llm_model): p.error('Supply both LLM provider and model, or neither')
    if a.answer_mode=='cited' and not a.llm_model: p.error('--answer_mode cited needs --llm_provider and --llm_model')
    elements=[]
    for path in a.documents:
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        elements.extend(DocumentElement.from_dict(e) for e in data['elements'])
    config=RAGConfig(context_budget=a.context_budget,query_routing=a.query_routing,dedup_pool=a.dedup_pool,
                     parent_rrf_weight=a.parent_rrf_weight,domain_pack=a.domain_pack,normalize_symbols=a.normalize_symbols,
                     reranker_model=a.reranker_model,source_labels='short' if a.answer_mode=='cited' else 'uuid')
    filters={}
    for spec in a.filter:
        key,_,value=spec.partition('=')
        if not key or not value: p.error(f'--filter needs KEY=VALUE, got {spec!r}')
        values=[v for v in value.split(',') if v]
        if not values: p.error(f'--filter needs KEY=VALUE, got {spec!r}')
        if key in ('page','heading_level'):  # integer fields: the string '3' would match nothing
            if not all(v.strip().isdigit() for v in values): p.error(f'--filter {key} needs integers, got {value!r}')
            values=[int(v) for v in values]
        filters[key]=values if len(values)>1 else values[0]
    store=None
    if a.qdrant_path:
        from sentence_transformers import SentenceTransformer
        from bl_pipeline.rag.qdrant_store import QdrantMultiTrackStore
        dense=SentenceTransformer(config.dense_model,revision=config.dense_revision)
        store=QdrantMultiTrackStore(a.qdrant_path,vector_size=dense.get_sentence_embedding_dimension())
        rag=ScientificRAG(config,load_token_counter(a.tokenizer),dense_model=dense,store=store)
    else:
        rag=ScientificRAG(config,load_token_counter(a.tokenizer))
    rag.index_elements(elements)
    trace=rag.retrieve(a.question,a.paper_id,filters=filters or None)
    result={'config':config.to_dict(),'tokenizer':a.tokenizer,'retrieval':trace}
    cited=None
    if a.answer_mode=='cited':
        cited=_cited_answer(a,rag,trace); result['cited_answer']=cited.to_dict()
    elif a.llm_model:
        result['generation']=asdict(generate(make_client(a.llm_provider),a.llm_model,build_prompt(a.question,trace['context'])))
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    if cited is not None:
        from bl_pipeline.rag.citations import format_for_terminal
        print(format_for_terminal(cited)); print()
    print(f'Saved {out}')

def _cited_answer(a,rag,trace):
    from bl_pipeline.rag.citations import (CitationChecker,LexicalScorer,LLMJudgeScorer,NLIScorer,
                                           answer_with_citations)
    client=make_client(a.llm_provider)
    ask=lambda prompt: generate(client,a.llm_model,prompt,max_tokens=a.max_output_tokens)
    if a.citation_checker=='nli': scorer=NLIScorer(a.nli_model)
    elif a.citation_checker=='llm': scorer=LLMJudgeScorer(lambda prompt: ask(prompt).answer,name=a.llm_model)
    else: scorer=LexicalScorer()
    chunks={c.chunk_id:c for c in rag.chunks}
    return answer_with_citations(a.question,trace,chunks,ask,CitationChecker(scorer,a.support_threshold),
                                 max_regenerations=a.max_regenerations,on_unsupported=a.on_unsupported)
if __name__=='__main__': main()
