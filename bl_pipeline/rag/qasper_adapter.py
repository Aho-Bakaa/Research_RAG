"""Adapter from official QASPER JSON to the standalone RAG schema.

This track uses supplied paper text and figure/table captions. It does not
exercise PDF parsing or provide the underlying figure/table contents.
"""
from .schema import DocumentElement


def qasper_elements(paper_id, paper):
    elements = []

    def add(text, section, kind='paragraph', evidence=None):
        if not text or not text.strip():
            return
        elements.append(DocumentElement(
            paper_id=paper_id, page=0, element_type=kind,
            text=text, section_path=section, reading_order=len(elements),
            metadata={'source_evidence': [evidence if evidence is not None else text],
                      'input_format': 'qasper_preparsed',
                      'page_provenance': 'unavailable'},
        ))

    add(paper.get('abstract', ''), 'Abstract')
    for i, section in enumerate(paper.get('full_text', [])):
        path = f'{i}: {section.get("section_name") or "Untitled"}'
        for paragraph in section.get('paragraphs', []):
            add(paragraph, path)
    for i, floating in enumerate(paper.get('figures_and_tables', [])):
        caption = floating.get('caption', '')
        add(caption, f'Figure/table {i}', 'figure', f'FLOAT SELECTED: {caption}')
    return elements
