"""test_hierarchical_chunker.py — Unit test for Multi-Tier Hierarchical Tree Chunker."""
from bl_pipeline.rag.schema import DocumentElement, ElementType
from bl_pipeline.rag.hierarchical_chunker import HierarchicalTreeChunker


def test_hierarchical_tree_generation():
    chunker = HierarchicalTreeChunker()
    elements = [
        DocumentElement(
            element_type=ElementType.HEADING.value,
            text="3. Mathematical Model",
            page=1,
            heading_level=1,
            reading_order=1,
        ),
        DocumentElement(
            element_type=ElementType.HEADING.value,
            text="3.1 Intermittency Equation",
            page=1,
            heading_level=2,
            reading_order=2,
        ),
        DocumentElement(
            element_type=ElementType.PARAGRAPH.value,
            text="The transport equation for turbulent intermittency gamma is formulated with local variables to avoid non-local integrals across the boundary layer.",
            page=1,
            reading_order=3,
        ),
        DocumentElement(
            element_type=ElementType.EQUATION.value,
            text=r"\frac{\partial (\rho \gamma)}{\partial t} = P_\gamma - E_\gamma",
            equation_ref="3.1",
            page=1,
            reading_order=4,
        ),
        DocumentElement(
            element_type=ElementType.PARAGRAPH.value,
            text="Here P_gamma is the transition onset production term and E_gamma represents relaminarization.",
            page=1,
            reading_order=5,
        ),
    ]

    tree = chunker.build_tree(elements, paper_id="langtry_menter_2009")

    # 1. Root checks
    assert tree.root is not None
    assert tree.root.depth == 0
    assert tree.root.paper_id == "langtry_menter_2009"

    # 2. Hierarchy depth checks
    section_nodes = tree.section_nodes
    assert len(section_nodes) == 2  # H1 + H2
    h1 = [n for n in section_nodes if n.depth == 1][0]
    h2 = [n for n in section_nodes if n.depth == 2][0]

    assert h1.heading_title == "3. Mathematical Model"
    assert h2.heading_title == "3.1 Intermittency Equation"
    assert h2.parent_id == h1.node_id
    assert h1.node_id in h2.ancestor_ids

    # 3. Leaf checks
    leaves = tree.leaf_nodes
    assert len(leaves) >= 2  # paragraph + equation
    eq_leaf = [l for l in leaves if l.element_type == "equation"][0]
    assert eq_leaf.parent_id == h2.node_id
    assert h2.node_id in eq_leaf.ancestor_ids

    # 4. Sibling pointers
    assert leaves[0].sibling_next == leaves[1].node_id
    assert leaves[1].sibling_prev == leaves[0].node_id

    # 5. Variable zoom expansion
    enclosing_h2 = tree.get_enclosing_section(eq_leaf.node_id, target_depth=2)
    assert enclosing_h2 is not None
    assert enclosing_h2.node_id == h2.node_id

    enclosing_h1 = tree.get_enclosing_section(eq_leaf.node_id, target_depth=1)
    assert enclosing_h1 is not None
    assert enclosing_h1.node_id == h1.node_id

    # 6. Sibling window
    window = tree.get_sibling_window(eq_leaf.node_id, before=1, after=1)
    assert len(window) >= 2
    assert eq_leaf in window
