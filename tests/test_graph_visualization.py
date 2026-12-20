
"""Tests for answer-specific knowledge graph visualization."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import plotly.graph_objects as go
import pytest

from frontend import graph_visualization


def test_calculate_node_positions_returns_empty_dict_for_empty_nodes():
    """Return no positions when the graph has no nodes."""
    # pylint: disable=protected-access
    assert not graph_visualization._calculate_node_positions([])


def test_calculate_node_positions_handles_single_node():
    """Place a single node at the top of the circular layout."""
    # pylint: disable=protected-access
    nodes = [{"id": "python"}]

    positions = graph_visualization._calculate_node_positions(nodes)

    assert len(positions) == 1
    assert positions["python"][0] == pytest.approx(0.0)
    assert positions["python"][1] == pytest.approx(-1.0)


def test_calculate_node_positions_is_deterministic():
    """Generate repeatable positions for the same node ordering."""
    # pylint: disable=protected-access
    nodes = [
        {"id": "python"},
        {"id": "langchain"},
        {"id": "neo4j"},
    ]

    first = graph_visualization._calculate_node_positions(nodes)
    second = graph_visualization._calculate_node_positions(nodes)

    assert first == second
    assert set(first) == {"python", "langchain", "neo4j"}


def test_build_entity_name_map_skips_nodes_without_ids():
    """Only map entities that have an ID."""
    # pylint: disable=protected-access
    nodes = [
        {"id": "python", "name": "Python"},
        {"name": "Unknown"},
        {"id": "neo4j", "name": "Neo4j"},
    ]

    result = graph_visualization._build_entity_name_map(nodes)

    assert result == {
        "python": "Python",
        "neo4j": "Neo4j",
    }


def test_resolve_entity_name_handles_known_and_unknown_ids():
    """Resolve known entity IDs and preserve unknown identifiers."""
    # pylint: disable=protected-access
    entity_names = {"python": "Python"}

    assert graph_visualization._resolve_entity_name(
        "python",
        entity_names,
    ) == "Python"

    assert graph_visualization._resolve_entity_name(
        "unknown",
        entity_names,
    ) == "unknown"

    assert graph_visualization._resolve_entity_name(
        None,
        entity_names,
    ) == "Unknown entity"


def test_collect_edge_coordinates_skips_missing_endpoints():
    """Only collect relationships whose endpoints have positions."""
    # pylint: disable=protected-access
    positions = {
        "python": (0.0, 1.0),
        "neo4j": (1.0, 0.0),
    }
    relationships = [
        {
            "source": "python",
            "target": "neo4j",
            "type": "USES",
        },
        {
            "source": "python",
            "target": "missing",
            "type": "RELATED_TO",
        },
    ]

    result = graph_visualization._collect_edge_coordinates(
        relationships,
        positions,
    )

    edge_x, edge_y, label_x, label_y, labels = result

    assert edge_x == [0.0, 1.0, None]
    assert edge_y == [1.0, 0.0, None]
    assert label_x == [0.5]
    assert label_y == [0.5]
    assert labels == ["USES"]


def test_build_graph_figure_returns_none_without_nodes():
    """Do not create a Plotly figure for an empty graph."""
    # pylint: disable=protected-access
    result = graph_visualization._build_graph_figure({
        "nodes": [],
        "relationships": [],
    })

    assert result is None


def test_build_graph_figure_creates_expected_traces():
    """Create relationship, label and entity traces."""
    # pylint: disable=protected-access
    graph_data = {
        "nodes": [
            {"id": "python", "name": "Python", "type": "LANGUAGE"},
            {"id": "neo4j", "name": "Neo4j", "type": "DATABASE"},
        ],
        "relationships": [
            {
                "source": "python",
                "target": "neo4j",
                "type": "USES",
            },
        ],
    }

    figure = graph_visualization._build_graph_figure(graph_data)

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 3

    assert figure.data[0].name == "Relationships"
    assert figure.data[0].mode == "lines"

    assert figure.data[1].name == "Relationship labels"
    assert list(figure.data[1].text) == ["USES"]

    assert figure.data[2].name == "Entities"
    assert list(figure.data[2].text) == ["Python", "Neo4j"]

    assert figure.layout.title.text == "Relevant Knowledge Graph"


def test_build_graph_figure_preserves_parallel_relationships():
    """Display multiple relationship types between the same two entities."""
    # pylint: disable=protected-access
    graph_data = {
        "nodes": [
            {"id": "mahesh", "name": "Mahesh", "type": "PERSON"},
            {
                "id": "university",
                "name": "University",
                "type": "INSTITUTION",
            },
        ],
        "relationships": [
            {
                "source": "mahesh",
                "target": "university",
                "type": "STUDIED_AT",
                "properties": {
                    "duration": "2023–2025",
                    "cgpa": 8.5,
                },
            },
            {
                "source": "mahesh",
                "target": "university",
                "type": "RESEARCHED_AT",
                "properties": {
                    "research_area": "Machine Learning",
                },
            },
            {
                "source": "mahesh",
                "target": "university",
                "type": "GRADUATED_FROM",
            },
        ],
    }

    figure = graph_visualization._build_graph_figure(graph_data)

    assert isinstance(figure, go.Figure)

    relationship_trace = next(
        trace for trace in figure.data
        if trace.name == "Relationships"
    )
    label_trace = next(
        trace for trace in figure.data
        if trace.name == "Relationship labels"
    )

    # Each relationship should contribute its own edge.
    assert relationship_trace.mode == "lines"
    assert list(label_trace.text) == [
        "STUDIED_AT",
        "RESEARCHED_AT",
        "GRADUATED_FROM",
    ]


def test_render_document_provenance_displays_filename_and_page(
    monkeypatch,
):
    """Display provenance for valid document records."""
    # pylint: disable=protected-access
    streamlit = SimpleNamespace(caption=MagicMock())
    monkeypatch.setattr(graph_visualization, "st", streamlit)

    graph_visualization._render_document_provenance([
        {
            "filename": "report.pdf",
            "page_number": 5,
        },
    ])

    streamlit.caption.assert_called_once_with(
        "Source: report.pdf — Page 5"
    )


def test_render_document_provenance_handles_empty_documents(monkeypatch):
    """Display a fallback when document provenance is unavailable."""
    # pylint: disable=protected-access
    streamlit = SimpleNamespace(caption=MagicMock())
    monkeypatch.setattr(graph_visualization, "st", streamlit)

    graph_visualization._render_document_provenance([])

    streamlit.caption.assert_called_once_with(
        "No document provenance available."
    )


def test_render_source_details_handles_empty_sources(monkeypatch):
    """Avoid rendering an expander when there are no sources."""
    # pylint: disable=protected-access
    streamlit = SimpleNamespace(expander=MagicMock())
    monkeypatch.setattr(graph_visualization, "st", streamlit)

    graph_visualization._render_source_details([])

    streamlit.expander.assert_not_called()


def test_render_source_details_displays_source_information(monkeypatch):
    """Display filenames and page numbers for answer sources."""
    # pylint: disable=protected-access
    streamlit = SimpleNamespace(
        expander=MagicMock(return_value=nullcontext()),
        markdown=MagicMock(),
    )
    monkeypatch.setattr(graph_visualization, "st", streamlit)

    graph_visualization._render_source_details([
        {
            "filename": "report.pdf",
            "page": 4,
        },
        {
            "filename": "notes.md",
        },
    ])

    streamlit.expander.assert_called_once_with(
        "Related document sources"
    )
    assert streamlit.markdown.call_count == 2
    streamlit.markdown.assert_any_call(
        "- **report.pdf** — Page 4"
    )
    streamlit.markdown.assert_any_call(
        "- **notes.md** — Page unavailable"
    )


def test_render_answer_graph_rejects_empty_question(monkeypatch):
    """Do not render a graph when the question is missing."""
    streamlit = SimpleNamespace(info=MagicMock())
    render_content = MagicMock()

    monkeypatch.setattr(graph_visualization, "st", streamlit)
    monkeypatch.setattr(
        graph_visualization,
        "_render_graph_content",
        render_content,
    )

    graph_visualization.render_answer_graph(
        graph_data={"nodes": [], "relationships": []},
        question=" ",
    )

    streamlit.info.assert_called_once_with(
        "No question is available for graph visualization."
    )
    render_content.assert_not_called()


def test_render_answer_graph_rejects_non_dictionary_graph(monkeypatch):
    """Show a warning when graph data is not a dictionary."""
    streamlit = SimpleNamespace(
        markdown=MagicMock(),
        warning=MagicMock(),
    )
    render_content = MagicMock()

    monkeypatch.setattr(graph_visualization, "st", streamlit)
    monkeypatch.setattr(
        graph_visualization,
        "_render_graph_content",
        render_content,
    )

    graph_visualization.render_answer_graph(
        graph_data=None,
        question="What is Python?",
    )

    streamlit.warning.assert_called_once_with(
        "Graph data is unavailable for this answer."
    )
    render_content.assert_not_called()


def test_render_answer_graph_passes_answer_data_to_renderer(monkeypatch):
    """Pass the selected answer's graph, sources and unique key."""
    streamlit = SimpleNamespace(markdown=MagicMock())
    render_content = MagicMock()

    monkeypatch.setattr(graph_visualization, "st", streamlit)
    monkeypatch.setattr(
        graph_visualization,
        "_render_graph_content",
        render_content,
    )

    graph_data = {
        "nodes": [{"id": "python"}],
        "relationships": [],
    }
    sources = [{"filename": "report.pdf"}]

    graph_visualization.render_answer_graph(
        graph_data=graph_data,
        question="What is Python?",
        sources=sources,
        key="session-1_message-1",
    )

    streamlit.markdown.assert_called_once_with(
        "**Question:** What is Python?"
    )
    render_content.assert_called_once_with(
        graph_data=graph_data,
        sources=sources,
        key="answer_graph_session-1_message-1",
    )


def test_render_answer_graph_handles_rendering_exception(monkeypatch):
    """Report rendering errors without crashing the chat interface."""
    streamlit = SimpleNamespace(
        markdown=MagicMock(),
        error=MagicMock(),
    )
    render_content = MagicMock(
        side_effect=ValueError("Invalid graph data")
    )

    monkeypatch.setattr(graph_visualization, "st", streamlit)
    monkeypatch.setattr(
        graph_visualization,
        "_render_graph_content",
        render_content,
    )

    graph_visualization.render_answer_graph(
        graph_data={"nodes": [], "relationships": []},
        question="What is Python?",
    )

    streamlit.error.assert_called_once_with(
        "The knowledge graph could not be displayed. "
        "Please try again."
    )
