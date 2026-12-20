
"""Answer-specific interactive Neo4j knowledge graph visualization."""

import logging
import math

import plotly.graph_objects as go
import streamlit as st

logger = logging.getLogger(__name__)


def _calculate_node_positions(nodes: list) -> dict:
    """Calculate deterministic circular positions for graph nodes."""
    node_count = len(nodes)
    radius = max(1.0, node_count / 5)
    positions = {}

    for index, node in enumerate(nodes):
        angle = (2 * math.pi * index / node_count) - math.pi / 2
        positions[node["id"]] = (
            radius * math.cos(angle),
            radius * math.sin(angle),
        )

    return positions


def _build_entity_name_map(nodes: list) -> dict:
    """Map internal entity IDs to readable entity names."""
    return {
        str(node["id"]): str(
            node.get("name", "Unknown entity")
        )
        for node in nodes
        if node.get("id") is not None
    }


def _resolve_entity_name(
    entity_value,
    entity_names: dict,
) -> str:
    """Resolve an entity ID to its readable name."""
    if entity_value is None:
        return "Unknown entity"

    entity_value = str(entity_value)

    return entity_names.get(entity_value, entity_value)


def _collect_edge_coordinates(
    relationships: list,
    positions: dict,
) -> tuple:
    """Collect relationship line coordinates and label positions."""
    edge_x = []
    edge_y = []
    label_x = []
    label_y = []
    labels = []

    for relationship in relationships:
        source = relationship.get("source")
        target = relationship.get("target")

        if source not in positions or target not in positions:
            continue

        source_x, source_y = positions[source]
        target_x, target_y = positions[target]

        edge_x.extend([source_x, target_x, None])
        edge_y.extend([source_y, target_y, None])
        label_x.append((source_x + target_x) / 2)
        label_y.append((source_y + target_y) / 2)

        labels.append(
            str(relationship.get("type", "RELATED_TO"))
        )

    return edge_x, edge_y, label_x, label_y, labels


def _build_edge_traces(
    relationships: list,
    positions: dict,
) -> tuple:
    """Build Plotly traces for graph relationships and their labels."""
    coordinates = _collect_edge_coordinates(
        relationships,
        positions,
    )

    edge_x, edge_y, label_x, label_y, labels = coordinates

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line={
            "width": 1.5,
            "color": "#8A94A6",
        },
        hoverinfo="none",
        name="Relationships",
    )

    label_trace = go.Scatter(
        x=label_x,
        y=label_y,
        mode="text",
        text=labels,
        textposition="middle center",
        textfont={"size": 9},
        hoverinfo="none",
        name="Relationship labels",
    )

    return edge_trace, label_trace


def _build_node_trace(nodes: list, positions: dict) -> go.Scatter:
    """Build the Plotly trace for graph entities."""
    node_x = []
    node_y = []
    labels = []
    hover_text = []

    for node in nodes:
        position_x, position_y = positions[node["id"]]

        name = str(node.get("name", "Unnamed entity"))
        entity_type = str(node.get("type", "UNKNOWN"))

        node_x.append(position_x)
        node_y.append(position_y)
        labels.append(name)

        hover_text.append(
            f"Entity: {name}<br>"
            f"Type: {entity_type}<br>"
            f"ID: {node['id']}"
        )

    return go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=labels,
        textposition="bottom center",
        hovertext=hover_text,
        hoverinfo="text",
        marker={
            "size": 25,
            "line": {
                "width": 1.5,
                "color": "#344054",
            },
        },
        name="Entities",
    )


def _configure_graph_layout(figure: go.Figure) -> None:
    """Configure interactive graph layout and navigation."""
    figure.update_layout(
        title="Relevant Knowledge Graph",
        showlegend=True,
        hovermode="closest",
        height=600,
        margin={
            "l": 20,
            "r": 20,
            "t": 60,
            "b": 20,
        },
        xaxis={
            "visible": False,
            "showgrid": False,
            "zeroline": False,
        },
        yaxis={
            "visible": False,
            "showgrid": False,
            "zeroline": False,
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        dragmode="pan",
    )


def _build_graph_figure(graph_data: dict) -> go.Figure | None:
    """Create an interactive Plotly graph from answer-specific graph data."""
    nodes = graph_data.get("nodes", [])
    relationships = graph_data.get("relationships", [])

    if not nodes:
        return None

    positions = _calculate_node_positions(nodes)

    edge_trace, label_trace = _build_edge_traces(
        relationships,
        positions,
    )

    node_trace = _build_node_trace(nodes, positions)

    figure = go.Figure(
        data=[
            edge_trace,
            label_trace,
            node_trace,
        ]
    )

    _configure_graph_layout(figure)

    return figure


def _render_graph_metrics(nodes: list, relationships: list) -> None:
    """Display graph entity and relationship counts."""
    columns = st.columns(2)

    with columns[0]:
        st.metric("Entities", len(nodes))

    with columns[1]:
        st.metric("Relationships", len(relationships))


def _render_document_provenance(documents: list) -> None:
    """Display document provenance associated with a graph element."""
    if not documents:
        st.caption("No document provenance available.")
        return

    for document in documents:
        if not isinstance(document, dict):
            continue

        filename = document.get("filename", "Unknown document")
        page = document.get("page_number")

        page_text = (
            f" — Page {page}"
            if page is not None
            else ""
        )

        st.caption(f"Source: {filename}{page_text}")


def _render_entity_details(nodes: list) -> None:
    """Display entity names, types and document provenance."""
    with st.expander("Entity details"):
        for node in nodes:
            st.markdown(
                f"- **{node.get('name', 'Unknown')}** "
                f"({node.get('type', 'UNKNOWN')})"
            )

            _render_document_provenance(
                node.get("documents", [])
            )


def _render_relationship_details(
    relationships: list,
    entity_names: dict,
) -> None:
    """Display readable relationship endpoints and provenance."""
    with st.expander("Relationship details"):
        if not relationships:
            st.caption("No relationships were returned.")
            return

        for relationship in relationships:
            source = _resolve_entity_name(
                relationship.get("source"),
                entity_names,
            )

            target = _resolve_entity_name(
                relationship.get("target"),
                entity_names,
            )

            relationship_type = relationship.get(
                "type",
                "RELATED_TO",
            )

            st.markdown(
                f"- **{source}** "
                f"**--{relationship_type}-->** "
                f"**{target}**"
            )

            description = relationship.get("description")

            if description:
                st.caption(description)

            _render_document_provenance(
                relationship.get("documents", [])
            )


def _render_source_details(sources: list[dict] | None) -> None:
    """Display document sources associated with the RAG answer."""
    if not sources:
        return

    with st.expander("Related document sources"):
        for source in sources:
            filename = source.get(
                "filename",
                "Unknown document",
            )

            page = source.get(
                "page",
                source.get("page_number"),
            )

            page_text = (
                f"Page {page}"
                if page is not None
                else "Page unavailable"
            )

            st.markdown(f"- **{filename}** — {page_text}")


def _render_graph_figure(
    figure: go.Figure,
    key: str,
) -> None:
    """Render the interactive Plotly graph."""
    st.plotly_chart(
        figure,
        width="stretch",
        key=key,
        config={
            "scrollZoom": True,
            "displaylogo": False,
            "responsive": True,
        },
    )


def _render_graph_content(
    graph_data: dict,
    sources: list[dict] | None,
    key: str,
) -> None:
    """Render graph visualization, details and document sources."""
    nodes = graph_data.get("nodes", [])
    relationships = graph_data.get("relationships", [])

    figure = _build_graph_figure(graph_data)

    if figure is None:
        st.info("No relevant graph relationships were found.")
        return

    entity_names = _build_entity_name_map(nodes)

    _render_graph_metrics(nodes, relationships)
    _render_graph_figure(figure, key)
    _render_entity_details(nodes)

    _render_relationship_details(
        relationships,
        entity_names,
    )

    _render_source_details(sources)


def render_answer_graph(
    graph_data: dict,
    question: str,
    sources: list[dict] | None = None,
    key: str | None = None,
) -> None:
    """
    Render the knowledge graph returned for a specific RAG answer.

    Graph data is supplied by the RAG workflow, avoiding a second
    Neo4j retrieval. Only the graph associated with the selected
    answer is displayed.
    """
    if not question or not question.strip():
        st.info("No question is available for graph visualization.")
        return

    st.markdown(f"**Question:** {question}")

    if not isinstance(graph_data, dict):
        st.warning("Graph data is unavailable for this answer.")
        return

    try:
        _render_graph_content(
            graph_data=graph_data,
            sources=sources,
            key=f"answer_graph_{key or 'default'}",
        )

    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception(
            "Could not render answer-specific knowledge graph."
        )
        st.error(
            "The knowledge graph could not be displayed. "
            "Please try again."
        )
