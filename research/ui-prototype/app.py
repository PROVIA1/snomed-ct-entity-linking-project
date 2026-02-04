"""
SNOMED Entity Linking Demo - Streamlit UI.

A prototype UI for the SNOMED CT entity linking system.
Currently uses mock data; will connect to FastAPI service when ready.

Usage:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from mock_service import link_entities, SNOMEDCandidate, LinkedEntity

# Page configuration
st.set_page_config(
    page_title="SNOMED Entity Linking",
    page_icon="🏥",
    layout="wide",
)

# Custom CSS for better styling
st.markdown(
    """
    <style>
    .entity-highlight {
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 500;
    }
    .entity-clinical-finding {
        background-color: #e3f2fd;
        border: 1px solid #1976d2;
        color: #1565c0;
    }
    .entity-body-structure {
        background-color: #f3e5f5;
        border: 1px solid #7b1fa2;
        color: #6a1b9a;
    }
    .entity-procedure {
        background-color: #e8f5e9;
        border: 1px solid #388e3c;
        color: #2e7d32;
    }
    .candidate-card {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 8px;
    }
    .score-badge {
        background-color: #28a745;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.85em;
    }
    .score-badge-medium {
        background-color: #ffc107;
        color: #212529;
    }
    .score-badge-low {
        background-color: #dc3545;
        color: white;
    }
    .snomed-id {
        font-family: monospace;
        color: #6c757d;
    }
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_entity_class(entity_type: str) -> str:
    """Map entity type to CSS class."""
    type_lower = entity_type.lower().replace(" ", "-")
    return f"entity-{type_lower}"


def get_score_class(score: float) -> str:
    """Get score badge class based on score value."""
    if score >= 0.85:
        return "score-badge"
    elif score >= 0.7:
        return "score-badge score-badge-medium"
    else:
        return "score-badge score-badge-low"


def highlight_entities_in_text(text: str, entities: list[LinkedEntity]) -> str:
    """Create HTML with highlighted entities."""
    if not entities:
        return text

    # Sort by start position (reverse to process from end)
    sorted_entities = sorted(entities, key=lambda x: x.start, reverse=True)

    result = text
    for entity in sorted_entities:
        css_class = get_entity_class(entity.entity_type)
        highlighted = f'<span class="entity-highlight {css_class}">{entity.mention}</span>'
        result = result[: entity.start] + highlighted + result[entity.end :]

    return result


def render_candidate(candidate: SNOMEDCandidate, rank: int) -> None:
    """Render a single SNOMED candidate."""
    score_class = get_score_class(candidate.score)
    score_pct = f"{candidate.score * 100:.1f}%"

    st.markdown(
        f"""
        <div class="candidate-card">
            <strong>#{rank}</strong> {candidate.term}
            <span class="{score_class}">{score_pct}</span>
            <br/>
            <small>
                <span class="snomed-id">SCTID: {candidate.concept_id}</span>
                &nbsp;|&nbsp;
                <em>{candidate.fsn}</em>
            </small>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    # Header
    st.markdown(
        """
        <div class="main-header">
            <h1>SNOMED CT Entity Linking</h1>
            <p>Extract medical entities and link them to SNOMED CT concepts</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar settings
    with st.sidebar:
        st.header("Settings")

        top_k = st.slider(
            "Candidates per entity",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of SNOMED candidate concepts to show per entity",
        )

        threshold = st.slider(
            "Score threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Minimum similarity score for candidates",
        )

        st.divider()

        st.markdown("### Legend")
        st.markdown(
            """
            <span class="entity-highlight entity-clinical-finding">Clinical Finding</span><br/>
            <span class="entity-highlight entity-body-structure">Body Structure</span><br/>
            <span class="entity-highlight entity-procedure">Procedure</span>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        st.markdown("### Example Inputs")
        example_texts = [
            "Patient has chest pain and fever",
            "Patient presents with shortness of breath and swelling in the lower extremities",
            "Performed laparoscopic cholecystectomy for gallstones",
        ]

        for i, example in enumerate(example_texts):
            if st.button(f"Try Example {i + 1}", key=f"example_{i}"):
                st.session_state.input_text = example

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Clinical Text")

        # Text input
        default_text = st.session_state.get("input_text", "Patient has chest pain and fever")
        input_text = st.text_area(
            "Enter clinical text:",
            value=default_text,
            height=150,
            label_visibility="collapsed",
            placeholder="Enter clinical text here...",
        )

        # Process button
        process_clicked = st.button("Extract & Link Entities", type="primary", use_container_width=True)

    # Process and display results
    if process_clicked or "last_result" in st.session_state:
        if process_clicked:
            with st.spinner("Processing..."):
                result = link_entities(input_text, top_k=top_k, threshold=threshold)
                st.session_state.last_result = result
                st.session_state.last_input = input_text
        else:
            result = st.session_state.last_result
            input_text = st.session_state.last_input

        with col1:
            st.divider()
            st.subheader("Annotated Text")

            highlighted_html = highlight_entities_in_text(result.text, result.entities)
            st.markdown(
                f'<div style="font-size: 1.1em; line-height: 1.8;">{highlighted_html}</div>',
                unsafe_allow_html=True,
            )

            st.caption(f"Processing time: {result.processing_time_ms:.0f}ms | Entities found: {len(result.entities)}")

        with col2:
            st.subheader("Linked SNOMED Concepts")

            if not result.entities:
                st.info("No medical entities detected in the text.")
            else:
                for entity in result.entities:
                    css_class = get_entity_class(entity.entity_type)

                    with st.expander(
                        f"**{entity.mention}** ({entity.entity_type}) - {len(entity.candidates)} candidates",
                        expanded=True,
                    ):
                        if entity.candidates:
                            for rank, candidate in enumerate(entity.candidates, 1):
                                render_candidate(candidate, rank)
                        else:
                            st.warning("No candidates above threshold.")

    # Footer
    st.divider()
    st.caption(
        "This is a prototype using mock data. "
        "The actual service will use GLiNER for entity extraction and KRISSBERT for SNOMED linking."
    )


if __name__ == "__main__":
    main()
