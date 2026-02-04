"""
SNOMED Entity Linking Demo - Streamlit UI.

A prototype UI for the SNOMED CT entity linking system.
Features:
- Hoverable entity spans with tooltip showing selected concept
- Click to select alternative SNOMED concepts (annotation mode)
- Export annotations

Usage:
    streamlit run app.py
"""
from __future__ import annotations

import json
import streamlit as st
import streamlit.components.v1 as components

from mock_service import link_entities, SNOMEDCandidate, LinkedEntity, EntityLinkingResponse

# Page configuration
st.set_page_config(
    page_title="SNOMED Entity Linking",
    page_icon="🏥",
    layout="wide",
)


def get_entity_color(entity_type: str) -> tuple[str, str, str]:
    """Return (background, border, text) colors for entity type."""
    colors = {
        "clinical finding": ("#e3f2fd", "#1976d2", "#1565c0"),
        "body structure": ("#f3e5f5", "#7b1fa2", "#6a1b9a"),
        "procedure": ("#e8f5e9", "#388e3c", "#2e7d32"),
    }
    return colors.get(entity_type.lower(), ("#f5f5f5", "#9e9e9e", "#616161"))


def get_score_color(score: float) -> str:
    """Get color based on score value."""
    if score >= 0.85:
        return "#28a745"
    elif score >= 0.7:
        return "#ffc107"
    else:
        return "#dc3545"


def init_session_state():
    """Initialize session state variables."""
    if "annotations" not in st.session_state:
        st.session_state.annotations = {}  # entity_key -> selected concept_id
    if "selected_entity" not in st.session_state:
        st.session_state.selected_entity = None
    if "last_result" not in st.session_state:
        st.session_state.last_result = None


def get_entity_key(entity: LinkedEntity) -> str:
    """Generate unique key for an entity."""
    return f"{entity.start}_{entity.end}_{entity.mention}"


def get_selected_concept(entity: LinkedEntity) -> SNOMEDCandidate | None:
    """Get the currently selected concept for an entity."""
    key = get_entity_key(entity)
    selected_id = st.session_state.annotations.get(key)

    if selected_id:
        for c in entity.candidates:
            if c.concept_id == selected_id:
                return c

    # Default to top candidate
    return entity.candidates[0] if entity.candidates else None


def build_interactive_text_html(text: str, entities: list[LinkedEntity]) -> str:
    """Build HTML with interactive hoverable/clickable entity spans."""
    if not entities:
        return f'<div class="annotated-text">{text}</div>'

    # Sort by start position (reverse to process from end)
    sorted_entities = sorted(entities, key=lambda x: x.start, reverse=True)

    result = text
    for entity in sorted_entities:
        key = get_entity_key(entity)
        selected = get_selected_concept(entity)
        bg, border, text_color = get_entity_color(entity.entity_type)

        # Build tooltip content
        if selected:
            tooltip = f"{selected.term} (SCTID: {selected.concept_id})"
            is_corrected = key in st.session_state.annotations
            correction_indicator = ' ✓' if is_corrected else ''
        else:
            tooltip = "No concept selected"
            correction_indicator = ''

        span_html = f'''<span
            class="entity-span"
            data-entity-key="{key}"
            data-tooltip="{tooltip}"
            style="
                background-color: {bg};
                border: 1px solid {border};
                color: {text_color};
                padding: 2px 6px;
                border-radius: 4px;
                cursor: pointer;
                position: relative;
            "
        >{entity.mention}{correction_indicator}</span>'''

        result = result[:entity.start] + span_html + result[entity.end:]

    return f'<div class="annotated-text">{result}</div>'


def render_entity_annotation_panel(entity: LinkedEntity):
    """Render the annotation panel for selecting concepts."""
    key = get_entity_key(entity)
    selected = get_selected_concept(entity)
    bg, border, text_color = get_entity_color(entity.entity_type)

    st.markdown(
        f'''<div style="
            background-color: {bg};
            border: 2px solid {border};
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 16px;
        ">
            <strong style="color: {text_color}; font-size: 1.1em;">"{entity.mention}"</strong>
            <span style="color: #666; margin-left: 8px;">({entity.entity_type})</span>
        </div>''',
        unsafe_allow_html=True,
    )

    if not entity.candidates:
        st.warning("No SNOMED candidates available for this entity.")
        return

    # Build options for radio selection
    options = []
    for i, c in enumerate(entity.candidates):
        score_pct = f"{c.score * 100:.1f}%"
        score_color = get_score_color(c.score)
        options.append({
            "concept_id": c.concept_id,
            "label": f"{c.term}",
            "sublabel": f"SCTID: {c.concept_id} | {c.fsn} | Score: {score_pct}",
            "score": c.score,
        })

    # Find current selection index
    current_idx = 0
    if key in st.session_state.annotations:
        for i, opt in enumerate(options):
            if opt["concept_id"] == st.session_state.annotations[key]:
                current_idx = i
                break

    # Radio selection with custom formatting
    st.markdown("**Select the correct SNOMED concept:**")

    for i, opt in enumerate(options):
        score_color = get_score_color(opt["score"])
        col1, col2 = st.columns([0.05, 0.95])

        with col1:
            is_selected = st.checkbox(
                "",
                value=(i == current_idx),
                key=f"radio_{key}_{i}",
                label_visibility="collapsed",
            )

        with col2:
            st.markdown(
                f'''<div style="
                    background-color: {'#e8f5e9' if i == current_idx else '#f8f9fa'};
                    border: 1px solid {'#4caf50' if i == current_idx else '#dee2e6'};
                    border-radius: 6px;
                    padding: 8px 12px;
                    margin-bottom: 4px;
                    cursor: pointer;
                ">
                    <strong>{opt["label"]}</strong>
                    <span style="
                        background-color: {score_color};
                        color: white;
                        padding: 2px 8px;
                        border-radius: 12px;
                        font-size: 0.8em;
                        margin-left: 8px;
                    ">{opt["score"]*100:.0f}%</span>
                    <br/>
                    <small style="color: #666;">{opt["sublabel"]}</small>
                </div>''',
                unsafe_allow_html=True,
            )

        if is_selected and (key not in st.session_state.annotations or
                           st.session_state.annotations[key] != opt["concept_id"]):
            st.session_state.annotations[key] = opt["concept_id"]
            st.rerun()


def render_annotations_summary(entities: list[LinkedEntity]):
    """Render a summary of all annotations."""
    if not st.session_state.annotations:
        return

    st.markdown("---")
    st.markdown("### Annotations Summary")

    data = []
    for entity in entities:
        key = get_entity_key(entity)
        selected = get_selected_concept(entity)
        if selected:
            is_corrected = key in st.session_state.annotations
            data.append({
                "Mention": entity.mention,
                "Type": entity.entity_type,
                "Selected Concept": selected.term,
                "SCTID": selected.concept_id,
                "Corrected": "Yes" if is_corrected else "No (default)",
            })

    if data:
        st.dataframe(data, use_container_width=True)


def export_annotations(result: EntityLinkingResponse) -> dict:
    """Export annotations as JSON."""
    output = {
        "text": result.text,
        "entities": [],
    }

    for entity in result.entities:
        key = get_entity_key(entity)
        selected = get_selected_concept(entity)

        entity_data = {
            "mention": entity.mention,
            "start": entity.start,
            "end": entity.end,
            "entity_type": entity.entity_type,
            "selected_concept": None,
            "was_corrected": key in st.session_state.annotations,
            "all_candidates": [
                {
                    "concept_id": c.concept_id,
                    "term": c.term,
                    "fsn": c.fsn,
                    "score": c.score,
                }
                for c in entity.candidates
            ],
        }

        if selected:
            entity_data["selected_concept"] = {
                "concept_id": selected.concept_id,
                "term": selected.term,
                "fsn": selected.fsn,
                "score": selected.score,
            }

        output["entities"].append(entity_data)

    return output


def main():
    init_session_state()

    # Custom CSS
    st.markdown(
        """
        <style>
        .annotated-text {
            font-size: 1.2em;
            line-height: 2;
            padding: 16px;
            background-color: #fafafa;
            border-radius: 8px;
            border: 1px solid #e0e0e0;
        }
        .entity-span {
            transition: all 0.2s ease;
        }
        .entity-span:hover {
            filter: brightness(0.95);
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
        }
        .entity-span::after {
            content: attr(data-tooltip);
            position: absolute;
            bottom: 100%;
            left: 50%;
            transform: translateX(-50%);
            background-color: #333;
            color: white;
            padding: 6px 10px;
            border-radius: 4px;
            font-size: 0.75em;
            white-space: nowrap;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.2s;
            z-index: 1000;
        }
        .entity-span:hover::after {
            opacity: 1;
        }
        .main-header {
            text-align: center;
            padding: 1rem 0 2rem 0;
        }
        .stRadio > label {
            display: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Header
    st.markdown(
        """
        <div class="main-header">
            <h1>🏥 SNOMED CT Entity Linking</h1>
            <p>Extract medical entities, view predictions, and annotate corrections</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        top_k = st.slider(
            "Candidates per entity",
            min_value=1,
            max_value=10,
            value=5,
        )

        threshold = st.slider(
            "Score threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
        )

        st.divider()

        st.markdown("### 🎨 Legend")
        st.markdown(
            """
            <div style="line-height: 2.2;">
            <span style="background-color: #e3f2fd; border: 1px solid #1976d2; color: #1565c0; padding: 2px 8px; border-radius: 4px;">Clinical Finding</span><br/>
            <span style="background-color: #f3e5f5; border: 1px solid #7b1fa2; color: #6a1b9a; padding: 2px 8px; border-radius: 4px;">Body Structure</span><br/>
            <span style="background-color: #e8f5e9; border: 1px solid #388e3c; color: #2e7d32; padding: 2px 8px; border-radius: 4px;">Procedure</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        st.markdown("### 📝 Examples")
        examples = [
            "Patient has chest pain and fever",
            "Patient presents with shortness of breath and swelling in the lower extremities",
            "Performed laparoscopic cholecystectomy for gallstones",
        ]

        for i, ex in enumerate(examples):
            if st.button(f"Example {i + 1}", key=f"ex_{i}", use_container_width=True):
                st.session_state.input_text = ex
                st.session_state.annotations = {}
                st.session_state.selected_entity = None
                st.session_state.last_result = None

    # Main content
    col_input, col_annotate = st.columns([1.2, 0.8])

    with col_input:
        st.subheader("📄 Input Clinical Text")

        default_text = st.session_state.get("input_text", "Patient has chest pain and fever")
        input_text = st.text_area(
            "Enter clinical text:",
            value=default_text,
            height=120,
            label_visibility="collapsed",
            placeholder="Enter clinical text here...",
        )

        process_clicked = st.button(
            "🔍 Extract & Link Entities",
            type="primary",
            use_container_width=True,
        )

        if process_clicked:
            with st.spinner("Processing..."):
                result = link_entities(input_text, top_k=top_k, threshold=threshold)
                st.session_state.last_result = result
                st.session_state.last_input = input_text
                st.session_state.annotations = {}
                st.session_state.selected_entity = None

        # Display results
        if st.session_state.last_result:
            result = st.session_state.last_result

            st.divider()
            st.subheader("🏷️ Annotated Text")
            st.caption("Hover over entities for info. Click an entity below to change its concept.")

            # Render interactive text
            html = build_interactive_text_html(result.text, result.entities)
            st.markdown(html, unsafe_allow_html=True)

            st.caption(
                f"Processing time: {result.processing_time_ms:.0f}ms | "
                f"Entities: {len(result.entities)} | "
                f"Corrections: {len(st.session_state.annotations)}"
            )

            # Entity selection buttons
            if result.entities:
                st.markdown("**Select entity to annotate:**")
                cols = st.columns(min(len(result.entities), 4))
                for i, entity in enumerate(result.entities):
                    key = get_entity_key(entity)
                    is_corrected = key in st.session_state.annotations
                    label = f"{'✓ ' if is_corrected else ''}{entity.mention}"

                    with cols[i % len(cols)]:
                        if st.button(label, key=f"select_{key}", use_container_width=True):
                            st.session_state.selected_entity = key

    with col_annotate:
        if st.session_state.last_result:
            result = st.session_state.last_result

            st.subheader("✏️ Annotation Panel")

            if st.session_state.selected_entity:
                # Find the selected entity
                for entity in result.entities:
                    if get_entity_key(entity) == st.session_state.selected_entity:
                        render_entity_annotation_panel(entity)
                        break
            else:
                st.info("👆 Click an entity above to select and annotate it.")

            # Export section
            st.divider()
            st.subheader("💾 Export")

            col_export1, col_export2 = st.columns(2)

            with col_export1:
                if st.button("📋 Copy JSON", use_container_width=True):
                    export_data = export_annotations(result)
                    st.code(json.dumps(export_data, indent=2), language="json")

            with col_export2:
                export_data = export_annotations(result)
                st.download_button(
                    "⬇️ Download JSON",
                    data=json.dumps(export_data, indent=2),
                    file_name="annotations.json",
                    mime="application/json",
                    use_container_width=True,
                )

            # Summary table
            render_annotations_summary(result.entities)

    # Footer
    st.divider()
    st.caption(
        "🔬 Prototype using mock data | "
        "Production: GLiNER (entity extraction) + KRISSBERT (SNOMED linking)"
    )


if __name__ == "__main__":
    main()
