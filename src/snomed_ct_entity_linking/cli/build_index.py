"""Build KRISSBERT vector index in Qdrant.

Usage:
    build-index [--recreate]

Builds the SNOMED entity linking index from:
- SNOMED CT terms (from terms.parquet)
- Training mention prototypes (from PhysioNet annotations)
- Athena/OMOP synonyms
- Ontology pseudo-sentences (from RF2 relationships)
"""

import argparse

from ..config import load_config
from ..data import load_snomed_rf2_data
from ..embedding import KrissbertEncoder
from ..indexing import (
    SnomedIndexBuilder,
    generate_ontology_pseudosentences,
    load_athena_synonyms,
    load_snomed_terms_for_indexing,
    load_train_mentions_with_context,
)
from ..vector_store import connect_qdrant


def main() -> None:
    """Build KRISSBERT vector index from all data sources."""
    parser = argparse.ArgumentParser(description="Build SNOMED KRISSBERT index")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for encoding (default: 256)",
    )
    parser.add_argument(
        "--skip-ontology",
        action="store_true",
        help="Skip ontology pseudo-sentences (fastest for testing, ~5x fewer entries)",
    )
    args = parser.parse_args()

    config = load_config()

    print("=" * 60)
    print("Building SNOMED KRISSBERT Index")
    print("=" * 60)

    # 1. Load SNOMED terms
    print("\n1. Loading SNOMED terms...")
    terms_df = load_snomed_terms_for_indexing(config.data.terms_parquet)
    print(f"   Loaded {len(terms_df):,} SNOMED terms")

    # Build concept_id -> semantic_tag mapping for ontology sentences
    concept_id_to_tag = dict(zip(terms_df["concept_id"], terms_df["semantic_tag"], strict=True))

    # Get unique concept IDs for Athena lookup
    snomed_concept_ids = set(terms_df["concept_id"].unique())

    # 2. Load training prototypes
    print("\n2. Loading training prototypes...")
    train_df = load_train_mentions_with_context(
        config.data.physionet.train_notes,
        config.data.physionet.train_annotations,
    )
    if len(train_df) > 0:
        print(f"   Loaded {len(train_df):,} training prototypes")
    else:
        print("   No training data available (skipping)")
        train_df = None

    # 3. Load Athena synonyms
    print("\n3. Loading Athena synonyms...")
    athena_df = load_athena_synonyms(
        config.data.athena.concept_file,
        config.data.athena.relationship_file,
        snomed_concept_ids,
    )
    if len(athena_df) > 0:
        print(f"   Loaded {len(athena_df):,} Athena synonyms")
    else:
        print("   No Athena data available (skipping)")
        athena_df = None

    # 4. Generate ontology pseudo-sentences
    if args.skip_ontology:
        print("\n4. Skipping ontology pseudo-sentences (--skip-ontology)")
        ontology_df = None
    elif config.data.snomed.relationship_file:
        print("\n4. Generating ontology pseudo-sentences...")
        relationships, desc_lookup, text_defs = load_snomed_rf2_data(
            config.data.snomed.relationship_file,
            config.data.snomed.description_file,
            config.data.snomed.text_definition_file,
        )
        ontology_df = generate_ontology_pseudosentences(
            terms_df,
            relationships,
            desc_lookup,
            text_defs,
            concept_id_to_tag,
        )
        if len(ontology_df) > 0:
            print(f"   Generated {len(ontology_df):,} ontology pseudo-sentences")
        else:
            ontology_df = None
    else:
        print("   No relationship file configured (skipping)")
        ontology_df = None

    # 5. Build index
    print("\n5. Initializing encoder and Qdrant...")
    encoder = KrissbertEncoder()
    client = connect_qdrant()

    builder = SnomedIndexBuilder(
        encoder=encoder,
        qdrant_client=client,
        collection_name=config.infrastructure.qdrant_collection,
    )

    print("\n6. Building index...")
    total = builder.build(
        terms_df=terms_df,
        train_df=train_df,
        athena_df=athena_df,
        ontology_df=ontology_df,
        batch_size=args.batch_size,
        show_progress=True,
        recreate_collection=args.recreate,
    )

    print("\n" + "=" * 60)
    print(f"Index built successfully: {total:,} vectors")
    print("=" * 60)


if __name__ == "__main__":
    main()
