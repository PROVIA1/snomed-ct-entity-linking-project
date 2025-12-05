# SNOMED CT Entity Linking

This repository contains an implementation and experimental framework for SNOMED CT entity linking, developed in the context of the SNOMED CT Entity Linking Challenge. The challenge focuses on linking spans of clinical text to standardized concepts in the SNOMED CT ontology, using annotated discharge summaries derived from MIMIC-IV-Note.

The purpose of this project is to provide a structured foundation for exploring and evaluating various entity-linking approaches using the challenge dataset and the SNOMED CT terminology.

---

## Background

The SNOMED CT Entity Linking Challenge released a large corpus of de-identified clinical notes annotated with SNOMED CT Concept IDs. The task is to identify mention spans in clinical text and accurately link them to the correct concept in the SNOMED CT hierarchy.

---

## Obtaining Data

### 1. SNOMED CT Terminology

Access to SNOMED CT requires registration through SNOMED International.

Steps:

1. Create an account at:  
   https://www.snomed.org/get-snomed
2. Log into the MLDS (Member Licensing and Distribution Service).
3. Download the SNOMED CT International Edition in RF2 format.

Once you have obtained the SNOMED CT RF2 files, you can construct a graph representation of the terminology using the `snomed_graph` library:

https://github.com/VerataiLtd/snomed_graph/tree/main/snomed_graph

---

### 2. Challenge Dataset

The SNOMED CT Entity Linking Challenge dataset is hosted on PhysioNet: https://physionet.org/content/snomed-ct-entity-challenge/1.1.0/ 

Access requires:

- A PhysioNet account  
- Completion of required data-use certifications



