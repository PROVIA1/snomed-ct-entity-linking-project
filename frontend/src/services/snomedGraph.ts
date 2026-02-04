// Mock SNOMED CT hierarchy data
// In production, this would come from the SNOMED CT API

export interface ConceptNode {
  conceptId: string;
  term: string;
  fsn: string;
  semanticTag: string;
}

export interface ConceptHierarchy {
  concept: ConceptNode;
  parents: ConceptNode[];      // is-a relationships (going up)
  children: ConceptNode[];     // is-a relationships (going down)
  attributes: Array<{          // Other relationships
    type: string;
    target: ConceptNode;
  }>;
}

// Mock hierarchy data for our concepts
const MOCK_HIERARCHIES: Record<string, ConceptHierarchy> = {
  '29857009': {
    concept: { conceptId: '29857009', term: 'Chest pain', fsn: 'Chest pain (finding)', semanticTag: 'finding' },
    parents: [
      { conceptId: '22253000', term: 'Pain', fsn: 'Pain (finding)', semanticTag: 'finding' },
      { conceptId: '301857004', term: 'Finding of region of thorax', fsn: 'Finding of region of thorax (finding)', semanticTag: 'finding' },
    ],
    children: [
      { conceptId: '426396005', term: 'Cardiac chest pain', fsn: 'Cardiac chest pain (finding)', semanticTag: 'finding' },
      { conceptId: '274668005', term: 'Acute chest pain', fsn: 'Acute chest pain (finding)', semanticTag: 'finding' },
      { conceptId: '102588006', term: 'Non-cardiac chest pain', fsn: 'Non-cardiac chest pain (finding)', semanticTag: 'finding' },
    ],
    attributes: [
      { type: 'Finding site', target: { conceptId: '51185008', term: 'Thoracic structure', fsn: 'Thoracic structure (body structure)', semanticTag: 'body structure' } },
    ],
  },
  '426396005': {
    concept: { conceptId: '426396005', term: 'Cardiac chest pain', fsn: 'Cardiac chest pain (finding)', semanticTag: 'finding' },
    parents: [
      { conceptId: '29857009', term: 'Chest pain', fsn: 'Chest pain (finding)', semanticTag: 'finding' },
    ],
    children: [
      { conceptId: '194828000', term: 'Angina pectoris', fsn: 'Angina pectoris (disorder)', semanticTag: 'disorder' },
    ],
    attributes: [
      { type: 'Finding site', target: { conceptId: '80891009', term: 'Heart', fsn: 'Heart structure (body structure)', semanticTag: 'body structure' } },
    ],
  },
  '386661006': {
    concept: { conceptId: '386661006', term: 'Fever', fsn: 'Fever (finding)', semanticTag: 'finding' },
    parents: [
      { conceptId: '386725007', term: 'Body temperature finding', fsn: 'Body temperature finding (finding)', semanticTag: 'finding' },
      { conceptId: '404684003', term: 'Clinical finding', fsn: 'Clinical finding (finding)', semanticTag: 'finding' },
    ],
    children: [
      { conceptId: '426000000', term: 'Fever with chills', fsn: 'Fever with chills (finding)', semanticTag: 'finding' },
      { conceptId: '62507009', term: 'Low grade fever', fsn: 'Low grade fever (finding)', semanticTag: 'finding' },
      { conceptId: '50177009', term: 'Intermittent fever', fsn: 'Intermittent fever (finding)', semanticTag: 'finding' },
    ],
    attributes: [],
  },
  '267036007': {
    concept: { conceptId: '267036007', term: 'Dyspnea', fsn: 'Dyspnea (finding)', semanticTag: 'finding' },
    parents: [
      { conceptId: '23924001', term: 'Respiratory finding', fsn: 'Respiratory finding (finding)', semanticTag: 'finding' },
    ],
    children: [
      { conceptId: '60845006', term: 'Dyspnea on exertion', fsn: 'Dyspnea on exertion (finding)', semanticTag: 'finding' },
      { conceptId: '161941007', term: 'Shortness of breath at rest', fsn: 'Shortness of breath at rest (finding)', semanticTag: 'finding' },
    ],
    attributes: [
      { type: 'Finding site', target: { conceptId: '20139000', term: 'Respiratory system', fsn: 'Respiratory system structure (body structure)', semanticTag: 'body structure' } },
    ],
  },
  '45595009': {
    concept: { conceptId: '45595009', term: 'Laparoscopic cholecystectomy', fsn: 'Laparoscopic cholecystectomy (procedure)', semanticTag: 'procedure' },
    parents: [
      { conceptId: '38102005', term: 'Cholecystectomy', fsn: 'Cholecystectomy (procedure)', semanticTag: 'procedure' },
      { conceptId: '234319005', term: 'Laparoscopic procedure', fsn: 'Laparoscopic surgical procedure (procedure)', semanticTag: 'procedure' },
    ],
    children: [],
    attributes: [
      { type: 'Procedure site', target: { conceptId: '28231008', term: 'Gallbladder', fsn: 'Gallbladder structure (body structure)', semanticTag: 'body structure' } },
      { type: 'Method', target: { conceptId: '129304002', term: 'Excision', fsn: 'Excision - action (qualifier value)', semanticTag: 'qualifier value' } },
    ],
  },
  '235919008': {
    concept: { conceptId: '235919008', term: 'Cholelithiasis', fsn: 'Cholelithiasis (disorder)', semanticTag: 'disorder' },
    parents: [
      { conceptId: '155831002', term: 'Disorder of gallbladder', fsn: 'Disorder of gallbladder (disorder)', semanticTag: 'disorder' },
    ],
    children: [
      { conceptId: '60513005', term: 'Calculus of gallbladder', fsn: 'Calculus of gallbladder (disorder)', semanticTag: 'disorder' },
      { conceptId: '698480009', term: 'Asymptomatic gallstones', fsn: 'Asymptomatic gallstones (disorder)', semanticTag: 'disorder' },
    ],
    attributes: [
      { type: 'Finding site', target: { conceptId: '28231008', term: 'Gallbladder', fsn: 'Gallbladder structure (body structure)', semanticTag: 'body structure' } },
    ],
  },
  '44054006': {
    concept: { conceptId: '44054006', term: 'Type 2 diabetes mellitus', fsn: 'Type 2 diabetes mellitus (disorder)', semanticTag: 'disorder' },
    parents: [
      { conceptId: '73211009', term: 'Diabetes mellitus', fsn: 'Diabetes mellitus (disorder)', semanticTag: 'disorder' },
    ],
    children: [
      { conceptId: '237599002', term: 'Insulin treated type 2 diabetes', fsn: 'Insulin treated Type 2 diabetes mellitus (disorder)', semanticTag: 'disorder' },
      { conceptId: '313436004', term: 'Type 2 diabetes without complication', fsn: 'Type 2 diabetes mellitus without complication (disorder)', semanticTag: 'disorder' },
    ],
    attributes: [
      { type: 'Associated morphology', target: { conceptId: '107669003', term: 'Metabolic dysfunction', fsn: 'Metabolic dysfunction (morphologic abnormality)', semanticTag: 'morphologic abnormality' } },
    ],
  },
  '38341003': {
    concept: { conceptId: '38341003', term: 'Hypertensive disorder', fsn: 'Hypertensive disorder, systemic arterial (disorder)', semanticTag: 'disorder' },
    parents: [
      { conceptId: '49601007', term: 'Disorder of cardiovascular system', fsn: 'Disorder of cardiovascular system (disorder)', semanticTag: 'disorder' },
    ],
    children: [
      { conceptId: '59621000', term: 'Essential hypertension', fsn: 'Essential hypertension (disorder)', semanticTag: 'disorder' },
      { conceptId: '194774006', term: 'Secondary hypertension', fsn: 'Secondary hypertension (disorder)', semanticTag: 'disorder' },
      { conceptId: '78975002', term: 'Malignant hypertension', fsn: 'Malignant hypertensive disorder (disorder)', semanticTag: 'disorder' },
    ],
    attributes: [
      { type: 'Finding site', target: { conceptId: '59820001', term: 'Blood vessel', fsn: 'Blood vessel structure (body structure)', semanticTag: 'body structure' } },
    ],
  },
  '61685007': {
    concept: { conceptId: '61685007', term: 'Lower extremity', fsn: 'Lower limb structure (body structure)', semanticTag: 'body structure' },
    parents: [
      { conceptId: '66019005', term: 'Limb', fsn: 'Limb structure (body structure)', semanticTag: 'body structure' },
    ],
    children: [
      { conceptId: '68367000', term: 'Thigh', fsn: 'Thigh structure (body structure)', semanticTag: 'body structure' },
      { conceptId: '30021000', term: 'Lower leg', fsn: 'Lower leg structure (body structure)', semanticTag: 'body structure' },
      { conceptId: '56459004', term: 'Foot', fsn: 'Foot structure (body structure)', semanticTag: 'body structure' },
    ],
    attributes: [],
  },
  '12738006': {
    concept: { conceptId: '12738006', term: 'Brain', fsn: 'Brain structure (body structure)', semanticTag: 'body structure' },
    parents: [
      { conceptId: '25087005', term: 'Central nervous system', fsn: 'Central nervous system structure (body structure)', semanticTag: 'body structure' },
    ],
    children: [
      { conceptId: '83251001', term: 'Frontal lobe', fsn: 'Frontal lobe structure (body structure)', semanticTag: 'body structure' },
      { conceptId: '180921003', term: 'Parietal lobe', fsn: 'Parietal lobe structure (body structure)', semanticTag: 'body structure' },
      { conceptId: '31065004', term: 'Temporal lobe', fsn: 'Temporal lobe structure (body structure)', semanticTag: 'body structure' },
      { conceptId: '113305005', term: 'Occipital lobe', fsn: 'Occipital lobe structure (body structure)', semanticTag: 'body structure' },
    ],
    attributes: [],
  },
  '83251001': {
    concept: { conceptId: '83251001', term: 'Frontal lobe', fsn: 'Frontal lobe structure (body structure)', semanticTag: 'body structure' },
    parents: [
      { conceptId: '12738006', term: 'Brain', fsn: 'Brain structure (body structure)', semanticTag: 'body structure' },
      { conceptId: '68594002', term: 'Cerebral hemisphere', fsn: 'Cerebral hemisphere structure (body structure)', semanticTag: 'body structure' },
    ],
    children: [
      { conceptId: '84782009', term: 'Prefrontal cortex', fsn: 'Prefrontal cortex structure (body structure)', semanticTag: 'body structure' },
      { conceptId: '50339003', term: 'Motor cortex', fsn: 'Motor cortex structure (body structure)', semanticTag: 'body structure' },
    ],
    attributes: [],
  },
  '113091000': {
    concept: { conceptId: '113091000', term: 'Magnetic resonance imaging', fsn: 'Magnetic resonance imaging (procedure)', semanticTag: 'procedure' },
    parents: [
      { conceptId: '363679005', term: 'Imaging', fsn: 'Imaging (procedure)', semanticTag: 'procedure' },
    ],
    children: [
      { conceptId: '241601008', term: 'MRI of brain', fsn: 'Magnetic resonance imaging of brain (procedure)', semanticTag: 'procedure' },
      { conceptId: '241620005', term: 'MRI of spine', fsn: 'Magnetic resonance imaging of spine (procedure)', semanticTag: 'procedure' },
    ],
    attributes: [
      { type: 'Using device', target: { conceptId: '277002', term: 'MRI scanner', fsn: 'Magnetic resonance imaging unit (physical object)', semanticTag: 'physical object' } },
    ],
  },
  '52988006': {
    concept: { conceptId: '52988006', term: 'Lesion', fsn: 'Lesion (morphologic abnormality)', semanticTag: 'morphologic abnormality' },
    parents: [
      { conceptId: '49755003', term: 'Morphologic abnormality', fsn: 'Morphologic abnormality (morphologic abnormality)', semanticTag: 'morphologic abnormality' },
    ],
    children: [
      { conceptId: '125605004', term: 'Fracture', fsn: 'Fracture (morphologic abnormality)', semanticTag: 'morphologic abnormality' },
      { conceptId: '4147007', term: 'Mass', fsn: 'Mass (morphologic abnormality)', semanticTag: 'morphologic abnormality' },
    ],
    attributes: [],
  },
  '65124004': {
    concept: { conceptId: '65124004', term: 'Swelling', fsn: 'Swelling (finding)', semanticTag: 'finding' },
    parents: [
      { conceptId: '404684003', term: 'Clinical finding', fsn: 'Clinical finding (finding)', semanticTag: 'finding' },
    ],
    children: [
      { conceptId: '267038008', term: 'Edema', fsn: 'Edema (finding)', semanticTag: 'finding' },
      { conceptId: '102572006', term: 'Peripheral edema', fsn: 'Peripheral edema (finding)', semanticTag: 'finding' },
    ],
    attributes: [],
  },
};

// Generate a default hierarchy for concepts not in our mock data
function generateDefaultHierarchy(conceptId: string): ConceptHierarchy {
  return {
    concept: {
      conceptId,
      term: 'Unknown concept',
      fsn: `Unknown concept (${conceptId})`,
      semanticTag: 'unknown',
    },
    parents: [
      { conceptId: '138875005', term: 'SNOMED CT Concept', fsn: 'SNOMED CT Concept (SNOMED RT+CTV3)', semanticTag: 'SNOMED RT+CTV3' },
    ],
    children: [],
    attributes: [],
  };
}

export function getConceptHierarchy(conceptId: string): ConceptHierarchy {
  return MOCK_HIERARCHIES[conceptId] || generateDefaultHierarchy(conceptId);
}

export function getSemanticTagColor(semanticTag: string): { bg: string; border: string; text: string } {
  const tag = semanticTag.toLowerCase();

  if (tag.includes('finding') || tag.includes('disorder')) {
    return { bg: '#dbeafe', border: '#3b82f6', text: '#1e40af' };
  }
  if (tag.includes('body') || tag.includes('structure')) {
    return { bg: '#f3e8ff', border: '#a855f7', text: '#7c3aed' };
  }
  if (tag.includes('procedure')) {
    return { bg: '#dcfce7', border: '#22c55e', text: '#166534' };
  }
  if (tag.includes('morphologic')) {
    return { bg: '#fef3c7', border: '#f59e0b', text: '#b45309' };
  }
  if (tag.includes('qualifier') || tag.includes('physical')) {
    return { bg: '#fce7f3', border: '#ec4899', text: '#be185d' };
  }

  return { bg: '#f1f5f9', border: '#94a3b8', text: '#475569' };
}
