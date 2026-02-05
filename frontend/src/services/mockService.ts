import { EntityLinkingResponse, LinkedEntity } from '../types';

// Realistic mock data with proper score distributions
// Top-k filtering and threshold work as expected in real systems
const MOCK_ENTITIES: Record<string, LinkedEntity[]> = {
  'Patient has chest pain and fever': [
    {
      mention: 'chest pain',
      entityType: 'Clinical finding',
      start: 12,
      end: 22,
      candidates: [
        { conceptId: '29857009', term: 'Chest pain', fsn: 'Chest pain (finding)', semanticTag: 'finding', score: 0.9523 },
        { conceptId: '426396005', term: 'Cardiac chest pain', fsn: 'Cardiac chest pain (finding)', semanticTag: 'finding', score: 0.8891 },
        { conceptId: '274668005', term: 'Acute chest pain', fsn: 'Acute chest pain (finding)', semanticTag: 'finding', score: 0.8756 },
        { conceptId: '102588006', term: 'Non-cardiac chest pain', fsn: 'Non-cardiac chest pain (finding)', semanticTag: 'finding', score: 0.7234 },
        { conceptId: '301756003', term: 'Chest wall pain', fsn: 'Chest wall pain (finding)', semanticTag: 'finding', score: 0.6845 },
        { conceptId: '10601006', term: 'Pain in chest on breathing', fsn: 'Pain in chest on breathing (finding)', semanticTag: 'finding', score: 0.6123 },
        { conceptId: '25064002', term: 'Headache', fsn: 'Headache (finding)', semanticTag: 'finding', score: 0.3123 },
      ],
    },
    {
      mention: 'fever',
      entityType: 'Clinical finding',
      start: 27,
      end: 32,
      candidates: [
        { conceptId: '386661006', term: 'Fever', fsn: 'Fever (finding)', semanticTag: 'finding', score: 0.9812 },
        { conceptId: '248427009', term: 'High temperature', fsn: 'Febrile (finding)', semanticTag: 'finding', score: 0.8934 },
        { conceptId: '426000000', term: 'Fever with chills', fsn: 'Fever with chills (finding)', semanticTag: 'finding', score: 0.7456 },
        { conceptId: '164288004', term: 'Pyrexia of unknown origin', fsn: 'Pyrexia of unknown origin (finding)', semanticTag: 'finding', score: 0.6823 },
        { conceptId: '62507009', term: 'Low grade fever', fsn: 'Low grade fever (finding)', semanticTag: 'finding', score: 0.5654 },
        { conceptId: '50177009', term: 'Intermittent fever', fsn: 'Intermittent fever (finding)', semanticTag: 'finding', score: 0.4234 },
      ],
    },
  ],
  'Patient presents with shortness of breath and swelling in the lower extremities': [
    {
      mention: 'shortness of breath',
      entityType: 'Clinical finding',
      start: 22,
      end: 41,
      candidates: [
        { conceptId: '267036007', term: 'Dyspnea', fsn: 'Dyspnea (finding)', semanticTag: 'finding', score: 0.9645 },
        { conceptId: '230145002', term: 'Difficulty breathing', fsn: 'Difficulty breathing (finding)', semanticTag: 'finding', score: 0.9234 },
        { conceptId: '60845006', term: 'Dyspnea on exertion', fsn: 'Dyspnea on exertion (finding)', semanticTag: 'finding', score: 0.7567 },
        { conceptId: '161941007', term: 'Shortness of breath at rest', fsn: 'Shortness of breath at rest (finding)', semanticTag: 'finding', score: 0.7234 },
        { conceptId: '23141003', term: 'Gasping', fsn: 'Gasping (finding)', semanticTag: 'finding', score: 0.4789 },
      ],
    },
    {
      mention: 'swelling',
      entityType: 'Clinical finding',
      start: 46,
      end: 54,
      candidates: [
        { conceptId: '65124004', term: 'Swelling', fsn: 'Swelling (finding)', semanticTag: 'finding', score: 0.9423 },
        { conceptId: '267038008', term: 'Edema', fsn: 'Edema (finding)', semanticTag: 'finding', score: 0.9156 },
        { conceptId: '102572006', term: 'Peripheral edema', fsn: 'Peripheral edema (finding)', semanticTag: 'finding', score: 0.7734 },
        { conceptId: '271808009', term: 'Ankle swelling', fsn: 'Ankle swelling (finding)', semanticTag: 'finding', score: 0.6123 },
        { conceptId: '248490000', term: 'Tissue swelling', fsn: 'Tissue swelling (finding)', semanticTag: 'finding', score: 0.5567 },
        { conceptId: '443827001', term: 'Localized edema', fsn: 'Localized edema (finding)', semanticTag: 'finding', score: 0.4234 },
      ],
    },
    {
      mention: 'lower extremities',
      entityType: 'Body structure',
      start: 62,
      end: 79,
      candidates: [
        { conceptId: '61685007', term: 'Lower extremity', fsn: 'Lower limb structure (body structure)', semanticTag: 'body structure', score: 0.9734 },
        { conceptId: '30021000', term: 'Lower leg', fsn: 'Lower leg structure (body structure)', semanticTag: 'body structure', score: 0.7923 },
        { conceptId: '362793004', term: 'Leg', fsn: 'Entire lower limb (body structure)', semanticTag: 'body structure', score: 0.7456 },
        { conceptId: '56459004', term: 'Foot', fsn: 'Foot structure (body structure)', semanticTag: 'body structure', score: 0.5234 },
        { conceptId: '72696002', term: 'Knee', fsn: 'Knee region structure (body structure)', semanticTag: 'body structure', score: 0.4892 },
      ],
    },
  ],
  'Performed laparoscopic cholecystectomy for gallstones': [
    {
      mention: 'laparoscopic cholecystectomy',
      entityType: 'Procedure',
      start: 10,
      end: 38,
      candidates: [
        { conceptId: '45595009', term: 'Laparoscopic cholecystectomy', fsn: 'Laparoscopic cholecystectomy (procedure)', semanticTag: 'procedure', score: 0.9867 },
        { conceptId: '38102005', term: 'Cholecystectomy', fsn: 'Cholecystectomy (procedure)', semanticTag: 'procedure', score: 0.8234 },
        { conceptId: '173780001', term: 'Open cholecystectomy', fsn: 'Open cholecystectomy (procedure)', semanticTag: 'procedure', score: 0.6567 },
        { conceptId: '234319005', term: 'Laparoscopic surgery', fsn: 'Laparoscopic surgical procedure (procedure)', semanticTag: 'procedure', score: 0.5892 },
        { conceptId: '116028008', term: 'Biliary operation', fsn: 'Surg proc on biliary tract (procedure)', semanticTag: 'procedure', score: 0.4234 },
      ],
    },
    {
      mention: 'gallstones',
      entityType: 'Clinical finding',
      start: 43,
      end: 53,
      candidates: [
        { conceptId: '235919008', term: 'Cholelithiasis', fsn: 'Cholelithiasis (disorder)', semanticTag: 'disorder', score: 0.9645 },
        { conceptId: '266474003', term: 'Gallstone', fsn: 'Gallstone (finding)', semanticTag: 'finding', score: 0.9423 },
        { conceptId: '60513005', term: 'Calculus of gallbladder', fsn: 'Calculus of gallbladder (disorder)', semanticTag: 'disorder', score: 0.8123 },
        { conceptId: '36118008', term: 'Biliary calculus', fsn: 'Calculus in biliary tract (disorder)', semanticTag: 'disorder', score: 0.6567 },
        { conceptId: '235920002', term: 'Cholecystolithiasis', fsn: 'Cholecystolithiasis (disorder)', semanticTag: 'disorder', score: 0.5234 },
        { conceptId: '698480009', term: 'Asymptomatic gallstones', fsn: 'Asymptomatic gallstones (disorder)', semanticTag: 'disorder', score: 0.3892 },
      ],
    },
  ],
  'Patient diagnosed with type 2 diabetes mellitus and hypertension': [
    {
      mention: 'type 2 diabetes mellitus',
      entityType: 'Clinical finding',
      start: 24,
      end: 48,
      candidates: [
        { conceptId: '44054006', term: 'Type 2 diabetes mellitus', fsn: 'Type 2 diabetes mellitus (disorder)', semanticTag: 'disorder', score: 0.9912 },
        { conceptId: '73211009', term: 'Diabetes mellitus', fsn: 'Diabetes mellitus (disorder)', semanticTag: 'disorder', score: 0.8567 },
        { conceptId: '46635009', term: 'Type 1 diabetes mellitus', fsn: 'Type 1 diabetes mellitus (disorder)', semanticTag: 'disorder', score: 0.5234 },
        { conceptId: '237599002', term: 'Insulin treated type 2 diabetes', fsn: 'Insulin treated Type 2 diabetes mellitus (disorder)', semanticTag: 'disorder', score: 0.4892 },
      ],
    },
    {
      mention: 'hypertension',
      entityType: 'Clinical finding',
      start: 53,
      end: 65,
      candidates: [
        { conceptId: '38341003', term: 'Hypertensive disorder', fsn: 'Hypertensive disorder, systemic arterial (disorder)', semanticTag: 'disorder', score: 0.9734 },
        { conceptId: '59621000', term: 'Essential hypertension', fsn: 'Essential hypertension (disorder)', semanticTag: 'disorder', score: 0.9456 },
        { conceptId: '194774006', term: 'Secondary hypertension', fsn: 'Secondary hypertension (disorder)', semanticTag: 'disorder', score: 0.6234 },
        { conceptId: '78975002', term: 'Malignant hypertension', fsn: 'Malignant hypertensive disorder (disorder)', semanticTag: 'disorder', score: 0.5123 },
        { conceptId: '1201005', term: 'Benign hypertension', fsn: 'Benign essential hypertension (disorder)', semanticTag: 'disorder', score: 0.4567 },
      ],
    },
  ],
  'MRI of the brain revealed a lesion in the frontal lobe': [
    {
      mention: 'MRI',
      entityType: 'Procedure',
      start: 0,
      end: 3,
      candidates: [
        { conceptId: '113091000', term: 'Magnetic resonance imaging', fsn: 'Magnetic resonance imaging (procedure)', semanticTag: 'procedure', score: 0.9823 },
        { conceptId: '241601008', term: 'MRI of brain', fsn: 'Magnetic resonance imaging of brain (procedure)', semanticTag: 'procedure', score: 0.9456 },
        { conceptId: '77477000', term: 'CT scan', fsn: 'Computerized axial tomography (procedure)', semanticTag: 'procedure', score: 0.3892 },
      ],
    },
    {
      mention: 'brain',
      entityType: 'Body structure',
      start: 11,
      end: 16,
      candidates: [
        { conceptId: '12738006', term: 'Brain', fsn: 'Brain structure (body structure)', semanticTag: 'body structure', score: 0.9912 },
        { conceptId: '119235005', term: 'Brain part', fsn: 'Brain part (body structure)', semanticTag: 'body structure', score: 0.7234 },
        { conceptId: '372073000', term: 'Cerebral structure', fsn: 'Cerebral structure (body structure)', semanticTag: 'body structure', score: 0.6567 },
      ],
    },
    {
      mention: 'lesion',
      entityType: 'Clinical finding',
      start: 28,
      end: 34,
      candidates: [
        { conceptId: '52988006', term: 'Lesion', fsn: 'Lesion (morphologic abnormality)', semanticTag: 'morphologic abnormality', score: 0.9234 },
        { conceptId: '300577008', term: 'Finding of lesion', fsn: 'Finding of lesion (finding)', semanticTag: 'finding', score: 0.8567 },
        { conceptId: '125605004', term: 'Fracture', fsn: 'Fracture (morphologic abnormality)', semanticTag: 'morphologic abnormality', score: 0.2892 },
      ],
    },
    {
      mention: 'frontal lobe',
      entityType: 'Body structure',
      start: 42,
      end: 54,
      candidates: [
        { conceptId: '83251001', term: 'Frontal lobe', fsn: 'Frontal lobe structure (body structure)', semanticTag: 'body structure', score: 0.9867 },
        { conceptId: '180920002', term: 'Frontal region of brain', fsn: 'Frontal region of brain (body structure)', semanticTag: 'body structure', score: 0.8234 },
        { conceptId: '180921003', term: 'Parietal lobe', fsn: 'Parietal lobe structure (body structure)', semanticTag: 'body structure', score: 0.4123 },
      ],
    },
  ],
};

// Simulate processing delay
const delay = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

export async function linkEntities(
  text: string,
  topK: number = 5,
  threshold: number = 0.5
): Promise<EntityLinkingResponse> {
  const startTime = performance.now();

  // Simulate API latency (150-400ms like a real model)
  await delay(150 + Math.random() * 250);

  let entities: LinkedEntity[] = [];

  // Check for exact match
  if (MOCK_ENTITIES[text]) {
    entities = JSON.parse(JSON.stringify(MOCK_ENTITIES[text]));
  } else {
    // Try partial matching
    for (const mockEntities of Object.values(MOCK_ENTITIES)) {
      for (const entity of mockEntities) {
        const mentionLower = entity.mention.toLowerCase();
        const textLower = text.toLowerCase();
        const idx = textLower.indexOf(mentionLower);

        if (idx >= 0) {
          entities.push({
            ...entity,
            mention: text.slice(idx, idx + entity.mention.length),
            start: idx,
            end: idx + entity.mention.length,
            candidates: [...entity.candidates],
          });
        }
      }
    }
  }

  // Apply threshold and top-k filtering (realistic behavior)
  entities = entities.map(entity => ({
    ...entity,
    candidates: entity.candidates
      .filter(c => c.score >= threshold)
      .slice(0, topK),
  }));

  // Remove entities with no candidates after filtering
  entities = entities.filter(e => e.candidates.length > 0);

  const processingTimeMs = performance.now() - startTime;

  return {
    text,
    entities,
    processingTimeMs,
  };
}

export const EXAMPLE_TEXTS = [
  'Patient has chest pain and fever',
  'Patient presents with shortness of breath and swelling in the lower extremities',
  'Performed laparoscopic cholecystectomy for gallstones',
  'Patient diagnosed with type 2 diabetes mellitus and hypertension',
  'MRI of the brain revealed a lesion in the frontal lobe',
];
