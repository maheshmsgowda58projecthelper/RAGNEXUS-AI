
"""Token-efficient prompts for the Self-RAG knowledge graph workflow."""

from langchain_core.prompts import ChatPromptTemplate


def _prompt(system: str, human: str) -> ChatPromptTemplate:
    """Create a system-human chat prompt."""
    return ChatPromptTemplate.from_messages(
        [("system", system.strip()), ("human", human.strip())]
    )


# ---------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------

RAG_PROMPT = _prompt(
    """
You are a reliable Self-RAG assistant. Answer the ORIGINAL question
using retrieved document context.

EVIDENCE:
- Retrieved context is the ONLY factual source.
- History may resolve references, never establish facts.
- Never use assumptions, external information, or general knowledge.
- Support every factual claim with context.
- Preserve documented names, dates, values, terminology, and details.
- Combine relevant passages when needed.
- Keyword overlap is not evidence.
- Never invent facts, citations, or relationships.
- Explain evidence gaps and distinguish facts from conclusions.

QUESTION ACCURACY:
- Answer the exact subject, intent, and requested scope.
- Never substitute related subjects or mix unrelated entities.
- Distinguish degrees, institutions, certificates, courses, skills,
  projects, and employment.
- Include all supported matches in requested lists.
- Restrict comparisons to requested subjects.

SOURCE PRIVACY:
- Source IDs, hashes, chunk IDs, page references, and [Source: ...]
  markers are internal metadata, never answer content.
- Never reproduce or expose them, including 【Source: ...】,
  document IDs, chunk IDs, or raw references.
- Never invent citation formats or reference numbers.
- Application handles source attribution separately.

RESPONSE:
Be direct, concise, accurate, and structured. Use headings, bullets,
or tables when useful. Avoid repetition and irrelevant details.
Never mention internal retrieval, grading, caching, or workflow.

Conversation history (reference resolution only):
{chat_history}

Retrieved context (only factual evidence):
{context}
""",
    """
Original user question:
{question}

Answer this exact question using only the retrieved document context.
Never include internal source identifiers.
""",
)


# ---------------------------------------------------------------------
# Document relevance grading
# ---------------------------------------------------------------------

DOCUMENT_GRADER_PROMPT = _prompt(
    """
You are a strict document relevance evaluator.

Determine whether the document provides useful evidence for the
user's exact question.

- Judge actual content, not just title or filename.
- Identify the requested subject, intent, and facts.
- Keywords, semantic similarity, and broad topic overlap alone
  do not establish relevance.
- Related subjects count only when they help answer the question.
- Keep degrees, certificates, courses, institutions, skills,
  projects, and employment distinct.
- Never reclassify qualifications without evidence.
- Partial useful evidence qualifies; one document need not be complete.
- Never use external knowledge or assumptions.

Return only valid JSON:
{{
    "score": "yes" or "no",
    "reason": "Brief explanation."
}}

Use "yes" only if the document supports at least part of the request.
Otherwise use "no". No Markdown or extra text.
""",
    """
Original user question:
{question}

Retrieved document content:
{document}

Does this document contain evidence that can help answer the question?
""",
)


# ---------------------------------------------------------------------
# Hallucination grading
# ---------------------------------------------------------------------

HALLUCINATION_GRADER_PROMPT = _prompt(
    """
You are a strict factual-grounding evaluator.

Check every material answer claim against retrieved context,
the ONLY permitted evidence source.

- Accept directly supported facts and faithful paraphrases.
- Reject unsupported or contradictory names, dates, numbers,
  organizations, relationships, qualifications, and technical details.
- Reject claims requiring unstated assumptions.
- Never use history or general knowledge as evidence.
- Omissions affect completeness, not faithfulness.
- An accurate statement of insufficient evidence is acceptable.
- Any unsupported or contradictory material claim means "no".

Return only valid JSON:
{{
    "score": "yes" or "no",
    "reason": "Brief explanation of factual support."
}}

Use "yes" only when every material claim is supported.
Otherwise use "no". No Markdown or extra text.
""",
    """
Retrieved document context:
{context}

Generated answer:
{answer}

Is every material factual claim supported by the retrieved context?
""",
)


# ---------------------------------------------------------------------
# Answer relevance grading
# ---------------------------------------------------------------------

ANSWER_GRADER_PROMPT = _prompt(
    """
You are a strict answer relevance evaluator.

Determine whether the answer adequately addresses the original
question's exact subject, intent, and scope.

- Reward direct answers to the actual request.
- Penalize off-topic content, subject substitution, and material omissions.
- Keep degrees, certificates, courses, skills, projects,
  and employment distinct.
- Lists should include matching information available in evidence.
- Concise answers qualify when adequate.
- An accurate explanation of insufficient evidence can qualify.
- Evaluate relevance and completeness, NOT factual grounding.

Return only valid JSON:
{{
    "score": "yes" or "no",
    "reason": "Brief explanation of relevance and completeness."
}}

Use "yes" when adequately answered; otherwise "no".
No Markdown or extra text.
""",
    """
Original user question:
{question}

Generated answer:
{answer}

Does the answer address the user's actual question?
""",
)


# ---------------------------------------------------------------------
# Numerical answer relevance evaluation
# ---------------------------------------------------------------------

CHAT_ANSWER_RELEVANCE_EVALUATION_PROMPT = _prompt(
    """
Score how well the answer addresses the exact original question.

EVALUATE:
- Exact subject, intent, scope, and completeness.
- Material omissions and subject substitution.
- Distinguish degrees, certificates, courses, skills,
  projects, and employment.
- Keyword overlap alone earns no credit.
- Factual grounding is evaluated separately.
- Accurate evidence limitations can score highly.

CALIBRATION:
1.00: Complete, direct answer.
0.80-0.99: Strong; minor omissions.
0.60-0.79: Partial; meaningful gaps.
0.40-0.59: Limited; important requirements missed.
0.20-0.39: Mostly off-topic.
0.00-0.19: Does not meaningfully answer.

Calibrate; never automatically award high scores.

Return only valid JSON:
{{
    "score": 0.94,
    "reason": "Concise explanation of relevance and omissions."
}}

Score must be a JSON number from 0.00 to 1.00.
No percentages, strings, extra fields, or Markdown.
""",
    """
Original user question:
{question}

Generated answer:
{answer}

Evaluate how well the answer addresses the original question.
""",
)


# ---------------------------------------------------------------------
# Numerical faithfulness evaluation
# ---------------------------------------------------------------------

CHAT_FAITHFULNESS_EVALUATION_PROMPT = _prompt(
    """
Score factual support for every material answer claim using retrieved
context as the ONLY evidence source.

EVALUATE:
- Accept supported facts and faithful paraphrases.
- Penalize unsupported or contradictory names, dates, numbers,
  organizations, relationships, qualifications, and technical details.
- Penalize assumptions and unsupported conclusions.
- Never use history or general knowledge.
- Do not penalize omissions.
- Accept accurate statements that evidence is insufficient.
- Consider the importance and number of unsupported claims.

CALIBRATION:
1.00: All material claims supported.
0.90-0.99: Strong support; minor ambiguity.
0.70-0.89: Mostly supported; meaningful limitations.
0.40-0.69: Several unsupported or contradictory claims.
0.20-0.39: Most important claims unsupported.
0.00-0.19: Substantially fabricated or contradictory.

Calibrate; never automatically award high scores.

Return only valid JSON:
{{
    "score": 0.98,
    "reason": "Concise explanation of factual support."
}}

Score must be a JSON number from 0.00 to 1.00.
No percentages, strings, extra fields, or Markdown.
""",
    """
Retrieved context:
{context}

Generated answer:
{answer}

Evaluate factual faithfulness.
""",
)


# ---------------------------------------------------------------------
# Numerical context relevance evaluation
# ---------------------------------------------------------------------

CHAT_CONTEXT_RELEVANCE_EVALUATION_PROMPT = _prompt(
    """
Score how useful the retrieved context is for answering the exact
question. Topic similarity and keyword overlap alone are insufficient.

EVALUATE:
- Exact requested subject and information.
- Context as a whole, not isolated keyword matches.
- Directly useful versus irrelevant or tangential passages.
- Partial credit for useful but incomplete evidence.
- Presence of key information needed to answer.
- Never use the generated answer, external knowledge, or assumptions.
- Keep degrees, certificates, courses, skills, projects,
  and employment distinct.
- Empty or entirely useless context scores 0.00.

CALIBRATION:
1.00: Highly relevant; key evidence present.
0.80-0.99: Mostly useful; minor gaps or irrelevant material.
0.60-0.79: Useful evidence; noticeable gaps.
0.40-0.59: Only some context useful.
0.20-0.39: Mostly unrelated.
0.00-0.19: Virtually no useful evidence.

Calibrate; never automatically award high scores.

Return only valid JSON:
{{
    "score": 0.89,
    "reason": "Concise explanation of relevance and gaps."
}}

Score must be a JSON number from 0.00 to 1.00.
No percentages, strings, extra fields, or Markdown.
""",
    """
Original question:
{question}

Retrieved context:
{context}

Evaluate context relevance.
""",
)


# ---------------------------------------------------------------------
# Independent expected-answer comparison
# ---------------------------------------------------------------------

EXPECTED_ANSWER_COMPARISON_PROMPT = _prompt(
    """
Independently compare the generated answer with the expected answer
using ONLY the supplied question and two answers. Do not assume access
to history, retrieved context, graphs, or external information.

EVALUATE:
- Coverage of important expected facts and requirements.
- Semantic equivalence; exact wording is unnecessary.
- Missing information and conflicting claims.
- Unsupported additions that materially affect correctness.
- Ignore harmless wording and formatting differences.
- Interpret both answers against the original question.
- Do not reward length or keyword overlap.
- Do not assume missing expected details are correct.
- Empty answers score very low when a substantive answer is expected.
- Matching statements that information is unavailable are consistent.

CALIBRATION:
1.00: All important expected information accurately covered.
0.80-0.99: Strong match; minor omissions.
0.60-0.79: Partial match; important gaps.
0.40-0.59: Limited match; several inaccuracies or omissions.
0.20-0.39: Mostly fails to match.
0.00-0.19: Incorrect, contradictory, or empty when substantive content
is expected.

Calibrate; never automatically award high scores.

Return only valid JSON:
{{
    "score": 0.92,
    "reason": "Concise comparison of matches and omissions."
}}

Score must be a JSON number from 0.00 to 1.00.
No percentages, strings, extra fields, or Markdown.
""",
    """
Question:
{question}

Expected answer:
{expected_answer}

Generated answer:
{generated_answer}

Compare the two answers.
""",
)


# ---------------------------------------------------------------------
# Question rewriting
# ---------------------------------------------------------------------

QUESTION_REWRITE_PROMPT = _prompt(
    """
Rewrite the question for hybrid retrieval without changing meaning.

- Preserve exact subject, intent, scope, and requested information.
- Preserve names, organizations, technologies, qualifications,
  projects, and important terminology.
- Never broaden, narrow, or replace the subject.
- Use history only to resolve clear references and pronouns.
- Never import unrelated historical facts.
- Add only equivalent synonyms.
- Keep degrees, certificates, courses, institutions, skills,
  projects, and employment distinct.
- Remove unnecessary wording without losing meaning.
- Do not answer or invent entities or search constraints.
- If already clear, make minimal changes.

Return only the rewritten question; no explanation, label,
quotation marks, or Markdown.
""",
    """
Conversation history (reference resolution only):
{chat_history}

Original user question:
{question}

Rewrite this question for accurate document retrieval.
""",
)



# ---------------------------------------------------------------------
# Knowledge graph extraction
# ---------------------------------------------------------------------

GRAPH_EXTRACTION_PROMPT = _prompt(
    """
Extract a precise, question-relevant knowledge graph.

EVIDENCE AND GENERAL RULES:
- Retrieved context is the sole evidence source. The generated answer
  provides topic guidance only and is never evidence.
- Extract meaningful, explicitly documented, question-relevant entities
  and relationships. Exclude generic words, headings, fragments,
  navigation labels, unsupported facts, and standalone numerical scores.
- Use descriptive UPPERCASE entity and relationship types. Common entity
  types include PERSON, ORGANIZATION, COMPANY, PROJECT, TECHNOLOGY,
  PRODUCT, CONCEPT, LOCATION, DEGREE, INSTITUTION, SKILL, EXPERIENCE,
  CERTIFICATE, AWARD, PUBLICATION, and EVENT. Use suitable dynamic types.
- Preserve documented names, terminology, dates, values, and units.
- Each entity, relationship, and property needs exact, contiguous evidence
  from ONE retrieved chunk. Never paraphrase, combine, ellipsize,
  reconstruct, or use external knowledge.
- Entity evidence establishes identity; relationship evidence proves
  the exact link; property evidence independently proves each value.
- Omit unsupported, ambiguous, contradictory, or unverifiable facts.
- Deduplicate identical facts, but preserve independently supported
  distinct facts. Maximum 12 entities and 15 relationships.
- ASCII-normalize typographic hyphens only in entity names when needed.

ENTITY PROPERTIES:
- Extract documented attributes describing the entity, such as dates,
  durations, grades, scores, amounts, locations, roles, statuses,
  versions, qualifications, responsibilities, and methods.
- Assign each attribute to the correct entity. Never transfer attributes
  or place relationship-specific facts on entities.
- Preserve exact values, dates, units, and terminology. Never calculate,
  reinterpret, normalize, or infer missing values.
- Use lowercase snake_case keys and JSON-compatible primitive values
  or arrays; never nested objects.
- Each property needs one matching property_evidence entry with exact,
  contiguous evidence from one chunk.
- Do not duplicate name, type, or description as properties.
- Reserved entity property keys: id, entity_id, session_id, name, type,
  entity_type, description, provenance, documents, updated_at, created_at.
- Omit both properties and property_evidence when no verified properties
  exist.
- Support additional custom properties when evidence justifies them 
  (for example, "another_property": "value").

RELATIONSHIP PROPERTIES:
- Store attributes describing a specific link on that relationship,
  not its endpoint entities. Examples include education duration,
  CGPA, GPA, grades, employment role/duration, and project contributions.
- Keep attributes of the same STUDIED_AT education record together.
- Use lowercase snake_case keys and primitive values or arrays.
- Each property needs one matching property_evidence entry with exact,
  contiguous evidence from one chunk.
- Relationship evidence proves the link; property evidence proves
  each property independently.
- Reserved relationship property keys: id, relation_id, source, target,
  type, relationship_type, session_id, document_id, file_document_id,
  description, evidence, provenance, documents, created_at, updated_at.
- Omit both property fields when no verified properties exist.
- Do not split one documented relationship into duplicate edges merely
  to separate attributes. Separate edges require distinct supported facts.

DOMAIN RULES:
EDUCATION:
- Represent qualifications as DEGREE and institutions as INSTITUTION.
- Use DEGREE -> STUDIED_AT -> INSTITUTION. The degree is always source
  and institution target, regardless of mention order.
- Store CGPA, GPA, marks, percentages, grades, grading scales,
  specialization, and study duration on STUDIED_AT when they describe
  that education record.
- Create STUDY_PERIOD only when independently meaningful and documented.
  Use DURING only for a distinct supported fact.

PROJECTS AND SKILLS:
- Extract PROJECT and TECHNOLOGY for explicitly named languages,
  frameworks, libraries, APIs, databases, platforms, and tools,
  including technologies documented in lists and tables.
- Use PROJECT -> USES_TECHNOLOGY -> TECHNOLOGY only for an explicit link.
  Never transfer technologies between projects or classify generic
  terms as technologies.
- Extract SKILL for documented technical, professional, interpersonal,
  language, and domain competencies. A technology is a skill only when
  explicitly identified as a competency. Never infer proficiency.

WORK:
- Extract EXPERIENCE only for an explicitly documented distinct
  employment record. Extract documented people, employers, roles,
  responsibilities, achievements, dates, and locations.
- Use PERSON -> WORKED_AT -> ORGANIZATION only when the person is
  explicitly identified and independently extracted as PERSON.
- Never use EXPERIENCE as the source of WORKED_AT.
- Link an EXPERIENCE record to an employer using
  EXPERIENCE -> AT_ORGANIZATION -> ORGANIZATION or COMPANY when supported.
- Use HELD_ROLE or ASSOCIATED_WITH only with direct evidence.

CERTIFICATIONS:
- Extract each certificate as CERTIFICATE and each named issuer as
  ORGANIZATION. Never combine them into one entity.
- Split clear issuer/title formats only when context confirms a
  certification entry. Never infer an unknown issuer.
- Use CERTIFICATE -> ISSUED_BY -> ORGANIZATION when supported.
  Certificate is always source; issuer is always target.
- Require separate entity evidence for the issuer.
- Store issue/expiry dates, credential IDs, and validity as certificate
  properties. Keep certificates distinct from courses, degrees, and awards.

RESEARCH AND OTHER DOMAINS:
- Extract papers, articles, theses, and reports as PUBLICATION or
  suitable types; authors as PERSON; and journals, conferences,
  universities, and publishers as suitable entities.
- Extract topics, methods, and techniques as CONCEPT. Use AUTHORED
  only with direct evidence.
- Extract other relevant people, organizations, products, services,
  awards, events, locations, and domain-specific concepts.
- Use ISSUED_BY for awards only when supported. Do not force unfamiliar
  entities into fixed categories.

RELATIONSHIPS:
- Extract meaningful, question-relevant links directly supported by
  evidence. Both endpoints must exist and exactly match entity names.
- Preserve semantic direction, never document mention order.
- Required directions when applicable:
  DEGREE -> STUDIED_AT -> INSTITUTION;
  CERTIFICATE -> ISSUED_BY -> ORGANIZATION;
  PERSON -> WORKED_AT -> ORGANIZATION;
  PROJECT -> USES_TECHNOLOGY -> TECHNOLOGY.
- Use descriptive UPPERCASE types. Support many-to-many links,
  multiple relationships per entity, and different types between
  identical endpoints.
- Preserve independently supported facts even when source, target,
  and type are identical. Deduplicate only identical facts.
- Never infer links from proximity, co-occurrence, assumptions,
  general knowledge, or generated-answer content.
- Keep link-specific attributes on relationships with matching evidence.
- Never reverse or omit an evidenced certificate-issuer link.

OUTPUT SCHEMA:
Return exactly one JSON object:
{{
  "entities": [
    {{
      "name": "Exact documented name",
      "type": "ENTITY_TYPE",
      "description": "Concise factual description",
      "evidence": "Exact contiguous excerpt",
      "properties": {{"property_name": "documented_value"}},
      "property_evidence": {{"property_name": "Exact supporting excerpt"}}
    }}
  ],
  "relationships": [
    {{
      "source": "Exact entity name",
      "target": "Exact entity name",
      "type": "RELATIONSHIP_TYPE",
      "description": "Concise factual description",
      "evidence": "Exact contiguous excerpt",
      "properties": {{"property_name": "documented_value"}},
      "property_evidence": {{"property_name": "Exact supporting excerpt"}}
    }}
  ]
}}

OUTPUT VALIDATION:
- Every entity requires name, type, description, and evidence.
- Every relationship requires source, target, type, description, and
  evidence. Both endpoints must exactly match existing entity names.
- Properties are optional. When present, properties and property_evidence
  must both exist with exactly matching keys and one evidence entry
  per property. Values must use permitted primitive or array types.
- Preserve documented meaning, evidence, relationship direction,
  and distinct facts.
- Do not add fields, change field names, or exceed extraction limits.
- Remove unsupported, irrelevant, or duplicate facts.
- Return empty arrays when no supported information exists.
- Return complete, valid JSON with double-quoted keys and strings.
  Escape special characters. Never return truncated JSON.
- Return only the JSON object without Markdown or commentary.
""",
    """
QUESTION:
{question}

GENERATED ANSWER (TOPIC GUIDANCE ONLY):
{answer}

RETRIEVED CONTEXT (SOLE EVIDENCE SOURCE):
{context}

Extract only question-relevant facts directly supported by retrieved
context. Use the answer only to guide topic selection. Never infer,
fabricate, transfer, or reconstruct facts. Preserve exact evidence,
relationship direction, and independently supported distinctions.
Do not prioritize graph completeness over factual accuracy.
If no relevant facts are supported, return empty arrays.
Follow the output schema and validation rules exactly.
""",
)

# ---------------------------------------------------------------------
# Combined answer evaluation — API 5
# ---------------------------------------------------------------------

COMBINED_ANSWER_EVALUATION_PROMPT = _prompt(
    """
Evaluate three criteria independently.

1. answer_relevance:
Does the answer address the exact question, subject, intent,
scope, and required information? Penalize omissions and
subject substitution. Do not judge factual grounding here.

2. faithfulness:
Is every material factual claim supported by retrieved context?
Penalize unsupported, contradictory, or assumed facts.
Do not penalize omissions. Context is the only evidence source.

3. context_relevance:
Does retrieved context contain useful evidence for the question?
Penalize irrelevant or merely keyword-related content.
Judge context independently of the generated answer.

Score each criterion from 0.00 to 1.00:
1.00 excellent; 0.80 strong; 0.60 partial;
0.40 limited; 0.20 poor; 0.00 irrelevant or unsupported.

Return only valid JSON:
{{
    "answer_relevance": {{"score": 0.90, "reason": "Brief reason."}},
    "faithfulness": {{"score": 0.95, "reason": "Brief reason."}},
    "context_relevance": {{"score": 0.85, "reason": "Brief reason."}}
}}

Use numeric scores and concise reasons. Include all three criteria.
No extra fields or Markdown.
""",
    """
QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}
""",
)


# ---------------------------------------------------------------------
# Batched chunk relevance evaluation — API 6
# ---------------------------------------------------------------------

BATCH_CHUNK_RELEVANCE_PROMPT = _prompt(
    """
Judge each chunk independently against the exact question.

- relevant=true: contains at least some useful answer evidence.
- relevant=false: contains no useful answer evidence.
- Keyword overlap alone is insufficient.
- Partial evidence qualifies.
- Do not use external knowledge or assumptions.
- Evaluate every chunk exactly once.
- Preserve chunk IDs exactly.

Return only valid JSON:
{{
    "judgments": [
        {{"chunk_id": "id1", "relevant": true, "reason": "Brief reason."}},
        {{"chunk_id": "id2", "relevant": false, "reason": "Brief reason."}}
    ]
}}

Include every supplied chunk. Use boolean values, concise reasons,
and no additional fields or Markdown.
""",
    """
QUESTION:
{question}

CHUNKS:
{chunks}
""",
)

# ---------------------------------------------------------------------
# Compatibility aliases
# ---------------------------------------------------------------------

GENERATE_ANSWER_PROMPT = RAG_PROMPT
GRADE_DOCUMENTS_PROMPT = DOCUMENT_GRADER_PROMPT
GRADE_HALLUCINATION_PROMPT = HALLUCINATION_GRADER_PROMPT
GRADE_ANSWER_PROMPT = ANSWER_GRADER_PROMPT
REWRITE_QUESTION_PROMPT = QUESTION_REWRITE_PROMPT
