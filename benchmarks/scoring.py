"""Offline scoring with the unchanged frozen system and Selector contracts."""
from revkv.native.quality_protocol import ScalarFactSpec, score_fact_exact_v1
from benchmarks.public_qa import score_with_frozen_rubric


def score_system(answer, document, question, depth):
    gold = question['versions'][str(depth)]
    source = document['source']
    canonical = gold['canonical_answer']
    spec = ScalarFactSpec(
        question_id=question['question_id'], answer_type=question['answer_type'],
        canonical_answer=canonical,
        accepted_aliases=tuple(gold.get('accepted_aliases', question.get('accepted_aliases', []))),
        rejected_superseded_answers=tuple(x for x in question.get('rejected_superseded_answers', []) if x != canonical),
        case_sensitive=question.get('case_sensitive', False), source_repository=source['url'],
        source_commit=source.get('source_commit', source.get('archive_date', 'frozen')),
        source_path=source['document_path'], evidence_start_byte=gold['evidence_start_byte'],
        evidence_end_byte=gold['evidence_end_byte'], evidence_sha256=gold['evidence_sha256'],
        evidence_review=gold['evidence_review'], license_id=source['license'])
    return score_fact_exact_v1(answer, spec)


def score_selector(answer, question):
    return score_with_frozen_rubric(answer, question['rubric'])
