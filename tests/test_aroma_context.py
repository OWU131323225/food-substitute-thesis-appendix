import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from food_substitute.aroma import evaluate_aroma, semantic_aroma_scores, tag_match
from food_substitute.candidate_engine import generate_candidates
from food_substitute.recommender import _candidate_payload
from food_substitute.role_analyzer import normalize_aroma_requirements, build_requirement_query, ROLE_ANALYSIS_SCHEMA


def feature(name, origin='user', evidence='香り指定'):
    return dict(feature=name, origin=origin, evidence=evidence)


def requirements(desired=(), avoid=(), preserve='no', importance=0.5):
    return dict(desired=[feature(x) for x in desired], avoid=[feature(x) for x in avoid],
                preserve_source=preserve, importance=importance, reason='テスト')


class AromaContextTests(unittest.TestCase):
    def test_dish_changes_fit_for_same_candidate(self):
        for wanted, expected in [('柑橘香', 1), ('燻製香', 0)]:
            self.assertEqual(evaluate_aroma(requirements([wanted]), ['レモン香'], [], None)['score'], expected)

    def test_preserve_and_avoid_reverse_preference(self):
        preserve = requirements(preserve='yes')
        avoid = requirements(avoid=['魚香'])
        self.assertEqual(evaluate_aroma(preserve, ['魚香'], ['魚香'], None)['score'], 1)
        self.assertEqual(evaluate_aroma(avoid, ['魚香'], ['魚香'], 1)['score'], 0)
        self.assertEqual(evaluate_aroma(avoid, ['柑橘香'], ['魚香'], 0)['score'], 1)

    def test_avoidance_penalty_even_with_desired_match(self):
        result = evaluate_aroma(requirements(['柑橘香'], ['燻製香']), ['柑橘香', '燻香'], [], None)
        self.assertEqual(result['score'], 0)
        self.assertTrue(any(d['kind'] == 'avoid' and d['match'] == 1 for d in result['details']))

    def test_missing_and_uninterpretable_are_not_zero(self):
        req = requirements(['柑橘香'])
        for tags in [[], ['独特の香り'], ['不明']]:
            self.assertIsNone(evaluate_aroma(req, tags, [], None)['score'])
        self.assertEqual(evaluate_aroma(req, ['柑橘香'], [], None)['score'], 1)

    def test_negation_and_weakness_do_not_match_positive_or_prove_absence(self):
        for tag in ['魚臭くない', '弱い魚香', '穏やかな魚香', 'ほぼ無臭']:
            self.assertIsNone(tag_match('魚香', [tag])[0])
            self.assertIsNone(evaluate_aroma(requirements(avoid=['魚香']), [tag], [], None)['score'])
        self.assertEqual(tag_match('魚香', ['無臭'])[0], 0)

    def test_source_embedding_cannot_override_negated_tags(self):
        result = evaluate_aroma(requirements(preserve='yes'), ['魚臭くない'], ['魚香'], 0.95)
        self.assertIsNone(result['score'])

    def test_explicit_avoidance_overrides_conflicting_dish_inference(self):
        req = requirements(avoid=['燻製香'])
        req['desired'] = [feature('スモーク香', 'dish')]
        result = {'aroma_requirements': req, 'scoring_weights': {'aroma_fit': 0.5, 'role_fit': 0.5}}
        normalize_aroma_requirements(result, '香り指定')
        self.assertEqual(req['desired'], [])
        self.assertEqual(len(req['avoid']), 1)

    def test_no_requirements_is_unevaluated_even_if_source_similar(self):
        result = evaluate_aroma(requirements(), ['魚香'], ['魚香'], 1)
        self.assertIsNone(result['score'])
        self.assertEqual(result['status'], 'unevaluated')

    def test_partial_evaluation_keeps_unknown_conditions(self):
        result = evaluate_aroma(requirements(['柑橘香', '独特の香り']), ['柑橘香'], [], None)
        self.assertEqual(result['score'], 1)
        self.assertEqual(result['status'], 'partial')
        self.assertTrue(any(d['match'] is None for d in result['details']))

    def test_semantic_supplement_only_positive_and_not_over_tag_evidence(self):
        req = requirements(['花の香り'], ['薬品香'])
        result = evaluate_aroma(req, ['花様香'], [], None, {'花の香り': 0.8, '薬品香': 1})
        self.assertEqual(result['score'], 0.8)
        self.assertIsNone(result['details'][1]['match'])
        result = evaluate_aroma(requirements(['柑橘香']), ['魚香'], [], None, {'柑橘香': 0.9})
        self.assertEqual(result['score'], 0)

    def test_semantic_embeddings_do_not_embed_avoidance_or_missing_aroma(self):
        client = Mock()
        client.embed_texts.return_value = np.array([[1., 0.]])
        req = requirements(['花の香り'], ['薬品香'])
        records = [{'aroma': '花様香'}, {'aroma': ''}, {'aroma': '花の香りなし'}]
        result = semantic_aroma_scores(client, req, records, {'aroma': np.array([[1., 0.]] * 3)})
        client.embed_texts.assert_called_once_with(['花の香り'], label='aroma_requirements')
        self.assertEqual(result, {'花の香り': [1., None, None]})
        client.reset_mock()
        self.assertEqual(semantic_aroma_scores(client, req, records, {}), {})
        client.embed_texts.assert_not_called()

    def test_requirements_normalization_rejects_inferred_avoidance(self):
        req = requirements(['柑橘香'], ['魚香'])
        req['avoid'].extend([feature('燻香', 'dish'), feature('豆香', evidence='存在しない引用')])
        result = {'aroma_requirements': req, 'scoring_weights': {'role_fit': 0.8, 'aroma_fit': 0.2}}
        normalize_aroma_requirements(result, '香り指定')
        self.assertEqual([x['feature'] for x in req['avoid']], ['魚香'])
        self.assertEqual(result['scoring_weights'], {'role_fit': 0.5, 'aroma_fit': 0.5})
        result['aroma_requirements'] = requirements()
        normalize_aroma_requirements(result, '')
        self.assertEqual(result['scoring_weights']['aroma_fit'], 0)
        self.assertAlmostEqual(sum(result['scoring_weights'].values()), 1)

    def test_query_includes_desired_not_avoided_aroma(self):
        query = build_requirement_query({'aroma_requirements': requirements(['柑橘香'], ['燻製香'])})
        self.assertIn('柑橘香', query)
        self.assertNotIn('燻製香', query)

    def test_schema_is_strict_recursively(self):
        def check(schema):
            if schema.get('type') == 'object':
                self.assertFalse(schema['additionalProperties'])
                self.assertEqual(set(schema['required']), set(schema['properties']))
                for value in schema['properties'].values():
                    check(value)
            if schema.get('type') == 'array':
                check(schema['items'])
        check(ROLE_ANALYSIS_SCHEMA)

    def test_context_retrieval_weight_and_payload_without_aroma_index(self):
        records = [dict(row_id=i, name=n, raw={}) for i, n in enumerate(['元', '魚候補', '柑橘候補'])]
        embeddings = {key: np.array([[1., 0.], [1., 0.], [0., 1.]])
                      for key in ['texture', 'taste', 'role', 'components', 'profile']}
        dictionary = {'元': {'aroma': ['魚香']}, '魚候補': {'aroma': ['魚香']}, '柑橘候補': {'aroma': ['柑橘香']}}
        analysis = dict(dish='料理', source_ingredient='元', role_in_dish={}, substitution_requirements={},
                        aroma_requirements=requirements(['柑橘香'], importance=0.8),
                        scoring_weights={'aroma_fit': 0.8, 'availability': 0.2})
        with TemporaryDirectory() as directory:
            def generate(pool_size=80):
                return generate_candidates(records[0], records, embeddings, dictionary, analysis,
                                           Path(directory) / 'none', pool_size=pool_size)[0]
            candidates = generate(1)
            self.assertEqual(candidates[0].name, '柑橘候補')
            self.assertIn('aroma_requirement', candidates[0].routes)
            payload = _candidate_payload(candidates)[0]
            self.assertEqual(payload['aroma_evaluation']['basis'], 'dish_requirements')
            self.assertEqual(payload['scores']['aroma_fit'], 1)
            high = {c.name: c.total_score for c in generate()}
            analysis['scoring_weights'] = {'aroma_fit': 0.01, 'availability': 0.99}
            low = {c.name: c.total_score for c in generate()}
        self.assertGreater(high['柑橘候補'] - high['魚候補'], low['柑橘候補'] - low['魚候補'])
