import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
import json

import numpy as np

from food_substitute.candidate_engine import generate_candidates, _score_candidate
from food_substitute.indexer import load_index, _embed_field
from food_substitute.models import FoodRecord
from food_substitute.ranker import aroma_similarity_scores, rerank_candidates
from food_substitute.recommender import _candidate_payload


class AromaTests(unittest.TestCase):
    def setUp(self):
        self.records = [dict(row_id=i, name=name, aroma='甘い香り', raw={})
                        for i, name in enumerate(['元食材', '候補'])]
        self.embeddings = {key: np.ones((2, 2)) for key in
                           ['texture', 'taste', 'role', 'components', 'profile']}
        self.embeddings['aroma'] = np.eye(2)
        self.analysis = dict(dish='料理', source_ingredient='元食材',
                             role_in_dish={}, substitution_requirements={},
                             scoring_weights={'aroma_fit': 0.5, 'availability': 0.5})

    def test_aroma_independent_of_other_vectors_and_requirement_route(self):
        with TemporaryDirectory() as directory:
            def generate():
                return generate_candidates(self.records[0], self.records, self.embeddings,
                                           {}, self.analysis, Path(directory) / 'none',
                                           requirement_embedding=np.ones(2))[0][0]
            first = generate()
            self.embeddings['texture'][1] *= -1
            second = generate()
        self.assertEqual(first.scores['aroma_fit'], 0.0)
        self.assertEqual(second.scores['aroma_fit'], 0.0)
        self.assertGreater(first.scores['vector_fit'], 0.9)

    def test_missing_either_side_and_invalid_vectors_are_unevaluated(self):
        for index in [0, 1]:
            for value in ['', '  ', '不明', None]:
                with self.subTest(index=index, value=value):
                    records = [dict(r) for r in self.records]
                    records[index]['aroma'] = value
                    self.assertIsNone(aroma_similarity_scores(0, records, self.embeddings)[1])
        for vector in [[0., 0.], [np.nan, 0.]]:
            self.embeddings['aroma'][1] = vector
            self.assertIsNone(aroma_similarity_scores(0, self.records, self.embeddings)[1])

    def test_missing_aroma_reweights_and_serializes_null(self):
        candidate = _score_candidate(self.records[1], {}, self.analysis, 0.6, 0.4, [])
        self.assertIsNone(_candidate_payload([candidate])[0]['scores']['aroma_fit'])
        self.assertAlmostEqual(candidate.total_score, 0.78 * 0.75 + 0.12 * 0.6 + 0.1 * 0.4)
        self.records[1]['aroma'] = ''
        ranked = rerank_candidates(self.records[0], self.records, self.embeddings)
        self.assertIsNone(ranked[0].aroma_score)
        self.assertAlmostEqual(ranked[0].total_score, 1.0)
        self.analysis['scoring_weights'] = {'aroma_fit': 1.0}
        candidate = _score_candidate(self.records[1], {}, self.analysis, 0.6, 0.4, [])
        self.assertAlmostEqual(candidate.total_score, (0.12 * 0.6 + 0.1 * 0.4) / 0.22)

    def test_legacy_appearance_is_not_aroma(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'records.jsonl').write_text(json.dumps({'row_id': 0, 'name': '食品', 'appearance': '白い'}) + '\n')
            for key in ['texture', 'taste', 'role', 'components', 'profile', 'appearance']:
                np.save(path / f'embeddings_{key}.npy', np.ones((1, 2)))
            records, embeddings = load_index(path)
        self.assertNotIn('aroma', records[0])
        self.assertNotIn('aroma', embeddings)
        self.assertEqual(aroma_similarity_scores(0, records, embeddings), [None])

    def test_index_embeds_only_known_aroma(self):
        records = [FoodRecord(i, '食品', '', '', '', aroma, '', {})
                   for i, aroma in enumerate(['', '甘い香り', '不明'])]
        client = Mock()
        client.embed_texts.return_value = np.ones((1, 2))
        result = _embed_field(client, records, 'aroma')
        client.embed_texts.assert_called_once_with(['甘い香り'], label='aroma')
        np.testing.assert_array_equal(result, [[0, 0], [1, 1], [0, 0]])
        client.reset_mock()
        result = _embed_field(client, records[:1], 'aroma')
        client.embed_texts.assert_not_called()
        self.assertFalse(result.any())
