import sys
import os
# Add root directory to path for word_pasting
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from wordorderbibles import compression_entropy
import word_pasting as wp
import unittest

import random
import string

# TODO: replace by mocking
MISMATCHER_PATH = '/home/pablo/ownCloud/WordOrderBibles/Literature/ThirdRound/dataverse_files/shortestmismatcher.jar'


class TestWordPasting(unittest.TestCase):
    def test_mask_word_structure(self):
        verse_tokens = [['I', 'am', 'nice', 'and', 'clean', 'and', 'that', 'matters', '.']]
        shuffled = wp.mask_word_structure(verse_tokens,
                                          string.ascii_letters,
                                          [1] * len(string.ascii_letters))
        self.assertEqual(1, len(shuffled))
        self.assertEqual(len(verse_tokens[0]), len(shuffled[0]))
        # Single-character tokens are left unchanged; all others are replaced
        self.assertTrue(all([verse_tokens[0][i] == shuffled[0][i] for i in range(len(shuffled[0]))
                             if len(verse_tokens[0][i]) == 1]))
        self.assertTrue(all([verse_tokens[0][i] != shuffled[0][i] for i in range(len(shuffled[0]))
                             if len(verse_tokens[0][i]) > 1]))
        self.assertTrue(all([len(verse_tokens[0][i]) == len(shuffled[0][i]) \
                             for i in range(len(shuffled[0]))]))
        self.assertEqual(shuffled[0][3], shuffled[0][5])

    def test_mask_word_structure_across_verses(self):
        verse_tokens = [['This', 'is', 'it'], ['It', 'is', 'good']]
        shuffled = wp.mask_word_structure(verse_tokens,
                                          string.ascii_letters,
                                          [1] * len(string.ascii_letters))
        self.assertEqual(2, len(shuffled))
        self.assertEqual(shuffled[0][1], shuffled[1][1])

    def test_join_verses(self):
        verse_tokens = [['I', 'hate', 'this'], ['I', 'love', 'this']]
        text = compression_entropy.join_verses(verse_tokens, insert_spaces=True)
        self.assertEqual('I hate this I love this', text)

    def test_get_text_length(self):
        sequences = ['Can you see the real me'.split(), 'Tommy can you hear me'.split()]
        length = compression_entropy.get_text_length(sequences)
        self.assertEqual(45, length)

    def test_truncate(self):
        sequences = ['Can you see the real me'.split(), 'Tommy can you hear me'.split()]
        excedent = 7
        truncated = compression_entropy.truncate(sequences, excedent)
        expected = ['Can you see the real me'.split(), 'Tommy can you'.split()]
        self.assertEqual(expected, truncated)
        self.assertEqual(['Can you see the real me'.split(), 'Tommy can you hear me'.split()], sequences)

    def test_replace_top_bigram(self):
        verses = ['Congratulations, you have finished installing TWiki!'.split(),
                  'Replace this text with a description of your new TWiki site and links to content.'.split(),
                  'To learn more about TWiki, visit the new TWiki web.'.split()]
        replaced = wp.replace_top_bigram(verses)
        self.assertEqual(verses[0], replaced[0])
        expected = [verses[0],
                    ['Replace', 'this', 'text', 'with', 'a', 'description', 'of', 'your', 'new TWiki', 'site', 'and',
                     'links', 'to', 'content.'],
                    ['To', 'learn', 'more', 'about', 'TWiki,', 'visit', 'the', 'new TWiki', 'web.']]
        self.assertEqual(expected, replaced)
        # Check that a copy was made even when no changes were made
        expected[0] = []
        self.assertEqual('Congratulations, you have finished installing TWiki!'.split(), replaced[0])

    def test_replace_top_bigram_all_merged(self):
        verses = [['Congratulations, you have finished installing TWiki!'],
                  ['Replace this text with a description of your new TWiki site and links to content.'],
                  ['To learn more about TWiki, visit the new TWiki web.']]
        replaced = wp.replace_top_bigram(verses)
        self.assertEqual([], replaced)

    def test_merge_positions(self):
        verses = [['I', 'love', 'the', 'nightlife', 'and', 'I', 'do', 'not', 'make', 'a', 'big', 'fuss', 'about', 'it'],
                  ['Belgium', 'plays', 'ugly'],
                  ['No', 'hubo', 'otro', 'como', 'Forlan']]
        positions = [(0, 4), (0, 7), (2, 1)]
        merged = wp.merge_positions(verses, positions)
        expected = [['I', 'love', 'the', 'nightlife', 'and I', 'do', 'not make', 'a', 'big', 'fuss', 'about', 'it'],
                    ['Belgium', 'plays', 'ugly'],
                    ['No', 'hubo otro', 'como', 'Forlan']]
        self.assertEqual(expected, merged)
        # Check that a copy was made even when no changes were made
        expected[1] = []
        self.assertEqual(['Belgium', 'plays', 'ugly'], merged[1])

    def test_join_words(self):
        tokens = 'I love the nightlife and I do not make a big fuss about it'.split()
        joined = wp.join_words(tokens, [5, 2])
        expected = ['I', 'love', 'the nightlife', 'and', 'I do', 'not', 'make', 'a', 'big', 'fuss', 'about', 'it']
        self.assertEqual(expected, joined)

    def test_join_words_copy(self):
        # Check that a copy was made even of the untouched verses
        tokens = 'I love the nightlife and I do not make a big fuss about it'.split()
        joined = wp.join_words(tokens, [])
        expected = ['I', 'love', 'the', 'nightlife', 'and', 'I', 'do', 'not', 'make', 'a', 'big', 'fuss', 'about', 'it']
        self.assertEqual(expected, joined)

    def test_create_word_pasted_sets(self):
        # Learning merges on a set and applying them to the same set reproduces the old create_word_pasted_sets
        id_verses = {0: [['I', 'am', 'here', 'I', 'am']], 1: [['I am here']]}
        steps_to_save = {0, 1}
        merges = wp.get_merge_order(id_verses, steps_to_save)
        self.assertEqual({0: ['I am'], 1: []}, merges)
        word_pasted_sets = wp.create_pasted_test_set(id_verses, steps_to_save, merges)
        expected = {0: {0: [['I', 'am', 'here', 'I', 'am']], 1: [['I am', 'here', 'I am']]},
                    1: {0: [['I am here']]}}
        self.assertEqual(expected, word_pasted_sets)

    def test_create_pasted_test_set_uses_training_merges(self):
        train = {0: [['the', 'lord', 'said'], ['the', 'lord', 'came']]}
        test = {0: [['and', 'the', 'lord', 'said'], ['lord', 'the']]}
        merges = wp.get_merge_order(train, {0, 1, 2})
        self.assertEqual({0: ['the lord', 'the lord said']}, merges)
        pasted = wp.create_pasted_test_set(test, {0, 1, 2}, merges)
        expected = {0: {0: [['and', 'the', 'lord', 'said'], ['lord', 'the']],
                        1: [['and', 'the lord', 'said'], ['lord', 'the']],
                        2: [['and', 'the lord said'], ['lord', 'the']]}}
        self.assertEqual(expected, pasted)
        # The input is not modified
        self.assertEqual([['and', 'the', 'lord', 'said'], ['lord', 'the']], test[0])

    def test_create_pasted_test_set_stops_when_merges_run_out(self):
        pasted = wp.create_pasted_test_set({0: [['a', 'b', 'c']]}, {0, 1, 5}, {0: ['a b']})
        self.assertEqual({0: {0: [['a', 'b', 'c']], 1: [['a b', 'c']]}}, pasted)

    def test_create_pasted_test_set_matches_apply_merge(self):
        # Same result as applying every merge to every verse, including merged tokens that contain spaces
        rng = random.Random(0)
        for _ in range(300):
            vocab = rng.choice([['a', 'b'], ['a', 'a a', 'b'], list('abcde')])
            make = lambda: [[rng.choice(vocab) for _ in range(rng.randint(0, 10))] for _ in range(rng.randint(1, 5))]
            train, test = make(), make()
            steps = set(rng.sample(range(0, 12), rng.randint(1, 5)))
            merges = wp.learn_merges(train, max(steps))
            expected, last = {}, test
            if 0 in steps:
                expected[0] = test
            for n, bigram in enumerate(merges, 1):
                last = wp.apply_merge(last, bigram)
                if n in steps:
                    expected[n] = last
            self.assertEqual({0: expected}, wp.create_pasted_test_set({0: test}, steps, {0: merges}))

    @staticmethod
    def reference_merges(verses, max_merges):
        # The original algorithm: rebuild all bigram counts at every step
        last, merges = [list(v) for v in verses], []
        for _ in range(max_merges):
            last, top = wp.replace_and_get_top_bigram(last)
            if top is None:
                break
            merges.append(top)
        return merges

    def test_learn_merges_tie_break(self):
        # All bigrams occur once: the one that occurs first in the corpus wins
        self.assertEqual(['x y', 'x y p', 'x y p q'], wp.learn_merges([['x', 'y', 'p', 'q']], 10))

    def test_learn_merges_overlapping(self):
        # "a a a" counts "a a" twice, and merges left to right
        self.assertEqual(['a a', 'a a a'], wp.learn_merges([['a', 'a', 'a']], 10))

    def test_learn_merges_max_merges(self):
        self.assertEqual(['x y'], wp.learn_merges([['x', 'y', 'p', 'q']], 1))
        self.assertEqual([], wp.learn_merges([['x'], []], 10))

    def test_learn_merges_does_not_modify_input(self):
        verses = [['a', 'b', 'a', 'b'], ['a', 'b']]
        wp.learn_merges(verses, 10)
        self.assertEqual([['a', 'b', 'a', 'b'], ['a', 'b']], verses)

    def test_learn_merges_matches_reference(self):
        verses = ['in the beginning was the word and the word was with god'.split(),
                  'and the word was god'.split(),
                  'the same was in the beginning with god'.split()]
        self.assertEqual(self.reference_merges(verses, 100), wp.learn_merges(verses, 100))
        rng = random.Random(0)
        for _ in range(500):
            # Small vocabularies give many ties, overlaps and string collisions ("a a" + "b" vs "a" + "a b")
            vocab = rng.choice([['a'], ['a', 'b'], ['a', 'a a', 'b'], list('abcdefg')])
            verses = [[rng.choice(vocab) for _ in range(rng.randint(0, 12))] for _ in range(rng.randint(1, 8))]
            max_merges = rng.choice([1, 3, 10, 1000])
            self.assertEqual(self.reference_merges(verses, max_merges), wp.learn_merges(verses, max_merges))


if __name__ == "__main__":
    unittest.main()
