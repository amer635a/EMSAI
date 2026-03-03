"""NLP utilities for chatbot: tokenization, stemming, bag-of-words."""

import re
import numpy as np

# Simple suffix-stripping stemmer (avoids nltk dependency).
# Ordered longest-first so the most specific suffix matches first.
_SUFFIXES = [
    "ational", "tional", "ization", "fulness", "ousness", "iveness",
    "ation", "enci", "anci", "izer", "abli", "alli", "entli", "ousli",
    "ment", "ness", "tion", "sion", "able", "ible", "less",
    "ing", "ful", "ous", "ive", "ize", "ist", "ity",
    "ies", "eli", "ely", "ed", "ly", "er", "es", "al", "s",
]


def tokenize(sentence):
    """Split sentence into lowercase word tokens, keeping only alphanumerics."""
    return re.findall(r"[a-zA-Z0-9]+", sentence.lower())


def stem(word):
    """Simple suffix-stripping stemmer. Returns lowercase stem."""
    word = word.lower()
    if len(word) <= 3:
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[: -len(suffix)]
    return word


def bag_of_words(tokenized_sentence, all_words):
    """Create bag-of-words binary vector from tokenized sentence.

    Args:
        tokenized_sentence: list of word strings
        all_words: sorted list of all vocabulary stems

    Returns:
        numpy array of shape (len(all_words),) with 0.0 or 1.0
    """
    sentence_stems = {stem(w) for w in tokenized_sentence}
    bag = np.zeros(len(all_words), dtype=np.float32)
    for i, w in enumerate(all_words):
        if w in sentence_stems:
            bag[i] = 1.0
    return bag
