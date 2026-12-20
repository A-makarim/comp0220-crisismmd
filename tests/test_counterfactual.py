import numpy as np

from crisismmd.counterfactual import append_token, as_tokens_text, remove_random_tokens, remove_token
from crisismmd.text import Vocabulary, tokenize

TWEET = "RT @user Cyclone Mora: 12 dead, roads flooded #SriLanka https://t.co/abc Mora"


def test_token_text_round_trips_through_the_tokenizer():
    assert tokenize(as_tokens_text(TWEET)) == tokenize(TWEET)


def test_token_text_encodes_like_the_original():
    vocab = Vocabulary.build([TWEET, TWEET], min_freq=1)
    assert vocab.encode(as_tokens_text(TWEET)) == vocab.encode(TWEET)


def test_remove_token_drops_every_occurrence_and_nothing_else():
    edited = tokenize(remove_token(TWEET, "mora"))
    assert "mora" not in edited
    assert edited == [t for t in tokenize(TWEET) if t != "mora"]


def test_remove_random_tokens_keeps_the_protected_token():
    rng = np.random.default_rng(0)
    for _ in range(20):
        edited = tokenize(remove_random_tokens(TWEET, 2, rng, protect="mora"))
        assert len(edited) == len(tokenize(TWEET)) - 2
        assert edited.count("mora") == 2


def test_append_token():
    assert tokenize(append_token(TWEET, "mora")) == [*tokenize(TWEET), "mora"]


def test_edits_keep_an_rt_that_becomes_the_first_token():
    assert tokenize(remove_token("mora RT roads flooded", "mora")) == ["rt", "roads", "flooded"]
    assert tokenize(as_tokens_text("RT rt roads")) == tokenize("RT rt roads") == ["rt", "roads"]
    assert tokenize(append_token("RT rt roads", "mora")) == ["rt", "roads", "mora"]
