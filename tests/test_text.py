from crisismmd.text import NUM, PAD, UNK, URL, USER, Vocabulary, tokenize


def test_tokenize_replaces_urls_users_and_numbers():
    text = "RT @NBCNews: Harvey hits 30,000 homes! https://t.co/abc #Harvey"
    assert tokenize(text) == [USER, "harvey", "hits", NUM, "homes", "!", URL, "harvey"]


def test_tokenize_drops_misencoded_emoji():
    assert tokenize("Sending ὤ to them ‚úä") == ["sending", "to", "them"]


def test_vocabulary_is_built_from_given_texts_only():
    vocab = Vocabulary.build(["flood flood rescue", "flood rescue"], min_freq=2)
    assert vocab.itos[:2] == [PAD, UNK]
    assert set(vocab.itos[2:]) == {"flood", "rescue"}


def test_encode_pads_truncates_and_maps_unknowns():
    vocab = Vocabulary([PAD, UNK, "flood", "rescue"])
    ids, length = vocab.encode("flood rescue earthquake", max_len=5)
    assert ids == [2, 3, 1, 0, 0]
    assert length == 3

    ids, length = vocab.encode("flood " * 10, max_len=4)
    assert ids == [2, 2, 2, 2] and length == 4

    ids, length = vocab.encode("", max_len=3)
    assert ids == [0, 0, 0] and length == 1


def test_vocabulary_round_trip(tmp_path):
    vocab = Vocabulary.build(["a b b", "b c c"], min_freq=1)
    path = tmp_path / "vocab.json"
    vocab.save(path)
    assert Vocabulary.load(path).itos == vocab.itos
