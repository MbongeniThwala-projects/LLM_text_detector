import numpy as np

from detector.features.lm_stats import prefix_features, prefix_token_count

def test_prefix_token_count_handles_split_words():
    text = "alpha beta gamma"       #words ends at characters 5, 10. 16
    starts = [0, 3, 6, 11]
    assert prefix_token_count(text, starts, 1) == 2
    assert prefix_token_count(text, starts, 2) == 3
    assert prefix_token_count(text, starts, 99) == 4        # asking for more words than exist

def test_prefix_features_ignore_later_tokens():
    rng = np.random.default_rng(0)
    nll, ent = rng.random(50), rng.random(50)
    top1 = (rng.random(50) > .5).astype(np.uint8)
    before = prefix_features(nll, ent, top1, 20)

    nll2, ent2, top2 = nll.copy(), ent.copy(), top1.copy()
    nll2[20:], ent2[20:], top2[20:] = 99.0, 99.0, 1     #change everything after token 20
    assert prefix_features(nll2, ent2, top2, 20) == before