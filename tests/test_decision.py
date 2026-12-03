import torch
import torch.nn.functional as F

from vision.gallery import Gallery

D = 384


def unit(*idx_vals):
    v = torch.zeros(D)
    for i, x in idx_vals:
        v[i] = x
    return F.normalize(v, dim=0)


def make_gallery():
    # product 10: two views (axes 0 and 1); product 20: one view (axis 2)
    vecs = torch.stack([unit((0, 1)), unit((1, 1)), unit((2, 1))]).half().cuda()
    owner = torch.tensor([0, 0, 1], device="cuda")
    return Gallery("v1", "", [10, 20], {10: "PRD-010", 20: "PRD-020"}, vecs, owner)


def test_max_similarity_per_product_not_mean():
    g = make_gallery()
    s = g.product_scores(unit((1, 1)).cuda()[None])
    assert abs(s[0, 0].item() - 1.0) < 1e-3  # matches the second view of product 10 exactly
    assert abs(s[0, 1].item()) < 1e-3


def test_accept_above_threshold():
    g = make_gallery()
    votes = torch.stack([unit((0, 1), (2, 0.2)), unit((1, 1), (2, 0.1)), unit((0, 1))]).cuda()
    d = g.decide(votes, 0.72)
    assert d.product_id == 10
    assert d.top_matches[0]["productId"] == 10 and d.top_matches[1]["productId"] == 20
    assert d.similarity >= 0.72


def test_reject_unknown_item_but_keep_top_matches():
    g = make_gallery()
    votes = torch.stack([unit((5, 1), (0, 0.5)), unit((6, 1), (2, 0.4))]).cuda()
    d = g.decide(votes, 0.72)
    assert d.product_id is None
    assert len(d.top_matches) == 2 and d.similarity < 0.72


def test_votes_are_averaged():
    g = make_gallery()
    # one strong vote for 20, two strong votes for 10 -> 10 wins
    votes = torch.stack([unit((2, 1)), unit((0, 1)), unit((1, 1))]).cuda()
    assert g.decide(votes, 0.5).product_id == 10


def test_empty_gallery_rejects():
    g = Gallery.empty()
    d = g.decide(unit((0, 1)).cuda()[None], 0.5)
    assert d.product_id is None and d.top_matches == []
