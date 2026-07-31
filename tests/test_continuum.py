import numpy as np

from astramia.continuum import ContinuumModel


def test_recall_scores_higher_than_creation():
    rng = np.random.default_rng(9)
    recall = rng.normal(0.0, 0.1, size=(20, 12)).astype(np.float32)
    creation = rng.normal(1.0, 0.1, size=(20, 12)).astype(np.float32)
    model = ContinuumModel.fit(recall, creation, kappa=0.5)
    assert model.score(recall.mean(axis=0)) > 0.9
    assert model.score(creation.mean(axis=0)) < 0.1
