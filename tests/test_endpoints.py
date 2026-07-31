from astramia.endpoints import CandidateStats, select_creation, select_recall


def test_endpoint_selection():
    rows = [
        CandidateStats("a", confidence=-1.0, entropy=3.0, overlap=0.0),
        CandidateStats("b", confidence=-0.1, entropy=1.0, overlap=0.9),
        CandidateStats("c", confidence=-0.3, entropy=2.0, overlap=0.5),
    ]
    assert select_recall(rows, 1)[0].text == "b"
    assert select_creation(rows, 1)[0].text == "a"
