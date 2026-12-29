import json

import numpy as np
import pytest

from src.app.passage_map import layout, map_html


def paper(texts):
    vectors = np.random.default_rng(0).normal(size=(len(texts), 8)).astype("float32")
    return {"chunks": [{"page": i + 1, "text": text} for i, text in enumerate(texts)], "embeddings": vectors}


@pytest.mark.parametrize("count", [1, 2, 3, 40])
def test_every_passage_is_inside_the_map(count):
    points, nearest = layout(paper(["text"] * count)["embeddings"])
    assert len(points) == len(nearest) == count
    assert all(0 <= value <= 1 for point in points for value in point)


def test_similar_passages_are_neighbours():
    _, nearest = layout(np.array([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0], [0, 0.9, 0.1]]))
    assert [near[0] for near in nearest] == [2, 3, 0, 1]


def test_only_the_passages_used_are_marked():
    p = paper(["one", "two", "three"])
    page = map_html(p, "found", found=p["chunks"][1:2])
    data = json.loads(page.split("passages } = ")[1].split(";\n")[0])
    assert [x["found"] for x in data["passages"]] == [False, True, False]


def test_paper_text_cannot_run_as_code():
    page = map_html(paper(["</script><script>alert(1)</script>", "two", "three"]), "idle")
    assert "alert(1)" in page and "<script>alert" not in page
