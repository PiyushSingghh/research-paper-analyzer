"""A live picture of a paper: one dot per passage, placed by the meaning of its text."""
import json
from pathlib import Path

import numpy as np

TEMPLATE = Path(__file__).with_name("passage_map.html")


def layout(embeddings):
    """Return a position from 0 to 1 for every passage, and the two passages closest to each in meaning."""
    vectors = np.asarray(embeddings, dtype=np.float32)
    if len(vectors) < 3:
        return [[(i + 1) / (len(vectors) + 1), 0.5] for i in range(len(vectors))], [[]] * len(vectors)
    # PCA: the two directions in which the passages differ most.
    centred = vectors - vectors.mean(axis=0)
    _, _, directions = np.linalg.svd(centred, full_matrices=False)
    points = centred @ directions[:2].T
    # Ranks blended in, so one unusual passage cannot squash all the others together.
    ranks = points.argsort(axis=0).argsort(axis=0) / (len(points) - 1)
    span = np.maximum(points.max(axis=0) - points.min(axis=0), 1e-9)
    points = 0.5 * (points - points.min(axis=0)) / span + 0.5 * ranks
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -np.inf)
    return points.round(4).tolist(), similarity.argsort(axis=1)[:, :-3:-1].tolist()


def map_html(paper, state, found=(), intro=False):
    """Return the page that draws the map. `state` is "idle", "searching" or "found"."""
    points, nearest = layout(paper["embeddings"])
    found_texts = {(chunk["page"], chunk["text"]) for chunk in found}
    data = {
        "state": state,
        "intro": intro,
        "passages": [
            {
                "x": x,
                "y": y,
                "near": near,
                "page": chunk["page"],
                "start": " ".join(chunk["text"].split()[:18]),
                "found": (chunk["page"], chunk["text"]) in found_texts,
            }
            for (x, y), near, chunk in zip(points, nearest, paper["chunks"])
        ],
    }
    # A paper can contain any text, so "<" is escaped: it must never end the script early.
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
