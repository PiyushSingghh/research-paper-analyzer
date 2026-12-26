from src.evaluate.experiments import MAX_TOKENS, drop_references, find_headings, fuse, keyword_scores, section_chunks


def one_each(words):
    return [1] * len(words)


def page(number, text):
    return {"page_num": number, "text": text}


def words(prefix, count):
    return " ".join(f"{prefix}{n}" for n in range(count))


def test_chunks_overlap_fit_the_limit_and_lose_nothing():
    text = words("w", 700)
    chunks = [chunk["text"].split() for chunk in section_chunks([page(1, text)], one_each)]
    assert max(map(len, chunks)) <= MAX_TOKENS
    assert chunks[0][-50:] == chunks[1][:50]
    assert set(text.split()) == {word for chunk in chunks for word in chunk}


def test_chunk_remembers_every_page_it_covers():
    chunks = section_chunks([page(1, words("a", 100)), page(2, words("b", 100))], one_each)
    assert [chunk["pages"] for chunk in chunks] == [[1, 2]]


def test_new_section_starts_a_new_chunk():
    text = words("a", 80) + "\n2. Method\n" + words("b", 80)
    first, second = section_chunks([page(1, "1. Introduction\n" + text)], one_each)
    assert "b0" not in first["text"] and second["text"].startswith("2. Method")


def test_a_single_huge_word_does_not_loop_forever():
    chunks = section_chunks([page(1, "a huge b")], lambda ws: [999 if w == "huge" else 1 for w in ws])
    assert " ".join(chunk["text"] for chunk in chunks).split()[-1] == "b"


def test_empty_pages_give_no_chunks():
    assert section_chunks([page(1, ""), page(2, "  ")], one_each) == []


def test_table_rows_are_not_headings():
    starts, last = find_headings("1. Introduction\ntext\n60\nDesk\n3 of the methods\n2 Related Work\n", (0,))
    assert len(starts) == 2 and last == (2,)


def test_references_are_dropped_but_the_appendix_stays():
    years = " ".join(["Smith et al. 2019."] * 10)
    pages = [page(1, "Body\nReferences\n[1] Smith"), page(2, years), page(3, "A. Details"), page(4, "In 2019 " * 9)]
    assert [p["text"] for p in drop_references(pages)] == ["Body\n", "A. Details", "In 2019 " * 9]


def test_keyword_scores_prefer_the_chunk_with_the_rare_word():
    texts = ["the model is good", "the model uses KAIST data", "the the the the"]
    scores = keyword_scores("the KAIST data?", texts)
    assert scores.argmax() == 1


def test_keyword_scores_survive_no_match_and_empty_text():
    assert keyword_scores("zebra", ["a b", ""]).tolist() == [0, 0]


def test_fuse_rewards_agreement():
    assert fuse([[0, 1, 2], [2, 1, 0], [1, 0, 2]])[0] == 1
    assert sorted(fuse([[0, 1], [1, 0]])) == [0, 1]
