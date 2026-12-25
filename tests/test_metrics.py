from src.evaluate.metrics import first_hit_rank, is_hit, within_budget

QUOTE = "one two three four five six seven eight nine ten"
EVIDENCE = [{"page": 1, "quote": QUOTE}]


def test_hit_ignores_case_and_spacing():
    assert is_hit("Start ONE two\nthree  four five six seven eight nine ten end", EVIDENCE)


def test_eight_of_ten_words_in_a_row_is_a_hit():
    assert is_hit("one two three four five six seven eight", EVIDENCE)


def test_seven_of_ten_words_in_a_row_is_a_miss():
    assert not is_hit("one two three four five six seven", EVIDENCE)


def test_same_words_out_of_order_are_a_miss():
    assert not is_hit("ten nine eight seven six five four three two one", EVIDENCE)


def test_partial_words_do_not_count():
    assert not is_hit("the art was", [{"page": 1, "quote": "he art wa"}])


def test_any_evidence_place_counts():
    other = {"page": 1, "quote": "abstract wording of it"}
    assert is_hit("abstract wording of it", [*EVIDENCE, other])


def test_first_hit_rank():
    chunks = [{"text": "nothing"}, {"text": QUOTE}]
    assert first_hit_rank(chunks, EVIDENCE) == 2
    assert first_hit_rank(chunks[:1], EVIDENCE) is None


def test_budget_includes_the_whole_hit_chunk():
    assert within_budget([400, 600, 1], 2)
    assert not within_budget([400, 601], 2)
    assert not within_budget([400], None)
