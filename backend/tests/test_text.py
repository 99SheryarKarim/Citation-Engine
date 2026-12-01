from app.text import clean_inline, content_tokens, sentence_spans, stem, stems


def test_stem_is_consistent_across_inflections():
    assert stem("stored") == stem("storing") == stem("stores") == stem("store")
    assert stem("policies") == stem("policy")
    assert stem("running") == stem("run")


def test_content_tokens_drop_stopwords():
    assert content_tokens("What is the capital of France?") == ["capital", "france"]
    assert "the" not in stems("The quick brown fox")


def test_sentence_spans_are_exact_offsets():
    text = "First sentence here. Second one follows! A third?\n\n# Heading\nBody text after heading."
    spans = sentence_spans(text)
    pieces = [text[s:e] for s, e in spans]
    assert pieces == ["First sentence here.", "Second one follows!", "A third?", "# Heading", "Body text after heading."]


def test_sentence_spans_keep_decimals_together():
    text = "The pH fell by 0.1 units. That is a 30 percent rise."
    assert [text[s:e] for s, e in sentence_spans(text)] == ["The pH fell by 0.1 units.", "That is a 30 percent rise."]


def test_clean_inline_strips_markdown():
    assert clean_inline("- **Bold**  item\n  wrapped") == "Bold item wrapped"


def test_derivational_stemming():
    assert stem("election") == stem("elect") == stem("elected")
    assert stem("replication") == stem("replicate") == stem("replicated")


def test_unpunctuated_heading_line_is_split_from_following_sentence():
    text = "Status Lights and Error Codes\nA solid green light indicates normal operation. Error code E12 means\noverheating."
    pieces = [text[s:e] for s, e in sentence_spans(text)]
    assert pieces[0] == "Status Lights and Error Codes"
    assert pieces[1] == "A solid green light indicates normal operation."
    assert pieces[2] == "Error code E12 means\noverheating."  # wrapped line stays one sentence
