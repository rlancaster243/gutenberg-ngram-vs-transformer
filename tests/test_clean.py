from gutenberg_experiment.data.clean import strip_gutenberg_boilerplate


def test_strip_boilerplate():
    raw = """Header noise
*** START OF THE PROJECT GUTENBERG EBOOK FOO ***
Body text here.

More body.
*** END OF THE PROJECT GUTENBERG EBOOK FOO ***
tail"""
    cleaned = strip_gutenberg_boilerplate(raw)
    assert "Body text here" in cleaned
    assert "START OF" not in cleaned
    assert "END OF" not in cleaned