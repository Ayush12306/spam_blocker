from src.preprocessing import clean_text


def test_clean_text_removes_punctuation_digits_and_stopwords():
    text = "This, is 2026 a TEST message!!!"
    stop_words = {"this", "is", "a"}
    cleaned = clean_text(text, stop_words)
    assert cleaned == "test message"

