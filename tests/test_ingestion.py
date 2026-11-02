from app.ingestion.normalize import looks_like_html, normalize_text, strip_html


def test_plain_text_whitespace_cleaned():
    assert normalize_text("Hello   there\r\n\r\n\r\n\r\nI need help.  ") == (
        "Hello there\n\nI need help."
    )


def test_empty():
    assert normalize_text("") == ""


def test_html_stripped_with_entities_and_blocks():
    html = (
        "<html><head><style>p{color:red}</style></head><body>"
        "<p>Hi&nbsp;team,</p><p>The export is <b>broken</b> &amp; slow.<br>Help!</p>"
        "<script>alert(1)</script></body></html>"
    )
    assert normalize_text(html) == "Hi team,\n\nThe export is broken & slow.\nHelp!"


def test_html_quote_blocks_removed():
    html = (
        '<div>New issue: calendar sync fails.</div>'
        '<div class="gmail_quote"><div>On Mon, Bob wrote:</div><div>old stuff</div></div>'
        "<blockquote>older stuff</blockquote>"
    )
    assert normalize_text(html) == "New issue: calendar sync fails."


def test_looks_like_html():
    assert looks_like_html("<p>hi</p>")
    assert looks_like_html("line<br/>line")
    assert not looks_like_html("2 < 3 and 5 > 4")
    assert strip_html("a<br>b") == "a\nb"


def test_on_wrote_reply_chain_cut():
    text = "Still broken after the update.\n\nOn Mon, Jan 1, 2024 at 10:00 AM Support wrote:\n> X"
    assert normalize_text(text) == "Still broken after the update."


def test_on_wrote_split_over_two_lines():
    text = "Still broken.\n\nOn Mon, Jan 1, 2024 at 10:00 AM Support <\nsupport@x.com> wrote:\nold"
    assert normalize_text(text) == "Still broken."


def test_outlook_header_block_cut():
    text = (
        "Any update?\n\n"
        "From: Support <support@x.com>\nSent: Monday\nTo: Me\nSubject: Re: sync\n\nold reply"
    )
    assert normalize_text(text) == "Any update?"


def test_from_without_header_block_kept():
    text = "From: my manager's account the export works, but not from mine."
    assert normalize_text(text) == text


def test_original_message_divider_cut():
    assert normalize_text("Ping.\n-----Original Message-----\nold") == "Ping."


def test_inline_quoted_lines_removed():
    assert normalize_text("> you said X\nNo, it's Y.") == "No, it's Y."


def test_signature_dashes_and_sent_from():
    assert normalize_text("Can't log in.\n-- \nJane Doe\nCEO, Foo") == "Can't log in."
    assert normalize_text("Can't log in.\n\nSent from my iPhone") == "Can't log in."


def test_sign_off_and_name_removed():
    text = "The invoice total is wrong.\nPlease fix.\n\nBest regards,\nJane Doe\nAcme Ltd"
    assert normalize_text(text) == "The invoice total is wrong.\nPlease fix."


def test_sign_off_word_mid_message_kept():
    text = "Thanks for the quick fix last week.\n\nNow the export fails again."
    assert normalize_text(text) == text


def test_never_returns_empty_when_everything_looks_quoted():
    assert normalize_text("> only a quote") == "> only a quote"
