import pytest

from app.core.pii import CARD_TOKEN, EMAIL_TOKEN, PHONE_TOKEN, luhn_ok, mask_pii


@pytest.mark.parametrize(
    "email", ["jane.doe@example.com", "j+tag@sub.example.co.uk", "X_Y-z@acme-corp.io"]
)
def test_masks_emails(email):
    r = mask_pii(f"Please reply to {email}, thanks.")
    assert r.text == f"Please reply to {EMAIL_TOKEN}, thanks."
    assert r.counts == {"email": 1}


@pytest.mark.parametrize(
    "card", ["4111111111111111", "4242 4242 4242 4242", "5555-5555-5555-4444", "378282246310005"]
)
def test_masks_luhn_valid_cards(card):
    r = mask_pii(f"My card {card} was charged twice")
    assert r.text == f"My card {CARD_TOKEN} was charged twice"
    assert r.counts == {"card": 1}


def test_keeps_luhn_invalid_long_numbers():
    order = "1234 5678 9012 3456"
    assert not luhn_ok(order.replace(" ", ""))
    assert mask_pii(f"Order {order} is late").text == f"Order {order} is late"


@pytest.mark.parametrize(
    "phone",
    [
        "+1 (555) 123-4567",
        "+44 20 7946 0958",
        "+919876543210",
        "(555) 123-4567",
        "555-123-4567",
        "555.123.4567",
        "020 7946 0958",
    ],
)
def test_masks_phones(phone):
    r = mask_pii(f"Call me at {phone}.")
    assert r.text == f"Call me at {PHONE_TOKEN}."
    assert r.counts == {"phone": 1}


@pytest.mark.parametrize(
    "text",
    [
        "Invoice INV-2024-00123 is wrong",
        "It broke on 2024-01-15 at 10:30",
        "Server 192.168.100.200 is down",
        "Version 2.14.3 crashes",
        "Ticket #123456 and order 98765",
        "We have 25 users on the 2023 plan",
    ],
)
def test_leaves_non_pii_numbers(text):
    r = mask_pii(text)
    assert r.text == text
    assert r.total == 0


def test_mixed_and_counts():
    r = mask_pii("a@b.com or c@d.org, card 4111 1111 1111 1111, phone +1 555 123 4567")
    assert r.text == f"{EMAIL_TOKEN} or {EMAIL_TOKEN}, card {CARD_TOKEN}, phone {PHONE_TOKEN}"
    assert r.counts == {"email": 2, "card": 1, "phone": 1}
    assert r.total == 4


def test_no_pii_unchanged():
    r = mask_pii("I can't log in to my account.")
    assert r.text == "I can't log in to my account."
    assert r.counts == {}
