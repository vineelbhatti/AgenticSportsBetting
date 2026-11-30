import base64

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from nbasim.data import kalshi_trade as kt


def test_book_mapping_and_fee():
    assert kt.to_book("yes", 0.42) == ("bid", 0.42)
    assert kt.to_book("no", 0.30) == ("ask", 0.70)  # buy NO at 30c = sell YES at 70c
    assert kt.order_fee(10, 0.5) == 0.18            # ceil(0.07*10*.25) = $0.18
    assert kt.order_fee(1, 0.5) == 0.02


def _trader(tmp_path, monkeypatch, sent):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    f = tmp_path / "k.key"
    f.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    monkeypatch.setenv("KALSHI_DEMO_KEY_ID", "kid")
    monkeypatch.setenv("KALSHI_DEMO_KEY_FILE", str(f))
    monkeypatch.setenv("KALSHI_MAX_BET", "10")
    monkeypatch.setenv("KALSHI_MAX_DAY", "15")
    monkeypatch.setattr(kt, "ORDERS_DIR", tmp_path / "orders")

    class R:
        ok, status_code, text = True, 201, ""
        def json(self): return {"order_id": "o1", "fill_count": "5.00", "remaining_count": "0.00", "average_fill_price": "0.6000", "average_fee_paid": "0.0200"}

    def fake(method, url, headers, timeout, **kw):
        sent.append((method, url, headers, kw.get("json")))
        return R()
    monkeypatch.setattr(kt.requests, "request", fake)
    return kt.KalshiTrader("demo"), key


def test_signed_order_and_limits(tmp_path, monkeypatch):
    sent = []
    t, key = _trader(tmp_path, monkeypatch, sent)
    rec = t.place("KXNBAPTS-X", "no", 5, 0.40)
    method, url, h, body = sent[0]
    assert url == "https://external-api.demo.kalshi.co/trade-api/v2/portfolio/events/orders"
    assert body["side"] == "ask" and body["price"] == "0.6000" and body["time_in_force"] == "immediate_or_cancel"
    msg = (h["KALSHI-ACCESS-TIMESTAMP"] + "POST/trade-api/v2/portfolio/events/orders").encode()
    key.public_key().verify(base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]), msg,
                            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH), hashes.SHA256())
    assert rec["avg_price"] == 0.4 and rec["cost"] == 2.1  # 5 x 40c + 5 x 2c fee
    with pytest.raises(ValueError, match="per-bet"):
        t.place("KXNBAPTS-X", "yes", 30, 0.5)
    for _ in range(4):
        t.place("KXNBAPTS-X", "yes", 5, 0.40)  # fake fills YES at 60c: $3.10 each
    with pytest.raises(ValueError, match="daily"):
        t.place("KXNBAPTS-X", "yes", 5, 0.40)
