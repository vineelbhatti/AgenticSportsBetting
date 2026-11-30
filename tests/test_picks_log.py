import pandas as pd

from nbasim.viewer.server import PICK_COLS, repair_picks_log


def test_repair_mixed_schemas(tmp_path):
    p = tmp_path / "log.csv"
    base = ",".join(PICK_COLS[:20])
    v = ["x"] * 20
    lines = [base + ",logged_at,model_as_of,n_sims",
             ",".join(v + ["t1", "d", "1000"]),                               # 23 cols (oldest)
             ",".join(v + ["kalshi", "Kalshi", "-170", "t2", "d", "1000"]),   # 26 cols
             ",".join(v + ["book", "FanDuel", "120", "3", "t3", "d", "1000"])]  # 27 cols
    p.write_text("\n".join(lines) + "\n")
    assert repair_picks_log(p) == 3
    d = pd.read_csv(p)
    assert list(d.columns) == PICK_COLS
    assert d.logged_at.tolist() == ["t1", "t2", "t3"]
    assert d.book.tolist() == ["Kalshi", "Kalshi", "FanDuel"] and d.n_books.tolist()[2] == 3
