"""Pre-game simulation of a past game using only information available before tip-off.

Rosters come from each team's recent games (via spec_for_matchup), and the official injury
report from at least 30 minutes before tip decides who is out / uncertain.
"""
import datetime as dt

import pandas as pd

from nbasim.data.injuries import ET, find_latest, download, match_players, parse
from nbasim.pipeline import ModelBundle, simulate_with_availability, spec_for_matchup


def report_before_tip(date: str, tip_et: str | None, directory):
    """Latest injury report at least 30 minutes before tip (default tip 19:00 ET)."""
    tip = dt.datetime.fromisoformat(f"{date}T{tip_et or '19:00'}").replace(tzinfo=ET)
    found = find_latest(tip - dt.timedelta(minutes=30), lookback_hours=8)
    if not found:
        return None, None
    rep = match_players(parse(download(found[0])), directory)
    return rep[rep.date == pd.Timestamp(date).strftime("%m/%d/%Y")], found[0].rsplit("/", 1)[1]


def tip_times(rep: pd.DataFrame) -> dict:
    """matchup ('AWY@HOM') -> 'HH:MM' 24h ET, read from the injury report."""
    out = {}
    for m, t in rep[["matchup", "time"]].drop_duplicates().itertuples(index=False):
        try:
            out[m] = dt.datetime.strptime(t.replace("(ET)", "").strip(), "%I:%M").strftime("%H:%M")
        except (ValueError, AttributeError):
            continue
    # Report times are 12h without AM/PM; NBA tips are afternoon/evening.
    return {m: f"{int(h) + 12 if int(h) < 12 else int(h)}:{mm}" for m, (h, mm) in
            ((m, t.split(":")) for m, t in out.items())}


class PregameSimulator:
    """Simulates past games pre-game; caches one injury report per date."""

    def __init__(self, bundle: ModelBundle, directory: pd.DataFrame, n_sims: int = 2000, n_jobs: int = 6):
        self.bundle, self.directory, self.n_sims, self.n_jobs = bundle, directory, n_sims, n_jobs
        self.abbr = directory.drop_duplicates("team_id").set_index("team_id").team
        self._reports = {}

    def matchup(self, g) -> str:
        return f"{self.abbr.get(g.away_id, '')}@{self.abbr.get(g.home_id, '')}"

    def simulate(self, g):
        """g: a games.parquet row. Returns (sim box scores, n_out, n_uncertain)."""
        assert g.date >= self.bundle.as_of, "game is before the bundle date: not out-of-sample"
        if g.date not in self._reports:
            rep, _ = report_before_tip(g.date, None, self.directory)
            self._reports[g.date] = (rep, tip_times(rep) if rep is not None else {})
        rep, tips = self._reports[g.date]
        m = self.matchup(g)
        if m in tips and tips[m] < "18:30":  # early tip: use an earlier report
            rep, _ = report_before_tip(g.date, tips[m], self.directory)
        spec = spec_for_matchup(self.bundle, int(g.home_id), int(g.away_id), before=g.date)
        spec.update(game_id=g.game_id, date=g.date, b2b=None)
        out, unc = [], {}
        if rep is not None:
            r = rep[rep.team_id.isin([g.home_id, g.away_id]) & rep.player_id.notna()]
            out = [int(p) for p in r[r.play_prob == 0].player_id]
            unc = {int(p): q for p, q in zip(r.player_id, r.play_prob) if 0 < q < 1}
        sim, _ = simulate_with_availability(self.bundle, spec, out=out, uncertain=unc, n_sims=self.n_sims,
                                            seed=int(g.game_id) % 2**31, n_jobs=self.n_jobs)
        return sim, len(out), len(unc)
