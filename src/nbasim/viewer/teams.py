"""Display info for teams (colors are for the court viewer only)."""
from nba_api.stats.static import teams as static_teams

PRIMARY = {
    "ATL": "#E03A3E", "BOS": "#007A33", "BKN": "#000000", "CHA": "#1D1160", "CHI": "#CE1141",
    "CLE": "#860038", "DAL": "#00538C", "DEN": "#0E2240", "DET": "#C8102E", "GSW": "#1D428A",
    "HOU": "#CE1141", "IND": "#002D62", "LAC": "#C8102E", "LAL": "#552583", "MEM": "#5D76A9",
    "MIA": "#98002E", "MIL": "#00471B", "MIN": "#0C2340", "NOP": "#0C2340", "NYK": "#006BB6",
    "OKC": "#007AC1", "ORL": "#0077C0", "PHI": "#006BB6", "PHX": "#1D1160", "POR": "#E03A3E",
    "SAC": "#5A2D81", "SAS": "#C4CED4", "TOR": "#CE1141", "UTA": "#002B5C", "WAS": "#002B5C",
}
# Second color, used for the away team when both primaries are too similar.
SECONDARY = {
    "ATL": "#C1D32F", "BOS": "#BA9653", "BKN": "#777D84", "CHA": "#00788C", "CHI": "#000000",
    "CLE": "#FDBB30", "DAL": "#B8C4CA", "DEN": "#FEC524", "DET": "#1D42BA", "GSW": "#FFC72C",
    "HOU": "#000000", "IND": "#FDBB30", "LAC": "#1D428A", "LAL": "#FDB927", "MEM": "#12173F",
    "MIA": "#F9A01B", "MIL": "#EEE1C6", "MIN": "#78BE20", "NOP": "#C8102E", "NYK": "#F58426",
    "OKC": "#EF3B24", "ORL": "#C4CED4", "PHI": "#ED174C", "PHX": "#E56020", "POR": "#000000",
    "SAC": "#63727A", "SAS": "#000000", "TOR": "#000000", "UTA": "#F9A01B", "WAS": "#E31837",
}


def all_teams() -> list[dict]:
    return sorted(({"id": t["id"], "abbr": t["abbreviation"], "name": t["full_name"],
                    "color": PRIMARY.get(t["abbreviation"], "#555555"),
                    "alt_color": SECONDARY.get(t["abbreviation"], "#999999")}
                   for t in static_teams.get_teams()), key=lambda t: t["abbr"])


def _rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def matchup_colors(home: dict, away: dict) -> tuple[str, str]:
    """Home keeps its primary; away switches to its second color if the two look alike."""
    d = sum((a - b) ** 2 for a, b in zip(_rgb(home["color"]), _rgb(away["color"]))) ** 0.5
    return home["color"], (away["alt_color"] if d < 120 else away["color"])
