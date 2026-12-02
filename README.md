# muniQuant Qualifiers – Trainingsdaten

Komplett synthetische Daten (kein echter Markt, fiktive Kalenderdaten ab 2004-11-29).

- `prices_hourly.csv`: 12 Stundenbars pro Handelstag (Mo–Fr), `timestamp` = Beginn des Bars (08:00 … 19:00),
  `bar_end` = Ende. Tagesschluss 20:00. Der 08:00-Bar enthält die Bewegung über Nacht; sein `open` ist der Vortagesschluss.
- `prices_daily.csv`: dieselben Daten als Tagesbars.
- `news.csv`: alle News mit exaktem Veröffentlichungszeitpunkt (`timestamp`), Fenster (`pre_open` 00:00–07:59,
  `intraday`, `after_close` 20:00–23:59), Kategorie, Sentiment, Stärke. `tradable_from_bar` = der erste Stundenbar,
  ab dem man auf die News reagieren kann (Open dieses Bars).
- Live wird im identischen Format gehandelt.

Zeitraum: 2004-11-29 bis 2026-12-01 (5742 Handelstage, 68904 Stundenbars, 45937 News). Daten nur für die eigene Teilnahme.

## Stand dieses Downloads

Zeitraum 2004-11-29 bis 2026-12-01, 68904 Stundenbars. Live-Session 1 beginnt mit dem nächsten Handelstag.
