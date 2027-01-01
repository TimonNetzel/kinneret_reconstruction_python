@AGENTS.md

# Quellmaterial der Dissertation

- Die ungeordneten Originaldateien der Dissertation liegen lokal in einem
  zusätzlich eingebundenen Arbeitsverzeichnis `diss` (außerhalb des Repos).
- `diss` nur lesen: dort nichts ändern, verschieben oder löschen.
- Übernommene Inhalte im Repo ablegen und die Herkunft (Datei in `diss`)
  angeben; keine stillen Quellenkorrekturen.
- Ist `diss` in einer Sitzung nicht eingebunden (z. B. in der Cloud), das
  kurz melden statt Inhalte zu raten.

# Arbeitsweise (Opus 5.6 und Sonnet 5.6)

Vom Nutzer am 01.01.2027 gewünscht, nach den Empfehlungen von Anthropic
([Opus](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5-6),
[Sonnet](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-sonnet-5-6),
[Claude Code](https://code.claude.com/docs/en/best-practices)).

- Aufwand `medium` als Ausgangspunkt; `high` für Sampler, Statistik und
  schwer erkennbare Fehler; `low` für Läufe nach Anleitung. Kein `max`.
  Claude stellt das nicht selbst um, sondern weist den Nutzer darauf hin.
- Gezielt lesen: nur nötige Dateien und Abschnitte, von Tests und Läufen nur
  das Ende oder die Fehler ausgeben.
- Keine Subagenten, außer der Nutzer wünscht sie. Unabhängige Läufe und
  Prüfungen als parallele Befehle, höchstens so viele wie Rechenkerne.
- Umkehrbare Schritte auf dem Branch der Sitzung ohne Rückfrage erledigen und
  Annahmen nennen. Die Freigaben in `AGENTS.md` gelten unverändert.
- Nur das Beauftragte ändern; weitere Ideen vorschlagen.
- Zahlen aus Ergebnisdateien lesen oder per Skript rechnen, nie im Kopf.
- Nach einer Änderung die passenden Tests, vor dem Push alle; Bestandenes
  nicht ohne neue Änderung wiederholen.
- Im Bericht jede Änderung nennen und alles, was fehlschlug, angenommen oder
  nicht geprüft wurde.
