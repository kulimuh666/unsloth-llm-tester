# Unsloth LLM Tester

Lokale Steuerung für Unsloth. Die App lädt kein eigenes Modell. Sie vergleicht installierte Engines und MTP-Einstellungen und speichert, bis zu welchem gefüllten Kontext die Decode-Geschwindigkeit mindestens 50 % des 8k-Werts hält.

Local controller for Unsloth. The app loads no model of its own. It compares installed engines and MTP settings, and stores the largest filled context that still decodes at 50% or more of the 8k baseline.

## Start

`Start-Unsloth-LLM-Tester.bat` öffnet http://127.0.0.1:8792/

Unsloth muss laufen, Standardadresse `http://127.0.0.1:8888`. Zum Kontext-Laden einen vollen API-Key eintragen (Avatar → Settings → API). Ein Key „Inference only“ kann nur listen und chatten.

Unsloth has to be running, default `http://127.0.0.1:8888`. Loading contexts needs a full API key. An inference-only key can list and chat, not load or change settings.

## Messung / Measurement

1. Warmup verwerfen. Zwei Läufe bei gefülltem 8k, Median der Decode-Tokens/s = Basis.
2. Angehakte Stufen füllen: 16k, 32k, 65k, 128k, 256k, 512k.
3. Höchste Stufe mit mindestens der Schwelle (Standard 50 %) der Basis = Knie. Die erste Stufe darunter wird gespeichert, dann Stopp.
4. Out-of-Memory oder Ladeabbruch ist ein Ergebnis, keine 0 Tokens/s.
5. „Kontexte laden“ lädt jede Stufe, misst, und stoppt bei der ersten Stufe unter der Schwelle. Ohne Laden wird nur die erste Stufe am bereits geladenen Modell gemessen.
6. 256k und 512k sind standardmäßig aus. Zu große Fenster können die GPU leeren und den PC neu starten.
7. Fair vergleichen: dieselbe Kontext-Spalte, nicht nur das Knie. Im Diagramm Zeilen abwählen.
8. Nicht installierte Engines werden übersprungen. MTP und n_draft nur bei GGUF.
9. Der Intelligenztest läuft nur für die schnellste Einstellung. Weitere Zeilen auf der Seite Auswertung anhaken.
10. Diagramm und Tabelle: http://127.0.0.1:8792/auswertung

1. Discard one warmup. Two filled-8k runs, median decode tokens/s = baseline.
2. Fill the checked steps: 16k, 32k, 65k, 128k, 256k, 512k.
3. The knee is the largest step still at or above the threshold (default 50%) of the baseline. The first step below is kept, then the run stops.
4. Out of memory is a stored result, not 0 tokens/s.
5. “Load contexts” loads each step, measures, and stops at the first step under the threshold. With loading off, only the first step of the model already loaded is measured.
6. 256k and 512k are off by default. A window that does not fit can OOM the GPU and reboot the PC.
7. Compare the same context column across models. Knees alone are not the same test. Untick rows to hide them on the chart.
8. Engines that are not installed are skipped. MTP and n_draft apply to GGUF only.
9. The intelligence set runs only for the fastest setting. Tick more rows on the results page.
10. Chart and table: http://127.0.0.1:8792/auswertung

## Dateien / Files

| Datei | Inhalt |
|---|---|
| `server.py` | stdlib HTTP auf 127.0.0.1:8792 |
| `index.html` | Testseite, Deutsch/Englisch |
| `auswertung.html` | Diagramm und Tabelle |
| `app.css`, `app.js` | gemeinsame Oberfläche |
| `config.json` | Adresse, Key, Sprache — nicht im Git |
| `results.json` | alle Läufe — nicht im Git |
| `Unsloth-LLM-Tester.log` | Log — nicht im Git |

Kein extra Paket. Start mit `py -3.15`. Der API-Key wird nicht ins Log geschrieben.

No extra packages. Start with `py -3.15`. The API key is never written to the log.

## Lizenz / License

MIT
