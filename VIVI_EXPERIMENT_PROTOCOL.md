# VIVI_EXPERIMENT_PROTOCOL.md — Reproduzierbares Versuchsprotokoll & Abnahmekriterien

---

## 1. Versuchsdesign & Episoden-Trennung

1. **Trainings-Episoden (`Train`):** Selbst gesampelte nichttriviale S0-Ziele ($|\Delta q_{\text{norm}}| \in [0.18, 0.45]$), strikt maskiert auf je 1 aktives Gelenk pro Episode; übrige 11 Gelenke halten `q_start`.
2. **Validierungs-Episoden (`Validation`):** Fester Seed-Block (`24` Episoden = `2` pro Gelenk) zur Curriculum-Bewertung, Lernfortschritt-Messung und Checkpointing.
3. **Unangetasteter Holdout (`Sealed Holdout`):** Fester Seed-Block (`60` frische Episoden = `5` pro Gelenk, `seedBase = 970000`), reserviert **vor** Auswertung und **niemals** für Training oder Schwellwert-Tuning verwendet.

---

## 2. Vergleichs-Baselines & S0-Abnahme-Gates

Auf demselben gepaarten Holdout-Satz (`60` Episoden) werden gemessen:
1. **`Home-Hold Baseline`:** Hält die Episoden-Startpose auf allen 12 Gelenken.
2. **`Masked-Random Baseline`:** Sendet gleichverteilte Zufallsdrehmomente in `[-1, 1]` auf das aktive Gelenk.
3. **`Untrained Initial Policy`:** Zufällig initialisierte `RecurrentS0Policy` vor Optimierung (Sanity-Check, dass Kompetenz nicht ab Werk vorliegt).
4. **`Trained S0 Policy`:** Dieselbe Architektur nach Training in der gekoppelten Rapier3D-Umgebung.

**Vorläufige Projekt-Abnahmekriterien für S0:**
- Aggregierte Zielerreichungsrate (`Success Rate`) $\ge 80\,\%$ (`|q_end - q_goal| / span <= 0.12`)
- Mindestens $+10$ Prozentpunkte besser als die stärkste Baseline (`Home-Hold`, `Masked-Random`)
- Mindestens $10\,\%$ relative Fehlerreduktion (`MAE`) gegenüber der besten Baseline
- Mindestens $70\,\%$ Zielerreichungsrate auf **jedem einzelnen** der 12 Gelenke
- Alle `5` Holdout-Episoden pro Gelenk dokumentiert, plus Überschwingen, Bewegungsdauer, Aktuatoraufwand und Stabilitätsmetrik.

---

## 3. World-Model-, Kausalitäts- & Generalisierungs-Protokoll

### 3.1 World Model (`Holdout-Episoden`, getrennt vom S0-Training)
Vergleich gegen:
- `Persistence-Baseline` ($\hat{s}_{t+1} = s_t$)
- `Constant-Velocity-Baseline` ($\hat{q}_{t+1} = q_t + \dot{q}_t \Delta t$, $\hat{v}_{t+1} = v_t$)
- `Action-Ablated World Model` (selbes trainiertes Modell mit $a_t = 0$)
- `Trained Recurrent World Model` (mit $a_t = a_{\text{applied}, t}$)

### 3.2 Gepaarte Physikalische Kausalinterventionen
- Exakt geklonte Startzustände (`seed`, identische Anfangsgelenke) werden zweimal physisch in Rapier3D gerollt: Zweig A mit angewandtem Drehmoment $+a$, Zweig B mit $-a$ (bzw. $0$).
- Gemessen wird:
  - tatsächliche physikalische Differenz $\|\Delta s_{\text{phys}}(A,B)\|_2$;
  - vom Weltmodell vorhergesagte Differenz $\|\Delta \hat{s}_{\text{model}}(A,B)\|_2$;
  - Richtungs-Übereinstimmung (Cosinus-Ähnlichkeit der vorhergesagten vs. realen Interventionsdifferenz) und MSE der Interventionsvorhersage vs. Persistence/Action-Ablation.

### 3.3 Domain Randomization (ID vs. OOD)
- **In-Distribution (`ID`):** Nominale Massen-, Dämpfungs-, Aktuator- und Rauschverteilung.
- **Out-of-Distribution (`OOD`):** Veränderte Segmentmassen (`×1.45`), reduzierte Aktuatorstärke (`×0.72`), erhöhte Dämpfung (`×1.55`), erhöhte Sensor-Verzögerung (`2 Steps`) und höheres Sensorrauschen (`2.0×`).

### 3.4 RunBundle-Provenienz
Jeder Lauf exportiert ein vollständiges RunBundle (`run_report.json`, `SHA256SUMS.json`) mit Run-ID, Timestamp, Code-Hash, Körper-/Sensor-/Aktionsvertrag, Seeds, Episodenmanifest, Checkpoints, Metriken und Gate-Entscheidungen.
