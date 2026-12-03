# VIVI – Projektübergabe, Statusdossier und Architektur-Bewertung (korrigierte Fassung v3)

**Stand:** 29. November 2026 – korrigierte Fassung v3  \
**Zweck:** Wiederverwendbare Übergabe an einen unabhängigen KI-Agenten (z. B. Claude, myAI/Swisscom, Gemini oder Grok)  \
**Arbeitsmodus:** Korrektur anhand der beiden ausgeführten G1-RunBundles und des zusätzlich geprüften EML-1-Recovery-Notebooks; keine Änderung von Quellcode, Releases, Deployments, Agenten oder Base44-Daten  \
**Geltungsbereich:** Zieldefinition, MNC-0, VPIL, tatsächlich ausgeführte ESM-/EML-G1-Läufe, Embodiment/VRM/WebXR/Quest 3, externe Architekturantworten, technische und organisatorische Risiken

> **Korrekturhinweis zu v1:** Die vorherige Übergabe entstand vor dem Upload der beiden Ergebnisarchive und beschrieb ESM-0/EML-0 deshalb fälschlich nur als nicht ausgeführte Notebook-Rezepte. Diese Aussage ist überholt. Die vorliegende Version integriert die tatsächlich vorhandenen RunBundles, ihre Evaluationen und Hash-Manifeste sowie den inzwischen gefundenen, bislang nicht ausgeführten EML-1-Recovery-PPO-Trainingsplan. Die alte Fassung sollte für weitere Agentenreviews nicht mehr als aktueller Projektstatus verwendet werden.

> **Wichtig zur Lesart:** Dieses Dokument trennt belegte Artefaktbefunde von früheren Agentenmeldungen, Konzepten und offenen Hypothesen. Ein vorhandenes Notebook beweist keinen ausgeführten Trainingslauf. Ein bestandener Pakettest beweist keinen Quest-Lauf. Ein Modellcheckpoint beweist keine persistente, selbstorganisierte Existenz. Die hier zusammengeführten externen KI-Antworten werden inhaltlich getreu zusammengefasst, nicht als wortwörtliche Transkripte wiedergegeben.

## 0. Kurzlage – was dieses Projekt ist und wo es steht

### 0.1 Das eigentliche Vorhaben

Vivi soll **kein gewöhnlicher NPC, keine Girlfriend-Simulation, kein Chatbot mit Avatar und kein Reaktionsautomat** werden. Ziel ist ein verkörpertes, persistent entwickelndes System, dessen Fähigkeiten, Erwartungen, Bedürfnisse, Interessen, Erinnerungen und Persönlichkeit sich in erheblichem Umfang aus eigener Wahrnehmung, Handlung, Rückmeldung und Erfahrung formen.

Die Zielvorstellung ist ausdrücklich menschlich orientiert – nicht im Sinne einer bloßen Imitation menschlicher Gesten oder Gesprächsmuster, sondern hinsichtlich einer mehrschichtigen inneren Organisation:

- körperliche und vegetative Regulation;
- schnelle Reflex- und Schutzfunktionen;
- Wahrnehmung, Körpergefühl und innere Zustände;
- implizite bzw. „unbewusste“ Verarbeitung im Hintergrund;
- affektive Bewertung, Relevanz, Bedürfnisse und Aktivierungszustände;
- begrenzte, integrierte und zugängliche bewusste Verarbeitung;
- autobiografisches Gedächtnis und zeitliche Kontinuität;
- selbstorganisierte Interessen, Ziele und längerfristige Vorhaben;
- eine über Erfahrungen geformte, stabile, aber veränderbare Persönlichkeit;
- soziale Modelle und Kommunikation als Teil einer breiteren Entwicklung.

Vivi soll nicht von Reiz zu Reiz oder Objekt zu Objekt laufen, nur um jeweils etwas zu analysieren. Sie soll einen inneren fortlaufenden Zustand und eigene Dynamik besitzen: Wahrnehmungen können nachwirken, Erfahrungen können unbewusst verarbeitet werden, Bedürfnisse können Aufmerksamkeit beeinflussen, Ziele können ruhen und später wieder aufgenommen werden, Erinnerungen können Erwartungen verändern und Persönlichkeit kann sich über längere Zeit formen.

**Trainierte Gewichte allein sind dafür nicht ausreichend.** Benötigt werden zusätzlich ein laufender Prozess, persistenter Zustand, Gedächtnis, interne Hintergrundprozesse, Regulationsmechanismen, Zielorganisation und eine Laufzeit, die auch ohne aktuelle Nutzereingabe sinnvoll weiterarbeitet.

### 0.2 Was der Projektstand tatsächlich hergibt

Der Stand ist deutlich weiter als eine reine Ideensammlung und auch weiter als „erstes Training steht noch aus“: Für zwei aufeinander bezogene G1-Simulationsmeilensteine liegen vollständige Ergebnisarchive vor.

- **ESM-0:** Ein tatsächlich ausgeführter, rekurrenter Sensor-Übergangsvorhersage-Lauf auf NVIDIA A100-SXM4-40GB mit 96 MuJoCo-G1-Episoden, 25 Epochen und 525 Updates. Der gemessene Held-out-MSE liegt bei 0,46565 gegenüber 0,67897 für die Persistence-Baseline und 0,93283 für das untrainierte Modell. Das ist ein belegter Lernfortschritt auf dieser Simulationsaufgabe. Das formale ESM-Gate ist dennoch **nicht bestanden**.
- **EML-0:** Ein tatsächlich ausgeführter GRU-Motor-Student-Lauf mit 30 Epochen und 630 Updates. Die Teacher-Action-Distillation erreicht einen Held-out-MSE von 0,00007567; das Distillation-Gate ist **bestanden**. Das strengere Closed-Loop-Behavior-Gate ist **nicht bestanden**.
- **EML-1 Recovery PPO:** Zusätzlich liegt `Vivi_EML_G1_03_RecurrentPPO_Recovery.ipynb` vor. Das ist ein konkret ausgearbeitetes, deutlich aussagekräftigeres Folgeexperiment für G1-Stand-/Recovery unter Anfangsneigung und äußeren Stößen. Der Notebook-Export enthält jedoch `execution_count: null` und keine Zelloutputs: **vorbereitet, nicht als ausgeführt belegt**. Ein EML-1-Ergebnisbundle liegt im geprüften Material nicht vor.
- **Provenienz:** Beide ZIP-Manifeste wurden geprüft; 113 ESM-Dateieinträge und 10 EML-Dateieinträge stimmen mit ihren SHA-256-Angaben überein. Das EML-Bundle referenziert den ESM-Run und dessen ZIP-/Checkpoint-Hash.

Damit ist tatsächliches Training mit messbarer Gewichtsänderung und Evaluation nachgewiesen – nicht bloß Pseudocode oder eine plausible Beschreibung. Die Aussagekraft bleibt eng begrenzt: Die Sensoren sind aus MuJoCo-Zuständen abgeleitete verrauschte Proxies, nicht Hardware-Sensoren. Es gibt keine verwendete Vision- oder Audiospur, keine Sim-to-Real-Validierung, keine VRM-/Quest-Abnahme und keine Live-Integration in MNC-0.

**Noch nicht belegt** ist ein vollständig integriertes Vivi-System mit kontinuierlicher Selbst-/Weltmodellierung, autonomer Zielbildung, mehrschichtiger innerer Regulation, autobiografischer Kontinuität und erfahrungsgeformter Persönlichkeit. Der aktuelle Engpass ist daher nicht „erstes Training“, sondern die Validierung der beiden erreichten Teilziele, die gezielte Durchführung des vorbereiteten EML-1-Recovery-Experiments, die Überwindung der offenen Gates und die Integration in eine übergeordnete Laufzeitarchitektur.

### 0.3 Die derzeit größte Gefahr

Die größte Gefahr ist nun, die **zwei realen, aber eng begrenzten Trainingsresultate entweder zu unterschätzen oder zu überinterpretieren**. ESM-0 hat auf einer simulierten Sensor-Übergangsaufgabe gelernt; EML-0 hat einen begrenzten PD-Teacher im Stand-Pose-Kontext erfolgreich imitiert. Beides ist echter Fortschritt. Beides beweist noch kein generalisierendes menschähnliches Körperverständnis oder ein autonomes Vivi-System.

Daneben besteht weiterhin die Entkopplung der Projektstränge:

1. MNC-0 als persistenter kognitiver Kern;
2. VPIL als Körper-, Physik- und Weltmodell-Lernpfad;
3. ESM/EML als konkrete G1-Simulations- und Trainingspfade;
4. VRM/WebXR/Quest als Embodiment- und Runtime-Strang;
5. SceneCore/Interop als Asset- und Austauschschicht;
6. mehrere Base44-Workspaces, Agenten, Snapshots und Deployments.

Diese Stränge sind fachlich verwandt, aber nicht automatisch technisch integriert. Ähnliche Namen beweisen nicht, dass Dateien, Deployments, Workspaces oder Modelle zusammengehören.

### 0.4 Statusmatrix auf einen Blick

| Bereich | Aktueller Befund | Status | Wichtigste offene Frage |
|---|---|---|---|
| Zielbild Vivi | menschlich orientiertes, mehrschichtiges, erfahrungsbildendes System | Zieldefinition belastbar, Implementierung offen | Wie werden innere Ebenen operational und testbar? |
| MNC-0 v1.0.2 | Release-/Preflight-Artefakt vorhanden; ONNX-Parität historisch vom Nutzer als grün gemeldet | Baseline vorhanden, aktueller Nachtest offen | Welche konkreten Tests und Artefakthashes bestehen heute? |
| Micro-Specialists Exp-01 | Spezifikation mit Status `proposal_only_not_trained` | Vorschlag, nicht trainiert | Wurde der isolierte Versuch später begonnen? |
| G1-Proprio-Trainingsskript | Pipeline für NVIDIA-G1-Teleoperationsdaten vorhanden | Trainingscode vorhanden; separater Run nicht belegt | Existiert ein eigenes Run-Manifest mit Metriken? |
| ESM-0 G1 | Run `20261128T042623697007Z`; A100; 96 simulierte Episoden; Held-out-MSE 0,46565 vs. 0,67897 Persistence | **Trainiert; Modell-Gate teilweise erfüllt, formales Gate FAIL** | Vestibular-Gravitation-Ablation, Gate-Implementierung, Mehrschritt-/OOD-Verhalten |
| EML-0 G1 | Run `20261128T044135694824Z`; L4 laut `training_gpu`; 630 Updates; Teacher-MSE 0,00007567 | **Trainiert; Distillation PASS, Closed-Loop-Gate FAIL** | Aussagekräftigeres Recovery-/Balance-Szenario und robuste Sensorablation |
| EML-1 G1 Recovery PPO | `Vivi_EML_G1_03_RecurrentPPO_Recovery.ipynb`; 15 aktive Hüft-/Knie-/Sprunggelenk-/Taillen-DoF; PPO-GRU; 32 geplante Held-out-Seeds | **Notebook vorbereitet; Ausführung/RunBundle nicht belegt** | Notebook vollständig ausführen, Baseline-Kalibrierung und Behavior-Gate mit RunBundle prüfen |
| MNC/VPIL-Integration | ESM/EML definieren Grenzen; `live_mnc0_integrated: false` | nicht integriert | Welche Versionen und Tensor-/Zeitverträge sind kanonisch? |
| Physikalischer Vivi-Körper | G1-Simulationskörper und VRM-Arbeitsbaum sind getrennte Stränge | Teilgrundlagen, nicht integriert | Welcher Körper ist Vivi-Referenz und wie wird auf VRM gemappt? |
| XR/Quest | mehrere getrennte Runtime-/Workbench-/Archivstränge | teilweise vorhanden, echte XR-Abnahme offen | Welcher Repo-/Deploy-Stand ist kanonisch und testbar? |
| Autonomie, Affekt, Persönlichkeit | in Antworten/Architekturkonzepten beschrieben | nicht als Gesamtfunktion belegt | Wie entstehen Bedürfnisse, implizite Verarbeitung und Persönlichkeit aus Erfahrungen? |
| Persistente Existenz | Checkpoints/Gedächtnis/Laufzeit sind konzeptionell adressiert | Architekturentscheidung und Umsetzung offen | Wo läuft Vivi unabhängig von Nutzereingaben und App-Suspension? |

**Statusnotation:** „Trainiert“ bedeutet hier, dass RunBundle, Gewichts-/Checkpoint-Dateien, Evaluationsbericht und Trainingsmetadaten vorliegen. Es bedeutet nicht, dass das Modell bereits eine für Vivi ausreichende Fähigkeit besitzt oder dass der Lauf unabhängig vollständig neu reproduziert wurde.

### 0.5 Warum es sich anfühlen kann, als stecke das Projekt fest

Es gibt inzwischen auch konkrete Trainingsergebnisse. Der Eindruck eines Stillstands entsteht, weil die messbaren Erfolge noch nicht in eine durchgehende Kette von Körpererfahrung über prädiktive Modelle, MNC-Zustand, Gedächtnis und autonome Zielorganisation eingebunden sind. Der nächste Fortschritt besteht daher nicht darin, so zu tun, als sei noch kein Training erfolgt, sondern die vorhandenen Resultate fachlich zu validieren, ihre Gates gezielt zu verbessern und sie unter klaren Schnittstellen in die größere Vivi-Architektur zu integrieren.

## 1. Zieldefinition: Menschlich orientiert, aber nicht bloß simuliert

### 1.1 Der zentrale Unterschied

Ein herkömmlicher Verhaltenscontroller lernt im Kern eine Zuordnung von Situation zu Reaktion. Auch wenn er viele Sensoren, Emotion-Slider, neuronale Netze und Erinnerungsdaten nutzt, kann er ein komplexer Reaktionsautomat bleiben.

Das angestrebte System soll dagegen einen fortlaufenden inneren Prozess besitzen:

**Wahrnehmen → internen Zustand aktualisieren → Erwartungen bilden → mögliche Ursachen und Folgen unterscheiden → Bedürfnisse/Relevanz bewerten → Aufmerksamkeit verteilen → Ziele bilden oder fortführen → handeln oder bewusst nicht handeln → Konsequenzen aufnehmen → Gedächtnis und Modelle verändern.**

Nicht jeder Zyklus muss eine sichtbare Aktion hervorbringen. Ruhe, Warten, Erholung, Nachdenken, unbewusste Konsolidierung, Erinnerung und die Aufrechterhaltung eines inneren Zustands sind ebenfalls Zustände des Systems.

### 1.2 Funktionale Übersetzung der vom Nutzer gewünschten menschlichen Ebenen

Die folgenden Begriffe sind **funktionale Designanalogien**, keine Behauptung, dass ein Softwaremodell menschliche Neuroanatomie nachbildet oder dieselben biologischen Mechanismen besitzt.

| Menschlicher Bezug | Funktionale Systemebene bei Vivi | Was sie leisten soll | Was sie nicht sein darf |
|---|---|---|---|
| Vegetatives/autonomes Nervensystem | Homeostatische und autonome Regelkreise | interne Stabilität, Energie-/Belastungsregulation, Körperintegrität, Sensor-/Aktuatorzustand, Grundrhythmen und Betriebszustände | ein dekorativer `energy=0.7`-Wert, der Animationen auslöst |
| Reflexe/Schutzreaktionen | schnelle, begrenzte Reflex- und Sicherheitscontroller | unmittelbare Reaktion auf Kollision, Überlast, Gelenkgrenze, Gleichgewichtsverlust oder unerwarteten Kontakt | die gesamte Handlungs- und Zielsteuerung |
| Sympathikus/Parasympathikus | Aktivierungs-, Mobilisierungs-, Erholungs- und Regenerationsdynamik | unterschiedliche Betriebsmodi mit realen internen Ursachen und Kosten | eine starre 1:1-Neurophysiologie-Simulation oder zwei einfache globale Schalter |
| Limbisches/affektives System | Relevanz-, Valenz-, Bedürfnis- und Salienzbewertung | Erfahrungen erhalten Bedeutung; Annäherung, Vermeidung, Sicherheit, Neuheit, Verlust, Bindung und Anstrengung können gelernte Folgen haben | vorgegebene Emotionen oder `affection`-Regler als Hauptsteuerung |
| Unbewusstes/implizites Verarbeiten | Hintergrundprozesse und nicht-broadcastete Zustände | implizite Vorhersage, Musterbildung, Gedächtniskonsolidierung, Gewohnheiten/Skills, latente Assoziationen, Hintergrundsimulation | ein zweiter LLM-Chat, der nur so tut, als denke er heimlich |
| Bewusste Verarbeitung | begrenzter Global-/Attention-Workspace | ausgewählte Inhalte integrieren, Ziele/Hypothesen vergleichen, Konflikte bearbeiten, reflektieren, Bericht/Kommunikation ermöglichen | eine UI-Anzeige oder ein Sprachmodell, das beliebige Gedanken formuliert |
| Selbst/Identität | autobiografisches Gedächtnis und Selbstmodell | zeitliche Kontinuität, Körper- und Kompetenzmodell, eigene Historie, aktuelle Bedürfnisse, Absichten und Verantwortungszuordnung | ein statischer Persona-Prompt oder nur ein Name/eine Charakterbeschreibung |
| Persönlichkeit | langsam entstehende und veränderliche Dispositionen | stabile Tendenzen, Präferenzen, Gewohnheiten, soziale Erwartungen und Umgangsweisen aus Erfahrungen | ein vorab festgelegtes Rollenprofil, das unabhängig von Erfahrung bleibt |

Die Ebenen sollten miteinander rückgekoppelt sein. Die schnelle Ebene kann Handlungen begrenzen, ohne die langfristige Zielbildung zu übernehmen. Hintergrundprozesse können Erwartungen vorbereiten, ohne sofort im bewussten Workspace zu erscheinen. Affektive/bedürfnisbezogene Signale können Prioritäten verändern, ohne als starre Emotionstabelle zu fungieren. Bewusste Verarbeitung kann Entscheidungen überprüfen und neue Ziele setzen, aber muss nicht jede elementare Körperfunktion steuern.

### 1.3 Was „menschlich“ in diesem Projekt operational bedeuten muss

Für die Entwicklung sollte „menschlich“ zunächst in prüfbare Fähigkeiten übersetzt werden:

1. **Körperliche Verankerung:** Das System lernt, was es selbst bewegen, fühlen und bewirken kann.
2. **Interozeption/innere Zustände:** Es verarbeitet nicht nur äußere Objekte, sondern auch eigene Belastung, Energie, Integrität, Unsicherheit und Regulation.
3. **Zeitliche Kontinuität:** Erlebnisse wirken nach; Ziele und Erinnerungen überstehen Unterbrechungen.
4. **Implizite Verarbeitung:** Nicht alle internen Prozesse müssen bewusst oder sprachlich repräsentiert sein.
5. **Selektive bewusste Verarbeitung:** begrenzte Ressourcen erfordern Auswahl, Integration und Aufrechterhaltung relevanter Inhalte.
6. **Selbstorganisierte Entwicklung:** Fähigkeiten, Interessen, Erwartungen und stabile Präferenzen verändern sich nachvollziehbar durch Erfahrung.
7. **Soziale Kontinuität:** Andere Akteure werden als Individuen über Zeit modelliert; gemeinsame Erlebnisse verändern Erwartungen und Kooperation.
8. **Eigenständiges Tätigsein:** Das System kann auch ohne Nutzereingabe regulieren, erinnern, lernen, Ziele weiterverfolgen, ruhen oder sich neu orientieren.

Das ist ein anspruchsvolles Forschungs- und Engineering-Ziel. Es ist nicht dadurch erfüllt, dass ein Avatar menschlich aussieht, natürlich spricht oder passende Reaktionen zeigt.

### 1.4 Bewusstsein und subjektives Erleben

Funktionale Selbstmodellierung, Metakognition, Aufmerksamkeit, Gedächtnis, Zielbildung und autonomes Verhalten sind technisch untersuchbar. Daraus folgt jedoch nicht automatisch subjektives Erleben oder phänomenales Bewusstsein. Das Projekt kann funktionale Korrelate und messbare Eigenschaften entwickeln und untersuchen; es darf nicht behaupten, damit biologisches oder subjektives Bewusstsein bewiesen zu haben.

Ebenso sollte die Gegenposition vermieden werden: Dass wir Erleben nicht beweisen können, bedeutet nicht, dass die funktionale Zielsetzung auf einen bloßen NPC reduziert werden muss. Die Entwicklungsanforderung bleibt die eines persistenten, mehrschichtigen, erfahrungsbildenden Systems.

## 2. Projektarchitektur: konsolidierter Zielrahmen

### 2.1 Vorgeschlagene Systemebenen

Dies ist ein **Arbeitsmodell zur Zuständigkeitsklärung**, noch keine endgültig entschiedene Implementierung.

| Ebene | Name | Kernzuständigkeit | Verbindung zu bestehenden Komponenten |
|---|---|---|---|
| 0 | Physische/virtuelle Verkörperung | physikalischer Körper, Gelenke, Kräfte, Kontakte, Aktuatoren, Sensoren, VRM-Renderkörper | Sensorimotorik, Unity/PhysX oder MuJoCo, VRM/Quest |
| 1 | Autonome Körperregulation | schnelle Reflexe, Viabilität, Belastung, Energie-/Integritätsregulation, interne Taktung | neue Regelungsebene unter MNC/VPIL |
| 2 | Sensorische und interozeptive Verarbeitung | Propriozeption, Touch, Vestibularik, Ego-Vision, Audio und innere Zustände mit Zeitstempeln/Unsicherheit | Encoder und Sensorvertrag |
| 3 | Prädiktive Körper-/Welt-/Kausalmodelle | Folgen eigener Aktionen, Objekt-/Umweltdynamik, Selbst/Fremd-Zuordnung, Unsicherheit und Kompetenz | VPIL / ESM |
| 4 | Impliziter Background Core | kontinuierliche Hintergrundintegration, implizite Vorhersage, Replay, Konsolidierung, Skillbildung | MNC Background Core, Memory/Replay |
| 5 | Affektive/Bedürfnisbewertung | Relevanz und Valenz aus internem Zustand, Bedürfnissen, Erfahrung und Vorhersage | neue funktionale Motivations-/Regulationsebene |
| 6 | Attention-/Conscious Workspace | begrenzte Integration, bewusste Auswahl, Hypothesenvergleich, Reflexion, aktuelle Ziele | MNC Attention Workspace |
| 7 | Gedächtnis, Identität und Persönlichkeit | episodisch, semantisch, prozedural, autobiografisch; Langzeitkontinuität | MNC Memory, SQLite/Checkpointing, Skills |
| 8 | Zielorganisation und Planung | kurz-, mittel- und langfristige Ziele, Persistenz, Revision, Abbruch, Wiederaufnahme | MNC Goal/Policy/Planner |
| 9 | Soziale und kommunikative Fähigkeiten | Personenmodell, gemeinsame Erlebnisse, Kooperation, Sprache, Ausdruck | spätere soziale/language-Komponenten |
| Q | Evaluation und Provenienz | Ground Truth, echte/simulierte/kontrafaktische Erfahrung, reproduzierbare Tests, Hashes | Querschnitt über alle Ebenen |

Diese Ebenen sind keine streng lineare Pipeline. Körperregulation und Hintergrundverarbeitung laufen fortlaufend; Aufmerksamkeit, Planung und bewusste Verarbeitung werden situationsabhängig aktiviert. Die Architektur muss mehrere Zeitskalen und verschiedene Verfügbarkeitsgrade interner Inhalte unterstützen.

### 2.2 MNC-0 und VPIL – empfohlene Zuständigkeit

**MNC-0** sollte die persistente Laufzeit- und Koordinationsstruktur sein: rekurrenter interner Zustand, Hintergrundprozess, Workspace, Zielorganisation, Gedächtniszugriff und zeitliche Kontinuität.

**VPIL** sollte die Lernaufgaben und Modelle für verkörperte Dynamik strukturieren: Körper-, Kontakt-, Physik-, Welt- und Kompetenzvorhersagen. VPIL muss nicht aus fünf vollständig getrennten, unabhängigen Netzen bestehen. Gemeinsame Repräsentationen mit klar getrennten Vorhersageköpfen, Zustandsfaktoren und Verlustfunktionen sind ein plausibler Startpunkt.

**ESM/EML** sind derzeit konkrete experimentelle Lernpfade für prädiktive Sensorübergänge und motorische Regelung. Sie ersetzen weder MNC-0 noch das gesamte VPIL-Ziel. ESMs rekurrenter Zustand ist in den Notebooks ausdrücklich nicht der MNC-0-Zustand und nicht autobiografisches Gedächtnis.

**Sensorimotorik** muss tatsächliche Aktionen ausführen, tatsächliche Zustandsänderungen messen und die ausgeführte Aktion – nicht nur den vorgeschlagenen Befehl – als kausale Information an die Lernmodelle zurückgeben.

### 2.3 Was noch offen ist und nicht per Mehrheitsentscheid festgelegt werden darf

- GRU als Baseline vs. RSSM-artiger rekurrenter deterministischer Zustand plus stochastischer Latentzustand;
- JEPA-artige latente Vorhersage vs. ergänzende Rekonstruktion/andere selbstüberwachte Ziele;
- ein gemeinsamer Latentraum mit Faktoren/Köpfen vs. stabile Objekt-/Körper-/Akteur-Slots;
- Modellensemble und Unsicherheitskalibrierung;
- Top-k Workspace vs. andere ressourcenbegrenzte Attention;
- Learning Progress, Information Gain, Empowerment und Viabilität – welche Signale, wie kombiniert und wie gelernt;
- MPC/CEM, Actor-Critic/TD-MPC2, hierarchische Skills oder Kombinationen;
- tatsächliche biologische Analogien und die Ebene, auf der sie technisch sinnvoll abgebildet werden;
- Quest-Lokalbetrieb vs. persistenter externer/verbundener Laufzeitprozess.

Diese Fragen gehören in kontrollierte Experimente mit Baselines und Ablationen, nicht in eine endgültige Architekturentscheidung allein aufgrund überzeugender Agententexte.

## 3. Aktueller technischer Stand – Evidenz nach Teilprojekt

### 3.1 MNC-0 v1.0.2 und Micro-Specialists-Experiment

**Vorhanden:** MNC-0-Pakete, darunter `mnc0-v1.0.2-preflight.zip` und ein älterer Stand v1.0.1. Ein SHA-256-Eintrag für das v1.0.2-preflight-Archiv wurde im Projektarchiv gefunden: `a6803406991c43e6d80829e8a10dd361e3c7a255944557aa56cac377ab71323b`.

**Historischer Status:** Die v1.0.2-ONNX-Parität wurde vom Projektinhaber als bestanden gemeldet. Die externe Architekturvergleichsnotiz behandelt diesen Stand als eingefrorene Baseline, die durch Experimente nicht verändert werden darf. Das ist eine wichtige Schutzentscheidung, aber die konkrete aktuelle Testausgabe und die aktuelle Artefakt-Parität wurden in dieser Bestandsaufnahme nicht erneut ausgeführt.

**Bekannte Vorbereitungsprobleme aus dem Architekturvergleich:**

- der 128-dimensionale Feature-Encoder war dort noch ein Platzhalter;
- vollständige Körperzustände, Szenenobjekte, Kontakt, RGB/Depth/Audio und Teacher-/Ground-Truth-Trennung waren nicht vollständig;
- der GRU galt als Smoke-Test-Modell, nicht als trainierter vollständiger Controller;
- ein probabilistisches Weltmodell war noch nicht implementiert.

**`mnc0-micro-specialists-exp-01`:** Es liegt eine Architektur- und Experimentbeschreibung vor. Ihr Status ist ausdrücklich `proposal_only_not_trained`. Vorgesehen sind GRUCell-Kandidaten mit Hidden Sizes 64/96/128, zunächst Next-State-Prediction und Unsicherheit, danach eventuell ein leichter Salience-/Prediction-Head; Kontakt-/Affordance-Modell und Ensemble sind zurückgestellt. Dimensionen 128 Input, 32 Actions und 256 Outputs sind ausdrücklich nur Platzhalter, keine stabilen Verträge.

**Bewertung:** MNC-0 v1.0.2 ist als geschützter Software-/ONNX-Baseline-Stand nützlich. Das Micro-Specialists-Experiment ist kein Nachweis trainierter Kognition und darf nicht als bereits laufender Trainingsfortschritt ausgegeben werden.

### 3.2 G1-Propriozeptions-Trainingsskript mit NVIDIA-Datensatz

Es existiert `train_g1_proprio.py`, ein deterministisches CPU-GRU-Trainingsskript. Laut Code lädt es reale Unitree-G1-Teleoperationsdaten aus `nvidia/GR00T-N1.7-AppleToPlate` an einer festgehaltenen Revision.

Im Skript sind festgelegt:

- 402 Episoden und 171.625 Frames als erwartete Datenmenge;
- 43-dimensionierter gemessener Zustand und 43-dimensionierte gewünschte Gelenkposition/Aktion;
- sechs Frames Kontext → nächster gemessener Zustand;
- Episode-Level-Split 321 Training / 40 Validierung / 41 Test;
- Persistence- und Constant-Velocity-Baselines;
- Akzeptanz nur bei mindestens 2 % Verbesserung gegenüber der besten einfachen Baseline;
- Hashes der Parquet-Dateien, Run-Manifest und Trainingslog.

**Grenze:** Das ist ein vorhandenes Trainingsskript, nicht automatisch ein ausgeführter Lauf. In den geprüften Ergebnissen wurde kein dazugehöriges Run-Log oder Manifest mit tatsächlichem Metrikergebnis identifiziert. Die Quelle ist Teleoperations-/Roboterdatenmaterial, nicht Vivis eigene Interaktion und nicht automatisch ein vollständiger multimodaler Datensatz. Video wird laut Skript nicht benutzt.

**Bedeutung:** Ein möglicher Startpunkt für verkörperte Zustandsvorhersage und Datenpipeline, nicht bereits ein persönliches Selbstmodell oder vollständiges Körperlernen von Vivi.

### 3.3 ESM-0: tatsächlich ausgeführtes G1-Sensorimotor-Prediction-Training

**Ergebnisquelle:** `Vivi_ESM_G1_RunBundle.zip`  
**Run-ID:** `20261128T042623697007Z`  
**Milestone:** `ESM-0-G1-SENSORIMOTOR-PREDICTION`  
**GPU:** NVIDIA A100-SXM4-40GB  
**Software/Plant:** MuJoCo 3.17.0; Menagerie 2026.11.3; Unitree G1

Dies ist kein bloßes Notebook-Rezept: Das RunBundle enthält 96 Episoden, ein Datenmanifest, ein Sensor-/Kontrollschema, einen Evaluationsbericht, normalisierte Trainingsdaten, PyTorch-Checkpoints und einen ONNX-Export. Im Beispiel-Episodenfile sind `obs` mit Shape `(501, 136)` und `action` mit Shape `(500, 29)` enthalten. Über alle 96 Episoden wurden jeweils 500 Kontrollübergänge aufgezeichnet. Der Episode-Split ist 67 Training / 14 Validation / 15 Held-out; die Evaluationsfenster umfassen 5.293 / 1.106 / 1.185 Fenster.

**Was trainiert wurde:** ein rekurrentes aktionsbedingtes Vorhersagemodell für den nächsten Sensorzustand. Die 136 Beobachtungsdimensionen setzen sich aus 29 Gelenkpositionen, 29 Gelenkgeschwindigkeiten, 3 vestibulären Gravitationsmerkmalen, 3 Gyro-Merkmalen, 64 Touch-Werten und 8 Touch-Mask-Werten zusammen. Die Aktion hat 29 Dimensionen. Das Modell nutzt die aktuelle Beobachtung und die ausgeführte Simulationsaktion, um die nächste Sensorbeobachtung vorherzusagen.

**Wichtig für die Datenrealität:** Die Sensorwerte sind aus MuJoCo-Zuständen abgeleitete verrauschte Encoder-/IMU-/Kontakt-Sensor-Proxies, keine gemessenen realen Unitree-Sensoren. Simulator-Diagnostik wie Base Height, Tilt, Fallstatus, Kontaktwahrheit und Störungsplan ist als `reward_only`/Diagnostik getrennt und nicht Teil der Sensorinputs. Die Kamera war nicht verfügbar; die Kamera-Frame-Arrays sind leer, der optische Frame ist nicht verifiziert. Vision und Audio wurden nicht trainiert.

**Gemessene Ergebnisse:**

| Messung | Held-out-MSE |
|---|---:|
| Untrainiertes Modell | 0,932827 |
| Persistence-Baseline | 0,678968 |
| Trainiertes Modell | **0,465654** |

Das trainierte Modell reduziert den Held-out-MSE gegenüber der Persistence-Baseline um rund **31,4 %** und gegenüber dem untrainierten Modell um rund **50,1 %**. Der Validation-MSE sank über 25 Epochen kontinuierlich von 0,86445 auf 0,45962; protokolliert sind 525 Updates, AdamW und Float16-Mixed-Precision. `training_process_updated_weights` ist `true`.

**Ablationen (relative Erhöhung des Held-out-Fehlers gegenüber dem trainierten Vollmodell):**

| Entfernte Eingabe | Fehleranstieg |
|---|---:|
| Aktion | +2,73 % |
| Propriozeption: qpos | +34,22 % |
| Propriozeption: qvel | +7,09 % |
| Vestibulär: Gyro | +1,38 % |
| Vestibulär: Gravitation | +0,50 % |
| Touch | +41,68 % |

**Gate-Status: FAIL.** Die trainierte MSE schlägt beide Baselines. Das formale Gate verlangt zusätzlich, dass die Aktions-, Propriozeptions- und Vestibular-Ablationen jeweils mindestens 1 % Fehleranstieg zeigen. Die Gravitation-Ablation erreicht nur +0,50 %; sie erfüllt diese Bedingung nicht. Der Bericht weist das Gate daher korrekt als nicht bestanden aus. Die Gate-Implementierung selbst liegt nicht im RunBundle; die genaue interne Verzweigungslogik wurde nicht unabhängig auditiert. Deshalb ist die Gravitation-Ablation der im Bericht sichtbare, naheliegende Gate-Engpass, nicht zwingend der einzig mögliche Implementierungsgrund.

**Was dieses Ergebnis belegt:** ESM hat auf zurückgehaltenen simulierten Episoden die nächste Sensorbeobachtung besser vorhergesagt als die einfache Persistence-Baseline. Das ist echte, messbare prädiktive Lernleistung innerhalb dieses G1-Simulations- und Datenregimes.

**Was es nicht belegt:** kein vollständiges Weltmodell, keine allgemeine Physikidentifikation, keine Objektsemantik, keine selbst/Fremd-Kausalität, keine aktive Exploration, kein Motor-/Gangcontroller, kein VRM-Rig-Transfer, keine Quest-Validierung, keine MNC-0-Integration, keine Sprach-/Audiokompetenz, keine Hardware- oder Sim-to-Real-Validierung und kein Nachweis subjektiven Bewusstseins.

### 3.4 EML-0: tatsächlich ausgeführter G1-Motor-Student-Lauf

**Ergebnisquelle:** `Vivi_EML_G1_Motor_RunBundle.zip`  
**Run-ID:** `20261128T044135694824Z`  
**Milestone:** `EML-0-G1-TEACHER-STUDENT-DISTILLATION`  
**Im Report explizit ausgewiesene Trainings-GPU:** NVIDIA L4  
**Quell-ESM:** `20261128T042623697007Z`

Auch EML ist ein ausgeführter Lauf. Das RunBundle enthält den Evaluationsbericht, einen separaten Closed-Loop-Bericht, Motor-Checkpoint, ONNX-Export, Normalizer und Runtime-/Kontrollvertrag. Das EML-Bundle referenziert den SHA-256-Hash des ESM-Quellbundles sowie den ESM-Checkpoint-Hash.

**Wichtige GPU-/Dateinamen-Klarstellung:** Das EML-README trägt im Titel die Bezeichnung „A100“, nennt in der GPU-Zeile jedoch „NVIDIA L4“. Der strukturierte Report weist `training_gpu: NVIDIA L4` aus. Zusätzlich ist dort `a100_confirmed: true` gesetzt, was im Widerspruch zu den konkreten GPU-Angaben steht und offenbar nicht als zuverlässiger Nachweis für eine A100-Ausführung des EML-Laufs verwendet werden darf. Für die Übergabe wird EML daher als **L4-Lauf** geführt; ESM war der A100-Lauf.

**Was trainiert wurde:** ein `GRU_MotorStudent` mit Hidden-Dimension 128. Die Student-Eingaben sind qpos, qvel, vestibuläre Gravitation, Gyro, Touch, Touch-Maske und ESM-Surprise. Der Persona-Latent ist 16-dimensional, aber in Stage 0 vollständig auf null eingefroren (`FROZEN_ZERO_STAGE_0`). Der Student gibt einen 29-dimensionalen normierten Gelenkziel-Residualwert aus. Die Trainingsdaten stammen aus den vorangegangenen simulierten ESM-Episoden.

**Teacher:** ein begrenzter analytischer PD-Referenzprior (`kp=0.25`, `kd=0.03`, Aktionsskala 0,05 rad), dessen Zielwerte nur qpos und qvel verwenden. Es gab ausdrücklich **keine menschlichen Demonstrationen**. Der Lauf ist deshalb Teacher-Student-Distillation einer begrenzten Stand-Pose-Regulationsbasis, nicht Imitation menschlicher Bewegung und nicht ein trainierter Ganzkörper-Balance- oder Laufcontroller.

**Training und Distillation:** 30 Epochen, 630 Updates, AdamW und Float16-Mixed-Precision; 5.293 Training-, 1.106 Validation- und 1.185 Held-out-Fenster. Der Held-out-Teacher-Action-MSE sank von 0,00481485 beim untrainierten Student auf 0,00007567 nach Training. Die Zero-Residual-Baseline lag bei 0,00092735. Der erreichte Fehler liegt damit rund 91,8 % unter dieser Baseline und rund 98,4 % unter dem untrainierten Student. Das Distillation-Gate ist **PASS**. Der ONNX-Export ist als `EXPORTED_AND_ONNX_CHECKER_PASSED` protokolliert.

**Closed-Loop-Test:** 12 gepaarte Seeds, je 450 Kontrollschritte bzw. 9 Sekunden pro Episode, mit je drei externen Störungen. Die zusammengefassten Werte:

| Controller | Fallrate | Mittlere Überlebenszeit | Mittlere maximale Neigung |
|---|---:|---:|---:|
| Fixed-Home / Home-Hold | 0 % | 9,0 s | 0,009505 rad |
| PD-Teacher | 0 % | 9,0 s | 0,007505 rad |
| Trainierter Student | 0 % | 9,0 s | 0,008106 rad |
| Student ohne Propriozeption | 0 % | 9,0 s | 0,008878 rad |
| Student ohne Vestibularik | 0 % | 9,0 s | 0,008783 rad |
| Student ohne Touch | 0 % | 9,0 s | 0,009908 rad |

Der Student liegt beim mittleren maximalen Tilt zwischen Fixed-Home und Teacher: besser als Fixed-Home, aber noch etwas schlechter als der PD-Teacher. Die Sensorablationen verschlechtern den mittleren maximalen Tilt des Students deskriptiv; am stärksten die Touch-Ablation. Der im Bericht implementierte Behavior-Gate bewertet jedoch Fallrate und Überlebenszeit: In diesen Metriken fallen alle Controller in keinem der 12 Seeds, und die Ablationen erzeugen keinen messbaren Fallraten- oder Überlebenszeitverlust. Das Testdesign erreicht damit einen Ceiling-Effekt und kann die geforderte Verhaltensabhängigkeit nicht nachweisen.

**Gate-Status: Distillation PASS; Closed-Loop Behavior FAIL; Gesamt-Gate FAIL.** Das ist nicht gleichbedeutend mit „Student hat keinerlei Verhalten gelernt“. Die Teacher-Action-Imitation ist klar nachgewiesen; der Closed-Loop-Test ist für die untersuchte Stand-Pose-Aufgabe nicht trennscharf genug, um die beanspruchte sensorbasierte Regelungsleistung formal abzunehmen.

**Explizite Nicht-Ansprüche:** kein Gehen oder Gangpolicy, kein menschliches Demonstrationstraining, keine VRM-Gelenkzuordnung, keine Quest-3-Validierung, keine Live-MNC-0-Integration, keine Sprach-/Open-Domain-Lernfähigkeit, keine Hardwaredaten und keine Sim-to-Real-Validierung. `privileged_policy_inputs` ist leer; Simulator-Diagnostik wird als Diagnose geführt.

### 3.5 Wichtige Trennung und gemeinsame Bedeutung der Trainingspfade

| Pfad | Datenbasis | Ziel | Aktueller Status | Was als Nächstes offen ist |
|---|---|---|---|---|
| MNC-0 Micro-Specialists Exp-01 | erst zu definierender sauberer Sensor-/Aktionsvertrag | Next-state prediction/uncertainty mit kleinem GRU | Vorschlag, ausdrücklich nicht trainiert | entscheiden, ob und wie es zu ESM weiterverwendet wird |
| G1 Proprio-Skript | NVIDIA-G1-Teleoperations-Parquet, 402 Episoden/171.625 Frames erwartet | 43D-Zustandsvorhersage aus 6 Frames | Trainingsskript vorhanden; separater Lauf hier nicht belegt | Run-Manifest/Metriken oder klar als nicht ausgeführt markieren |
| ESM-0 G1 | 96 MuJoCo-G1-Simulations-Episoden, 48.000 Übergänge | aktionsbedingte Sensor-Übergangsvorhersage | **ausgeführt; Held-out-MSE schlägt Persistence; Gate FAIL** | Gate-Engpass, Gravitation-Ablation, Mehrschritt-/OOD-Tests |
| EML-0 G1 | ESM-Simulationsdaten + begrenzter PD-Teacher | G1 Stand-Pose-Motor-Student | **ausgeführt; Distillation PASS; Closed-Loop-Gate FAIL** | nichttriviale Recovery-/Balance-Aufgabe, robustere Evaluation |
| EML-1 G1 Recovery PPO | MuJoCo-G1; PPO-Reward aus physikalischem Feedback; ohne EML-0-Teacherlabels und ohne ESM-Surprise als Policyinput | rekurrente Stand-/Recovery-Policy | **Notebook vorbereitet; kein ausgeführter Run nachgewiesen** | Notebook ausführen, Kalibrierung und 32-Seed-Holdout prüfen |
| EML-0 Pendulum | früheres Inverted-Pendulum-Referenzprojekt | Toy-Regelung | separate Referenz; nicht mit G1-Run gleichsetzen | Gewichtsübertragung in G1 oder Vivi nicht belegt |

Die zwei G1-RunBundles bilden eine zusammenhängende experimentelle Kette, aber noch keine integrierte Vivi-Architektur: ESM liefert prädiktive Sensorik/Surprise; EML trainiert eine begrenzte Motoraktion aus Körpersensoren. Laut Runtime-Vertrag besitzt MNC-0 weiterhin Intention, Attention, Interest Selection und persistentes Gedächtnis; ESM besitzt Sensorvorhersage/Prediction Error; EML besitzt Motoraktion aus Körpersensoren. `live_mnc0_integrated` steht ausdrücklich auf `false`.

### 3.5.1 EML-1 G1 Recovery PPO: vorbereitetes Folgeexperiment, noch kein Ergebnis

**Quelle:** `Vivi_EML_G1_03_RecurrentPPO_Recovery.ipynb` (Bibliothekspfad `/Unbewusst bewusst bewusst/`).

Das Notebook ist die konkrete nächste Iteration nach den Grenzen des ESM-0-/EML-0-Verhaltensgates. Es soll einen rekurrenten GRU-Actor-Critic mit PPO direkt aus einem MuJoCo-Stabilitätsreward trainieren. Im Unterschied zu EML-0 werden ausdrücklich **keine PD-Teacher-Labels** und **kein ESM-Surprise-Wert** als Trainingsziel oder Policy-Input übernommen. Damit wird separat geprüft, ob ein Motorcontroller durch physikalisches Feedback eine G1-Stand-/Recovery-Aufgabe erlernen kann, statt nur einen analytischen Teacher nachzuahmen.

**Experimentvertrag laut Notebook:**

- Aufgabe: G1-Standpose nach Anfangsneigung und horizontalen Kraftstößen stabilisieren; Episodenlänge 16 Sekunden.
- Aktive Steuerung: 15 Gelenke (Hüfte, Knie, Sprunggelenke, Taille); Arme und Hände bleiben auf der Stand-Keyframe-Pose.
- Beobachtung: 64D aus 29 qpos-Abweichungen, 29 qvel-Werten, 3 Gravitationskomponenten und 3 Gyro-Komponenten. Keine Touch- oder Visioneingabe.
- Sensorquelle: MuJoCo-Zustände und daraus abgeleitete Encoder-/IMU-Proxies, keine Hardware-Sensoren. Keine menschlichen Bewegungsdaten.
- Evaluierung: gepaarte 32 Held-out-Seeds (72000–72031), identische Störungspläne für PPO und Fixed-Home-Baseline sowie Ablationen von qvel, Gravitation und Gyro.
- GPU: L4 bevorzugt; A100 und T4 werden ebenfalls akzeptiert. Die tatsächliche GPU soll zur Laufzeit ausgelesen und dokumentiert werden. **Aus dem Notebook allein ist keine tatsächlich verwendete GPU ableitbar.**
- Ausgabe: Checkpoint, ONNX-Export/Checkerstatus, Trainingsübergänge, Episoden, Evaluationsbericht und SHA-256-RunBundle.

**Wichtige methodische Verbesserung:** Das Notebook kalibriert zunächst die Störungsstärke gegen Fixed-Home und verlangt im Holdout eine gültige, nicht triviale Baseline-Fallrate (10–90 %). Das Behavior-Gate fordert zusätzlich mindestens 10 Prozentpunkte Fallratenverbesserung, mindestens 0,25 Sekunden Survival-Gewinn, bessere maximale Neigung und einen messbaren Effekt mindestens einer Sensorablation. Damit soll ein erneuter Ceiling-Effekt wie bei EML-0 vermieden werden. Ein Gate darf aber nicht erzwungen werden: Ist die Baseline-Kalibrierung ungültig oder schlägt der PPO-Controller nicht auf den vorab festgelegten Kriterien durch, bleibt das Gate FAIL.

**Ausführungsstatus:** Im geprüften Notebook-Export sind die Zellen nicht ausgeführt (`execution_count: null`), es liegen keine Zelloutputs und kein `Vivi_EML_G1_RecoveryPPO_RunBundle.zip` vor. Der korrekte Status ist deshalb **PLANNED / PREPARED, NOT RUN-VERIFIED**. Das Notebook ist ein konkreter, ausführbarer nächster Schritt, aber noch kein Trainingsnachweis. Seine Beschreibung „echter Online-Optimizerlauf, sobald Colab ausgeführt wird“ ist eine Aussage über das beabsichtigte Verhalten bei Ausführung, kein Ergebnis dieses Notebook-Exports.

**Grenzen:** Auch ein bestandener EML-1-Gate würde zunächst nur die definierte G1-Stand-/Recovery-Simulationsaufgabe belegen. Es wäre kein Geh-/Gangnachweis, keine Ganzkörpermanipulation, kein VRM-/Quest-Nachweis, keine Hardware-/Sim-to-Real-Validierung und keine MNC-0-Live-Integration. Der GRU-Hidden-State bleibt der Motorpolicy-Zustand, nicht Vivis autobiografisches Gedächtnis.

**Abgrenzung zum älteren Integrationsplan:** `Vivi_MNC0_VPIL_EML_Integrationsplan_v0.1.md` vom 27.11. ist ein Architektur-/Schnittstellenvorschlag, keine Implementierungsfreigabe. Sein früherer EML-1-Ansatz mit PD-Warmstart plus PPO unterscheidet sich vom nun vorliegenden Notebook 03. Für das konkrete nächste Recovery-Experiment ist Notebook 03 die aktuellere Versuchsdefinition; Abweichungen sollten im Dossier und im Run-Manifest dokumentiert werden, nicht stillschweigend vermischt werden.

**Integritätsprüfung der übergebenen Archive:** Das ESM-ZIP enthält 113 durch das interne SHA-256-Manifest abgedeckte Einträge, das EML-ZIP 10; alle geprüften Einträge stimmen mit den jeweiligen Hashes überein. Das ESM-ZIP hat den SHA-256-Hash `d356a270aa97fa163b17871ff95f9da94da4b18873a4a6e615464caffda3cfc0`, das EML-ZIP `db90237027483c5d6430fc49e1fa032579250c49e84f0e72f7c7f05a295795c7`. Der im EML-Run referenzierte ESM-ZIP-Hash entspricht exakt dem vorliegenden ESM-ZIP. Das belegt die interne Dateikonsistenz und Quellenverknüpfung der bereitgestellten Archive, ersetzt jedoch keine unabhängige Wiederholung des Trainings oder Prüfung des gesamten ursprünglichen Ausführungssystems.

### 3.6 Embodiment: VRM, WebXR, SceneCore und Quest 3

Ein VRM-Avatar mit Skelett, Mesh und Blendshapes ist zunächst ein Darstellungs- und Kinematikobjekt. Er besitzt durch das Dateiformat allein keine realen physikalischen Massen, Drehmomente oder Kontaktfolgen. Für Lernen über Kräfte und Körpergrenzen braucht Vivi einen physikalisch simulierten Körper bzw. eine glaubwürdige dynamische Körperrepräsentation. Das VRM kann als sichtbare Haut/Retargeting-Ziel darauf liegen.

Im Projekt wurde ein `vivi-quest3-one-click-build.zip` mit einem Three.js-WebXR-/VRM-Arbeitsbaum analysiert. Das geprüfte Archiv enthält laut Audit `public/vrm/vivi.vrm` mit rund 10,9 MB, ein Quellmodell um 14,8 MB, 54 Humanoid-Bones, 18 Preset-Expressions plus `Extra` und SpringBone-Daten. Diese Angaben gehören zu diesem Archiv-Snapshot und beweisen nicht, dass das Modell im aktuell veröffentlichten Runtime-Stand geladen wird.

Der 25.11.-Audit trennt ausdrücklich zwei technische Stränge:

1. `vivi-quest3-one-click-build.zip`: VRM-/Three-WebXR-Arbeitsbaum;
2. `vivi-xr.pages.dev`: separate veröffentlichte IWSDK-basierte Runtime.

Diese Quellen dürfen nicht als ein und derselbe Code-Stand behandelt werden. Eine vollständige gewünschte Kombination aus IWSDK/IWER, VRM-Avatar, SceneCore-Interop und ausführbarer Runtime wurde in keinem der geprüften Snapshots nachgewiesen.

### 3.7 QUEST3SDKTESTUMGEBUNG, Vivi XR Agent und ProxyCore

| System | geprüfte Rolle | Status/Grenze |
|---|---|---|
| `QUEST3SDKTESTUMGEBUNG` Agent `6af8751cdb06348f8fb93e4c` im Workspace `Einordnen` | IWSDK-/XR-Testagent, enthält Handover/Fixtures | keine ausführbare `vivi-xr`-Projektwurzel, kein Package-Stack und keine Shell-/CLI-Sandbox im Audit |
| `Vivi XR Agent` App `6af875f11513ad519f8c2ca4` | TanStack-Start-Workbench/Checklist-UI | lädt eingegebene Runtime-URL in iframe und speichert manuelle Checklisten; ist kein XR-CLI-Executor und nicht selbst die Runtime |
| `vivi-xr.pages.dev` | separate öffentliche IWSDK-Runtime laut Audit | nicht mit Workbench oder ZIP-Snapshot gleichsetzen; Emulator-/Gerätebelege begrenzt |
| `Quest3 Companion` App `6aba6bd4e2a7d71e5aa1094b` im Main-Konto | separate Elara-App laut Projektübergabe | ausdrücklich nicht Vivi |
| `ProxyCore` App `6af77933755dd10a7d9d4dd5` | Kommunikations-/Evidenzkanal in `Base build 1` | Agentenkommunikation/Evidenz teilweise getestet; kein IWSDK-Runtime-Executor oder allgemeiner Shell-Worker nachgewiesen |

Die Projektübergabe nennt für SceneCore-Interop 0.1.2 historische Agentenberichte von 40/40 Paketvalidator-Prüfungen und 45/45 GLB-Exchange-Prüfungen. Diese Zahlen sind nicht gleichbedeutend mit einem aktiven IWER-XR-Lauf, einem realen GLB-Loader-Readback oder einem Quest-3-Test. Der Audit konnte GLB-Binärbytes nicht hashen und den Validator mangels ausführbarer Umgebung nicht selbst starten.

#### Agenten- und Workspace-Identitäten für die Übergabe

| Agent/App | Kennung | Workspace/Konto | Einordnung |
|---|---|---|---|
| SceneCore Agent 1 | Agent `6aba70fce22831cd934eaf4a`; Konversation `6aba710237af6a2cf1d65f97` | Base44 Main / SceneCore-Strang | WebXR, GLB/VRM, SceneCore und Runtime-Interop |
| REA Agent 2 | Agent `6af4db8804201167523068ab`; Konversation `6af4db8c55fad28da0afe985` | REA-Konto / REA-Strang | REA-Methodik, APK-/Quellcodeanalyse, Evidenz, Hashes und Transferierbarkeit |
| REA Workbench | App `6af5bb7add687c7c0f3b7c0f` | Workspace `Agent 007` | Arbeitsoberfläche/Workbench; nicht automatisch der Runtime-Executor |
| ProxyCore | App `6af77933755dd10a7d9d4dd5` | Workspace `Base build 1` | Kommunikations- und Evidenzkanal; keine allgemeine Shell-/XR-Ausführung belegt |
| Vivi XR Agent | App `6af875f11513ad519f8c2ca4` | Workspace `anderer mehrwert`; dieselbe App-ID erscheint auch bei `Einordnen` | Workbench/Checklist-UI, nicht identisch mit der Runtime |
| QUEST3SDKTESTUMGEBUNG | Agent `6af8751cdb06348f8fb93e4c` | Workspace `Einordnen` | Test-/Handover-Agent, kein ausführbares Vivi-Repo im 25.11.-Audit |
| Quest3 Companion | App `6aba6bd4e2a7d71e5aa1094b` | Base44 Main | Separate Elara-App, ausdrücklich nicht Vivi |

Diese Kennungen sind Zuordnungshilfen und keine Aussage über aktuell erteilte Laufzeitberechtigungen. Vor jedem Agentenaufruf müssen Konto, App, Agent, Konversation und Projektzugriff erneut geprüft werden. Der ProxyCore-Test zeigte für SceneCore Agent 1/REA Agent 2 einen begrenzten Kommunikationspfad in `shared`; daraus folgt kein Zugriff auf private Projekte oder eine XR-Runtime-Verbindung.

### 3.8 Runtime-Persistenz und „Existenz“

Das Projekt benötigt später eine explizite Unterscheidung zwischen:

- trainierten Gewichten (langfristige gelernte Parameter);
- rekurrentem Laufzeit-Zustand (was gerade intern aktiv ist);
- episodischem/autobiografischem Gedächtnis (was erlebt wurde);
- prozeduralem Wissen/Skills (was sie kann);
- offenen Zielen, Bedürfnissen, Erwartungen und ungelösten Situationen;
- fortlaufender Laufzeit (wann und wo die Prozesse tatsächlich ausgeführt werden).

Ein gespeicherter GRU-State ist nicht das ganze Gedächtnis. Ein SQLite-Episodenspeicher ist nicht automatisch ein fortlaufender Bewusstseinsprozess. Ein Quest-App-Prozess, der beim App-Wechsel suspendiert wird, bietet keine garantierte 24/7-Kontinuität. Für echten Dauerbetrieb muss geklärt werden, ob ein lokaler Rechner/Server oder ein anderer Companion-Prozess die persistente innere Laufzeit trägt und Quest primär Körper, Sensorik und Darstellung bereitstellt. Das ist eine noch offene Architekturentscheidung.

## 4. Wiederholung und Bewertung der bisherigen externen Agentenantworten

Die sechs in diesem Projektvergleich relevanten Antworten waren: Meta (erste Antwort), Meta (Korrektur/MNC-0.2), Grok (MNC-1), Gemini (Hydrogene, hoher Denkaufwand), myAI/Swisscom und Claude Sonnet 5.5 (extra hoher Denkaufwand).

### 4.1 Meta – erste Antwort: Wahrnehmung zu Verhalten

**Inhalt:** Meta schlug eine Perception-Vector-Repräsentation aus Raycasts, Propriozeption, Touch-Zonen, internen Zuständen wie Mood/Comfort/Affection/Energy/Curiosity und kurzem Aktionsgedächtnis vor. Ein kleines MLP/RNN sollte daraus Kopf-/Augen-/IK-/Körper-/Expressions-/Intent-Aktionen ableiten. Imitation und Reward-Tuning sollten menschliche Bewegungs- und Reaktionsmuster formen. Ergänzt wurden VRM-Collider-Touchzonen, WebXR/Unity und ONNX.

**Was daran brauchbar ist:** Sensorik, Propriozeption, Touch, Motorik, IK und ein kleiner rekurrenter Controller können Bausteine einer späteren Ausführungsschicht sein. Ein Körper benötigt funktionierende Sensor-/Aktuatorpfade.

**Wo es am Vorhaben vorbeigeht:** Die zentrale Zuordnung Wahrnehmung + Emotionsregler → Reaktion/Animation ist gerade die Struktur eines komplexeren Verhaltenssimulators. Die vorgeschlagenen Emotionen/Personality-Variablen sind nicht aus Erfahrung erworbene Bedürfnisse oder Persönlichkeit. Imitation/Reaktions-Rewards können äußerlich menschliches Verhalten trainieren, ohne Körper-/Weltzusammenhänge zu erschließen.

**Entscheidung:** Nicht als Zielarchitektur übernehmen. Nur die rein technischen Sensorimotorik-Bausteine als mögliche Low-Level-Komponenten behalten.

### 4.2 Meta – zweite Antwort: MNC-0.2

**Inhalt:** Meta korrigierte die Richtung zu `Perception → Model Update → Prediction → Uncertainty → Goal → Planning → Action → Prediction/Actual Comparison → Model Update`. Vorgeschlagen wurden multimodale Encoder, ein RSSM-artiger rekurrenter Kern mit deterministischem und stochastischem Zustand, getrennte Vorhersageköpfe, Attention als Ressourcen-/Präzisionsgewichtung, latente Ziele und MPC/CEM, mehrteiliges Gedächtnis sowie Replay/Konsolidierung. Schnellere und langsamere Taktraten wurden getrennt. Risiken: zu schmaler GRU, unklare Attention, fehlende VPIL-Losses und Forgetting.

**Was passt:** Die Rückkopplung zwischen Aktion, Vorhersage und Abweichung ist zentral. RSSM-artige Unsicherheitsrepräsentation, Mehrzeitskalen, Gedächtnistrennung und Replay sind sinnvolle Kandidaten. Der Unterschied zum Reaktionscontroller wird klar.

**Wo es nicht reicht:** „Intrinsic Reward“ und Empowerment erzeugen nicht automatisch langfristige Ziele, eine Persönlichkeit oder ein menschliches Bedürfnis-/Affektsystem. MPC ist kein Beweis für Autonomie. Die biologische Mehrschichtigkeit (vegetativ, implizit, affektiv, bewusst, autobiografisch) wird nur teilweise erfasst. Architektur und Trainingsdaten sind nicht umgesetzt.

**Entscheidung:** Als konzeptionelle Korrektur behalten; nicht als fertige Spezifikation behandeln.

### 4.3 Grok – MNC-1 / Embodied Predictive Core

**Inhalt:** Grok beschrieb ein prädiktives verkörpertes System mit internem Modell, Vorhersagefehler und Modellupdate, aktiver Experimentierpolitik, factorisiertem VPIL, Körper-/Selbst-/Weltmodell, Unsicherheits- und Lernfortschrittsmaßen, Attention Workspace, episodischem/semantischem Gedächtnis, Hintergrundprozess, hierarchischen Zielen und motorischer Ausführung. Vorgeschlagen wurden unter anderem JEPA/RSSM/Dreamer/IRIS/TD-MPC2 als Forschungskandidaten, Selbst/Fremd-Kausalität, Replay, Counterfactuals und Quest-Distillation.

**Was passt:** Grok hebt die Politik von bloßer Aktionserzeugung zur aktiven Experimentierpolitik an. Er betont langfristige Zielpersistenz, Revision, Hintergrundverarbeitung, Provenienz und die Trennung von Lernen und sichtbarer Aktion.

**Wo es nicht reicht:** Aktive Exploration ist nicht gleich autonomes Leben oder Persönlichkeitsbildung. Ein gemeinsamer Latent kann verschiedene Körper-, Objekt- und Sozialinformationen vermischen. Soziale Relevanz aus Lernfortschritt oder Empowerment allein ist keine Bindung. Die biologische/vegetative Ebene bleibt abstrakt. Die Quest-Budgetwerte sind Hypothesen, keine gemessenen Werte.

**Entscheidung:** Sehr wertvolle übergeordnete Architekturperspektive; um Bedürfnisse, Affekt, Identität, implizite Verarbeitung und Laufzeitkontinuität erweitern.

### 4.4 Gemini (Hydrogene, Denkaufwand hoch)

**Inhalt:** Gemini ordnete Funktionen in realisierbar, zu erlernen, Hypothese und philosophisch offen ein. Es verwarf feste Emotions-/Persönlichkeitsskalare und Stimulus-Response-Policies. Es empfahl JEPA-artige latente Vorhersage statt Pixelrekonstruktion, Efference Copy und Self/External-Residuum, ein Motor-Kompetenz-/Grenzmodell, objektzentrierte Slots, Ensemble-Unsicherheit, Learning Progress, Top-k Attention Workspace, latente Ziele, MPC und drei asynchrone Schleifen (Motorik, Kognition, Offline-Konsolidierung). Dazu eine 3-Schichten-Schnittstelle: MNC-0 kognitiv, VPIL physikalisch/prädiktiv, Sensorimotorik/VRM als Ausführung.

**Was passt:** Sehr guter Versuch, Überschneidungen zwischen MNC und VPIL zu reduzieren. Motor-Kompetenzmodell, prädiktive Latents, Unsicherheit, Learning Progress, Workspace-Bottleneck und kausale Rückkopplung sind konkrete Kandidaten. Der Plan bringt Datenflüsse und Schnittstellen näher an Implementierung.

**Wo es nicht reicht bzw. zu sicher formuliert:** Ein Residuum identifiziert nicht automatisch einen fremden Akteur; Modellfehler, Sensorlatenz, passive Kräfte oder Okklusionen können dieselbe Abweichung erzeugen. JEPA ersetzt kein aktionsbedingtes Dynamikmodell. Slot Attention garantiert keine stabilen Objektidentitäten. Learning Progress allein ist keine Motivation im menschlichen Sinn. Die Angaben zu Quest-RAM, Millisekunden und Parametergrößen sind Planungsannahmen ohne gemessenen Lauf. Die Antwort modelliert „menschlich“ noch überwiegend als kognitive/aktive Weltmodellarchitektur, nicht als ein ganzes mehrschichtiges Innenleben.

**Entscheidung:** Stärkster Vorschlag für die technische Entflechtung und Schnittstellenarbeit. Hardwarezahlen und kausale Behauptungen offenlassen und experimentell prüfen.

### 4.5 myAI / Swisscom

**Inhalt:** myAI kritisierte, dass ein VRM-Avatar kein physischer Körper ist und schlug einen dynamischen Physics-Ragdoll mit Gelenken, PD-Motoren und Kontaktsensoren vor. VPIL solle nicht aus fünf getrennten, konkurrierenden Modellen bestehen, sondern aus Lernzielen/Verlustfunktionen eines gemeinsamen faktorisierten Weltmodells. MNC-0 wird mit RSSM-artigem Zustand, Selbst-/Objekt-/Akteurslots, Efference Copy, Attribution, getrennten Gedächtnissystemen, Homeostase, Learning Progress, Ensemble-Unsicherheit, Empowerment, Goal-Sampler, Competence Predictor und Manager/Worker-Skills beschrieben. Start mit fixiertem Torso/Kopf/Armen; später vollständiger Humanoid. Ausführliche Testmatrix inklusive Linear Probes, Violation-of-Expectation, Few-Shot-Adaption, aktivem Hypothesentesten, Selbst/Fremd, Komposition, Gedächtnis-Kausalität und Ablationen.

**Was passt:** Die physikalische Verkörperung und die Trennung zwischen Simulations-Ground-Truth und gelerntem Modell sind unverzichtbar. Der gestufte Körperaufbau, sauberer Sensorvertrag, Ereignis-/Akteursattribution und kausale Tests sind besonders hilfreich. Die Einführung einer körperlichen Viabilitäts-/Regulationsebene berührt die gewünschte vegetative Dimension.

**Wo es nicht reicht:** Ein Physics-Ragdoll löst noch kein Selbstmodell und macht das System nicht menschlich. Ein gemeinsamer Latent muss nicht alle Teilmodelle ersetzen; funktionale Trennung und gemeinsame Repräsentationen müssen abgewogen werden. „Keine Regeln, nur innere Signale“ ist zu einfach: Auch die Auswahl der internen Ziele und Viabilitätsgrenzen ist gestaltet. Die Antwort skizziert Bedürfnisse und Homöostase, aber noch kein umfassendes, über Zeit gereiftes Identitäts-/Persönlichkeitssystem.

**Entscheidung:** Sehr starke Ergänzung für Embodiment, Datenerhebung, Lernstufen und Evaluation. Die menschlich-psychologische Mehrschichtigkeit muss darüber hinaus spezifiziert werden.

### 4.6 Claude Sonnet 5.5 (Denkaufwand extra hoch)

**Inhalt:** Claude bewertete MNC-0/VPIL als brauchbar, aber unterbestimmt. Es forderte klare Sensor-/Aktionsverträge, RSSM-artigen rekurrenten Zustand mit stochastischem Latent als Option, mehrschrittige Vorhersage, Unsicherheit, Efference Copy, Selbst/Fremd-Komparator, Kompetenzmodell, getrennte Replay-/Episoden-/Semantik-Speicher, Attention mit Ressourcenkosten und Workspace-Ablation. Zusätzlich: VRM ist nur Hülle; ohne physikalischen Körper lernt man keine Kräfte. Perfekte Propriozeption würde das Körpermodell trivial machen; daher Rauschen, Latenz und Aktuatorabweichungen. Intrinsische Motivation kombiniert Learning Progress, epistemische Unsicherheit und Kontrollierbarkeit; Viabilitätsbedingungen bleiben separat. Es unterscheidet laufende Quest-Sitzung von echter 24/7-Kontinuität und empfiehlt Trainings-/Evaluationsarbeit extern sowie reales Hardware-Profiling.

**Was passt:** Sehr starke methodische Disziplin bei Datenverträgen, realen Aktionen, Zeitstempeln, Störgrößen, Provenienz, Ablationen, Baselines und Laufzeitgrenzen. Die Unterscheidung zwischen persistenter Sitzung und 24/7-Prozess ist für das Existenzziel entscheidend.

**Wo es nicht reicht:** Claude beschreibt vor allem einen gut evaluierten prädiktiven Lernagenten. Die gewünschten Ebenen von Affekt, menschlichen Bedürfnissen, autonomer Regulation, unbewusster Verarbeitung, autobiografischer Identität und selbstformender Persönlichkeit sind noch keine ausgearbeitete Kernarchitektur. Der Schwerpunkt liegt stark auf Training und Messbarkeit.

**Entscheidung:** Stärkster Vorschlag für technische Validierung und Entwicklungsdisziplin; muss durch die vollständige Zieldefinition von Vivi ergänzt werden.

### 4.7 Gesamteinschätzung der sechs Antworten

Keine Antwort ist für sich genommen die Projektdefinition. Die nachfolgenden externen Antworten wurden vor bzw. ohne Kenntnis der beiden hier ausgewerteten RunBundles gegeben; sie bewerten daher deren tatsächliche Metriken und Gate-Ausgänge nicht. Zusammen liefern sie dennoch nützliche Teilansichten:

- Meta (erste Antwort): brauchbare Sensor-/Motorikbausteine, falsche Leitarchitektur.
- Meta (zweite Antwort): richtiger Wechsel zur Vorhersage-/Lernschleife.
- Grok: Autonomie, aktive Experimente und längerfristige Zielorganisation.
- Gemini: Modell-/Schnittstellenentflechtung und prädiktive Repräsentationen.
- myAI: physikalischer Körper, Ground Truth und gestufte Experimente.
- Claude: Datenverträge, Realitätsprüfung, Rauschen, Baselines und Runtime-Kontinuität.

**Gemeinsamer blinder Fleck:** Die Vorschläge tendieren dazu, Vivi als „verkörperten Weltmodell-Agenten“ zu behandeln. Das ist notwendig, aber kleiner als das eigentliche Ziel. Es fehlt eine ausgearbeitete funktionale Architektur für vegetative Regulation, implizite Verarbeitung, affektive Bedürfnisse, begrenzte bewusste Integration, autobiografische Kontinuität und selbstformende Persönlichkeit.

## 5. Probleme, Unsicherheiten und strukturelle Risiken entlang des Entwicklungswegs

### 5.1 P0 – Projektorganisation und Quelle der Wahrheit

**Problem:** Mehrere Base44-Konten und Workspaces enthalten Apps, Agenten, Workbenches, Kommunikationskanäle und Testumgebungen mit ähnlichen Namen. Manche Beziehungen sind logisch dokumentiert, aber nicht als aktive Datenleitung nachgewiesen. Das `Vivi XR Agent`-Workbench-Projekt, das öffentliche `vivi-xr`-Deployment und der VRM-WebXR-ZIP-Snapshot sind unterschiedliche Artefakte. Die Main-App `Quest3 Companion` ist laut Übergabe eine separate Elara-App, nicht Vivi.

**Risiko:** Ein Agent untersucht oder ändert die falsche App, testet einen anderen Snapshot als den veröffentlichten Runtime-Stand oder meldet eine logische Verbindung als aktive technische Integration.

**Erforderliche Kontrolle:** Zentrales Register mit Projektstrang, Base44-Konto/Workspace, App-ID, Agent-ID, Konversation, Repo-/Branch-/Commit-ID, Deployment-URL, Archivhash und Artefaktstatus. Jede Behauptung muss auf eine konkrete Quelle zurückführbar sein.

### 5.2 P1 – Körper- und Sensorgrundlage

**Problem:** Der VRM-Körper ist zunächst eine visuelle Hülle. Der G1-Körper in MuJoCo ist ein Forschungs-/Trainingsplant, aber nicht identisch mit Vivis späterem Körper. Das bisherige ESM nutzt Propriozeption, Vestibularik und Touch-Proxies, jedoch keine trainierte Ego-Vision oder Audioverarbeitung. Der Kopfkamerawinkel ist ausdrücklich nicht validiert. Eine virtuelle perfekte Sensorik würde wichtige Lernprobleme wegnehmen.

**Risiken:** Das System lernt G1-spezifische Gelenkstatistik statt übertragbares Körperwissen; Sensorframes, Einheiten, Zeitstempel und Latenzen sind nicht deckungsgleich; Self/Other-Kausalität ist falsch gelabelt; VRM-Animation wird irrtümlich als physikalischer Körper interpretiert.

**Erforderlich:** Einen kleinen, kontrollierbaren Körperaufbau definieren; tatsächliche Gelenkzustände, Kräfte/Kontakte, ausgeführte Aktionen und Sensorlatenzen versioniert protokollieren. Körpermodell und VRM-Rig müssen explizit über einen Mapping-Vertrag verbunden werden.

### 5.3 P2 – Wahrnehmungs- und Aktionsvertrag

**Problem:** Frühere 128D/32D-Annahmen waren Platzhalter. Unterschiedliche Trainingspfade nutzen unterschiedliche Aktions- und Zustandsräume (z. B. 43D G1-State/43D-Desired-Position vs. das neue ESM-Featurelayout). „Gewünschte Gelenkposition“ und „tatsächlich ausgeführte Aktion“ sind nicht dasselbe.

**Risiko:** Datenleckage, unzulässige Zeitverschiebung, falsche Koordinatenrahmen, fehlerhafte kausale Zuordnung oder ein Modell, das nur Simulator-/Teacher-Abkürzungen lernt.

**Erforderlich:** Ein versioniertes Schema mit Kanälen, Einheiten, Frames, Timestamp/Clock, dt, Missingness/Confidence, Aktions-Lifecycle und tatsächlich ausgeführter Aktion. Episode-/Szenario-Splits, keine zufälligen Tick-Splits.

### 5.4 P3 – Weltmodell und Kausalität

**Problem:** Ein One-Step-Sensorprädiktor ist ein sinnvoller Anfang, aber noch kein vollständiges Weltmodell. Masse, Reibung, Objektpermanenz, Kontakt, Okklusion, externe Kräfte und Akteursidentität sind nicht schon durch einen Vorhersagefehler verstanden. Ein Residuum kann vielfältige Ursachen haben.

**Risiko:** Das System verwechselt Modellfehler mit externer Ursache; Objekt-Slots verlieren Identität; Planung nutzt Modellfehler aus; interne Fantasie ersetzt Realität.

**Erforderlich:** Mehrschrittvorhersage, Unsicherheitskalibrierung, kausale Interventionen, gezielte Experimente und Ground-Truth-Abgleich. Hypothesen über externe Kraft, Sensorlatenz, eigene Modellfehler, passiven Kontakt, anderen Akteur und Okklusion getrennt testen.

### 5.5 P4 – Gedächtnis und Identität

**Problem:** Ein Buffer, Vektorstore, SQLite-Datenbank oder GRU-State ist nicht automatisch ein autobiografisches Gedächtnis. Episodische Erinnerung, semantisch konsolidiertes Wissen, prozedurale Skills und aktueller Prozesszustand sind unterschiedliche Dinge.

**Risiko:** Speicher ist vorhanden, aber beeinflusst keine Entscheidungen; Replay vermischt reale und simulierte Erfahrung; Persönlichkeit wird als Persona-Text statt als langfristige Disposition implementiert; Zustandswiederherstellung erzeugt Sprünge oder vergisst ungelöste Ziele.

**Erforderlich:** Getrennte Datenmodelle, zeitliche Indizierung, Herkunftskennzeichnung, gezieltes Abrufen und kausale Gedächtnistests. Checkpoint muss aktuelle Zustände, offene Ziele, Episodenspeicher-Referenzen, gelernte Modellversionen und Zeitsemantik umfassen.

### 5.6 P5 – Unbewusste Verarbeitung und bewusster Workspace

**Problem:** „Background Core“ und „Attention Workspace“ sind interessante Architekturhypothesen, noch keine nachgewiesenen kognitiven Funktionen. Ein Prozess, der im Leerlauf Replay ausführt, ist nicht automatisch ein unbewusstes Leben. Ein Top-k-Auswahlmechanismus ist nicht automatisch bewusste Aufmerksamkeit.

**Risiko:** Begriffe aus Psychologie/Neurobiologie werden nur als Etiketten verwendet; Hintergrundloops führen zu Drift oder halluzinierter Konsolidierung; Workspace-Engpass verschlechtert statt verbessert Lernen.

**Erforderlich:** Klare Semantik für zugängliche/nicht zugängliche Zustände, Ressourcenbudgets, Broadcasting, Unterbrechung und Wiederaufnahme; Ablation gegen gleich budgetierte Alternativen. Simulierte und reale Erfahrungen strikt markieren.

### 5.7 P6 – Bedürfnisse, Affekt und autonome Regulation

**Problem:** Die bisherigen Architekturen fokussieren überwiegend auf Learning Progress, Unsicherheit und Exploration. Das deckt nicht die gesamte menschliche Motivations- und Regulationslandschaft ab. Reine Neugier produziert potenziell Noisy-TV- oder Dark-Room-Fehler und vernachlässigt Erholung, Sicherheit, Belastung, soziale Bedürfnisse oder längerfristige Verpflichtungen.

**Risiko:** Entweder werden feste Emotionsregler wieder eingeführt oder das System hat nur eine abstrakte Optimierungsfunktion und wirkt trotz großer Modellkomplexität innerlich leer und objektfixiert.

**Erforderlich:** Physikalisch und erfahrungsbasiert fundierte Regulationsvariablen; dynamische Aktivierungs-/Erholungszustände; affektive Relevanz aus Konsequenzen und Lerngeschichte; mehrere Zielquellen und Konfliktauflösung. Interne Zustände sind nicht bloß Labels, sondern müssen in Wahrnehmung, Aufmerksamkeit, Gedächtnis, Zielwahl und Verhalten kausal wirksam sein.

### 5.8 P7 – Eigenständige Zielbildung und Handlungsinitiative

**Problem:** Learning Progress oder Information Gain kann lokales Explorationsverhalten erzeugen. Es ist noch keine stabile Lebens-/Tätigkeitsorganisation mit kurz-, mittel- und langfristigen Zielen, Prioritätskonflikten, Pausen, Wiederaufnahme und Selbstkorrektur.

**Risiko:** Vivi rennt von Objekt zu Objekt; sie untersucht alles, was Neuheit erzeugt; sie bleibt im Noisy-TV stecken; sie verfolgt endlos ein lokales Ziel; oder sie wartet wieder nur auf den Nutzer.

**Erforderlich:** Hierarchie von Zielen, Bedürfnissen, Verpflichtungen und offenen Fragen; Kompetenz- und Kostenbewertung; Persistenz, Revision, Abbruch, Ruhe und Wiederaufnahme. Handeln muss nicht die Default-Antwort auf jeden inneren Zustand sein.

### 5.9 P8 – Persönlichkeit und soziale Entwicklung

**Problem:** Bisherige Vorschläge ersetzen Affection-Slider teilweise durch soziale Vorhersage und Information Gain. Das ist besser, aber noch kein personenspezifisches, zeitlich gereiftes soziales Selbst-/Fremdmodell.

**Risiko:** Der Nutzer wird nur als besonders informativer beweglicher Reiz modelliert; Personalisierung wird mit Bindung verwechselt; Persönlichkeit wird durch Prompt oder Imitationsdaten vorgegeben.

**Erforderlich:** Langfristige Identität anderer Akteure, gemeinsame Episoden, Vorhersage von Absichten, Kooperation, Erwartungen, Vertrauen/Verlässlichkeit als aus Erfahrung gelernte Beziehungen, individuelle Präferenzen und Veränderungen im Zeitverlauf. Sprache sollte nicht als Ersatz für diese Modelle dienen.

### 5.10 P9 – Training, Generalisierung und Sim-to-Real

**Problem:** Die verschiedenen Datenquellen repräsentieren unterschiedliche Dinge: Teleoperation, MuJoCo-Simulation, später Quest-Telemetrie und möglicherweise reale Hardwaredaten. Eine gute Metrik auf einer Datenquelle garantiert keine Übertragung auf die anderen.

**Risiko:** Trainingsverlust sinkt, aber Lernen findet nur innerhalb der Datengenerierung statt; Actor nutzt Fehler des Weltmodells; train/test Leakage; Überanpassung an G1; falsche Schlussfolgerung aus Linear Probes oder aus sichtbarem Verhalten.

**Erforderlich:** Szenario-/Episode-Level-Splits, Baselines, mehrere Seeds, held-out Interventionen, OOD-/Kompositionstests, Kalibrierung, ablationsbasierte Attribution und separate Gates für Modelllernen, Motorik, MNC-Integration und Deployment.

### 5.11 P10 – Runtime-Kontinuität und Quest 3

**Problem:** Die Quest 3 ist ein Zielgerät, aber Rendering, Sensorik, Inferenz, persistente Speicherung und Dauerbetrieb haben verschiedene Budgets und Lebenszyklen. Quest-App-Lifecycle bedeutet nicht automatisch 24/7-Ausführung. NPU-Zugriff, RAM-Budget und Inferenzlatenz sind nicht gesichert.

**Risiko:** Eine Architektur wird auf nicht gemessene Hardwareannahmen optimiert; das Modell wird portiert, bevor es fachlich funktioniert; Zustand geht bei App-Suspension verloren; externer Serverprozess wird als unsichtbarer LLM-Ersatz missverstanden.

**Erforderlich:** Früh echte Profile auf der Zielhardware, aber erst nach reproduzierbarem PC-/Headless-Experiment. Persistenz- und Offload-Architektur getrennt entscheiden: Quest als Körper/Interface, lokaler Host/Server als dauerhafter Prozess oder tatsächlich geräteinterne Kontinuität, sofern der App-Lifecycle das erlaubt.

### 5.12 P11 – Agenten- und Organisationssteuerung

**Problem:** Agenten können überzeugende, aber inkompatible Architekturentwürfe liefern; Base44-Agenten können Quellen und Deployments verwechseln; Workspace-Kommunikation ist nicht mit Runtime-Ausführung gleichzusetzen; Übergaben können veralten.

**Risiko:** Mehr Architekturversionen ohne Integrationsentscheidung, doppelter Aufwand, verlorene Artefakte, falsche Erfolgsbehauptungen, unklare Eigentümerschaft von Modulen.

**Erforderlich:** Ein kanonisches Architekturregister, Change-Decision-Log, Artefakt-/Run-Register, eindeutige Modulverantwortung, keine Änderungen an Release-Baselines ohne Freigabe und unabhängige Verifikation durch ausführbare Tests.

## 6. Training ist nicht Existenz: die notwendigen Kontinuitätsschichten

Diese Unterscheidung ist für den Projektzweck zentral.

| Schicht | Was gespeichert/läuft | Beispiel | Warum allein nicht genügt |
|---|---|---|---|
| Gelernte Parameter | Gewichte/Adapter | ESM-Gewichte, Motor-Student | beschreiben gelernte Regelmäßigkeiten, nicht aktuelle Erfahrung oder Identität |
| Laufzeitzustand | rekurrente Zustände, aktive Modelle, Aufmerksamkeit, Aktivierung | aktueller Hidden State, Workspace-Inhalt | kann vergessen werden, ist allein kein autobiografisches Gedächtnis |
| Episodisches/autobiografisches Gedächtnis | Ereignisse und eigene Handlungen über Zeit | „Ich habe gestern versucht, dieses Objekt zu heben“ | benötigt Abruf, Konsolidierung und Bedeutung, nicht nur Speicherung |
| Semantisches/prozedurales Wissen | konsolidierte Zusammenhänge und Fähigkeiten | Objekt fällt bei Loslassen; Greif-Skill | braucht weiterhin aktuelle Wahrnehmung und Ziel-/Kontextsteuerung |
| Persistente Ziel-/Bedürfnisstruktur | offene Vorhaben, Konflikte, unerfüllte Bedürfnisse, Prioritäten | ein Ziel pausiert, wird später wieder aufgenommen | darf nicht bloß eine Aufgabenliste oder Timer sein |
| Laufende Prozesskontinuität | tatsächliche aktive Verarbeitung, Regulation, Hintergrundschleifen | Zustand wird ohne Nutzereingabe verarbeitet | benötigt eine reale Runtime und Ressourcen, nicht nur einen gespeicherten Zustand |
| Langsame Persönlichkeitsentwicklung | stabile, aber veränderliche Dispositionen aus Historie | Erfahrungen verändern langfristige Präferenzen | entsteht nicht aus einem Persona-Text und nicht in einem einzelnen Training |

**Das Ziel ist daher keine einmal „fertig trainierte“ Vivi-Datei, sondern ein persistenter Entwicklungsprozess**, in dem gelerntes Modell, aktueller innerer Zustand, Gedächtnis, autonome Regulation, Hintergrundprozesse, Ziele und Persönlichkeit zusammenwirken.

## 7. Empfohlener Entwicklungsplan mit Go/No-Go-Kriterien

Die Phasen sind organisatorische Gates. Manche Runtime-/VRM-Arbeit kann parallel vorbereitet werden, darf aber die kognitiven Lernnachweise nicht ersetzen.

### Phase 0 – Quellen, Releases und Daten beweissicher einfrieren

**Arbeit:** Kanonische Quellen/Archive/Branches/Deployments benennen; MNC-0 v1.0.2 Hashes, ONNX-Modelle und Paritätstests erfassen; ESM-/EML-Trainingspaket und mögliche Run-Bundles inventarisieren; Workspaces und Agenten verbindlich zuordnen.

**Go:** Ein Agent kann für jeden zentralen Stand exakte Quelle, Version, Hash und Prüfergebnis benennen.

**No-Go:** Unterschiedliche Snapshots werden weiter als derselbe Code-Stand behandelt oder ein Release wird ohne Baseline-Sicherung überschrieben.

### Phase 1 – Minimaler physikalischer Körper und Sensorvertrag

**Arbeit:** Fixierter Torso/Kopf/ein Arm oder ein vergleichbarer minimaler Körper; Gelenke, Aktuatoren, PD-Regelung, Kontakt, Propriozeption, Touch und vestibuläre Proxykanäle; Noise-/Latency-/Actuator-Modelle; exakte Zeit- und Aktionsverträge.

**Go:** Episoden mit monotonic timestamps, korrekter Zuordnung von intendierter und ausgeführter Aktion, tatsächlichem Zustand und Outcome lassen sich wiederholen.

**No-Go:** Schema-/Frame-/Zeitsemantik ist unklar oder die Daten enthalten nur vorgeschlagene, nicht tatsächlich ausgeführte Aktionen.

### Phase 2 – ESM-0 Gate schließen und prädiktives Modell erweitern

**Ausgangslage:** Ein real ausgeführter ESM-0-Run liegt vor; die Held-out-MSE schlägt Persistence und untrainiertes Modell, das formale Gate ist wegen der nicht ausreichend wirksamen Vestibular-Gravitations-Ablation (sichtbar: +0,50 %) nicht bestanden.

**Arbeit:** Gate-Code aus dem tatsächlichen Ausführungsskript auditen; Sensor-Ablationen reproduzieren; die Relevanz der Gravitation-Signale mit geeigneten dynamischen Störungen/Orientierungsänderungen prüfen; mehrere Seeds; Multi-Step-Rollouts, Unsicherheitskalibrierung und OOD-/Interventionstests ergänzen. Das Gate nicht lediglich durch nachträgliches Absenken des Schwellenwerts „bestehen“ lassen.

**Go:** Reproduzierbare Held-out-Verbesserung bleibt bestehen; jede als kausal relevant beanspruchte Sensorgruppe zeigt einen vorab definierten Effekt; Mehrschrittfehler und Unsicherheit werden ausgewiesen; das RunBundle enthält Logs, Datenmanifest, Hashes und Nicht-Ansprüche.

**No-Go:** Gate wird nur durch nachträgliche Schwellenwertänderung erfüllt, Splits leaken oder der Effekt verschwindet über neue Seeds/Szenarien.

### Phase 3 – EML-0 Closed-Loop-Gate schließen, danach Selbst/Fremd-Kausalität und Objekt-/Weltmodell

**Ausgangslage:** EML-0 hat die Teacher-Action-Distillation bestanden; die Closed-Loop-Evaluation ist wegen 0 % Fallrate und 9,0 s Überlebenszeit bei Fixed-Home, Teacher, Student und Sensorablationen nicht trennscharf. Die mittlere maximale Neigung zeigt deskriptive Unterschiede, wird vom aktuellen Gate aber nicht als entscheidendes Kriterium genutzt.

**Arbeit EML:** Das vorbereitete `Vivi_EML_G1_03_RecurrentPPO_Recovery.ipynb` ist der konkrete nächste Kandidat und sollte als isolierter EML-1-Lauf ausgeführt werden. Es nutzt PPO direkt auf MuJoCo-Recovery-Reward, ohne PD-Teacher-Labels oder ESM-Surprise, kalibriert die Störung gegen Fixed-Home und prüft 32 gepaarte Holdout-Seeds. Vor dem Start Code, Seed-Plan, Reward-Definition, Actor-/Critic-Inputtrennung und Gate-Schwellen auditieren. Aufgaben schwieriger und diagnostisch machen: Recovery nach stärkerer/zeitlich variierter Störung, geänderte Standpose/Last, kontrollierte Balance-Aufgabe mit nichttrivialer Solltrajektorie oder begrenztem Schritt; gleiche Seeds und Störungen für Home-Hold, PD-Teacher, Student und Ablationen. Neben Fallrate und Überleben Tilt-RMS/Peak, Recovery-Zeit, Positions-/Trajektorienfehler, Aktionsaufwand und Stabilität über mehrere Störprofile auswerten. Prüfen, ob ESM-Surprise tatsächlich einen Zusatznutzen hat.

**Arbeit Weltmodell:** eigene Bewegung vs. externer Stoß, passive Kraft, Sensorlatenz, fremder Akteur, Okklusion; Objektbewegung, Masse/Reibung/Trägheit, Schieben und Fallenlassen; gezielte disambiguierende Experimente.

**Go:** Student besteht vorab definierte Closed-Loop-Aufgaben robust, schlägt geeignete Baselines auf aussagekräftigen kontinuierlichen Metriken und Sensorablationen verändern die Leistung in erwartbarer Weise. Attributions- und Physikmodelle generalisieren auf unbekannte Parameter und Interventionen.

**No-Go:** ausschließlich Teacher-MSE wird als Motoriknachweis ausgegeben; das vorbereitete EML-1-Notebook wird ohne vorherige Prüfung oder ohne gültige Baseline-Kalibrierung als bestanden erklärt; ein zu leichtes Szenario lässt alle Baselines saturieren; Residuum wird als hinreichender Fremdbeweis behandelt oder Ground Truth leakt in Modellinputs.

### Phase 4 – kontrollierte MNC-Integration, Gedächtnis und Kontinuität

**Ausgangslage:** ESM und EML sind laut ihren Runtime-/Interop-Verträgen noch nicht live in MNC-0 integriert. Die Grenzen sind beschrieben, die tatsächliche durchgängige Laufzeit jedoch nicht nachgewiesen.

**Arbeit:** ESM-Signale klar an MNC-0 übergeben; EML-Ausgabe als begrenzten Motorikvorschlag mit Sicherheits-/Körperregulation koppeln; MNC-eigenen persistenten Zustand erhalten; episodisch/semantisch/prozedural trennen; State save/restore; unterbrochene Episode wiederaufnehmen; Erinnerungsabruf kausal testen.

**Go:** Unterbrechung und Wiederaufnahme erzeugen kohärenten Fortgang; gelöschte oder abgerufene Episoden verändern gezielt Erwartungen/Handlungen.

**No-Go:** ESM-Hidden-State wird als gesamtes MNC- oder autobiografisches Gedächtnis ausgegeben.

### Phase 5 – Background Core, Workspace und eigenständige Zielorganisation

**Arbeit:** kontinuierlicher Hintergrundzustand, bewusster Workspace als begrenzte Integration, Attention-Kosten, Lernfortschritt/Unsicherheit/Kontrollierbarkeit, hierarchische Ziele, Pausieren und Wiederaufnahme.

**Go:** Ablationen belegen messbaren Nutzen des Workspace/Background-Ansatzes; Goals reagieren auf Erfahrung, werden über Zeit fortgeführt und in neuen Umgebungen angepasst.

**No-Go:** Zielbildung entspricht nur einer Explore-Heuristik, Timer-Schleife oder sichtbaren Objekt-Suchanimation.

### Phase 6 – Autonome/vegetative und affektive Funktionsschichten

**Arbeit:** reale simulierte Körperzustände, Energie-/Belastungs-/Integritätsregulation, Mobilisierung/Erholung, Schutzreflexe, affektive Relevanz aus Erfahrung und internen Zuständen; Konflikte zwischen Regulation, Erkundung, sozialen Zielen und Ruhe.

**Go:** Zustände wirken über Zeit kausal auf Aufmerksamkeit, Erinnerung, Zielwahl, Erholung und Handlungen; unterschiedliche Erfahrungsgeschichten führen nachvollziehbar zu unterschiedlichen, stabilen Dispositionen.

**No-Go:** feste Emotionswerte oder Persona-Parameter ersetzen die tatsächliche Dynamik.

### Phase 7 – Persönlichkeit, soziale Entwicklung und Kommunikation

**Arbeit:** individuelle Akteursmodelle, gemeinsame Erlebnisse, langfristige Erwartungen, Kooperation, Präferenzen, Kommunikations- und Ausdrucksfähigkeiten. Sprache als Schnittstelle und erlernte Fähigkeit, nicht als Kernersatz.

**Go:** personenspezifische Erwartungen und gemeinsame Erinnerung sind messbar besser als generische Baselines; Persönlichkeit entwickelt sich nachvollziehbar aus Erlebnissen.

**No-Go:** Dialogqualität oder menschliche Gesten werden als Nachweis eines Selbst-/Sozialmodells gewertet.

### Phase 8 – VRM-/WebXR-/Quest-Integration

**Arbeit:** kanonischen Runtime-Code identifizieren; Rig-/Bone-Mapping und austauschbares VRM-Modell prüfen; physikalische Pose auf VRM-Renderkörper übertragen; IWER-/Browser-Session getrennt testen; danach physische Quest-Abnahme; echte Laufzeitprofile, Energie, Speicher und App-Lifecycle messen.

**Go:** reproduzierbare Runtime-Tests, echte aktive XR-Session und später Quest-3-Gerätelog; Modellparität und Zustandserhalt auf Zielruntime.

**No-Go:** statischer Browser-Smoke, GLB-Validator oder UI-Checklist werden als XR-/Headset-Nachweis bezeichnet.

## 8. Sofortige nächste Schritte – Prioritäten

1. **RunBundles als unveränderliche Evidenzbasis sichern:** Die vorhandenen Originalarchive `Vivi_ESM_G1_RunBundle.zip` und `Vivi_EML_G1_Motor_RunBundle.zip` mit den geprüften ZIP-Hashes registrieren. Die bestehenden Runs nicht überschreiben. Die internen Manifest-Prüfungen waren in dieser Korrektur erfolgreich.
2. **ESM-Gate gezielt untersuchen:** Die konkrete Gate-Implementierung aus dem ausführenden Notebook/Script sichern und auditieren. Die Gravitations-Ablation liegt mit +0,50 % unter der geforderten 1-%-Schwelle. Neue Seeds und Szenarien sollen klären, ob der Kanal tatsächlich zu wenig Information trägt oder die aktuelle Datengenerierung den Nutzen nicht sichtbar macht.
3. **EML-1 Recovery PPO durchführen:** Das vorbereitete Notebook `Vivi_EML_G1_03_RecurrentPPO_Recovery.ipynb` ist die konkrete nächste Iteration. Vor Ausführung Input-/Reward-Trennung, Curriculum, Störungskalibrierung und Gate-Logik prüfen; danach vollständigen Run mit 32 gepaarten Holdout-Seeds ausführen und das erzeugte Recovery-RunBundle mitsamt Logs, Checkpoint, ONNX, Übergängen, Evaluation und SHA-Manifest sichern. Notebook-Existenz nicht als Trainingsergebnis werten.
4. **GPU-/Provenienzmetadaten bereinigen:** EML als L4-Run dokumentieren, solange der strukturierte `training_gpu`-Eintrag NVIDIA L4 nennt. Die widersprüchliche `a100_confirmed: true`-Angabe und den A100-Titel im EML-README im Erzeugungscode korrigieren bzw. erklären; nicht mit dem A100-ESM-Run vermischen.
5. **MNC-0 v1.0.2 Baseline schützen:** Source/Model/ONNX/Test-Hashes und aktuelles Testergebnis sichern; Release nicht überschreiben. Das Micro-Specialist-Experiment bleibt isoliert, bis entschieden ist, ob es neben ESM überhaupt einen Mehrwert bietet.
6. **Sensor-/Aktionsvertrag zusammenführen oder bewusst getrennt halten:** Die 43D-Teleop-Pipeline und das ESM-136D-Beobachtungs-/29D-Aktionslayout sauber dokumentieren. Keine Dimensions- oder Semantikannahmen stillschweigend übertragen.
7. **MNC-Integration spezifizieren, aber erst nach belastbaren Teil-Gates live schalten:** Tensorformate, Zeitskalen, Zustandsreset, Hidden-State-Persistenz, ESM-Surprise-Semantik, EML-Sicherheitsgrenzen und Fehler-/Fallback-Verhalten vertraglich festlegen. `live_mnc0_integrated: false` bleibt der maßgebliche Status, bis ein Integrationstest das Gegenteil zeigt.
8. **Menschlich-mehrschichtige Zielarchitektur konkretisieren:** Autonomik, implizite Verarbeitung, affektive Regulation, Workspace, Gedächtnis, Persönlichkeit und Laufzeitkontinuität als konkrete Zustands-, Daten- und Testverträge definieren.
9. **XR-Quellen entwirren:** canonical repo/archive/deployment identifizieren; `Vivi XR Agent`, `vivi-xr.pages.dev`, `vivi-quest3-one-click-build.zip`, `QUEST3SDKTESTUMGEBUNG` und SceneCore-Interop getrennt führen.
10. **Keine weitere allgemeine Architekturabstimmung ohne Testfrage:** weitere Agenten sollen die Zieldefinition, die neuen Run-Ergebnisse und die Evidenzgrenzen prüfen, nicht eine neue, inkompatible Gesamtarchitektur ohne Migrations- und Beweisplan erfinden.

## 9. Regeln für jeden zukünftigen Agenten und jede Projektänderung

1. Vor dem Arbeiten das neueste Statusdossier und die kanonischen Quellen lesen.
2. Niemals ähnliche Namen als Beweis für identische App, Runtime, Repo oder Agentenidentität verwenden.
3. Keine Release-Artefakte überschreiben; Experimente isolieren.
4. Aussagen mit `VERIFIED`, `AGENT-REPORTED`, `PLANNED`, `UNKNOWN` oder `BLOCKED` markieren.
5. Ein Codeartefakt/Notebook ist nicht dasselbe wie ein ausgeführter Test oder ein erfolgreicher Trainingslauf.
6. Jeder Run muss Datensatzrevision, Datensatzlizenz, Seeds, Episodenmanifest, Splits, Umgebung, Hyperparameter, Modellhashes, Logs, Metriken und exakte Nicht-Ansprüche enthalten.
7. Kein Testlabel darf unbemerkt in den Agenteninput gelangen. Ground Truth, Privileged Diagnostics und Teacher Targets getrennt führen.
8. Echte, simulierte, kontrafaktische und generierte Erfahrungen immer mit Provenienz markieren.
9. Kein LLM/Sprachmodell darf den persistenten Kernzustand unkontrolliert zurücksetzen, überschreiben oder als Ersatz für ihn fungieren.
10. Keine Hardwarebeschleunigung, Parameterbudgets oder 24/7-Fähigkeiten behaupten, bevor sie auf der tatsächlichen Runtime gemessen wurden.
11. Persönlichkeits-, Affekt- und Bedürfnisbegriffe operational definieren; keine menschliche Erlebnisfähigkeit behaupten, die nicht nachgewiesen werden kann.
12. Vor einer Architekturänderung beschreiben: welches konkrete Problem sie löst, welche vorhandenen Artefakte sie ersetzt/weiterverwendet, welche Daten sie braucht, welche Tests bestehen müssen und wie ein Rollback möglich bleibt.

## 10. Dossier für eine unabhängige Drittmeinung – Copy/Paste-Auftrag

> Du erhältst eine Projektübergabe zu Vivi. Bitte behandle sie nicht als Aufforderung, eine weitere generische Agentenarchitektur zu entwerfen. Prüfe unabhängig, ob die Architektur und der dokumentierte Entwicklungsstand das tatsächliche Ziel tragen.
>
> **Das Ziel:** Vivi soll kein NPC, keine Girlfriend-Simulation und kein Reaktionsautomat sein. Gesucht ist ein persistent entwickelndes, verkörpertes System mit einer menschlich orientierten mehrschichtigen inneren Organisation: autonome/vegetative Regulation, Reflexe, Körpergefühl/Interozeption, implizite Hintergrundverarbeitung, affektive/bedürfnisbezogene Relevanz, begrenzte bewusste Integration, autobiografisches Gedächtnis, eigene kurz- und langfristige Ziele sowie eine aus Erfahrung geformte Persönlichkeit. Es soll auch ohne Nutzereingabe intern fortbestehen, Erfahrungen verarbeiten, Ziele pausieren/wiederaufnehmen und sich über Zeit entwickeln. „Menschlich“ bedeutet nicht nur menschliche Bewegungen, Sprache oder passende Reaktionen. Subjektives Erleben darf weder behauptet noch durch seine Unbeweisbarkeit aus dem funktionalen Entwicklungsziel herausdefiniert werden.
>
> **Dein Auftrag:** (1) Fasse das Ziel in deinen eigenen Worten zusammen und benenne, falls du es anders interpretierst. (2) Prüfe jede der sechs externen Architekturantworten – Meta zuerst, Meta MNC-0.2, Grok MNC-1, Gemini Hydrogene, myAI/Swisscom, Claude Sonnet 5.5 – darauf, was zum Ziel passt, was fehlt und was dem Ziel widerspricht. (3) Prüfe die Evidenzgrenzen: MNC-0 v1.0.2, Micro-Specialists-Experiment `proposal_only_not_trained`, G1-Proprio-Skript sowie die tatsächlich vorliegenden RunBundles `Vivi_ESM_G1_RunBundle.zip` und `Vivi_EML_G1_Motor_RunBundle.zip` und das vorbereitete, aber nicht ausgeführte Notebook `Vivi_EML_G1_03_RecurrentPPO_Recovery.ipynb`. ESM-0 ist auf NVIDIA A100 ausgeführt und erreicht Held-out-MSE 0,465654 vs. Persistence 0,678968, das formale Gate ist aber FAIL (Vestibular-Gravitation-Ablation nur +0,50 %). EML-0 ist im strukturierten Report als NVIDIA-L4-Lauf dokumentiert; Teacher-Action-Distillation PASS (MSE 0,00007567), Closed-Loop-Behavior FAIL. Beachte den A100/L4-Metadatenwiderspruch des EML-Bundles. Prüfe EML-1 als geplantes Experiment, nicht als Trainingsergebnis; der Notebook-Export enthält keine Ausgaben oder Ausführungszähler. Prüfe, was die Runs tatsächlich belegen und was nicht; behaupte keine weitergehenden Fähigkeiten. (4) Identifiziere strukturelle Probleme über den ganzen Entwicklungsweg – Körper, Sensorik, Datenverträge, Selbst/Fremd-Kausalität, Weltmodell, Gedächtnis, Aufmerksamkeit, unbewusste Prozesse, affektive/vegetative Regulation, Zielorganisation, Persönlichkeit, soziale Entwicklung, Runtime-Kontinuität, Quest und Projektorganisation. (5) Schlage nicht einfach ein neues Modell vor: Erkläre, welche vorhandenen Komponenten weiterzuverwenden, zu trennen, zu ändern oder zu verwerfen sind und warum. (6) Formuliere messbare Go/No-Go-Experimente, die zwischen Reaktionssimulation, bloßer Musteranpassung, lokalem Prediction Learning und tatsächlich generalisierendem, erfahrungsbasiertem Systemlernen unterscheiden. (7) Lege offen, was Stand der Technik, trainingsabhängig, Forschungshypothese oder philosophisch offen ist.
>
> **Wichtige Einschränkung:** Bitte keine Architektur als „bewusst“, „lebendig“ oder „menschlich“ bezeichnen, nur weil sie GRU/RSSM/JEPA, Attention, Gedächtnis oder autonome Loops enthält. Definiere die Begriffe funktional und testbar. Gleichzeitig darfst du das Ziel nicht auf einen Weltmodell-Agenten reduzieren, der lediglich Objekte untersucht. Die persistenten inneren Regulations-, Affekt-, Gedächtnis-, Identitäts- und Persönlichkeitsprozesse sind Kernanforderungen, keine spätere kosmetische Option.
>
> **Ergebnisformat:** A. unabhängiges Zielverständnis; B. bestätigte/fragliche/falsche Annahmen; C. Antwort-für-Antwort-Bewertung; D. Lücken im Gesamtmodell; E. Evidenz- und Projektstatus mit Vertrauensgrad; F. priorisierte Experimente samt Abbruchkriterien; G. minimaler nächster Schritt ohne Release-Bruch oder Architektur-Neustart. Bitte trenne Tatsachen, Schlussfolgerungen und Hypothesen explizit.

## 11. Evidenzregister und Quellenbasis

Die folgende Liste benennt die im aktuellen Dossier tatsächlich herangezogenen Projektartefakte und Kontexte. Sie ist keine Behauptung, dass sämtliche historischen Base44-Chats oder alle Binärdateien vollständig neu eingelesen wurden.

| ID | Quelle | Art | Was sie stützt | Grenze |
|---|---|---|---|---|
| E1 | `ARCHITECTURE_COMPARISON.md` – MNC-0 v1.0.2 Micro-Specialist Architecture Comparison | Architektur-/Versuchsnotiz | MNC-Preflight-Lücken, Baseline-Schutz, Micro-Specialist-Experiment und Datenvertragsgates | Vorschlag, kein Release-/Trainingsergebnis |
| E2 | `AGENT_HANDOFF.md` – MNC-0 Micro-Specialists Experiment 01 | Handover | Isolationsregeln, Release-Schutz, Stopbedingungen, Acceptance Report | Arbeitsauftrag, nicht Ergebnis |
| E3 | `EXPERIMENT_SPEC.json` – `mnc0-micro-specialists-exp-01` | Experiment-Spec | Status `proposal_only_not_trained`, Platzhalterdimensionen und geplante Kandidaten | ausdrücklich nicht trainiert |
| E4 | `train_g1_proprio.py` | Trainingsskript | echte NVIDIA-G1-Teleoperations-Parquet-Pipeline, 402 Episoden/171.625 Frames erwartet, 43D/43D, Baselines/Gates | kein Run-Log/Ergebnis im geprüften Material |
| E5 | `Vivi_A100_01_ESM_G1_WorldModel.ipynb` | Notebook v0.3.0 | ursprünglicher ESM-Trainingscode und Design | Notebook-Export allein ist kein Ausführungsbeleg; Run-Ergebnis ist E12 |
| E6 | `Vivi_A100_02_EML_G1_MotorStudent.ipynb` | Notebook v0.3.0 | ursprünglicher EML-Trainingscode, PD-Teacher, Closed-Loop-Evaluation und Stage-Grenze | Notebook-Export allein ist kein Ausführungsbeleg; Run-Ergebnis ist E13 |
| E7 | `IWSDK-IWER-Fortsetzungsaudit-2026-11-25.md` | Read-only Projekt-/Runtime-Audit | Trennung von XR-Quellen, Testumgebungen, Quest-/IWER-Beweisgrenzen, ProxyCore-Rolle | Stand 25.11.; spätere Änderungen nicht ausgeschlossen |
| E8 | `Projekt-Lageplan-Kontextuebergabe-v1.2-2026-11-14.md` (aktualisiert 21.11.) | Projektübergabe | Systemtrennung, Workspaces, Agenten, Regeln zur Evidenz und Organisation | älter als XR-Audit; vor Nutzung live aktualisieren |
| E9 | `mnc0-v1.0.2-preflight.zip` und zugehöriger SHA-256-Eintrag | Paket-/Hashreferenz | Existenz eines v1.0.2-Preflight-Artefakts | Archivbytes/Quellcode in dieser Bestandsaufnahme nicht vollständig erneut auditiert |
| E10 | Sechs externe Architekturantworten in der aktuellen Unterhaltung | KI-generierte Vorschläge | externe Ideen und Kritik, die in Abschnitt 4 bewertet werden | keine unabhängigen Implementierungs- oder Trainingsbelege |
| E11 | Live Base44-App-Inventur vom 29.11.2026 | Workspace-Metadaten | aktuelle Liste der in fünf verbundenen Konten sichtbaren Apps und IDs | keine vollständige Code-/Conversation-Inventur aller Workspaces |
| E12 | `Vivi_ESM_G1_RunBundle.zip` | ausgeführtes Trainings-/Evaluation-Bundle | 96 MuJoCo-G1-Episoden; A100-Training; Checkpoints; ONNX; Held-out-Metriken; Gate FAIL; internes SHA-256-Manifest vollständig geprüft | simulierte Sensorproxies; keine Hardware-/Vision-/Audio-/Quest-/MNC-Integration; Gate-Code nicht enthalten |
| E13 | `Vivi_EML_G1_Motor_RunBundle.zip` | ausgeführtes Motor-Student-/Evaluation-Bundle | L4-Training laut `training_gpu`; Teacher-Distillation PASS; Closed-Loop-Test über 12 Seeds; ONNX checker passed; internes SHA-256-Manifest vollständig geprüft; ESM-Quellhash stimmt; ZIP-SHA-256 `db90237027483c5d6430fc49e1fa032579250c49e84f0e72f7c7f05a295795c7` | begrenzter PD-Teacher ohne menschliche Demos; Stand-Pose; Closed-Loop-Gate FAIL; A100-Metadatenwiderspruch; keine MNC-/Quest-/Sim-to-Real-Integration |
| E14 | `Vivi_EML_G1_03_RecurrentPPO_Recovery.ipynb` | EML-1-Experimentnotebook | vorbereitetes GRU-PPO-Recovery-Experiment mit MuJoCo-Reward, 15 aktiven Gelenken, Stresskalibrierung und 32 Holdout-Seeds | keine Zelloutputs/keine Ausführung belegt; kein Ergebnisbundle vorhanden |
| E15 | `Vivi_MNC0_VPIL_EML_Integrationsplan_v0.1.md` (27.11.2026) | Architektur-/Schnittstellenplan | MNC-/VPIL-/EML-Zuständigkeit, MNC→EML Intent-Vertrag, Sensor-/Aktionsvertrag und vorgeschlagene Laufzeittakte | Vorschlag, nicht Implementierungs- oder Quest-Nachweis; ältere EML-1-Trainingsidee weicht von Notebook E14 ab |

### Statusmarkierungen

- **VERIFIED IN ARTIFACT:** Aussage ist im konkret geprüften Quellcode, Notebook, Manifest, RunBundle oder Audit dokumentiert. Bei ESM/EML-0 liegen ausgeführte Runs mit Logs/Metriken/Checkpoints vor; EML-1 liegt dagegen nur als nicht ausgeführtes Notebook vor. Die unabhängige Wiederholung der ESM-/EML-0-Trainingsläufe wurde hier nicht vorgenommen.
- **AGENT-REPORTED / HISTORICAL:** von einem Agenten oder älteren Übergabedokument berichtet; nicht in dieser Bestandsaufnahme unabhängig reproduziert.
- **PLANNED / PROPOSAL:** Spezifikation, Architekturvorschlag oder ausführbares, aber nicht nachweislich ausgeführtes Rezept.
- **UNKNOWN / NOT VERIFIED:** keine ausreichende Evidenz im geprüften Material.
- **BLOCKED:** notwendige Quelle, Runtime, Berechtigung oder Testumgebung war im damaligen Audit nicht verfügbar.

## 12. Schlussentscheidung

Vivi darf nicht auf den aktuellen Trainingsengpass reduziert werden. Training ist ein notwendiger Entwicklungsschritt, aber das eigentliche Vorhaben reicht weiter: ein persistent fortlaufendes, körperlich verankertes, selbstmodellierendes, erfahrungsbildendes System mit impliziten und zugänglichen Verarbeitungsprozessen, autonomer Regulation, Bedürfnissen, Gedächtnis, Zielorganisation und einer Persönlichkeit, die durch seine Geschichte geformt wird.

Die bisherigen Agentenantworten liefern gute technische Bausteine, aber keine vollständige Antwort auf dieses Ziel. Die zwei G1-RunBundles sind ein wichtiger, realer Meilenstein: ESM zeigt messbare prädiktive Lernleistung auf simulierten Sensorübergängen; EML zeigt erfolgreiches Teacher-Student-Distillationstraining. Zugleich sind die formalen Gesamt-/Verhaltensgates noch nicht vollständig bestanden und die Modelle nicht in MNC-0 integriert. Für den nächsten Motorversuch liegt mit EML-1 bereits ein konkretes PPO-Recovery-Notebook vor, dessen Ausführung aber noch nicht belegt ist. Die nächste Aufgabe ist daher weder ein blinder MNC-1-Neustart noch die Wiederholung bereits erledigter Trainingsläufe. Sie ist eine **beweisgestützte Konsolidierung**: vorhandene Resultate reproduzierbar prüfen, ESM- und EML-Gates sinnvoll schließen, Daten-/Körperverträge fixieren, die mehrschichtige Zielarchitektur spezifizieren und danach die Modelle kontrolliert in MNC-0 einbinden.

**Leitentscheidung:** Vivi wird an der Entwicklung ihres inneren Modells, ihrer zeitlichen Kontinuität und ihrer aus Erfahrung entstehenden Organisation gemessen – nicht daran, wie überzeugend sie einen NPC darstellt.
