# Plakatentwurf: UnBARableAIEnvironment

## Kernaussage

**Eine lernende KI für Beyond All Reason – trainiert in einer Python-Umgebung, die direkt mit der C++-Spielengine kommuniziert.**

Das Plakat soll diese Verbindung und den wiederholten Lernzyklus auf einen Blick erklären. Die drei Hauptbereiche sind **Zielsetzung**, **Programmstruktur** und **Ergebnisse**. Bilder, Pfeile und Kennzahlen tragen die Erklärung; Text bleibt auf Überschriften und kurze Bildunterschriften beschränkt.

## Format und visueller Aufbau

- **Format:** A1, Hochformat; drei klar getrennte Bereiche untereinander.
- **Lesefluss:** von oben nach unten: Warum? → Wie? → Was kam dabei heraus?
- **Gestaltung:** dunkler, spieltypischer Hintergrund; Python und C++ farblich konsequent unterscheiden. Für Ergebniswerte eine kontrastreiche Akzentfarbe nutzen.
- **Textmenge:** pro Bereich eine Überschrift, eine zentrale Grafik und höchstens zwei kurze Bildunterschriften.
- **Titel oben:** *UnBARableAIEnvironment*
- **Untertitel:** *Reinforcement Learning in Beyond All Reason*

## 1. Motivation und Zielsetzung – Eine KI soll aus Spielzügen lernen

### Hauptgrafik

Zeige eine stilisierte BAR-Kampfszene mit zwei kleinen Teams. Über einem Team steht ein Gehirn- oder Agentensymbol. Ein Pfeil führt von der Spielsituation zur KI, ein Rückpfeil von der KI zu den Einheiten.

Als kleine Bildfolge:

**Spielzustand → Entscheidung → Aktion im Spiel → Feedback**

### Kurze Bildunterschrift

> Die KI beobachtet Einheiten und Spielsituation, wählt Aktionen und erhält für den Ausgang eine Belohnung.

### Inhaltliche Aussage

Das Projekt entwickelt eine Reinforcement-Learning-Umgebung für **Beyond All Reason (BAR)**. Die Trainingslogik soll in Python arbeiten, während die Spielsimulation in der C++-Engine läuft. So kann eine Policy wiederholt in echten Spielabläufen trainiert werden, ohne Trainingsalgorithmus und Engine zu einem Programm zu vermischen.

## 2. Programmstruktur – Python und Engine im Lernkreislauf

### Hauptgrafik

Nutze das vorhandene Sequenzdiagramm als technische Hauptgrafik:

[Sequenzdiagramm öffnen](img/sequenzdiagramm.drawio)

Für den Druck das Diagramm in diagrams.net als **SVG** exportieren. Das Diagramm ist detailreich; für gute Lesbarkeit auf dem Plakat empfiehlt sich ein vereinfachter Ausschnitt oder eine nachgezeichnete Version des zentralen Ablaufs:

1. **Training** startet bzw. setzt die Umgebung zurück.
2. **Python-Umgebung** fordert das nächste Engine-Update an.
3. **Engine / UnBARableAI** schreibt Beobachtungen in den Shared Memory.
4. **Python** liest die Beobachtung und berechnet Aktionen.
5. Aktionen werden in den Shared Memory geschrieben; die Engine führt sie aus.
6. Der Kreislauf wiederholt sich, bis die Episode endet.

Hebe die wiederkehrende Schleife **Beobachtung → Policy → Aktion → Spielzustand** farblich hervor. Beschrifte die Hauptkomponenten groß: **Python / MAPPO**, **gRPC-Server**, **Shared Memory**, **C++-Engine**. Das Diagramm zeigt außerdem, dass gRPC den Ablauf koordiniert, während größere Zustandsdaten über Shared Memory ausgetauscht werden.

### Kurze Bildunterschrift

> Python berechnet die Policy; die Engine simuliert die Folgen der Aktionen.

### Inhaltliche Aussage

Die Trainingsseite nutzt **MAPPO**. Beobachtungen werden in Merkmale pro kontrollierter Einheit umgewandelt; die Policy wählt Aktionen wie Bewegung oder Angriff. Die Engine liefert neue Spielzustände zurück. Shared Memory ist für Zustands- und Aktionsdaten vorgesehen, der gRPC-Aufruf signalisiert Engine-Updates.

## 3. Ergebnisse – 1.000 trainierte 10-gegen-10-Episoden

### Hauptgrafik

Zeige die Ergebnisse als große, gut lesbare Balken- oder Ringgrafik:

- **442 Siege** – 44,2 %
- **558 Niederlagen** – 55,8 %
- In der Mitte bzw. darüber: **1.000 Episoden**

Verwende Grün für Siege und eine zweite kontrastreiche Farbe für Niederlagen. Ergänze daneben eine kleine Spielgrafik mit **10 Einheiten gegen 10 Einheiten**.

### Kurze Bildunterschrift

> Ein protokollierter 10v10-Trainingslauf: 1.000 abgeschlossene Episoden.

### Einordnung

Die Zahlen stammen aus dem lokalen Trainingslauf `python/experiments/10v10/Training_2026-11-30_22-34-50.log`; der Lauf meldet den Abschluss von Episode 1000 und speichert anschließend einen finalen Modell-Checkpoint. Die Siege und Niederlagen sind **Trainingsresultate**, keine unabhängige Testauswertung. Deshalb nicht behaupten, die KI sei bereits zuverlässig überlegen oder habe nachweislich eine bestimmte Lernkurve erreicht. Für eine belastbare Aussage zur Spielstärke wäre zusätzlich ein separater Test gegen eine feste Vergleichsstrategie nötig.

## Text, der direkt aufs Plakat kann

**Titel:**  
*UnBARableAIEnvironment*

**Untertitel:**  
*Eine Reinforcement-Learning-Umgebung für Beyond All Reason*

**Drei Abschnittstitel:**  
*Motivation und Zielsetzung* · *Programmstruktur* · *Ergebnisse*

**Text für „Motivation und Zielsetzung“:**  

1. **Warum eignet sich das Spiel für RL?**  
   Die großen Schlachten von Beyond All Reason bieten eine spannende Herausforderung für eine lernende KI.
2. **Warum ist Open Source ein Vorteil?**  
   Da Beyond All Reason Open Source ist, können Code und Schnittstellen eingesehen, nachvollzogen und erweitert werden. So lässt sich die KI-Umgebung transparent anpassen und gemeinsam weiterentwickeln.
3. **Was ist unser Ziel?**  
   Ziel ist eine offene, erweiterbare Grundlage, um KI für Beyond All Reason zu entwickeln. Darauf sollen andere aufbauen und eigene Lernstrategien ergänzen können.

**Bildunterschriften:**

1. *Beobachten. Entscheiden. Handeln. Lernen.*
2. *Python trainiert – die C++-Engine simuliert.*
3. *1.000 Trainingsspiele: 442 Siege, 558 Niederlagen.*

## Vor dem Druck prüfen

- Das Diagramm als SVG exportieren und bei Plakatgröße auf Lesbarkeit prüfen.
- Prüfen, ob die 10v10-Ergebniszahlen weiterhin dem verwendeten Trainingslauf entsprechen.
- Die Trainingsresultate sichtbar als Trainingsdaten kennzeichnen, nicht als unabhängigen Leistungsvergleich.
- Diagrammlegende, Pfeilrichtung und Farben auch aus etwas Abstand eindeutig halten.
