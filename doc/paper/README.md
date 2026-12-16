# LaTeX-Vorlage Projektdokumentation

Vorlage für eine Projektdokumentation als Gruppenarbeit, mit Deckblatt, allen Verzeichnissen und Literaturangaben.

## Ordnerstruktur

```
main.tex                      Hauptdatei: Deckblatt-Angaben, Reihenfolge der Kapitel
einstellungen/pakete.tex      Pakete, Seitenränder, Zitierstil
einstellungen/titelblatt.tex  Layout des Deckblatts
kapitel/                      Ein Kapitel pro Datei
literatur.bib                 Literaturdatenbank
bilder/                       Alle Abbildungen
```

## Kompilieren

```
latexmk -pdf main.tex
```

Ohne latexmk muss die Reihenfolge eingehalten werden, sonst fehlen Quellen und Verweise:

```
pdflatex main.tex
biber main
pdflatex main.tex
pdflatex main.tex
```

In **Overleaf** lädst du das ZIP über *Neues Projekt → Projekt hochladen* hoch. Danach funktioniert alles direkt.

Erscheinen im PDF `??` oder `[?]`, dann muss noch einmal kompiliert werden. Hilft das nicht, ist ein Label oder Quellenschlüssel falsch geschrieben.

---

## Deckblatt anpassen

Alle Angaben stehen oben in `main.tex`:

```latex
\newcommand{\arbeitTitel}{Titel des Projekts}
\newcommand{\arbeitModul}{Modul / Lehrveranstaltung}
...
\newcommand{\arbeitGruppe}{%
  Anna Muster   & 123456 \\
  Ben Beispiel  & 234567 \\
}
```

Für ein weiteres Gruppenmitglied ergänzt du einfach eine Zeile.

**Bild in der Ecke:** Lege die Datei in `bilder/` ab und passe diese drei Zeilen an:

```latex
\newcommand{\titelbild}{bilder/logo.png}
\newcommand{\titelbildBreite}{4.5cm}
\newcommand{\titelbildEcke}{oben-rechts}   % oben-links | oben-rechts | unten-links | unten-rechts
```

Den Abstand zum Seitenrand stellst du in `einstellungen/titelblatt.tex` über `\titelbildRand` ein.

---

## Kapitel hinzufügen

1. Lege eine neue Datei in `kapitel/` an, z. B. `kapitel/08_wartung.tex`:
   ```latex
   \chapter{Wartung}
   \label{chap:wartung}

   \section{Erster Abschnitt}
   Text ...
   ```
2. Binde sie in `main.tex` an der passenden Stelle ein:
   ```latex
   \input{kapitel/08_wartung}
   ```

Die Kapitel werden in der Reihenfolge der `\input`-Zeilen gesetzt. Die Nummern in den Dateinamen dienen nur der Übersicht.

Unterhalb eines Kapitels gibt es die Gliederungsebenen `\section`, `\subsection` und `\subsubsection`.

---

## Quellen

### 1. Quelle in `literatur.bib` eintragen

Jede Quelle bekommt einen eindeutigen **Schlüssel**, im Beispiel unten `mueller2023`. Über diesen Schlüssel wird sie im Text zitiert.

**Buch**
```bibtex
@book{mueller2023,
  author    = {Müller, Hans and Schmidt, Eva},
  title     = {Titel des Buches},
  edition   = {3},
  publisher = {Verlag},
  location  = {Stadt},
  year      = {2023}
}
```

**Zeitschriftenartikel**
```bibtex
@article{schulz2021,
  author  = {Schulz, Peter},
  title   = {Titel des Artikels},
  journal = {Name der Zeitschrift},
  volume  = {12},
  number  = {3},
  pages   = {45--67},
  year    = {2021}
}
```

**Webseite**
```bibtex
@online{herstellerdoku,
  author  = {{Firma GmbH}},
  title   = {Titel der Seite},
  url     = {https://www.beispiel.de/seite},
  urldate = {2026-12-12},
  year    = {2026}
}
```

**Datenblatt / Norm**
```bibtex
@manual{datenblattXY,
  author       = {{Texas Instruments}},
  title        = {LM317 Datasheet},
  organization = {Texas Instruments},
  year         = {2020}
}

@standard{din1234,
  title        = {DIN 1234: Titel der Norm},
  organization = {Deutsches Institut für Normung},
  year         = {2019}
}
```

Hinweise zur Schreibweise in der `.bib`-Datei:

- Mehrere Autoren trennst du mit `and`, nicht mit Kommas.
- Firmen und Institutionen setzt du in doppelte Klammern `{{...}}`. Sonst wird der Name als „Nachname, Vorname“ zerlegt.
- Großschreibung im Titel erzwingst du mit Klammern, z. B. `{PID}-Regler`.
- Fertige Einträge kannst du direkt aus Google Scholar (Zitieren → BibTeX), Zotero oder Citavi exportieren.

### 2. Im Text zitieren

```latex
Wie in \cite{mueller2023} beschrieben ...
Siehe \cite[S.~42]{mueller2023}.                % mit Seitenangabe
Mehrere Quellen \cite{mueller2023,schulz2021}.
```

Ins Literaturverzeichnis kommen nur Quellen, die mindestens einmal zitiert wurden. Soll eine Quelle ohne Zitat erscheinen, schreibst du `\nocite{schluessel}`, und mit `\nocite{*}` erscheinen alle.

### Zitierstil ändern

In `einstellungen/pakete.tex`:

```latex
style=ieee,        % numerisch [1], Standard in der Technik
% style=authoryear,  % (Müller 2023)
% style=apa,
```

---

## Bilder

1. Lege die Bilddatei in `bilder/` ab. Möglich sind `.png`, `.jpg` und `.pdf`. Für Diagramme und Zeichnungen ist PDF am besten, weil es vektorbasiert und damit scharf ist.
2. Füge das Bild im Kapitel ein:

```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.7\textwidth]{schaltplan.png}
  \caption[Kurztitel]{Ausführliche Bildunterschrift \cite{mueller2023}.}
  \label{fig:schaltplan}
\end{figure}
```

- Der Pfad `bilder/` muss nicht angegeben werden, er ist voreingestellt.
- `width=0.7\textwidth` bedeutet 70 % der Textbreite.
- Der Kurztitel in `[...]` erscheint im Abbildungsverzeichnis, die lange Bildunterschrift unter dem Bild. Der Kurztitel ist optional.
- `[htbp]` lässt LaTeX die beste Position wählen: hier, oben, unten oder auf einer eigenen Seite.
- Bilder aus fremden Quellen kennzeichnest du in der Bildunterschrift mit `\cite{...}`, eigene Abbildungen z. B. mit „(eigene Darstellung)“.

Das **Abbildungsverzeichnis** wird automatisch erstellt.

### Mehrere Bilder nebeneinander

```latex
\begin{figure}[htbp]
  \centering
  \begin{subfigure}{0.45\textwidth}
    \includegraphics[width=\linewidth]{bild_a.png}
    \caption{Vorher}
    \label{fig:vorher}
  \end{subfigure}
  \hfill
  \begin{subfigure}{0.45\textwidth}
    \includegraphics[width=\linewidth]{bild_b.png}
    \caption{Nachher}
    \label{fig:nachher}
  \end{subfigure}
  \caption{Vergleich vorher/nachher}
  \label{fig:vergleich}
\end{figure}
```

### Tabellen

Tabellen funktionieren genauso wie Bilder. Sie landen automatisch im Tabellenverzeichnis.

```latex
\begin{table}[htbp]
  \centering
  \caption{Technische Daten}
  \label{tab:daten}
  \begin{tabular}{lr}
    \toprule
    Größe & Wert \\
    \midrule
    Spannung & \qty{24}{\volt} \\
    Strom    & \qty{1,5}{\ampere} \\
    \bottomrule
  \end{tabular}
\end{table}
```

Bei Tabellen steht die Beschriftung üblicherweise **über** der Tabelle, bei Bildern **unter** dem Bild.

---

## Abkürzungen

### 1. In `kapitel/00_abkuerzungen.tex` definieren

```latex
\begin{acronym}[SPS-XXX]
  \acro{CAN}{Controller Area Network}
  \acro{SPS}{Speicherprogrammierbare Steuerung}
  \acro{LED}{Leuchtdiode}
\end{acronym}
```

Die Angabe `[SPS-XXX]` bestimmt die Spaltenbreite. Trage dort die längste Abkürzung ein. Die Einträge solltest du alphabetisch sortieren, denn die Liste wird in genau dieser Reihenfolge ausgegeben.

### 2. Im Text verwenden

| Befehl       | Ergebnis                                                           |
|--------------|--------------------------------------------------------------------|
| `\ac{SPS}`   | Beim 1. Mal „Speicherprogrammierbare Steuerung (SPS)“, danach „SPS“ |
| `\acs{SPS}`  | immer nur „SPS“                                                    |
| `\acl{SPS}`  | immer nur „Speicherprogrammierbare Steuerung“                      |
| `\acf{SPS}`  | immer die volle Form mit Abkürzung                                 |
| `\acp{LED}`  | Plural: „LEDs“                                                     |

Im Verzeichnis erscheinen nur Abkürzungen, die im Text mit `\ac{...}` & Co. verwendet werden. Ungenutzte Einträge dürfen also in der Liste stehen bleiben.

---

## Querverweise

Alles, was ein `\label{...}` hat, kannst du referenzieren: Kapitel, Abschnitte, Bilder, Tabellen, Formeln und Anhänge.

```latex
\label{chap:konzept}    % hinter \chapter{...}
\label{sec:hardware}    % hinter \section{...}
\label{fig:schaltplan}  % hinter \caption{...}
\label{tab:daten}       % hinter \caption{...}
\label{eq:pid}          % in der equation-Umgebung
```

Bezug darauf nimmst du so:

```latex
Kapitel~\ref{chap:konzept} zeigt ...
Abbildung~\ref{fig:schaltplan} auf Seite~\pageref{fig:schaltplan} ...
Gleichung~\eqref{eq:pid} ...
```

Ein paar Regeln dazu:

- Bei Bildern und Tabellen muss `\label` **nach** `\caption` stehen, sonst zeigt der Verweis auf die falsche Nummer.
- Die Präfixe `chap:`, `sec:`, `fig:`, `tab:`, `eq:` und `app:` sind nur Konvention, aber sie helfen bei der Übersicht.
- Die Tilde `~` ist ein geschütztes Leerzeichen. Sie verhindert, dass „Abbildung“ und die Nummer auf zwei Zeilen getrennt werden.
- Im PDF sind alle Verweise anklickbare Links.

---

## Anhänge

Alles, was in `main.tex` nach `\appendix` eingebunden wird, ist Anhang. Die Kapitel werden dort mit Buchstaben nummeriert: A, B, C usw.

1. Lege eine neue Datei an, z. B. `kapitel/B_messdaten.tex`:
   ```latex
   \chapter{Messdaten}
   \label{app:messdaten}

   \section{Messreihe 1}
   ...
   ```
2. Binde sie in `main.tex` hinter `\appendix` ein:
   ```latex
   \appendix
   \input{kapitel/A_anhang}
   \input{kapitel/B_messdaten}
   ```
3. Im Text verweist du darauf mit `siehe Anhang~\ref{app:messdaten}`.

### PDF-Dokumente einbinden (Datenblätter, Schaltpläne)

Ganze PDF-Seiten bindest du mit dem Paket `pdfpages` ein. Füge dazu in `einstellungen/pakete.tex` folgende Zeile hinzu:

```latex
\usepackage{pdfpages}
```

Im Anhang schreibst du dann:

```latex
\chapter{Datenblätter}
\label{app:datenblaetter}
\includepdf[pages=-, scale=0.9]{bilder/datenblatt.pdf}   % alle Seiten
\includepdf[pages={1,3-5}]{bilder/datenblatt.pdf}        % bestimmte Seiten
```

### Quellcode im Anhang

Kurzen Code schreibst du direkt ins Dokument:

```latex
\begin{lstlisting}[language=C, caption={Hauptprogramm}, label={lst:main}]
int main(void) { return 0; }
\end{lstlisting}
```

Ganze Dateien bindest du so ein:

```latex
\lstinputlisting[language=Python, caption={Auswertung}]{code/auswertung.py}
```

---

## Formeln und Einheiten

```latex
\begin{equation}
  P = U \cdot I
  \label{eq:leistung}
\end{equation}

Die Spannung beträgt \qty{24}{\volt}, die Frequenz \qty{50}{\hertz}.
Reine Zahl mit deutschem Komma: \num{3,1415}
```

`siunitx` sorgt für den korrekten Abstand zwischen Zahl und Einheit und setzt das deutsche Dezimalkomma.

---

## Tipps für die Gruppenarbeit

- Jedes Kapitel ist eine eigene Datei. So kann jedes Gruppenmitglied an seinen Dateien arbeiten, ohne dass es zu Konflikten kommt.
- Legt Labels und Quellenschlüssel nach einem gemeinsamen Schema an, damit nichts doppelt vergeben wird, z. B. `fig:hw_schaltplan` und `fig:sw_ablauf`.
- Die Aufgabenverteilung tragt ihr in `kapitel/06_projektmanagement.tex` ein.
- Zur Versionsverwaltung eignen sich Git oder Overleaf. Generierte Dateien gehören nicht ins Repository: `*.aux, *.log, *.bbl, *.bcf, *.blg, *.toc, *.lof, *.lot, *.out, *.run.xml, *.fls, *.fdb_latexmk`.
