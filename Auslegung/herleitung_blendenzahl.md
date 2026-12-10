# Herleitung: Blendenzahl eines Lochblendenstapels im Rohr

Dieses Dokument leitet her, wie viele Lochblenden ein Kollimatorrohr auf der NIR-Seite (Port C) braucht, damit die Austrittsblende keine direkt beleuchtete Rohrwand sieht. Umgesetzt ist die Rechnung in `optische_auslegung.py` (`lochblendenstapel`, `blendenzahl_rohr`), geprüft in `tests/test_quelle.py`.

Das Ergebnis vorweg: Bei gleichmäßiger Teilung ist der Stapel dicht ab

$$
n_\mathrm{min} = \left\lceil 2 + \frac{1}{q} \right\rceil,
\qquad
q = \frac{R - r}{a + r}
$$

Blenden, beide äußeren eingerechnet. Die Stapellänge kommt darin nicht vor.

---

## 1. Aufbau und Bezeichnungen

Ein zylindrisches Rohr mit Innenradius $R$ trägt $n$ dünne Lochblenden. Die Achse ist $z$, gemessen von der Austrittsblende am Fenster ($z = 0$) zur Eintrittsblende vor der LED ($z = L$).

```
Fenster                                                         LED
   X ────── Z_1 ────── Z_2 ────── … ────── Z_(n-2) ────── E
 z = 0      z_1        z_2                 z_(n-2)       z = L
 Radius a    r          r                    r           Radius a
```

| Zeichen | Bedeutung |
|---|---|
| $X$, $E$ | Austritts- und Eintrittsblende, beide mit Radius $a$ (halber Strahldurchmesser) |
| $Z_k$ | Zwischenblende $k = 1 \dots n-2$ bei $z_k$, Radius $r = a + s$ mit radialem Spiel $s$ |
| $R$ | Innenradius des Rohrs, $R > r$ |
| $L$ | Abstand von $E$ zu $X$ in Luft |
| $y$ | radiale Koordinate im Längsschnitt durch die Achse |

$E$ und $X$ legen den Strahl fest: Der steilste durchgelassene Strahl läuft von Rand zu Rand unter $\theta = \arctan(2a/L)$. Die Zwischenblenden sollen daran nichts ändern und nur das Licht zurückhalten, das die LED an die Rohrwand wirft.

## 2. Kriterium

In der Streulichtliteratur unterscheidet man Flächen, die die Quelle direkt beleuchtet, von Flächen, die der Empfänger sieht (vgl. Breault & Turner 2012; Fest 2013). Einen Streulichtpfad erster Ordnung gibt es nur über eine Fläche, die beides ist. Übertragen auf das Rohr übernimmt $E$ die Rolle der Quelle und $X$ die des Empfängers:

- Eine Wandstelle $W = (R, z_w)$ ist **beleuchtet**, wenn eine Gerade von einem Punkt in $E$ durch alle Löcher zwischen $E$ und $W$ nach $W$ führt.
- Sie ist **sichtbar**, wenn eine Gerade von einem Punkt in $X$ durch alle Löcher zwischen $X$ und $W$ nach $W$ führt.

**Forderung: Keine Wandstelle darf zugleich beleuchtet und sichtbar sein.**

Eine durchgehende enge Bohrung erfüllt das nie. Sie ist zudem ungünstig, weil auch eine schwarze Wand unter streifendem Einfall stark reflektiert.

## 3. Die Zwischenblenden beschneiden das Nutzbündel nicht

Ein durchgelassener Strahl beginnt in $E$ und endet in $X$, beide Endpunkte liegen also innerhalb des Radius $a$. Eine Kreisscheibe ist konvex, deshalb bleibt die Verbindungsstrecke dazwischen ebenfalls innerhalb von $a$. Zwischenblenden mit $r \ge a$ nehmen dem Nutzbündel also nichts weg. Restaufweitung, Strahldurchmesser und Etendue hängen nur an $a$ und $L$. Das Spiel $s = r - a$ bleibt für Fertigungs- und Justagefehler.

## 4. Schatten hinter einer Blende

Betrachtet wird der Wandabschnitt zwischen Blende $k-1$ auf der Fensterseite und Blende $k$ auf der LED-Seite.

### 4.1 Von der LED aus: der beleuchtete Bereich

Licht, das die Wand in diesem Abschnitt trifft, muss durch das Loch der Blende $k$. Der steilste solche Strahl läuft vom unteren Rand von $E$ bei $(y, z) = (-a, L)$ über den oberen Lochrand bei $(r_k, z_k)$. Seine Steigung in Richtung Fenster ist

$$
m_k = \frac{a + r_k}{L - z_k}.
$$

Hinter dem Lochrand fehlen bis zur Wand noch $R - r_k$ in $y$. Nach dem Strahlensatz trifft der Strahl die Wand also im Abstand

$$
\Delta_k = \frac{R - r_k}{m_k} = \frac{(R - r_k)\,(L - z_k)}{a + r_k}
$$

vor der Blende $k$.

- Ein noch steilerer Strahl müsste $E$ unterhalb von $-a$ passieren und wird dort abgehalten.
- Flachere Strahlen treffen die Wand weiter in Richtung Fenster oder gar nicht.
- Der Strahl passiert auch alle Löcher zwischen $E$ und $Z_k$: Sein $y$ läuft monoton von $-a$ nach $r_k$, bleibt also innerhalb von $\max(a, r_k) \le r$.

Die Zone $[z_k - \Delta_k,\, z_k]$ direkt vor Blende $k$ liegt damit im Schatten. Beleuchtet werden kann höchstens $[z_{k-1},\, z_k - \Delta_k]$. Strahlen, die die Wand im Abschnitt nicht erreichen, landen auf der LED-seitigen Fläche der Blende $k-1$. Diese Fläche zeigt von $X$ weg und ist deshalb nicht sichtbar.

Für $k = E$ ist $\Delta = 0$: Die LED sitzt direkt hinter $E$, deshalb wird hier konservativ unterstellt, dass sie die Wand bis an $E$ heran beleuchtet.

### 4.2 Von der Austrittsblende aus: der sichtbare Bereich

Spiegelbildlich dazu verläuft die steilste Sichtlinie vom unteren Rand von $X$ bei $(-a, 0)$ über den oberen Rand des Lochs $k-1$ bei $(r_{k-1}, z_{k-1})$. Sie erreicht die Wand im Abstand

$$
\Delta'_{k-1} = \frac{(R - r_{k-1})\, z_{k-1}}{a + r_{k-1}}
$$

hinter der Blende $k-1$. Sichtbar ist also höchstens $[z_{k-1} + \Delta'_{k-1},\, z_k]$. Für $k - 1 = X$ ist $\Delta' = 0$: Zwischen $X$ und $Z_1$ ist die ganze Wand sichtbar.

### 4.3 Bedingung je Abschnitt

```
Rohrwand zwischen Blende k-1 (Fensterseite) und Blende k (LED-Seite)

z_(k-1)                                                          z_k
   ├──────── Δ'_(k-1) ───────┤               ├────── Δ_k ────────┤
   │  von X aus verdeckt     │               │  Schatten von E   │
   ├──────────── von E beleuchtet ───────────┤                   │
   │                         ├──────────── von X sichtbar ───────┤

(dargestellt ist der undichte Fall: die beiden Zonen überlappen)
```

Beleuchtete und sichtbare Zone überlappen nicht, wenn $z_k - \Delta_k \le z_{k-1} + \Delta'_{k-1}$ gilt. Die beiden Schatten müssen den Abschnitt also zusammen überdecken:

$$
\rho_k = \frac{\Delta_k + \Delta'_{k-1}}{z_k - z_{k-1}} \;\ge\; 1 .
$$

$\rho_k$ ist die Reserve des Abschnitts. Der Stapel ist dicht, wenn jeder Abschnitt $\rho_k \ge 1$ erfüllt.

### 4.4 Warum der Längsschnitt genügt

Gerechnet wurde in der Ebene durch die Achse. Für windschiefe Strahlen seien $\vec p_1$ ein Punkt in $E$ ($|\vec p_1| \le a$) und $\vec p_2$ ein Punkt im Loch $k$ ($|\vec p_2| \le r_k$). Nach einer weiteren axialen Strecke $t$ in Richtung Fenster hat der Strahl nach der Dreiecksungleichung den Radialabstand

$$
\left| \vec p_2 + (\vec p_2 - \vec p_1)\,\frac{t}{L - z_k} \right|
\;\le\; r_k + (a + r_k)\,\frac{t}{L - z_k}.
$$

Gleichheit gilt nur, wenn $\vec p_1$ und $\vec p_2$ auf entgegengesetzten Enden desselben Durchmessers liegen, also genau für den Strahl aus 4.1. Kein windschiefer Strahl erreicht die Wand früher. Die Schattengrenzen sind damit auch räumlich exakt, und das Kriterium ist innerhalb der Annahmen aus Abschnitt 8 notwendig und hinreichend. Für die Sichtlinien aus 4.2 gilt dasselbe.

## 5. Gleichmäßige Teilung: geschlossene Form

Die Blenden liegen bei $z_k = kL/(n-1)$, also im Abstand $g = L/(n-1)$. Alle Zwischenblenden haben den Radius $r$. Mit dem Schattenmaß

$$
q = \frac{R - r}{a + r}
$$

ergibt sich für jeden Abschnitt dieselbe Reserve:

| Abschnitt | $\Delta_k$ | $\Delta'_{k-1}$ | Summe |
|---|---|---|---|
| erster ($X$ bis $Z_1$) | $q\,(L - g)$ | $0$ | $q\,(L - g)$ |
| mittlerer | $q\,(L - z_k)$ | $q\, z_{k-1}$ | $q\,(L - g)$ |
| letzter ($Z_{n-2}$ bis $E$) | $0$ | $q\, z_{n-2} = q\,(L - g)$ | $q\,(L - g)$ |

Mit $(L - g)/g = n - 2$ folgt

$$
\rho = q\,(n - 2).
$$

Die Bedingung $\rho \ge 1$ liefert $n \ge 2 + 1/q$, und die kleinste ganzzahlige Lösung ist

$$
\boxed{\,n_\mathrm{min} = \left\lceil 2 + \frac{1}{q} \right\rceil\,}
$$

**Die Länge $L$ kürzt sich heraus:** Schattenlängen und Abschnitte wachsen beide linear mit ihr. $L$ bestimmt die Restaufweitung, nicht die Blendenzahl.

### Grenzfälle

- **$n = 2$ (keine Zwischenblende):** $\rho = 0$. Die Austrittsblende sieht beleuchtete Wand.
- **$R \le r$, also $q \le 0$:** Zwischen Loch und Wand gibt es keine Stufe und damit keinen Schatten. Das ist die durchgehende Bohrung, und keine Blendenzahl hilft.
- **$q \ge 1$, also $R \ge a + 2r$:** Eine einzige Zwischenblende genügt, $n_\mathrm{min} = 3$.
- **Einfluss des Spiels:** Mehr Spiel vergrößert $r$, verkleinert damit $q$ und erhöht $n_\mathrm{min}$.

## 6. Zahlenbeispiel

Werte aus `Messkammer_NIR.ipynb`: Strahl $2a = 2{,}5$ mm, Spiel $s = 0{,}25$ mm (also $2r = 3{,}0$ mm), Rohr 6 mm, Restaufweitung $1{,}5°$ im Wasser bzw. $2{,}0°$ in Luft.

- Stapellänge: $L = 2{,}5\ \mathrm{mm} / \tan 2{,}0° = 71{,}6$ mm.
- Mit $n = 6$ liegen die Blenden bei $0 / 14{,}3 / 28{,}6 / 43{,}0 / 57{,}3 / 71{,}6$ mm, die Lochdurchmesser sind $2{,}5 / 3{,}0 / 3{,}0 / 3{,}0 / 3{,}0 / 2{,}5$ mm.
- Rohr 6 mm ($R = 3$ mm): $q = 1{,}5 / 2{,}75 = 0{,}545$, $n_\mathrm{min} = \lceil 3{,}83 \rceil = 4$, Reserve mit 6 Blenden $\rho = 0{,}545 \cdot 4 = 2{,}18$.

| Rohr-Ø | $q$ | $n_\mathrm{min}$ | $\rho$ bei $n = 6$ |
|---|---|---|---|
| 3,5 mm | 0,091 | 13 | 0,36 |
| 4,0 mm | 0,182 | 8 | 0,73 |
| 5,0 mm | 0,364 | 5 | 1,45 |
| 6,0 mm | 0,545 | 4 | 2,18 |
| 8,0 mm | 0,909 | 4 | 3,64 |
| 11,0 mm | 1,455 | 3 | 5,82 |

## 7. Dicke der Blenden

Bisher waren die Blenden unendlich dünn. Eine reale Blende hat ihre **scharfe Kante zur LED**; $z_k$ bezeichnet ab jetzt diese Kante. Zur Fensterseite schließt sich ein zylindrischer **Steg** der Länge $t$ an, danach öffnet eine **Fase** mit dem Halbwinkel $\varphi$ gegen die Achse. Bei einer glatt gebohrten Platte ohne Fase ist $t$ die Plattendicke. Die Dicke wirkt an vier Stellen.

### 7.1 Wirksame Länge

Die äußersten Ebenen des Blendenpaars sind die Kante von $E$ bei $z = L$ und das Stegende von $X$ bei $z = -t$. Ein Strahl, der in beiden Ebenen innerhalb von $a$ liegt, bleibt dazwischen ebenfalls innerhalb von $a$ (Konvexität wie in Abschnitt 3). Die inneren Stegkanten begrenzen also nichts, und das Paar wirkt exakt wie zwei dünne Blenden im Abstand

$$
L_\mathrm{w} = L + t,
\qquad
\theta = \arctan\frac{2a}{L + t},
\qquad
G = G_\mathrm{koax}(a, a, L + t).
$$

Der Winkel wird kleiner, für die Norm ist das unkritisch. Der Durchsatz sinkt ungefähr mit $(L/L_\mathrm{w})^2$.

### 7.2 Die Lochwand als Streulichtquelle

Der Steg ist selbst ein kurzes Rohr. Seine Wand liegt am Lochrand, wird streifend beleuchtet und liegt im direkten Blick der Austrittsblende: Keine andere Blende schattet sie ab, weil sie selbst die Kante ist. Das ist ein Streulichtpfad, den kein Blendenabstand schließt.

Ein Strahl tritt an der scharfen Kante mit $y \le r_k$ in den Steg ein und steigt darin um $t \tan\theta$. Er trifft die Stegwand, wenn er näher als $t \tan\theta$ am Rand eintritt. Mit dem steilsten Strahl aus 4.1, der von $E$ kommend die Blende erreicht,

$$
\tan\theta_k = \frac{a + r_k}{L - z_k},
$$

wird ein **Randstreifen der Breite** $b_k = t \tan\theta_k$ beleuchtet. An der Austrittsblende ist $\theta_X$ der Randstrahlwinkel selbst.

- $b_k$ ist eine Güteangabe, kein Ausschlusskriterium.
- **An $X$ wiegt der Streifen am schwersten:** Was dort streut, geht ohne weitere Blende in die Kammer.
- **An der Zwischenblende nahe $E$ ist er am breitesten**, weil dort die steilsten Strahlen ankommen.
- **An $E$ entfällt er:** Was dort streut, muss noch durch alle Blenden und verhält sich wie weiteres LED-Licht.

### 7.3 Fase

Hinter der Kante laufen die Strahlen höchstens unter $\theta_k$ auseinander. Die Fase bleibt deshalb unbeleuchtet, solange

$$
\varphi > \theta_k \quad \text{für alle Blenden}.
$$

Die Austrittsblende sieht die Fase dann zwar, aber sie ist dunkel. Die flache Seite zur LED wird beleuchtet, zeigt aber von $X$ weg. Ein 90°-Senker ($\varphi = 45°$) reicht bei langen Stapeln weit. Kurze, dichte Stapel können steilere Winkel erreichen: Bei $L = 30$ mm und 10 Blenden kommt der Strahl an der letzten Zwischenblende mit $39{,}5°$ an.

### 7.4 Die Schattenprüfung bleibt gültig

Die Reserve $\rho_k$ aus 4.3 wird weiter mit dünnen Blenden gerechnet. Das ist konservativ:

- Von der LED aus bindet an $Z_k$ das Stegende bei $z_k - t$, weil der Strahl zur Fensterseite hin steigt. Der Schatten $\Delta_k$ beginnt also weiter vorn.
- Von $X$ aus bindet das Stegende von $X$ bei $-t$. Die Sichtlinie wird flacher, und $\Delta'_{k-1}$ wird länger.
- Die Platte belegt selbst ein Stück Wand und verkürzt die Abschnitte.

Auch Streulicht von der Lochwand der Eintrittsblende ändert daran nichts. Es kann höchstens am Stegende von $E$ starten, also um $t$ näher an $X$. Das bindende Stegende jeder Zwischenblende liegt aber ebenfalls um $t$ weiter vorn. Die Schattengrenze verschiebt sich also mit und liegt immer noch mindestens so weit vorn wie im dünnen Modell.

### 7.5 Zahlen für den Stapel aus Abschnitt 6

| Steg $t$ | $L_\mathrm{w}$ | Restaufweitung im Wasser | Durchsatz | breitester Randstreifen | Randstreifen an $X$ |
|---|---|---|---|---|---|
| dünn | 71,6 mm | 1,50° | 100 % | – | – |
| 0,2 mm | 71,8 mm | 1,50° | 99,4 % | 0,038 mm | 0,007 mm |
| 0,5 mm | 72,1 mm | 1,49° | 98,6 % | 0,096 mm | 0,017 mm |
| 1,0 mm | 72,6 mm | 1,48° | 97,3 % | 0,192 mm | 0,035 mm |
| 2,0 mm | 73,6 mm | 1,46° | 94,6 % | 0,384 mm | 0,070 mm |

Der breiteste Streifen liegt an der Zwischenblende bei 57,3 mm, wo der Strahl mit $10{,}9°$ ankommt. Für die Konstruktion folgt daraus: Der Steg sollte höchstens etwa 0,1 bis 0,2 mm lang sein, die Platte selbst darf dicker sein, wenn sie von der Kammerseite angefast ist. Grate an der Kante sind selbst Streulichtquellen und gehören entfernt.

## 8. Annahmen und Grenzen

1. **Nur Streuung erster Ordnung.** Licht, das nach zwei Reflexionen $X$ erreicht, ist nicht erfasst. Dieser Anteil skaliert etwa mit dem Quadrat des Reflexionsgrads der Beschichtung.
2. **Blendendicke** behandelt Abschnitt 7. Die Schattenprüfung selbst rechnet mit dünnen Blenden, das ist konservativ. Die Streuung an der Stegwand wird nur als Breite des Randstreifens angegeben, nicht als Leistung.
3. **Die LED strahlt konservativ in alle Richtungen durch $E$.** Ein begrenzter Abstrahlwinkel verlängert die Schatten nur.
4. **Zylindrisches Rohr mit konstantem Radius.** Bei einem gestuften Rohr rechnet man mit dem engsten Abschnitt.
5. **Koaxiale, exakt zentrierte Blenden.** Versatz und Verkippung deckt das Spiel $s$ ab. Wie genau ein Umlenkspiegel zwischen den Blenden sitzen muss, rechnet `umlenkspiegel`.

## 9. Umsetzung im Code und Prüfung

- `lochblendenstapel(laenge, n_blenden, d_strahl, d_rohr, spiel)` verteilt die Blenden gleichmäßig. Die Funktion rechnet $\rho_k$ je Abschnitt nach 4.3 und prüft die Restaufweitung gegen ISO 7027-1, 5.3.1.1 b).
- `blendenzahl_rohr(d_rohr, d_strahl, spiel)` liefert $q$ und $n_\mathrm{min}$, auch für ganze Arrays von Rohrdurchmessern. Vor dem Aufrunden wird ein winziger Betrag abgezogen, damit ein ganzzahliges $1/q$ nicht durch Rundung eine Blende zu viel ergibt.
- `t_steg` und `fasenwinkel` in `lochblendenstapel` rechnen Abschnitt 7: wirksame Länge, steilster Strahl $\theta_k$ und Randstreifen $b_k$ je Blende sowie die Prüfung der Fase (`ok_fase`).
- **Unabhängige Gegenprobe:** `_wandkonflikte` in `tests/test_quelle.py` tastet die Rohrwand im Längsschnitt ab. Für jede Wandstelle prüft sie direkt, ob eine Gerade von $E$ und eine von $X$ sie durch alle Löcher erreicht. Das Ergebnis stimmt mit dem Kriterium aus 4.3 überein. Mit durchgehend 1 mm dicken Bohrungen und Startpunkten auch am Stegende von $E$ findet sie ebenfalls keinen Konflikt (7.4).
- Weitere Tests prüfen die Reserve $q\,(n-2)$ für mehrere $n$, die Unabhängigkeit von $L$ und die Grenzfälle.

## Quellen

**Prinzip:** beleuchtete und sichtbare Flächen, Streulichtpfade.

- Breault, R. P.; Turner, M. (2012): *Optical Design and Stray Light Concepts and Principles*. In: Springer Handbook of Lasers and Optics. Berlin, Heidelberg: Springer, S. 427–445. doi:[10.1007/978-3-642-19409-2_7](https://doi.org/10.1007/978-3-642-19409-2_7)
- Fest, E. (2013): *Stray Light Analysis and Control*. Bellingham: SPIE Press. doi:[10.1117/3.1000980](https://doi.org/10.1117/3.1000980)

**Konstruktion:** Anordnung von Blenden in einem Rohr.

- Freniere, E. R. (1981): *First-Order Design of Optical Baffles*. Proc. SPIE 0257, S. 19–28. doi:[10.1117/12.959598](https://doi.org/10.1117/12.959598)
- Leinert, C.; Klüppelberg, D. (1974): *Stray Light Suppression in Optical Space Experiments*. Applied Optics 13(3), S. 556. doi:[10.1364/AO.13.000556](https://doi.org/10.1364/AO.13.000556)

**Norm:**

- ISO 7027-1:2016: *Water quality — Determination of turbidity — Part 1: Quantitative methods*, Abschnitt 5.3.1.1.

Die geschlossene Form in Abschnitt 5 und das Argument in 4.4 sind eine eigene Herleitung für den hier vorliegenden Sonderfall: gleich große äußere Blenden, gleich große Zwischenblenden, zylindrisches Rohr, gleichmäßige Teilung. In der Literatur werden die Blendenlagen üblicherweise Schritt für Schritt geometrisch konstruiert.
