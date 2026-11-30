"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange); eine Instanz wird in allen Ansichten mit demselben Ausschnitt gezeichnet."""

import numpy as np
import plotly.graph_objects as go

import ptw_constants as C
import ptw_gegner as G

GITTER = 110
ENTFERNT_FARBE = "rgba(110,110,110,0.9)"


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.05, yanchor="top"),
                      plot_bgcolor="rgba(0,0,0,0)", separators=",.")
    return lock_axes(fig)


def ausschnitt(daten) -> tuple[float, float, float, float]:
    """Quadratischer Ausschnitt um alle Trainingspunkte, mit Rand; hängt nur an der Instanz."""
    lo, hi = daten.x.min(axis=0), daten.x.max(axis=0)
    mitte = (lo + hi) / 2
    halb = float((hi - lo).max()) / 2 + 0.05
    return float(mitte[0] - halb), float(mitte[0] + halb), float(mitte[1] - halb), float(mitte[1] + halb)


def gitter(bereich, n: int = GITTER):
    x0, x1, y0, y1 = bereich
    xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
    gx, gy = np.meshgrid(xs, ys)
    return xs, ys, np.column_stack([gx.ravel(), gy.ravel()])


def gebiete_prototypen(bereich, xp, yp) -> np.ndarray:
    """Entscheidungsgebiete des nächsten Prototyps auf dem Gitter (0 oder 1)."""
    _, _, punkte = gitter(bereich)
    return G.naechster_prototyp(xp, yp, punkte).reshape(GITTER, GITTER)


def gebiete_knn(bereich, x, y, k: int) -> np.ndarray:
    _, _, punkte = gitter(bereich)
    return G.knn(x, y, punkte, k).reshape(GITTER, GITTER)


def build_karte(daten, gebiete, xp=None, yp=None, radius=None, offen=(), entfernt=None, kippt=None, protoname="Prototyp",
                symbol="diamond", height=430):
    """Trainingspunkte, Entscheidungsgebiete, Prototypen (mit Kreisen im Radius, falls angegeben), offene und gestrichene Punkte."""
    bereich = ausschnitt(daten)
    xs, ys, _ = gitter(bereich)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=xs, y=ys, z=gebiete, zmin=0, zmax=1, showscale=False, hoverinfo="skip",
                             colorscale=[[0.0, C.FLAECHEN[0]], [0.5, C.FLAECHEN[0]], [0.5, C.FLAECHEN[1]], [1.0, C.FLAECHEN[1]]]))
    if kippt is not None and kippt.any():
        z = np.where(kippt, 1.0, np.nan)
        fig.add_trace(go.Heatmap(x=xs, y=ys, z=z, zmin=0, zmax=1, showscale=False, hoverinfo="skip",
                                 colorscale=[[0.0, "rgba(123,45,142,0.55)"], [1.0, "rgba(123,45,142,0.55)"]]))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Einordnung kippt",
                                 marker=dict(symbol="square", size=11, color="rgba(123,45,142,0.55)")))
    weg = np.zeros(len(daten.y), dtype=bool) if entfernt is None else entfernt
    for klasse in (0, 1):
        wahl = (daten.y == klasse) & ~weg
        fig.add_trace(go.Scatter(x=daten.x[wahl, 0], y=daten.x[wahl, 1], mode="markers", name=f"Training, Label {C.KLASSEN[klasse]}",
                                 marker=dict(size=6, color=C.FARBEN[klasse]), hovertemplate="%{x:.3f} | %{y:.3f}<extra></extra>"))
    if weg.any():
        fig.add_trace(go.Scatter(x=daten.x[weg, 0], y=daten.x[weg, 1], mode="markers", name="gestrichen (Bereinigung)",
                                 marker=dict(symbol="x-thin", size=8, line=dict(width=1.6, color=ENTFERNT_FARBE)),
                                 hovertemplate="gestrichen<extra></extra>"))
    if len(offen):
        idx = np.asarray(offen, dtype=int)
        fig.add_trace(go.Scatter(x=daten.x[idx, 0], y=daten.x[idx, 1], mode="markers", name="nicht gedeckt (offen)",
                                 marker=dict(symbol="circle-open", size=11, line=dict(width=1.5), color="rgba(40,40,40,0.9)"), hoverinfo="skip"))
    if xp is not None and len(xp):
        if radius is not None:                                             # alle Kreise auf einmal: einzelnes add_shape ist langsam
            fig.update_layout(shapes=[dict(type="circle", xref="x", yref="y", x0=a - radius, x1=a + radius, y0=b - radius, y1=b + radius,
                                           line=dict(color=C.FARBEN[int(klasse)], width=1.2), opacity=0.75) for (a, b), klasse in zip(xp, yp)])
        for klasse in (0, 1):
            wahl = np.asarray(yp) == klasse
            if not wahl.any():
                continue
            fig.add_trace(go.Scatter(x=xp[wahl, 0], y=xp[wahl, 1], mode="markers", name=f"{protoname}, Klasse {C.KLASSEN[klasse]}",
                                     marker=dict(symbol=symbol, size=13, color=C.FARBEN[klasse], line=dict(width=1.8, color="black")),
                                     hovertemplate=f"{protoname}: %{{x:.3f}} | %{{y:.3f}}<extra></extra>"))
    fig.update_xaxes(range=None, showgrid=False, zeroline=False, showticklabels=False, constrain="domain")
    fig.update_yaxes(scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False, showticklabels=False, constrain="domain")
    return _base(fig, height)


def build_hist_diff(differenzen, aktuell: float | None = None):
    """Verteilung der gepaarten Differenzen (Überdeckung minus Gegner) über die Messinstanzen; Linie bei 0 und bei dieser Instanz."""
    fig = go.Figure(go.Histogram(x=[round(float(d), 2) for d in differenzen], xbins=dict(size=0.5), marker_color="#4c78a8",
                                 name="Instanzen", hovertemplate="%{x}: %{y} Instanzen<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="black", width=1.5))
    if aktuell is not None:
        fig.add_vline(x=aktuell, line=dict(color=C.FARBE_KIPPT, width=2, dash="dash"))
    fig.update_xaxes(title_text="Überdeckung minus Gegner (Fehlerpunkte; unter 0: Überdeckung besser)")
    fig.update_yaxes(title_text="Instanzen")
    fig.update_layout(showlegend=False)
    return _base(fig, 300)


def build_hist_fehler(fehler, zentral: float):
    """Testfehler der gezogenen gleich guten Lösungen; gestrichelt die zentralste."""
    fig = go.Figure(go.Histogram(x=[round(float(f), 2) for f in fehler], xbins=dict(size=0.25), marker_color="#4c78a8",
                                 hovertemplate="%{x} %: %{y} Ziehungen<extra></extra>"))
    fig.add_vline(x=zentral, line=dict(color=C.FARBE_KIPPT, width=2, dash="dash"))
    fig.update_xaxes(title_text="Testfehler in % (gestrichelt: zentralste Lösung)")
    fig.update_yaxes(title_text="Ziehungen")
    fig.update_layout(showlegend=False)
    return _base(fig, 280)
