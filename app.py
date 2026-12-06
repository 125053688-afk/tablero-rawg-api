"""Tablero interactivo de análisis de videojuegos consumiendo la API de RAWG."""

from __future__ import annotations

import altair as alt
import pandas as pd
import requests
import streamlit as st

# Paleta oficial del curso
COLOR_CONTEXTO = "#B9C3D1"
COLOR_DESTACADO = "#1C4C9A"
PALETA_CATEGORIAS = ["#1C4C9A", "#E69F00", "#56B4E9", "#009E73", "#0072B2"]

RAWG_GAMES_URL = "https://api.rawg.io/api/games"
TOKENS_INVALIDOS = {"", "AQUI_VA_TU_TOKEN", "el-token-de-verdad"}


class RawgAPIError(Exception):
    """Error controlado al consultar o procesar datos de la API de RAWG."""


def obtener_token_seguro() -> str:
    """Lee el token desde st.secrets sin provocar errores fatales si falta."""
    try:
        token = st.secrets["mi_token"]
    except Exception:
        st.error(
            "No se encontró el token `mi_token` en la configuración de secretos. "
            "En local, créalo en `.streamlit/secrets.toml` (usa `secrets.toml.ejemplo` como guía). "
            "En Streamlit Cloud, agrégalo en **Settings → Secrets**."
        )
        st.stop()

    if not isinstance(token, str) or token.strip() in TOKENS_INVALIDOS:
        st.warning(
            "El valor de `mi_token` aún no está configurado con tu llave real de RAWG. "
            "Genera una llave gratuita en rawg.io/apidocs y colócala en `.streamlit/secrets.toml` "
            "(en local) o en **Settings → Secrets** (en Streamlit Cloud)."
        )
        st.stop()

    return token.strip()


def _normalizar_generos(df: pd.DataFrame, max_grupos: int = 8) -> pd.DataFrame:
    """Agrupa géneros poco frecuentes en 'Otros' para mantener entre 3 y 12 grupos."""
    conteo = df["genero"].value_counts()
    if len(conteo) <= max_grupos:
        return df

    principales = set(conteo.head(max_grupos - 1).index)
    df = df.copy()
    df["genero"] = df["genero"].where(df["genero"].isin(principales), "Otros")
    return df


@st.cache_data(ttl=3600, show_spinner="Consultando catálogo de videojuegos en RAWG API...")
def cargar_datos_rawg(token: str, paginas: int = 8) -> pd.DataFrame:
    """Descarga, limpia y estructura registros de videojuegos desde RAWG API."""
    registros: list[dict] = []

    for pagina in range(1, paginas + 1):
        params = {
            "key": token,
            "page": pagina,
            "page_size": 40,
            "dates": "2005-01-01,2025-12-31",
            "metacritic": "1,100",
            "ordering": "-ratings_count",
        }
        try:
            respuesta = requests.get(RAWG_GAMES_URL, params=params, timeout=15)
        except requests.exceptions.Timeout as exc:
            raise RawgAPIError(
                "La API de RAWG tardó demasiado en responder. Intenta recargar en unos momentos."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise RawgAPIError(
                f"No fue posible conectar con RAWG API ({exc}). Verifica tu conexión a internet."
            ) from exc

        if respuesta.status_code in (401, 403):
            raise RawgAPIError(
                "La API de RAWG rechazó el token configurado (HTTP "
                f"{respuesta.status_code}). Verifica que `mi_token` sea válido."
            )
        if respuesta.status_code == 429:
            raise RawgAPIError(
                "Se alcanzó temporalmente el límite de peticiones de RAWG API (HTTP 429). "
                "Espera un momento antes de volver a consultar."
            )
        if respuesta.status_code != 200:
            raise RawgAPIError(
                f"La API de RAWG devolvió un estado inesperado (HTTP {respuesta.status_code})."
            )

        try:
            payload = respuesta.json()
        except ValueError as exc:
            raise RawgAPIError("La respuesta de RAWG API no contiene JSON válido.") from exc

        resultados = payload.get("results") or []
        for juego in resultados:
            generos = juego.get("genres") or []
            genero_principal = generos[0].get("name") if generos else None
            registros.append(
                {
                    "id": juego.get("id"),
                    "nombre": juego.get("name"),
                    "fecha_lanzamiento": juego.get("released"),
                    "rating": juego.get("rating"),
                    "metacritic": juego.get("metacritic"),
                    "playtime": juego.get("playtime"),
                    "ratings_count": juego.get("ratings_count"),
                    "genero": genero_principal,
                }
            )

        if not payload.get("next"):
            break

    if not registros:
        raise RawgAPIError("La API de RAWG no devolvió registros para los parámetros solicitados.")

    df = pd.DataFrame(registros).drop_duplicates(subset=["id"])
    df["fecha_lanzamiento"] = pd.to_datetime(df["fecha_lanzamiento"], errors="coerce")
    for col in ("rating", "metacritic", "playtime", "ratings_count"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["nombre", "fecha_lanzamiento", "rating", "metacritic", "playtime", "genero"]
    )
    df = df[(df["rating"] > 0) & (df["metacritic"] > 0) & (df["playtime"] >= 0)].copy()

    if df.empty:
        raise RawgAPIError("No quedaron registros válidos después de limpiar los datos de la API.")

    df["anio"] = df["fecha_lanzamiento"].dt.year.astype(int)
    df = _normalizar_generos(df, max_grupos=8)
    return df.reset_index(drop=True)


def construir_grafica_distribucion(df: pd.DataFrame) -> alt.Chart:
    """Gráfica 1 (Distribución): histograma del puntaje Metacritic con mediana y casos extremos."""
    q25 = df["metacritic"].quantile(0.25)
    mediana = df["metacritic"].median()
    q75 = df["metacritic"].quantile(0.75)
    iqr = q75 - q25
    extremos = df[(df["metacritic"] < q25 - 1.5 * iqr) | (df["metacritic"] > q75 + 1.5 * iqr)]

    if len(extremos) > 0:
        titulo = (
            f"El 50% central se ubica entre {q25:.0f} y {q75:.0f} pts "
            f"(mediana: {mediana:.0f} pts; {len(extremos)} casos extremos)"
        )
    else:
        titulo = (
            f"El 50% central se concentra entre {q25:.0f} y {q75:.0f} pts "
            f"en Metacritic (mediana: {mediana:.0f} pts)"
        )

    barras = (
        alt.Chart(df)
        .mark_bar(color=COLOR_CONTEXTO, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X(
                "metacritic:Q",
                bin=alt.Bin(step=5),
                title="Puntaje Metacritic (puntos, 0–100)",
            ),
            y=alt.Y("count():Q", title="Cantidad de videojuegos (títulos)"),
            tooltip=[
                alt.Tooltip("metacritic:Q", bin=alt.Bin(step=5), title="Rango Metacritic (pts)"),
                alt.Tooltip("count():Q", title="Cantidad de juegos"),
            ],
        )
    )

    df_med = pd.DataFrame({"mediana": [mediana], "etiqueta": [f"Mediana: {mediana:.0f} pts"]})
    linea_mediana = (
        alt.Chart(df_med)
        .mark_rule(color=COLOR_DESTACADO, strokeWidth=2.5)
        .encode(
            x=alt.X("mediana:Q"),
            tooltip=[alt.Tooltip("etiqueta:N", title="Referencia")],
        )
    )

    return (
        (barras + linea_mediana)
        .properties(title=titulo, height=340)
        .configure_title(fontSize=14, anchor="start")
    )


def construir_grafica_comparacion(df: pd.DataFrame) -> alt.Chart:
    """Gráfica 2 (Comparación): puntaje Metacritic promedio por género destacando al líder."""
    resumen = (
        df.groupby("genero", as_index=False)
        .agg(meta_prom=("metacritic", "mean"), n_juegos=("id", "count"))
        .sort_values("meta_prom", ascending=False)
        .reset_index(drop=True)
    )
    lider = resumen.iloc[0]
    ultimo = resumen.iloc[-1]

    if len(resumen) > 1:
        brecha = lider["meta_prom"] - ultimo["meta_prom"]
        titulo = (
            f"{lider['genero']} lidera con {lider['meta_prom']:.1f} pts promedio "
            f"(+{brecha:.1f} pts sobre {ultimo['genero']})"
        )
    else:
        titulo = (
            f"{lider['genero']} promedia {lider['meta_prom']:.1f} pts en "
            f"{int(lider['n_juegos'])} videojuegos"
        )

    resumen["destacado"] = resumen["genero"] == lider["genero"]
    orden_generos = resumen["genero"].tolist()

    barras = (
        alt.Chart(resumen)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
        .encode(
            x=alt.X(
                "meta_prom:Q",
                title="Puntaje Metacritic promedio (puntos, 0–100)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            y=alt.Y(
                "genero:N",
                sort=orden_generos,
                title="Género principal (categoría)",
            ),
            color=alt.Color(
                "destacado:N",
                scale=alt.Scale(domain=[True, False], range=[COLOR_DESTACADO, COLOR_CONTEXTO]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("genero:N", title="Género"),
                alt.Tooltip("meta_prom:Q", title="Metacritic promedio (pts)", format=".1f"),
                alt.Tooltip("n_juegos:Q", title="Videojuegos"),
            ],
        )
    )

    etiquetas = (
        alt.Chart(resumen)
        .mark_text(align="left", dx=5, fontSize=11, color="#94A3B8")
        .encode(
            x=alt.X("meta_prom:Q"),
            y=alt.Y("genero:N", sort=orden_generos),
            text=alt.Text("meta_prom:Q", format=".1f"),
        )
    )

    return (
        (barras + etiquetas)
        .properties(title=titulo, height=340)
        .configure_title(fontSize=14, anchor="start")
    )


def construir_grafica_relacion(df: pd.DataFrame) -> alt.Chart:
    """Gráfica 3 (Relación): correlación entre puntaje Metacritic y calificación de usuarios."""
    df_rel = df.copy()
    puede_correlacionar = (
        len(df_rel) >= 2
        and df_rel["metacritic"].nunique() > 1
        and df_rel["rating"].nunique() > 1
    )
    corr = df_rel["metacritic"].corr(df_rel["rating"]) if puede_correlacionar else float("nan")
    if pd.isna(corr):
        titulo = "Relación entre puntaje de crítica y calificación de usuarios"
    elif corr >= 0.45:
        titulo = (
            f"Crítica y usuarios se mueven juntos: a mayor Metacritic sube la nota (r = {corr:.2f})"
        )
    elif corr >= 0.15:
        titulo = (
            f"Relación positiva moderada entre Metacritic y usuarios (r = {corr:.2f})"
        )
    elif corr > -0.15:
        titulo = (
            f"La nota de usuarios varía casi independiente de Metacritic (r = {corr:.2f})"
        )
    else:
        titulo = (
            f"Divergencia entre puntaje Metacritic y calificación de usuarios (r = {corr:.2f})"
        )

    # Máximo 4 géneros con color distintivo de la paleta + 'Otros' en gris contexto
    top_generos = df_rel["genero"].value_counts().head(4).index.tolist()
    df_rel["grupo_color"] = df_rel["genero"].where(df_rel["genero"].isin(top_generos), "Otros")

    dominio_color = top_generos + (["Otros"] if "Otros" in df_rel["grupo_color"].values else [])
    rango_color = PALETA_CATEGORIAS[: len(top_generos)] + (
        [COLOR_CONTEXTO] if "Otros" in dominio_color else []
    )

    meta_min = max(0, int(df_rel["metacritic"].min()) - 3)
    rat_min = max(0.0, float(df_rel["rating"].min()) - 0.2)

    puntos = (
        alt.Chart(df_rel)
        .mark_circle(size=55, opacity=0.72)
        .encode(
            x=alt.X(
                "metacritic:Q",
                title="Puntaje Metacritic (puntos, 0–100)",
                scale=alt.Scale(domain=[meta_min, 100]),
            ),
            y=alt.Y(
                "rating:Q",
                title="Calificación de usuarios (estrellas, 0–5)",
                scale=alt.Scale(domain=[rat_min, 5.0]),
            ),
            color=alt.Color(
                "grupo_color:N",
                title="Género destacado",
                scale=alt.Scale(domain=dominio_color, range=rango_color),
            ),
            tooltip=[
                alt.Tooltip("nombre:N", title="Videojuego"),
                alt.Tooltip("genero:N", title="Género"),
                alt.Tooltip("metacritic:Q", title="Metacritic (pts)"),
                alt.Tooltip("rating:Q", title="Usuarios (0–5)", format=".2f"),
                alt.Tooltip("playtime:Q", title="Tiempo de juego (hrs)"),
            ],
        )
    )

    capa_final: alt.Chart | alt.LayerChart = puntos
    if puede_correlacionar:
        tendencia = (
            alt.Chart(df_rel)
            .transform_regression("metacritic", "rating")
            .mark_line(color=COLOR_DESTACADO, strokeWidth=2.5, strokeDash=[6, 4])
            .encode(x="metacritic:Q", y="rating:Q")
        )
        capa_final = puntos + tendencia

    return (
        capa_final
        .properties(title=titulo, height=360)
        .configure_title(fontSize=14, anchor="start")
    )


def construir_grafica_evolucion(df: pd.DataFrame) -> alt.Chart:
    """Gráfica 4 (Evolución): cambio anual del puntaje Metacritic promedio."""
    anual = (
        df.groupby("anio", as_index=False)
        .agg(meta_prom=("metacritic", "mean"), n_juegos=("id", "count"))
        .sort_values("anio")
    )
    promedio_periodo = df["metacritic"].mean()

    if len(anual) >= 2:
        inicio = anual.iloc[0]
        fin = anual.iloc[-1]
        pico = anual.loc[anual["meta_prom"].idxmax()]
        titulo = (
            f"El promedio pasó de {inicio['meta_prom']:.1f} ({int(inicio['anio'])}) "
            f"a {fin['meta_prom']:.1f} pts ({int(fin['anio'])}), con pico en {int(pico['anio'])}"
        )
    else:
        unico = anual.iloc[0]
        titulo = (
            f"En {int(unico['anio'])} el puntaje Metacritic promedio fue de "
            f"{unico['meta_prom']:.1f} pts"
        )

    y_min = max(0, float(anual["meta_prom"].min()) - 4)
    y_max = min(100, float(anual["meta_prom"].max()) + 4)

    referencia = (
        alt.Chart(pd.DataFrame({"prom": [promedio_periodo]}))
        .mark_rule(color=COLOR_CONTEXTO, strokeDash=[5, 5], strokeWidth=2)
        .encode(y="prom:Q")
    )

    linea = (
        alt.Chart(anual)
        .mark_line(color=COLOR_DESTACADO, strokeWidth=2.5)
        .encode(
            x=alt.X(
                "anio:Q",
                title="Año de lanzamiento (año)",
                axis=alt.Axis(format="d", tickMinStep=1),
            ),
            y=alt.Y(
                "meta_prom:Q",
                title="Puntaje Metacritic promedio (puntos, 0–100)",
                scale=alt.Scale(domain=[y_min, y_max]),
            ),
        )
    )

    puntos = (
        alt.Chart(anual)
        .mark_circle(color=COLOR_DESTACADO, size=70)
        .encode(
            x="anio:Q",
            y="meta_prom:Q",
            tooltip=[
                alt.Tooltip("anio:Q", title="Año", format="d"),
                alt.Tooltip("meta_prom:Q", title="Metacritic promedio (pts)", format=".1f"),
                alt.Tooltip("n_juegos:Q", title="Títulos en el año"),
            ],
        )
    )

    return (
        (referencia + linea + puntos)
        .properties(title=titulo, height=360)
        .configure_title(fontSize=14, anchor="start")
    )


def main() -> None:
    """Punto de entrada principal del tablero en Streamlit."""
    st.set_page_config(
        page_title="Análisis de Videojuegos · RAWG API",
        page_icon="🎮",
        layout="wide",
    )

    st.title("Panorama de videojuegos mejor valorados (RAWG API)")
    st.caption(
        "Fuente: RAWG Video Games Database API (`api.rawg.io/api/games`) · "
        "Catálogo de títulos con puntuación Metacritic y reseñas de usuarios (2005–2025)."
    )

    token = obtener_token_seguro()

    try:
        df = cargar_datos_rawg(token)
    except RawgAPIError as exc:
        st.error(str(exc))
        st.stop()
    except Exception:
        st.error("Ocurrió un error inesperado al procesar la información de la API.")
        st.stop()

    # --- Controles en la barra lateral ---
    st.sidebar.header("Filtros del tablero")

    fecha_min = df["fecha_lanzamiento"].min().date()
    fecha_max = df["fecha_lanzamiento"].max().date()
    rango_fechas = st.sidebar.date_input(
        "Rango de fechas de lanzamiento",
        value=(fecha_min, fecha_max),
        min_value=fecha_min,
        max_value=fecha_max,
    )

    if not (isinstance(rango_fechas, tuple) and len(rango_fechas) == 2):
        st.info("Selecciona tanto la fecha inicial como la fecha final en la barra lateral.")
        st.stop()

    fecha_inicio, fecha_fin = rango_fechas
    if fecha_inicio > fecha_fin:
        st.warning("La fecha inicial no puede ser posterior a la fecha final.")
        st.stop()

    generos_disponibles = sorted(df["genero"].unique().tolist())
    generos_sel = st.sidebar.multiselect(
        "Géneros principales",
        options=generos_disponibles,
        default=generos_disponibles,
    )

    meta_min_global = int(df["metacritic"].min())
    meta_max_global = int(df["metacritic"].max())
    metacritic_min = st.sidebar.slider(
        "Puntaje Metacritic mínimo (pts)",
        min_value=meta_min_global,
        max_value=meta_max_global,
        value=meta_min_global,
        step=1,
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Registros cargados desde la API (limpios): **{len(df):,}** videojuegos "
        f"en **{len(generos_disponibles)}** géneros."
    )

    # --- Aplicar filtros ---
    mascara = (
        (df["fecha_lanzamiento"].dt.date >= fecha_inicio)
        & (df["fecha_lanzamiento"].dt.date <= fecha_fin)
        & (df["genero"].isin(generos_sel))
        & (df["metacritic"] >= metacritic_min)
    )
    df_filtrado = df.loc[mascara].copy()

    if df_filtrado.empty:
        st.warning(
            "No hay videojuegos que coincidan con los filtros seleccionados. "
            "Amplía el rango de fechas, incluye más géneros o reduce el puntaje mínimo."
        )
        st.stop()

    # --- Indicadores superiores (st.metric) ---
    meta_global = df["metacritic"].mean()
    rat_global = df["rating"].mean()
    play_global = df["playtime"].median()

    meta_actual = df_filtrado["metacritic"].mean()
    rat_actual = df_filtrado["rating"].mean()
    play_actual = df_filtrado["playtime"].median()
    pct_catalogo = len(df_filtrado) / len(df) * 100

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric(
        "Videojuegos visibles",
        f"{len(df_filtrado):,}",
        f"{pct_catalogo:.1f}% del catálogo",
        delta_color="off",
    )
    col_m2.metric(
        "Metacritic promedio",
        f"{meta_actual:.1f} pts",
        f"{meta_actual - meta_global:+.1f} pts vs catálogo",
    )
    col_m3.metric(
        "Calificación de usuarios",
        f"{rat_actual:.2f} / 5",
        f"{rat_actual - rat_global:+.2f} vs catálogo",
    )
    col_m4.metric(
        "Tiempo de juego mediano",
        f"{play_actual:.1f} hrs",
        f"{play_actual - play_global:+.1f} hrs vs catálogo",
    )

    st.markdown("---")

    # --- Cuatro gráficas cubriendo los 4 tipos de pregunta ---
    fila1_col1, fila1_col2 = st.columns(2)
    with fila1_col1:
        st.altair_chart(construir_grafica_distribucion(df_filtrado), use_container_width=True)
    with fila1_col2:
        st.altair_chart(construir_grafica_comparacion(df_filtrado), use_container_width=True)

    fila2_col1, fila2_col2 = st.columns(2)
    with fila2_col1:
        st.altair_chart(construir_grafica_relacion(df_filtrado), use_container_width=True)
    with fila2_col2:
        st.altair_chart(construir_grafica_evolucion(df_filtrado), use_container_width=True)

    with st.expander("Ver muestra de registros filtrados"):
        st.dataframe(
            df_filtrado[
                ["nombre", "genero", "fecha_lanzamiento", "metacritic", "rating", "playtime"]
            ]
            .sort_values("metacritic", ascending=False)
            .head(50),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
