"""Build the two Excel workbooks (Spanish) from data/raw and outputs/:
excel/90_Teoria_Volatilidad_GARCH_Ridge.xlsx  - heterocedasticidad condicional, GARCH(1,1), persistencia y vida media, máxima verosimilitud, Ridge y Lasso, validación cruzada en series de tiempo, QLIKE, Mincer-Zarnowitz, Diebold-Mariano y volatility targeting; trampas, traductor y funciones
excel/90_Esqueleto_GARCH_VolTarget.xlsx       - GARCH(1,1) a mano con su log-verosimilitud (lista para Solver), pronóstico a 5 días, Ridge con MINVERSA/MMULT, estrategia de volatility targeting y ejercicios
Formulas are stored in Excel's internal (English) form; Excel in Spanish shows them as MINVERSA, MMULT, ESTIMACION.LINEAL, etc., with ';'.
"""
import datetime
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
XL = ROOT / "excel"
F = "Arial"
BLUE, BLACK, GREEN, WHITE = "0000FF", "000000", "008000", "FFFFFF"
YELLOW = PatternFill("solid", fgColor="FFFF00")
HEAD = PatternFill("solid", fgColor="1F2430")
SOFT = PatternFill("solid", fgColor="EEF4F6")
THIN = Border(bottom=Side(style="thin", color="D0D5DD"))
SRC = "Fuente: Yahoo Finance: S&P 500 (^GSPC), SPY, VIX y letras del Tesoro (^IRX), diario."


def font(cell, color=BLACK, bold=False, size=10, italic=False):
    cell.font = Font(name=F, color=color, bold=bold, size=size, italic=italic)


def title(ws, text, sub=None):
    ws["A1"] = text
    font(ws["A1"], bold=True, size=14)
    if sub:
        ws["A2"] = sub
        font(ws["A2"], color="5B6475", italic=True)


def header(ws, row, labels, col=1):
    for j, t in enumerate(labels):
        c = ws.cell(row=row, column=col + j, value=t)
        c.fill = HEAD
        font(c, WHITE, bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="center")


def put(ws, ref, v, color=BLACK, fmt=None, bold=False, fill=None, wrap=False):
    c = ws[ref]
    c.value = v
    font(c, color, bold)
    if fmt:
        c.number_format = fmt
    if fill:
        c.fill = fill
    if wrap:
        c.alignment = Alignment(wrap_text=True, vertical="top")
    return c


def widths(ws, w):
    for i, x in enumerate(w, 1):
        ws.column_dimensions[get_column_letter(i)].width = x


def rows(ws, start, data, wrap=True, fmts=None):
    for i, r in enumerate(data):
        for j, v in enumerate(r):
            c = ws.cell(row=start + i, column=1 + j, value=v)
            font(c)
            c.alignment = Alignment(wrap_text=wrap, vertical="top")
            c.border = THIN
            if fmts and fmts[j]:
                c.number_format = fmts[j]


import math  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from openpyxl.worksheet.formula import ArrayFormula  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import garch_excel as G  # noqa: E402
from data import load  # noqa: E402

N = 1000
R0 = 6
RIDGE = ["lrv1", "lrv5", "lrv22", "lvix"]
RIDGE_ES = ["ln r² hoy", "ln media r² 5 días", "ln media r² 22 días", "ln VIX² diario"]
LAMBDA = 50.0


def styled_header(ws, r):
    for c in ws[r]:
        if c.value is not None:
            c.fill = HEAD
            font(c, WHITE, bold=True)


def window():
    f = load()
    w = f.dropna(subset=["y"]).iloc[-N:].copy()
    w["r_pct"] = w["r"] * 100
    return w


def garch_params(w):
    return G.fit(w["r_pct"].values)


def esqueleto(m):
    w = window()
    (om, al, be), ll = garch_params(w)
    last = R0 + N - 1
    wb = Workbook()
    ws = wb.active
    ws.title = "Leeme"
    title(ws, "Proyecto 90 · Esqueleto: GARCH(1,1), Ridge y volatility targeting", f"Últimos {N} días hábiles del S&P 500. Fórmulas nativas; los parámetros amarillos se pueden cambiar o reestimar con Solver.")
    rows(ws, 4, [
        ["Convención", "Significado"],
        ["Texto azul", "Dato o parámetro"],
        ["Texto negro", "Fórmula"],
        ["Texto verde", "Viene de otra hoja"],
        ["Fondo amarillo", "Celda para experimentar: ω, α, β, λ de Ridge, volatilidad objetivo, apalancamiento, costo"],
        ["Hojas", "Datos → GARCH (σ²_t, log-verosimilitud, pronóstico) → Ridge (MCO vs Ridge con matrices) → VolTarget (pesos y capital) → Ejercicios"],
        ["Solver", "Datos > Solver: Establecer objetivo GARCH!$B$12 (ln L) → Máx; Cambiando GARCH!$B$4:$B$6; restricciones ω ≥ 0,000001, α ≥ 0, β ≥ 0, B9 (α + β) ≤ 0,9999; método GRG no lineal. Los valores iniciales ya son el óptimo que encontró Python."],
        ["Unidades", "Retornos en porcentaje (1 = 1%). σ² en %² por día; para anualizar la volatilidad: √(252·σ²)."],
        ["Fuente", SRC + " En Python el GARCH usa errores t de Student y se reestima cada 21 días; aquí, para enseñar, es normal y sobre una sola ventana."],
    ])
    styled_header(ws, 4)
    font(ws["B5"], BLUE)
    font(ws["B7"], GREEN)
    ws["B8"].fill = YELLOW
    widths(ws, [16, 120])

    ws = wb.create_sheet("Datos")
    title(ws, f"S&P 500, SPY, letras del Tesoro y variables de volatilidad, últimos {N} días", SRC)
    header(ws, 5, ["Fecha", "Retorno S&P 500 (%)", "Retorno SPY", "Tasa libre diaria"] + RIDGE_ES + ["y = ln media r² próximos 5 días"])
    for i, (dt, row) in enumerate(w.iterrows()):
        r = R0 + i
        put(ws, f"A{r}", dt.date(), BLUE, "yyyy-mm-dd")
        put(ws, f"B{r}", float(row["r_pct"]), BLUE, "0.000")
        put(ws, f"C{r}", float(row["spy_ret"]), BLUE, "0.00%")
        put(ws, f"D{r}", float(row["rf_daily"]), BLUE, "0.0000%")
        for j, k in enumerate(RIDGE):
            put(ws, f"{get_column_letter(5 + j)}{r}", float(row[k]), BLUE, "0.000")
        put(ws, f"I{r}", float(row["y"]), BLUE, "0.000")
    ws.row_dimensions[5].height = 44
    widths(ws, [11, 12, 10, 12, 11, 12, 12, 12, 14])
    ws.freeze_panes = "B6"

    ws = wb.create_sheet("GARCH")
    title(ws, "GARCH(1,1): σ²_t = ω + α·r²_{t−1} + β·σ²_{t−1}", "Log-verosimilitud normal: ln L = −½ Σ [ln(2π) + ln σ²_t + r²_t/σ²_t]. Maximízala con Solver.")
    pars = [("ω (omega)", om, "0.000000"), ("α (alpha): reacción a la noticia de ayer", al, "0.0000"), ("β (beta): memoria de la varianza", be, "0.0000")]
    for i, (lab, v, fm) in enumerate(pars):
        put(ws, f"A{4 + i}", lab, bold=True)
        put(ws, f"B{4 + i}", v, BLUE, fm, fill=YELLOW)
    calc = [("Varianza inicial σ²_1 = varianza muestral", f"=_xlfn.VAR.S(Datos!B{R0}:B{last})", "0.0000"), ("Persistencia α + β", "=B5+B6", "0.0000"),
            ("Varianza de largo plazo ω/(1 − α − β)", "=B4/(1-B9)", "0.0000"), ("Volatilidad anual de largo plazo √(252·σ̄²)", "=SQRT(252*B10)/100", "0.0%"),
            ("ln L (objetivo de Solver)", f"=SUM(E{R0 + 1}:E{last})+E{R0}", "0.00"), ("Vida media de un choque (días) = ln 0,5 / ln(α + β)", "=LN(0.5)/LN(B9)", "0.0"),
            ("σ² de mañana (pronóstico a 1 día)", f"=B4+B5*Datos!B{last}^2+B6*F{last}", "0.0000"),
            ("Pronóstico promedio próximos 5 días: σ̄² + (σ²_{T+1} − σ̄²)·(1 − φ⁵)/(5(1 − φ)), φ = α + β", "=B10+(B14-B10)*(1-B9^5)/(5*(1-B9))", "0.0000"),
            ("Volatilidad anual pronosticada", "=SQRT(252*B15)/100", "0.0%"), ("VIX del último día (referencia)", round(float(math.sqrt(math.exp(w['lvix'].iloc[-1]) * 252) * 100), 2), "0.00")]
    for i, (lab, f, fm) in enumerate(calc):
        put(ws, f"A{8 + i}", lab, bold=lab.startswith("ln L"))
        put(ws, f"B{8 + i}", f, BLUE if i == len(calc) - 1 else BLACK, fm, bold=lab.startswith("ln L"), fill=SOFT if lab.startswith("ln L") else None)
    header(ws, 5, ["Fecha", "r_t (%)", "σ²_t", "Volatilidad anual", "ln L_t", "r_t/σ_t (residuo estandarizado)"], col=4)
    # columns D..I hold the table: D fecha, E r, F σ², G vol, H lnL, I z  -> reorganize letters below
    for i in range(N):
        r = R0 + i
        put(ws, f"D{r}", f"=Datos!A{r}", GREEN, "yyyy-mm-dd")
        put(ws, f"E{r}", f"=Datos!B{r}", GREEN, "0.000")
        put(ws, f"F{r}", "=$B$8" if i == 0 else f"=$B$4+$B$5*E{r - 1}^2+$B$6*F{r - 1}", fmt="0.0000")
        put(ws, f"G{r}", f"=SQRT(252*F{r})/100", fmt="0.0%")
        put(ws, f"H{r}", f"=-0.5*(LN(2*PI())+LN(F{r})+E{r}^2/F{r})", fmt="0.000")
        put(ws, f"I{r}", f"=E{r}/SQRT(F{r})", fmt="0.00")
    for i, (lab, f, fm) in enumerate(calc):
        if lab.startswith("ln L"):
            ws[f"B{8 + i}"] = f"=SUM(H{R0}:H{last})"
    put(ws, "A20", "Diagnóstico de los residuos estandarizados z = r/σ", bold=True, fill=SOFT)
    diag = [("Desviación de z (≈ 1 si el modelo acierta la escala)", f"=STDEV.S(I{R0}:I{last})", "0.000"), ("Curtosis en exceso de z (0 si fuera normal)", f"=KURT(I{R0}:I{last})", "0.00"),
            ("Curtosis en exceso de los retornos crudos", f"=KURT(E{R0}:E{last})", "0.00"), ("Proporción de |z| > 2,576 (normal: 1%)", f"=(COUNTIF(I{R0}:I{last},\">2.576\")+COUNTIF(I{R0}:I{last},\"<-2.576\"))/{N}", "0.00%")]
    for i, (lab, f, fm) in enumerate(diag):
        put(ws, f"A{21 + i}", lab)
        put(ws, f"B{21 + i}", f.replace("STDEV.S", "_xlfn.STDEV.S"), fmt=fm)
    widths(ws, [58, 14, 3, 11, 9, 10, 12, 10, 14])
    ws.freeze_panes = "D6"

    ws = wb.create_sheet("Ridge")
    title(ws, "MCO vs Ridge para pronosticar ln(varianza de los próximos 5 días)", "Ridge: b = (Z'Z + λI)⁻¹ Z'y con las variables estandarizadas (Z) y y centrada. λ = 0 da MCO. Lasso no tiene fórmula cerrada (ver Teoría).")
    put(ws, "A3", "λ (penalización)", bold=True)
    put(ws, "B3", LAMBDA, BLUE, "0.0", fill=YELLOW)
    header(ws, 5, ["#"] + [f"z {x}" for x in RIDGE_ES] + ["y centrada"])
    for j in range(4):
        col = get_column_letter(5 + j)
        put(ws, f"{get_column_letter(2 + j)}4", f"=AVERAGE(Datos!{col}{R0}:{col}{last})", fmt="0.000")
    put(ws, "A4", "media / desv →", bold=True)
    put(ws, "F4", f"=AVERAGE(Datos!I{R0}:I{last})", fmt="0.000")
    put(ws, "H4", "desv:", bold=True)
    for j in range(4):
        col = get_column_letter(5 + j)
        put(ws, f"{get_column_letter(9 + j)}4", f"=_xlfn.STDEV.P(Datos!{col}{R0}:{col}{last})", fmt="0.000")
    for i in range(N):
        r = R0 + i
        put(ws, f"A{r}", i + 1)
        for j in range(4):
            col = get_column_letter(5 + j)
            put(ws, f"{get_column_letter(2 + j)}{r}", f"=(Datos!{col}{r}-{get_column_letter(2 + j)}$4)/{get_column_letter(9 + j)}$4", fmt="0.000")
        put(ws, f"F{r}", f"=Datos!I{r}-$F$4", fmt="0.000")
    Z, Yc = f"B{R0}:E{last}", f"F{R0}:F{last}"
    put(ws, "H6", "Z'Z", bold=True)
    ws["H7"] = ArrayFormula("H7:K10", f"=MMULT(TRANSPOSE({Z}),{Z})")
    put(ws, "H12", "Z'Z + λI", bold=True)
    for a in range(4):
        for b in range(4):
            put(ws, f"{get_column_letter(8 + b)}{13 + a}", f"={get_column_letter(8 + b)}{7 + a}+IF({a}={b},$B$3,0)", fmt="0.0")
    put(ws, "H18", "Z'y", bold=True)
    ws["H19"] = ArrayFormula("H19:H22", f"=MMULT(TRANSPOSE({Z}),{Yc})")
    put(ws, "J18", "b Ridge = (Z'Z + λI)⁻¹ Z'y", bold=True)
    ws["J19"] = ArrayFormula("J19:J22", "=MMULT(MINVERSE(H13:K16),H19:H22)")
    put(ws, "L18", "b MCO (λ = 0)", bold=True)
    ws["L19"] = ArrayFormula("L19:L22", "=MMULT(MINVERSE(H7:K10),H19:H22)")
    put(ws, "N18", "Comprobación MCO con ESTIMACION.LINEAL", bold=True)
    for j in range(4):
        put(ws, f"G{19 + j}", RIDGE_ES[j])
        put(ws, f"N{19 + j}", f"=INDEX(LINEST({Yc},{Z},TRUE,FALSE),1,{4 - j})", fmt="0.0000")
    for r in list(range(7, 11)) + list(range(19, 23)):
        for c in range(8, 13):
            ws.cell(row=r, column=c).number_format = "0.0000" if c >= 10 or r >= 19 else "0.0"
    put(ws, "H24", "Norma de los coeficientes ‖b‖ (Ridge la encoge)", bold=True)
    put(ws, "J24", "=SQRT(SUMSQ(J19:J22))", fmt="0.0000")
    put(ws, "L24", "=SQRT(SUMSQ(L19:L22))", fmt="0.0000")
    put(ws, "H25", "R² dentro de la muestra", bold=True)
    put(ws, "J25", f"=1-SUMXMY2({Yc},MMULT({Z},J19:J22))/SUMSQ({Yc})", fmt="0.0000")
    put(ws, "L25", f"=1-SUMXMY2({Yc},MMULT({Z},L19:L22))/SUMSQ({Yc})", fmt="0.0000")
    put(ws, "H27", "Sube λ: los coeficientes se encogen hacia 0 y el R² dentro de la muestra baja un poco. Ridge gana fuera de la muestra cuando las variables están correlacionadas (aquí las cuatro miden volatilidad).", wrap=True)
    ws.merge_cells("H27:N27")
    ws.row_dimensions[27].height = 44
    widths(ws, [8, 10, 10, 10, 10, 10, 22, 11, 11, 11, 11, 11, 3, 14])

    ws = wb.create_sheet("VolTarget")
    title(ws, "Volatility targeting con el GARCH de la hoja anterior", "Peso en SPY decidido al cierre de t: mín(tope, σ objetivo diaria / σ pronosticada para t+1). El resto en letras del Tesoro. Costo por unidad de peso que cambia.")
    vt = [("Volatilidad objetivo anual", 0.15, "0.0%"), ("Tope de peso (apalancamiento)", 1.5, "0.00"), ("Costo por unidad negociada (pb)", 2, "0.0")]
    for i, (lab, v, fm) in enumerate(vt):
        put(ws, f"A{3 + i}", lab, bold=True)
        put(ws, f"B{3 + i}", v, BLUE, fm, fill=YELLOW)
    header(ws, 7, ["Fecha", "σ² GARCH para mañana (%²)", "Peso w_t", "Retorno SPY", "Tasa libre", "Retorno estrategia", "Capital estrategia", "Capital comprar y mantener", "Caída estrategia", "Caída comprar y mantener"])
    G0 = R0 + 2
    for i in range(N):
        r = G0 + i
        g = R0 + i
        put(ws, f"A{r}", f"=Datos!A{g}", GREEN, "yyyy-mm-dd")
        put(ws, f"B{r}", f"=GARCH!$B$4+GARCH!$B$5*GARCH!E{g}^2+GARCH!$B$6*GARCH!F{g}", GREEN, "0.0000")
        put(ws, f"C{r}", f"=MIN($B$4,($B$3/SQRT(252))/(SQRT(B{r})/100))", fmt="0.000")
        put(ws, f"D{r}", f"=Datos!C{g}", GREEN, "0.00%")
        put(ws, f"E{r}", f"=Datos!D{g}", GREEN, "0.0000%")
        if i == 0:
            put(ws, f"F{r}", 0, fmt="0.00%")
            put(ws, f"G{r}", 1, fmt="0.0000")
            put(ws, f"H{r}", 1, fmt="0.0000")
        else:
            prev2 = f"C{r - 2}" if i >= 2 else f"C{r - 1}"
            put(ws, f"F{r}", f"=C{r - 1}*D{r}+(1-C{r - 1})*E{r}-$B$5/10000*ABS(C{r - 1}-{prev2})", fmt="0.00%")
            put(ws, f"G{r}", f"=G{r - 1}*(1+F{r})", fmt="0.0000")
            put(ws, f"H{r}", f"=H{r - 1}*(1+D{r})", fmt="0.0000")
        put(ws, f"I{r}", f"=G{r}/MAX(G${G0}:G{r})-1", fmt="0.0%")
        put(ws, f"J{r}", f"=H{r}/MAX(H${G0}:H{r})-1", fmt="0.0%")
    L2 = G0 + N - 1
    put(ws, "L7", "Resumen", bold=True, fill=SOFT)
    summ = [("", "Estrategia", "Comprar y mantener"),
            ("Retorno anual", f"=G{L2}^(252/{N - 1})-1", f"=H{L2}^(252/{N - 1})-1"),
            ("Volatilidad anual", f"=_xlfn.STDEV.S(F{G0 + 1}:F{L2})*SQRT(252)", f"=_xlfn.STDEV.S(D{G0 + 1}:D{L2})*SQRT(252)"),
            ("Sharpe", f"=AVERAGE(F{G0 + 1}:F{L2})/_xlfn.STDEV.S(F{G0 + 1}:F{L2})*SQRT(252)-AVERAGE(E{G0 + 1}:E{L2})/_xlfn.STDEV.S(F{G0 + 1}:F{L2})*SQRT(252)",
             f"=(AVERAGE(D{G0 + 1}:D{L2})-AVERAGE(E{G0 + 1}:E{L2}))/_xlfn.STDEV.S(D{G0 + 1}:D{L2})*SQRT(252)"),
            ("Caída máxima", f"=MIN(I{G0}:I{L2})", f"=MIN(J{G0}:J{L2})"), ("Peor día", f"=MIN(F{G0 + 1}:F{L2})", f"=MIN(D{G0 + 1}:D{L2})"),
            ("Peso promedio", f"=AVERAGE(C{G0}:C{L2 - 1})", 1)]
    for i, (lab, a, b) in enumerate(summ):
        put(ws, f"L{8 + i}", lab, bold=True)
        put(ws, f"M{8 + i}", a, fmt="0.00" if lab in ("Sharpe", "Peso promedio") else "0.0%", bold=i == 0)
        put(ws, f"N{8 + i}", b, fmt="0.00" if lab in ("Sharpe", "Peso promedio") else "0.0%", bold=i == 0)
    put(ws, "L16", "Nota: el Sharpe usa el exceso sobre la tasa libre promedio; en Python se calcula día a día (el resultado es casi igual).", wrap=True)
    ws.merge_cells("L16:N16")
    ws.row_dimensions[16].height = 44
    widths(ws, [11, 14, 9, 10, 10, 11, 12, 12, 11, 11, 3, 18, 12, 16])
    ws.freeze_panes = "B8"
    return wb, (om, al, be), ll


def ejercicios(wb, m):
    ws = wb.create_sheet("Ejercicios")
    title(ws, "Ejercicios tipo parcial (con respuesta)", "Intenta primero sin mirar; los datos en azul vienen del enunciado.")
    ex = [
        ("1. Actualizar el GARCH", "ω = 0,03; α = 0,10; β = 0,88. Ayer r = −3% y σ² = 1,5. ¿σ² de hoy? (4 decimales)", [("ω", 0.03), ("α", 0.10), ("β", 0.88), ("r ayer (%)", -3.0), ("σ² ayer", 1.5)],
         "=ROUND(B{0}+B{1}*B{3}^2+B{2}*B{4},4)", "Trampa: se usa r² (el signo no importa en el GARCH simple)."),
        ("2. Volatilidad de largo plazo", "Con esos parámetros, ¿volatilidad anual de largo plazo? (porcentaje, 1 decimal)", [("ω", 0.03), ("α", 0.10), ("β", 0.88)],
         "=ROUND(SQRT(252*B{0}/(1-B{1}-B{2}))/100,3)", "Trampa: σ̄² = ω/(1 − α − β) está en %² diarios: multiplica por 252 y saca raíz."),
        ("3. Vida media", "α + β = 0,98. ¿En cuántos días se disipa la mitad de un choque de volatilidad? (1 decimal)", [("α + β", 0.98)], "=ROUND(LN(0.5)/LN(B{0}),1)",
         "Trampa: con α + β cerca de 1 la vida media es larga; si fuera 1 (IGARCH) los choques nunca se disipan."),
        ("4. Peso de volatility targeting", "Objetivo 15% anual; el pronóstico es 30% anual; tope 1,5. ¿Peso en acciones? (2 decimales)", [("Objetivo", 0.15), ("Pronóstico", 0.30), ("Tope", 1.5)],
         "=ROUND(MIN(B{2},B{0}/B{1}),2)", "Trampa: el peso es objetivo/pronóstico (volatilidades, no varianzas)."),
        ("5. Ridge en una variable", "Con una sola variable estandarizada: Σzy = 450, Σz² = 1.000. ¿Coeficiente MCO y Ridge con λ = 250? (Ridge, 3 decimales)", [("Σzy", 450), ("Σz²", 1000), ("λ", 250)],
         "=ROUND(B{0}/(B{1}+B{2}),3)", "Trampa: Ridge divide por Σz² + λ: encoge el coeficiente (0,45 → 0,36) pero nunca lo vuelve exactamente 0; Lasso sí puede."),
        ("6. QLIKE", "La varianza realizada fue 2,0 y el pronóstico 1,0. ¿Pérdida QLIKE = RV/F − ln(RV/F) − 1? (4 decimales)", [("RV", 2.0), ("F", 1.0)], "=ROUND(B{0}/B{1}-LN(B{0}/B{1})-1,4)",
         "Trampa: QLIKE castiga más quedarse corto (subestimar el riesgo) que pasarse; con F = 4 la pérdida sería 0,1931."),
    ]
    header(ws, 4, ["Ejercicio", "Dato", "Valor"])
    r = 5
    for name, text, dat, formula, trap in ex:
        put(ws, f"A{r}", name, bold=True, fill=SOFT)
        ws.merge_cells(f"A{r}:F{r}")
        r += 1
        put(ws, f"A{r}", text, wrap=True)
        ws.merge_cells(f"A{r}:F{r}")
        ws.row_dimensions[r].height = 46
        r += 1
        cells = []
        for lab, v in dat:
            put(ws, f"A{r}", lab)
            put(ws, f"B{r}", v, BLUE, "0.000" if isinstance(v, float) else "0")
            cells.append(r)
            r += 1
        put(ws, f"A{r}", "Respuesta", bold=True)
        put(ws, f"B{r}", formula.format(*cells), fmt="0.####", bold=True, fill=YELLOW)
        r += 1
        put(ws, f"A{r}", trap, wrap=True)
        font(ws[f"A{r}"], color="B3412E", italic=True)
        ws.merge_cells(f"A{r}:F{r}")
        ws.row_dimensions[r].height = 30
        r += 2
    widths(ws, [48, 16, 14, 14, 14, 14])


def teoria(m):
    gl, fc = m["garch_last"], m["forecast"]
    wb = Workbook()
    ws = wb.active
    ws.title = "Mapa"
    title(ws, "Proyecto 90 · Pronóstico de volatilidad y volatility targeting (teoría masticada)", "Probabilidad y Estadística · varianza condicional, máxima verosimilitud, regresión regularizada, pruebas de pronóstico")
    rows(ws, 4, [
        ["Hoja", "Qué hay"],
        ["Conceptos", "Agrupamiento de volatilidad, varianza condicional vs incondicional, GARCH(1,1), persistencia y vida media, varianza de largo plazo, MLE, Ridge y Lasso, validación cruzada en series de tiempo, QLIKE, Mincer-Zarnowitz, Diebold-Mariano, volatility targeting y prueba de Sharpe."],
        ["Trampas", "Varianza vs volatilidad, anualizar, α + β ≥ 1, validación cruzada que mira el futuro, comparar pronósticos con MSE de varianzas, mejor pronóstico ≠ mejor estrategia."],
        ["Traductor", "Frases del enunciado → qué calcular → fórmula en Excel."],
        ["Excel_ES", "VAR.S, DESVEST.M, CURTOSIS, LN, RAIZ, MINVERSA, MMULT, TRANSPONER, ESTIMACION.LINEAL, Solver."],
    ])
    styled_header(ws, 4)
    widths(ws, [16, 110])

    ws = wb.create_sheet("Conceptos")
    title(ws, "Conceptos con ejemplo vivo", "Celdas azules = resultados del proyecto (S&P 500, 2015-2026 fuera de muestra). " + SRC)
    inp = (("α (GARCH-t, último ajuste)", gl["alpha[1]"]), ("β", gl["beta[1]"]), ("ω (%²)", gl["omega"]), ("QLIKE GARCH", fc["garch"]["qlike"]), ("QLIKE Lasso", fc["lasso"]["qlike"]),
           ("Volatilidad objetivo", m["target"]), ("Vol. comprar y mantener", m["perf"]["bh"]["vol"]))
    for i, (lab, v) in enumerate(inp):
        put(ws, f"A{4 + i}", lab)
        put(ws, f"B{4 + i}", round(float(v), 6), BLUE, "0.0000", fill=YELLOW)
    header(ws, 12, ["Concepto", "Qué es", "Fórmula", "En Excel (español)", "Resultado"])
    dat = [
        ["Agrupamiento de volatilidad", "Días agitados siguen a días agitados: la varianza cambia en el tiempo (heterocedasticidad condicional).", "Var(r_t | pasado) = σ²_t", "—", "—"],
        ["GARCH(1,1)", "La varianza de hoy = constante + reacción a la noticia de ayer + memoria de la varianza de ayer.", "σ²_t = ω + α r²_{t−1} + β σ²_{t−1}", "Escribe: =omega+alfa*r_ant^2+beta*s2_ant", "=\"ver Esqueleto\""],
        ["Persistencia", "Qué tan lento se olvida un choque.", "α + β", "Escribe: =alfa+beta", "=B4+B5"],
        ["Vida media", "Días para que se disipe la mitad de un choque.", "ln 0,5 / ln(α + β)", "Escribe: =LN(0,5)/LN(alfa+beta)", "=LN(0.5)/LN(B4+B5)"],
        ["Varianza de largo plazo", "A dónde vuelve la varianza.", "σ̄² = ω/(1 − α − β)", "Escribe: =omega/(1-alfa-beta)", "=SQRT(252*B6/(1-B4-B5))/100"],
        ["Máxima verosimilitud", "ω, α, β que hacen más probables los retornos observados.", "ln L = −½ Σ [ln 2π + ln σ²_t + r²_t/σ²_t]", "Solver: maximizar ln L", "=\"ver Esqueleto\""],
        ["Ridge", "MCO con penalización λΣβ²: encoge los coeficientes, baja la varianza a cambio de algo de sesgo.", "b = (Z'Z + λI)⁻¹Z'y", "Escribe: =MMULT(MINVERSA(ZtZ+λI);Zty)", "=\"ver Esqueleto\""],
        ["Lasso", "Penalización λΣ|β|: puede volver coeficientes exactamente 0 (selecciona variables).", "mín Σe² + λΣ|β|", "Sin fórmula cerrada", "=\"ver README\""],
        ["Validación cruzada temporal", "Elegir λ entrenando con el pasado y validando con el futuro inmediato, nunca al revés.", "TimeSeriesSplit", "—", "—"],
        ["QLIKE", "Pérdida para pronósticos de varianza, robusta al ruido de la varianza realizada.", "RV/F − ln(RV/F) − 1", "Escribe: =RV/F-LN(RV/F)-1", "=B8-B7"],
        ["Diebold-Mariano", "¿Un pronóstico es significativamente mejor? Prueba t sobre la diferencia de pérdidas con errores Newey-West.", "DM = d̄ / ee(d̄)", "—", f"={m['dm_vs_lasso']['garch']['z']:.4f}"],
        ["Volatility targeting", "Peso = volatilidad objetivo / volatilidad pronosticada: más exposición en calma, menos en tormenta.", "w = mín(tope, σ*/σ̂)", "Escribe: =MIN(tope;objetivo/pronostico)", "=B9/B10"],
    ]
    for i, r_ in enumerate(dat):
        rr = 13 + i
        for j, v in enumerate(r_):
            c = ws.cell(row=rr, column=1 + j, value=v)
            font(c, bold=(j == 0))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = THIN
        ws.cell(row=rr, column=5).number_format = "0.0000"
    widths(ws, [26, 56, 34, 44, 12])

    ws = wb.create_sheet("Trampas")
    title(ws, "Trampas de enunciado y cómo no caer", "Las que más aparecen")
    header(ws, 4, ["Trampa", "Cómo aparece", "Cómo detectarla", "Ejemplo", "Resultado"])
    rows(ws, 5, [
        ["Varianza vs volatilidad", "\"σ² = 1,5, la volatilidad diaria es 1,5%\"", "Volatilidad = √varianza.", "√1,5", "=SQRT(1.5)"],
        ["Anualizar", "\"vol diaria 1%, anual 252%\"", "Se multiplica por √252, no por 252.", "1% diario", "=0.01*SQRT(252)"],
        ["α + β ≥ 1", "Varianza de largo plazo negativa o infinita", "El GARCH estacionario exige α + β < 1.", "α + β = 1,01", "=IF(1.01>=1,\"no estacionario\",0)"],
        ["Validación que mira el futuro", "K-fold aleatorio en series de tiempo", "Usa bloques en orden: entrenar con el pasado, validar con lo que sigue.", "—", "—"],
        ["Mejor pronóstico ≠ mejor estrategia", "\"Lasso pronostica mejor, así que gana más plata\"", f"Lasso tuvo QLIKE {fc['lasso']['qlike']:.3f} vs {fc['garch']['qlike']:.3f} del GARCH, pero Sharpe {m['perf']['lasso']['sharpe']:.2f} vs {m['perf']['garch']['sharpe']:.2f}.", "Diferencia de Sharpe", f"={m['perf']['lasso']['sharpe']:.4f}-{m['perf']['garch']['sharpe']:.4f}"],
        ["Anticipar ≠ reaccionar", "\"el modelo predijo el crash\"", "Una semana antes de las 10 peores semanas el peso promedio aún era ~0,9: la protección vino al caer, no antes.", "Peso previo (Lasso)", f"={m['exposure_before_worst']['lasso']:.4f}"],
    ], fmts=[None, None, None, None, "0.0000"])
    widths(ws, [28, 40, 60, 22, 14])

    ws = wb.create_sheet("Traductor")
    title(ws, "Traductor de palabras", "Del enunciado al cálculo")
    header(ws, 4, ["Frase en el enunciado", "Qué es", "En Excel (español)"])
    rows(ws, 5, [
        ["\"varianza condicional\"", "σ²_t del GARCH", "Escribe: =omega+alfa*r^2+beta*s2"],
        ["\"persistencia de la volatilidad\"", "α + β", "Escribe: =alfa+beta"],
        ["\"volatilidad de largo plazo\"", "√(252·ω/(1 − α − β))", "RAIZ(252*omega/(1-alfa-beta))"],
        ["\"estimar por máxima verosimilitud\"", "Maximizar ln L", "Solver, GRG no lineal"],
        ["\"regularización\"", "Ridge (λΣβ²) o Lasso (λΣ|β|)", "MINVERSA y MMULT para Ridge"],
        ["\"ajustar el tamaño de posición\"", "Volatility targeting", "MIN(tope;objetivo/pronostico)"],
    ])
    widths(ws, [40, 36, 50])

    ws = wb.create_sheet("Excel_ES")
    title(ws, "Funciones de Excel en español para este tema", "Separador ';'")
    header(ws, 4, ["Función (español)", "Sintaxis", "Qué devuelve", "Ejemplo", "Resultado"])
    rows(ws, 5, [
        ["VAR.S", "VAR.S(rango)", "Varianza muestral (σ² inicial del GARCH)", "—", "—"],
        ["CURTOSIS", "CURTOSIS(rango)", "Curtosis en exceso (colas pesadas)", "—", "—"],
        ["MINVERSA", "MINVERSA(matriz)", "Inversa (fórmula matricial)", "—", "—"],
        ["MMULT", "MMULT(A; B)", "Producto de matrices", "—", "—"],
        ["TRANSPONER", "TRANSPONER(matriz)", "Z' para Z'Z", "—", "—"],
        ["LN / RAIZ", "LN(x), RAIZ(x)", "Log-verosimilitud, volatilidad", "RAIZ(252)", "=SQRT(252)"],
        ["Solver", "Datos > Solver", "Maximiza ln L cambiando ω, α, β", "—", "—"],
    ], fmts=[None, None, None, None, "0.0000"])
    widths(ws, [16, 32, 44, 16, 12])
    for s_ in wb.worksheets:
        s_.sheet_view.showGridLines = False
    return wb


def main():
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    XL.mkdir(exist_ok=True)
    teoria(m).save(XL / "90_Teoria_Volatilidad_GARCH_Ridge.xlsx")
    wb, p, ll = esqueleto(m)
    ejercicios(wb, m)
    for s in wb.worksheets:
        s.sheet_view.showGridLines = False
    wb.save(XL / "90_Esqueleto_GARCH_VolTarget.xlsx")
    print("excel garch params", p, ll)


if __name__ == "__main__":
    main()
