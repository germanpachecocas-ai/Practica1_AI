import json
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA = ROOT / "data"

validation = json.loads((OUTPUTS / "validation_report.json").read_text(encoding="utf-8"))
test = json.loads((OUTPUTS / "test_report.json").read_text(encoding="utf-8"))
original = json.loads((OUTPUTS / "version_original" / "test_report.json").read_text(encoding="utf-8"))
manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
summary = json.loads((OUTPUTS / "data_summary.json").read_text(encoding="utf-8"))
revision = manifest.get("revision_manual", {})
segunda = revision.get("segunda_muestra", {})

PAGE = (8.27, 11.69)

TIPOS_CORTOS = {
    "etiqueta ambigua con superficie compartida": "ambigua",
    "etiqueta ambigua": "ambigua",
    "texto con faltas de ortografía": "con faltas",
    "texto demasiado corto": "corto",
    "negación o doble sentido": "negación",
    "clase confundida con otra": "confundida",
    "otro": "otro",
}

HIPOTESIS_CORTA = {
    "etiqueta ambigua con superficie compartida": "misma forma, dos etiquetas; ruido irreducible",
    "etiqueta ambigua": "mezcla consulta y queja; límite difuso",
    "texto con faltas de ortografía": "falta ortográfica debilita TF-IDF",
    "texto demasiado corto": "pocas señales léxicas",
    "negación o doble sentido": "negación invierte la señal",
    "clase confundida con otra": "indicios de ambas clases",
    "otro": "causa no única; revisión manual",
}


def new_page(pdf, title, subtitle=""):
    fig = plt.figure(figsize=PAGE)
    fig.patch.set_facecolor("white")
    fig.text(0.08, 0.955, title, fontsize=19, fontweight="bold", color="#17365d")
    if subtitle:
        fig.text(0.08, 0.925, subtitle, fontsize=10, color="#555555")
    fig.text(0.08, 0.035, "Práctica 1 - Clasificador queja vs consulta | German Pacheco", fontsize=8, color="#777777")
    return fig


def write_blocks(fig, blocks, y=0.89, fontsize=8.6, width=104, gap=0.008, x=0.08):
    for heading, body in blocks:
        if heading:
            fig.text(x, y, heading, fontsize=10.5, fontweight="bold", color="#17365d", va="top")
            y -= 0.024
        lines = textwrap.fill(body, width=width).split("\n")
        fig.text(x, y, "\n".join(lines), fontsize=fontsize, va="top", linespacing=1.35)
        y -= 0.0165 * len(lines) + gap
    return y


def write_mono(fig, text, x, y, fontsize=6.2, linespacing=1.16):
    fig.text(x, y, text, fontsize=fontsize, va="top", family="monospace", linespacing=linespacing)
    return y - 0.0115 * len(text.split("\n"))


def add_figure(fig, path, rect, title):
    image = mpimg.imread(path)
    ax = fig.add_axes(rect)
    ax.imshow(image)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.axis("off")


def main():
    metricas_val = validation["metricas_validacion"]
    metricas_test = test["modelo_final"]
    baseline_test = test["baselines_test"]["clase_mayoritaria"]
    regla_test = test["baselines_test"]["regla_palabras_clave"]
    old_test = original["modelo_final"]
    old_baseline = original["baselines_test"]["clase_mayoritaria"]
    grupos = Counter(error["tipo_falla"] for error in validation["error_analysis"])
    ood_ok = sum(item["rechazada"] for item in validation["fuera_de_dominio"])
    metodo_cal = validation["calibracion"]["metodo"]
    raw_05 = next(r for r in validation["umbral"]["barrido_sin_calibrar"] if abs(r["umbral"] - 0.5) < 1e-9)
    efecto_calibracion = raw_05["costo_esperado_por_1000"] - metricas_val["costo_esperado_por_1000"]

    output = OUTPUTS / "informe_practica1.pdf"
    with PdfPages(output) as pdf:
        fig = new_page(pdf, "Introducción y planteamiento del problema", "Práctica 1 - Aplicación de lenguaje sin modelos de lenguaje")
        write_blocks(fig, [
            ("Contexto", "Esta práctica muestra un programa que lee un mensaje de atención a cliente y decide si es queja o consulta. El modelo se construyó con TF-IDF, una forma de destacar las palabras importantes, y una red neuronal pequeña entrenada aquí. No se usó un sistema de IA generativa ni un clasificador ya entrenado."),
            ("Problema", "La idea es que una persona escriba un mensaje nuevo y reciba tres cosas claras: la clase, una probabilidad ajustada y el umbral usado para decidir. Si el texto no corresponde al dominio, el programa debe rechazarlo en lugar de inventar una clase."),
            ("Caso y costo de cada error", f"Una queja no detectada es más grave que una consulta marcada como queja. Por eso un falso negativo pesa {validation['costos']['falso_negativo']} y un falso positivo pesa {validation['costos']['falso_positivo']}. La regla es: si la probabilidad de queja es mayor o igual a {test['decision_congelada']['umbral']:.2f}, se reporta queja; si no, consulta."),
            ("Resultado en prueba", f"En la prueba final, el programa acertó {metricas_test['exactitud']:.1%} y tuvo un costo de {metricas_test['costo_esperado_por_1000']:.1f} por cada 1000 casos. La clase mayoritaria tuvo {baseline_test['costo_esperado_por_1000']:.1f} y la regla de palabras clave {regla_test['costo_esperado_por_1000']:.1f}."),
            ("Corrección declarada", "La primera versión se guardó en outputs/version_original/: tenía mensajes repetidos entre particiones y la regla de comparación estaba mal calculada. Esta versión usa mensajes únicos y una sola corrida final."),
            ("Estructura", "El reporte empieza con el planteamiento, sigue con el desarrollo de datos, decisiones y evaluación, y termina con las conclusiones y los límites de uso."),
            ("Reproducibilidad", "Para repetir el trabajo se ejecuta: python scripts/make_data.py, python scripts/train.py, python scripts/final_test.py y streamlit run src/app.py. La semilla es 42 y la prueba quedó cerrada en outputs/test_run.json."),
        ], fontsize=8.6)
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page(pdf, "Desarrollo 1. Datos y etiquetado")
        write_blocks(fig, [
            ("Volumen y clases", f"Se generaron {summary['ejemplos_totales']} mensajes únicos: {summary['clase_queja']} quejas y {summary['clase_consulta']} consultas, con {summary['longitud_promedio_palabras']:.1f} palabras por mensaje en promedio. Se supera el mínimo de 500 exigido."),
            ("Origen", "Los mensajes se construyeron con plantillas de quejas y consultas, errores de escritura leves y casos limítrofes. No incluyen nombres, correos, teléfonos ni identificadores."),
            ("Cómo se etiquetó", "La etiqueta se puso según la intención de cada plantilla. El 32% de los casos son frases parecidas con etiquetas distintas, lo que explica parte de la confusión del modelo."),
            ("Quién etiquetó y cuánto se tardó", "Las etiquetas automáticas se hicieron con ayuda del asistente. Después etiqueté a mano 120 casos de dev.csv en 20 minutos: 60 en una primera revisión y 60 más con reglas escritas, de los cuales 30 eran claros y 30 ambiguos. Esa revisión manual quedó en 77 quejas y 43 consultas. La etiqueté una sola persona, yo (German); eso es un límite del montaje y en producción haría falta una segunda persona."),
            ("Revisión manual", f"La coincidencia global fue {revision.get('acuerdo', 0):.1%} (κ = {revision.get('kappa', 0):.3f}), con {revision.get('desacuerdos', 0)} diferencias. En la segunda muestra, con reglas escritas, la coincidencia subió a {segunda.get('acuerdo', 0):.1%}: {segunda.get('acuerdo_claros', 0):.0%} en casos claros y {segunda.get('acuerdo_ambiguos', 0):.1%} en ambiguos. Las diferencias se reportan como parte del montaje."),
            ("Límite del montaje", "Los mensajes son una muestra sintética con la misma estructura, suficiente para reproducir el montaje; no se contó con mensajes reales de una empresa. Las etiquetas dependen de la intención con la que se generó cada frase, por lo que el uso directo en producción queda limitado."),
            ("División de datos", manifest["split"] + f" Se quitaron {manifest['duplicados_eliminados']} textos repetidos antes de dividir. No hay fechas, así que la división es estratificada y no temporal. El hash de la prueba se revisó antes de la corrida final."),
        ], fontsize=8.6)
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page(pdf, "Desarrollo 2. Decisiones metodológicas")
        write_blocks(fig, [
            ("Modelo entregado", f"Se usó TF-IDF de 1 y 2 palabras ({validation['caracteristicas_tfidf']} rasgos) y una red pequeña con 32 neuronas ReLU y una salida sigmoide. El entrenamiento se detuvo cuando la validación dejó de mejorar."),
            ("Regla dura", "El asistente ayudó con datos y redacción, pero el clasificador es este modelo propio. No se usó un modelo preentrenado ni un servicio externo para decidir."),
            ("Alternativas descartadas", f"No se eligió una LSTM porque es más compleja y puede memorizar con pocos datos. Se prefirió la red pequeña: entrena en {validation['tiempo_ejecucion_segundos']:.2f} s en CPU. La regla de palabras clave quedó solo como comparación."),
            ("Calibración", f"La probabilidad se ajustó con el método {metodo_cal}. En validación, el error de confianza bajó de {validation['calibracion']['ece_antes']:.3f} a {validation['calibracion']['ece_despues']:.4f}. La otra opción dejó {validation['calibracion']['alternativas']['platt']['ece'] if metodo_cal != 'platt' else validation['calibracion']['alternativas']['isotónica']['ece']:.3f}."),
            ("Umbral", f"Se probaron umbrales de 0.05 a 0.95 y se eligió {validation['umbral']['elegido']:.2f} por menor costo en validación. En empate se tomó el umbral más alto para evitar falsas alarmas."),
            ("Fuera de dominio", "Antes del modelo se revisa si el texto está vacío, es demasiado corto, está en otro idioma, no tiene vocabulario del dominio o parece contener datos personales. En esos casos se rechaza."),
        ], fontsize=8.6)
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page(pdf, "Desarrollo 3. Evaluación")
        write_blocks(fig, [
            ("Regla sencilla", f"La clase mayoritaria dio exactitud {baseline_test['exactitud']:.1%}, con {baseline_test['fn']} falsos negativos y costo {baseline_test['costo_esperado_por_1000']:.1f} por 1000. La regla de palabras clave dio {regla_test['costo_esperado_por_1000']:.1f}."),
            ("Modelo final", f"El modelo alcanzó exactitud {metricas_test['exactitud']:.1%}: TN {metricas_test['tn']}, FP {metricas_test['fp']}, FN {metricas_test['fn']} y TP {metricas_test['tp']}. Costo esperado: {metricas_test['costo_esperado_por_1000']:.1f} por 1000 casos."),
            ("Comparación", f"El costo bajó {(1 - metricas_test['costo_esperado_por_1000'] / baseline_test['costo_esperado_por_1000']) * 100:.1f}% frente a la clase mayoritaria y {(1 - metricas_test['costo_esperado_por_1000'] / regla_test['costo_esperado_por_1000']) * 100:.1f}% frente a la regla de palabras."),
            ("Corrida única", f"Modelo, calibración y umbral se cerraron en validación. La prueba se leyó una sola vez; outputs/test_run.json guarda el hash {test['test_sha256'][:16]}... y la fecha. No hubo ajustes después."),
            ("Tiempo", f"El entrenamiento tardó {validation['tiempo_ejecucion_segundos']:.2f} s. Cada respuesta sale en milisegundos, muy por debajo del límite de 2 segundos."),
        ], fontsize=8.6, width=50)
        add_figure(fig, OUTPUTS / "figures" / "confusion_prueba.png", (0.60, 0.30, 0.34, 0.32), "Matriz de confusión - prueba")
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page(pdf, "Desarrollo 4. Umbral, costo y calibración")
        write_blocks(fig, [
            ("Barrido y umbral", f"Se eligió {validation['umbral']['elegido']:.2f} por mínimo costo en validación. El mejor sin calibrar fue {validation['umbral']['mejor_sin_calibrar']['costo_esperado_por_1000']:.1f} por 1000 y el del modelo final {metricas_val['costo_esperado_por_1000']:.1f}: efecto en costo = {validation['umbral']['mejor_sin_calibrar']['costo_esperado_por_1000'] - metricas_val['costo_esperado_por_1000']:.1f}."),
            ("ECE y corrección", f"ECE en validación: {validation['calibracion']['ece_antes']:.3f} -> {validation['calibracion']['ece_despues']:.4f} con isotónica; Platt dejó {validation['calibracion']['alternativas']['platt']['ece']:.3f}. En prueba: {test['calibracion_test']['ece_sin_calibrar']:.3f} -> {test['calibracion_test']['ece_calibrada']:.3f} (mejora {test['calibracion_test']['mejora_ece']:.4f})."),
            ("Efecto y límite", f"Para medir el efecto de la corrección se compara, en validación, la probabilidad sin calibrar con el umbral natural de 0.50 ({raw_05['costo_esperado_por_1000']:.1f} por 1000) contra la probabilidad calibrada con el umbral elegido 0.57 ({metricas_val['costo_esperado_por_1000']:.1f} por 1000): el costo baja {efecto_calibracion:.1f} por cada 1000 casos. Contra el mejor umbral sin calibrar (0.30) hay empate porque la isotónica concentra las probabilidades; por eso se reporta también el escenario 0.50. En prueba no se reabrió la corrida: el costo final fue {metricas_test['costo_esperado_por_1000']:.1f} por 1000 y el ECE pasó de {test['calibracion_test']['ece_sin_calibrar']:.3f} a {test['calibracion_test']['ece_calibrada']:.3f}. Isotónica genera valores casi 0/1: la probabilidad sirve para ordenar y aplicar el umbral, no como número exacto."),
            ("Por qué no usar 0.50", f"Un falso negativo pesa {validation['costos']['falso_negativo']}, así que conviene aceptar más consultas marcadas como quejas. El video muestra un caso nuevo y un rechazo por idioma."),
        ], fontsize=8.6, width=50)
        add_figure(fig, OUTPUTS / "figures" / "barrido_umbral.png", (0.60, 0.50, 0.34, 0.26), "Barrido de umbral")
        add_figure(fig, OUTPUTS / "figures" / "fiabilidad.png", (0.60, 0.16, 0.34, 0.26), "Curva de fiabilidad")
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page(pdf, "Desarrollo 5. Errores y entradas fuera de dominio")
        group_resumen = "  ".join(
            f"{TIPOS_CORTOS.get(name, name)}:{count}"
            for name, count in grupos.most_common()
        )
        error_rows = []
        for i, error in enumerate(validation["error_analysis"], 1):
            tipo = TIPOS_CORTOS.get(error["tipo_falla"], error["tipo_falla"])[:8]
            texto = error["texto"][:24]
            hipotesis = HIPOTESIS_CORTA.get(error["tipo_falla"], error["hipotesis"])[:22]
            error_rows.append(
                f"{i:02d} {error['clase_real']}->{error['clase_predicha']} "
                f"p{error['probabilidad']:.2f} {tipo:8} {texto:24} {hipotesis:22}"
            )
        ood_rows = []
        for item in validation["fuera_de_dominio"]:
            raw_entry = item["entrada"][:20]
            entrada = "".join(ch for ch in raw_entry if ord(ch) < 0x10000)
            if not entrada.strip():
                entrada = "(vacío)" if not raw_entry.strip() else "(emoji)"
            ood_rows.append(f"{entrada:20} esp:rechazar app:{item['motivo'][:26]}")
        fig.text(
            0.08, 0.890,
            f"20 errores de validación (probabilidad calibrada). Grupos: {group_resumen}",
            fontsize=9.2, fontweight="bold", color="#17365d", va="top"
        )
        fig.text(
            0.08, 0.866,
            "Formato: # real->pred p tipo | texto | hipótesis. Detalle completo en outputs/validation_report.json.",
            fontsize=7.2, color="#555555", va="top"
        )
        write_mono(fig, "\n".join(error_rows[:10]), 0.08, 0.842)
        write_mono(fig, "\n".join(error_rows[10:]), 0.54, 0.842)
        fig.text(
            0.08, 0.485,
            f"Fuera de dominio: {ood_ok}/10 rechazados. esp = respuesta esperada; app = motivo real.",
            fontsize=9.2, fontweight="bold", color="#17365d", va="top"
        )
        write_mono(fig, "\n".join(ood_rows[:5]), 0.08, 0.461)
        write_mono(fig, "\n".join(ood_rows[5:]), 0.54, 0.461)
        write_blocks(fig, [
            ("Causa dominante y qué debería pasar", "Frases parecidas con etiquetas distintas y textos cortos concentran los errores. Lo esperado es rechazar sin dar clase ni probabilidad, explicar el motivo y no guardar datos personales. En producción haría falta un filtro de dominio con ejemplos reales."),
        ], fontsize=8.2, width=96, x=0.08, y=0.35)
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page(pdf, "Desarrollo 6. Correcciones y límites de uso")
        write_blocks(fig, [
            ("Cuándo no usar", "El programa no debe usarse con otro idioma, con jerga distinta, con datos personales o con textos muy cortos. Tampoco para sanciones automáticas sin revisión humana."),
            ("Qué lo invalidaría", f"El modelo dejaría de ser válido si ECE sube de 0.15, si el costo supera al de la regla sencilla con datos reales, si aparecen más del 10% de falsos negativos o si la exactitud cae más de 10 puntos."),
            ("Riesgo principal", "Las frases ambiguas suben los falsos positivos. En un despliegue real se volvería a etiquetar con dos personas y se repetiría el barrido de umbral."),
            ("Versión anterior", f"Antes se obtuvo exactitud {old_test['exactitud']:.1%} y costo {old_test['costo_esperado_por_1000']:.1f} por 1000, pero la comparación estaba mal calculada ({old_baseline['costo_esperado_por_1000']:.1f}) y había textos repetidos."),
            ("Corrección", f"Se quitaron {manifest['duplicados_eliminados']} repetidos, se calculó la clase mayoritaria desde entrenamiento y se hizo una nueva corrida final. El resultado anterior se conserva solo como declaración."),
            ("Privacidad", "No se usaron datos personales para entrenar. La app rechaza entradas con apariencia de dato personal y no guarda los mensajes que clasifica."),
        ], fontsize=8.6)
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page(pdf, "Conclusiones")
        write_blocks(fig, [
            ("Conclusión general", f"Se construyó una aplicación que responde casos nuevos en menos de dos segundos, muestra clase, probabilidad y umbral, y rechaza entradas fuera de dominio. El clasificador es propio: TF-IDF y una red pequeña, sin IA generativa ni modelo preentrenado."),
            ("Datos", f"Se trabajó con {summary['ejemplos_totales']} mensajes únicos y se revisaron {revision.get('casos', 0)} a mano en {revision.get('minutos', 0)} minutos. La coincidencia fue {revision.get('acuerdo', 0):.1%}; las diferencias quedan documentadas."),
            ("Evaluación", f"El costo bajó de {baseline_test['costo_esperado_por_1000']:.1f} a {metricas_test['costo_esperado_por_1000']:.1f} por 1000 casos, con exactitud {metricas_test['exactitud']:.1%}. La corrida final quedó cerrada y verificada por hash."),
            ("Umbral y probabilidad", f"El umbral de {test['decision_congelada']['umbral']:.2f} refleja que una queja perdida pesa más. El ECE en prueba de {test['calibracion_test']['ece_calibrada']:.3f} indica que la probabilidad sirve para ordenar y decidir con cuidado, no como verdad exacta."),
            ("Límites", "El uso queda limitado a mensajes de atención a cliente en español. Otros idiomas, otra jerga o datos personales requieren revisión humana."),
            ("Si falla en producción", f"Un ECE mayor a 0.15, un costo por encima de la regla sencilla, más del 10% de falsos negativos o una caída de 10 puntos de exactitud invalidaría el uso del modelo."),
            ("Comandos", "pip install -r requirements.txt\npython scripts/make_data.py\npython scripts/train.py\npython scripts/final_test.py\nstreamlit run src/app.py"),
        ], fontsize=8.6)
        pdf.savefig(fig)
        plt.close(fig)

    print(output)


if __name__ == "__main__":
    main()
