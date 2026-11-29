import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import OOD_EXAMPLES, generate_corpus, stratified_split

SEED = 42
N = 1300
TRAIN_SIZE = 650
VAL_SIZE = 240


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data_dir = ROOT / "data"
    outputs_dir = ROOT / "outputs"
    data_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)

    df = generate_corpus(n=N, seed=SEED)
    train, val, test = stratified_split(df, seed=SEED, train_size=TRAIN_SIZE, val_size=VAL_SIZE)

    conjuntos = [set(train["text"]), set(val["text"]), set(test["text"])]
    if any(conjuntos[i] & conjuntos[j] for i in range(3) for j in range(i + 1, 3)):
        raise SystemExit("Hay textos repetidos entre particiones; no se escribe el dataset.")

    train = train.copy()
    val = val.copy()
    train["split"] = "train"
    val["split"] = "val"
    dev = pd.concat([train, val], ignore_index=True)
    dev_path = data_dir / "dev.csv"
    test_path = data_dir / "test.csv"
    ood_path = data_dir / "ood.csv"
    dev.to_csv(dev_path, index=False, encoding="utf-8")
    test.to_csv(test_path, index=False, encoding="utf-8")
    pd.DataFrame(OOD_EXAMPLES).to_csv(ood_path, index=False, encoding="utf-8")

    manifest = {
        "seed": SEED,
        "candidatos_generados": N,
        "duplicados_eliminados": N - len(df),
        "total_ejemplos": len(df),
        "train": len(train),
        "validacion": len(val),
        "prueba": len(test),
        "split": f"estratificado {len(train)}/{len(val)}/{len(test)} sobre textos únicos, semilla 42; sin texto repetido entre particiones; prueba aislada en data/test.csv",
        "etiquetado": "Yo generé el corpus con ayuda del asistente y asigné la etiqueta según la intención de cada plantilla; el 32% de los candidatos son casos limítrofes con superficie compartida y ruido irreducible declarado.",
        "who_labeled": "Las etiquetas automáticas se generaron con ayuda del asistente; yo etiqueté manualmente 120 casos de dev.csv en 20 minutos: 60 ambiguos sin reglas escritas y 60 con un criterio (30 claros y 30 ambiguos). El acuerdo global fue 74.2% (kappa = 0.483); en la segunda muestra con criterio fue 83.3% (kappa = 0.667), con 100% en casos claros y 66.7% en ambiguos. Reporto los 31 desacuerdos como ruido del montaje.",
        "tiempo_etiquetado": "La generación y el etiquetado automático tardaron menos de 1 minuto de cómputo; mis dos revisiones manuales tardaron 10 minutos cada una, 20 minutos en total.",
        "revision_manual": {
            "casos": 120,
            "minutos": 20,
            "acuerdo": 0.742,
            "kappa": 0.483,
            "desacuerdos": 31,
            "archivos": ["outputs/revision_etiquetas.csv", "outputs/revision_etiquetas_2.csv"],
            "criterio": "outputs/criterio_etiquetado.txt",
            "segunda_muestra": {
                "casos": 60,
                "minutos": 10,
                "acuerdo": 0.833,
                "kappa": 0.667,
                "desacuerdos": 10,
                "casos_claros": 30,
                "casos_ambiguos": 30,
                "acuerdo_claros": 1.0,
                "acuerdo_ambiguos": 0.667,
            },
        },
        "datos_personales": "Ninguno en entrenamiento, validación ni prueba: sin nombres, correos, teléfonos ni identificadores.",
        "test_sha256": sha256(test_path),
        "dev_sha256": sha256(dev_path),
        "correccion_declarada": "La versión original quedó archivada en outputs/version_original/ porque tenía textos duplicados entre particiones; esta versión regenera el corpus sin duplicados.",
        "reglas_uso": "data/test.csv solo se lee una vez desde scripts/final_test.py tras fijar modelo, calibración y umbral en validación.",
    }
    (data_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "ejemplos_totales": len(df),
        "textos_unicos": int(df["text"].nunique()),
        "duplicados_eliminados": N - len(df),
        "clase_queja": int((df["label"] == 1).sum()),
        "clase_consulta": int((df["label"] == 0).sum()),
        "longitud_promedio_palabras": float(df["text"].str.split().str.len().mean()),
        "ejemplos_ambigua_detectables": int(df["text"].str.contains("No es una queja|No quiero quejarme|Siento confusión|Me molesta", regex=True).sum()),
    }
    (outputs_dir / "data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
