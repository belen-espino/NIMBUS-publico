import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA, EMPRESA

import os
import glob
import pandas as pd
import numpy as np



def procesar_disponibilidad_inversores(ruta_carpeta):
    """
    Lee todos los archivos de disponibilidad en la carpeta especificada,
    consolida las series temporales y calcula métricas clave por inversor y globales.
    """
    # 1. Buscar todos los archivos Excel en la carpeta
    patron_archivos = os.path.join(
        ruta_carpeta, f"{EMPRESA}_Inversores disponibilidad_*.[xX][lL][sS][xX]"
    )
    archivos = glob.glob(patron_archivos)

    if not archivos:
        # Intento genérico por si varían las extensiones o nombres
        archivos = glob.glob(os.path.join(ruta_carpeta, "*.[xX][lL][sS][xX]")) + glob.glob(
            os.path.join(ruta_carpeta, "*.[xX][lL][sS]")
        )

    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos de Excel en la ruta: {ruta_carpeta}"
        )

    print(f"Se encontraron {len(archivos)} archivos para procesar.")

    dfs = []
    for archivo in archivos:
        try:
            df_temp = pd.read_excel(archivo)

            # Asegurar que la columna Fecha exista
            if "Fecha" in df_temp.columns:
                df_temp["Fecha"] = pd.to_datetime(df_temp["Fecha"])
                dfs.append(df_temp)
            else:
                print(
                    f"Advertencia: El archivo {os.path.basename(archivo)} no contiene la columna 'Fecha'."
                )
        except Exception as e:
            print(f"Error al leer {os.path.basename(archivo)}: {e}")

    if not dfs:
        raise ValueError("No se pudieron extraer datos válidos de los archivos.")

    # 2. Concatenar y consolidar datos
    df_raw = pd.concat(dfs, ignore_index=True)

    # Eliminar duplicados por fecha si los archivos se solapan
    df_raw = (
        df_raw.drop_duplicates(subset=["Fecha"])
        .sort_values(by="Fecha")
        .reset_index(drop=True)
    )

    # Normalizar nombres de columnas de inversores (ej. 'inverter' -> 'Inverter')
    columnas_renombradas = {}
    for col in df_raw.columns:
        if col != "Fecha":
            # Estandarizar formato: <planta> - Inverter X.YY - Availability (%)
            partes = col.split(" - ")
            if len(partes) >= 3:
                inv_name = partes[1].capitalize().replace("inverter", "Inverter")
                columnas_renombradas[col] = f"{partes[0]} - {inv_name} - {partes[2]}"
            else:
                columnas_renombradas[col] = col

    df_raw.rename(columns=columnas_renombradas, inplace=True)

    # Identificar columnas correspondientes a datos de inversores
    cols_inversores = [c for c in df_raw.columns if c != "Fecha"]

    # Convertir valores numéricos por seguridad
    for col in cols_inversores:
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

    # 3. Cálculo de Métricas por Inversor
    metricas_inversores = []

    for col in cols_inversores:
        serie = df_raw[col].dropna()
        if len(serie) == 0:
            continue

        # Extraer solo el identificador limpio del inversor (ej. Inverter 1.01)
        nombre_inversor = (
            col.replace(f"{NOMBRE_PLANTA} - ", "").replace(" - Availability (%)", "").strip()
        )

        disp_media = serie.mean()
        disp_mediana = serie.median()
        disp_min = serie.min()
        dias_totales = len(serie)
        dias_100 = (serie >= 99.9).sum()
        dias_falla_parcial = ((serie < 99.0) & (serie > 0)).sum()
        dias_falla_total = (serie == 0).sum()

        metricas_inversores.append(
            {
                "Inversor": nombre_inversor,
                "Disponibilidad Promedio (%)": round(disp_media, 2),
                "Mediana (%)": round(disp_mediana, 2),
                "Mínima Disponibilidad (%)": round(disp_min, 2),
                "Días Operativos (100%)": dias_100,
                "Días Indisponibilidad Parcial (<99%)": dias_falla_parcial,
                "Días Indisponibilidad Total (0%)": dias_falla_total,
                "Total Días Registrados": dias_totales,
            }
        )

    df_metricas_inv = pd.DataFrame(metricas_inversores)

    # 4. Cálculo de Métricas Diarias de Planta
    df_diario = pd.DataFrame()
    df_diario["Fecha"] = df_raw["Fecha"]
    df_diario["Disponibilidad Promedio Planta (%)"] = (
        df_raw[cols_inversores].mean(axis=1).round(2)
    )
    df_diario["Disponibilidad Mínima Inversores (%)"] = (
        df_raw[cols_inversores].min(axis=1).round(2)
    )
    df_diario["Inversores Operativos 100%"] = (df_raw[cols_inversores] >= 99.9).sum(
        axis=1
    )
    df_diario["Inversores Fuera de Servicio (0%)"] = (df_raw[cols_inversores] == 0).sum(
        axis=1
    )

    # 5. Resumen General de la Planta
    disp_global_planta = df_raw[cols_inversores].mean().mean()
    fecha_inicio = df_raw["Fecha"].min().strftime("%Y-%m-%d")
    fecha_fin = df_raw["Fecha"].max().strftime("%Y-%m-%d")

    resumen_planta = pd.DataFrame(
        [
            {
                "Período Inicio": fecha_inicio,
                "Período Fin": fecha_fin,
                "Días Totales Analizados": len(df_raw),
                "Total Inversores Monitorizados": len(cols_inversores),
                "Disponibilidad Global Promedio Planta (%)": round(
                    disp_global_planta, 3
                ),
            }
        ]
    )

    # 6. Imprimir Resumen en Consola
    print("\n" + "=" * 50)
    print("RESUMEN DE DISPONIBILIDAD DE PLANTA")
    print("=" * 50)
    print(f"Período: {fecha_inicio} a {fecha_fin}")
    print(f"Total Inversores: {len(cols_inversores)}")
    print(f"Disponibilidad Promedio Global: {disp_global_planta:.2f}%")
    print("\nTop 5 Inversores con Menor Disponibilidad Promedio:")
    print(
        df_metricas_inv.sort_values(by="Disponibilidad Promedio (%)")
        .head()
        .to_string(index=False)
    )
    print("=" * 50 + "\n")

    # 7. Guardar resultados consolidado en un archivo Excel
    # Incluye la hoja "Datos Consolidados" (datos crudos de la planta):
    # se guarda en Datos/ (confidencial, fuera de git)
    archivo_salida = rutas.DATOS_PROCESADOS / "Metricas_Disponibilidad_Inversores.xlsx"
    with pd.ExcelWriter(archivo_salida, engine="openpyxl") as writer:
        resumen_planta.to_excel(writer, sheet_name="Resumen General", index=False)
        df_metricas_inv.to_excel(
            writer, sheet_name="Métricas por Inversor", index=False
        )
        df_diario.to_excel(writer, sheet_name="Serie Diaria Planta", index=False)
        df_raw.to_excel(writer, sheet_name="Datos Consolidados", index=False)

    print(f"Proceso completado con éxito. Resultados guardados en: {archivo_salida}")


# Executar el script indicando la ruta correspondiente
if __name__ == "__main__":
    ruta_datos = rutas.DATOS_CRUDOS_INVERSORES
    procesar_disponibilidad_inversores(ruta_datos)
