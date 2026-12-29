# NIMBUS
Proyecto de fin de carrera

<video src="https://github.com/user-attachments/assets/81e3e7e6-f69b-4400-98c2-996ae0d57bc2" autoplay loop muted playsinline width="600"></video>

## Organización del repositorio

```
NIMBUS/
├── config.py              Constantes de la planta (sitio, seguidor, módulos, inversor)
├── rutas.py               Rutas del proyecto (única fuente de verdad, ver abajo)
├── privado.py             Lee la info confidencial de Datos/privado.json
│
├── Datos/                 (ignorado por git, confidencial) TODOS los datos de entrada
│   ├── Datos crudos inversores <planta>/ tal cual los entregó la empresa
│   ├── Datos plantas PV cubico/          tal cual los entregó la empresa
│   ├── Datos solares <planta>/           tal cual los entregó la empresa
│   ├── privado.json                      nombre real de la planta (ver privado.py)
│   ├── Datos_procesados/                 GHI/GTI filtradas, potencias, matrices kc, strings_xy, ...
│   ├── Datos_inversor/                   curvas de eficiencia del inversor (hoja de datos)
│   └── McClear.csv, temperaturas.csv, P20_GHI_...(LCIM).csv, Análisis de Hincas.xlsx, ...
│
├── recurso_solar/         Recurso solar
│   ├── modelo_gti.py      Modelo GHI -> GTI (módulo central)
│   ├── ghi/               Lectura, filtrado y completado de GHI
│   ├── gti/               Lectura/filtrado de GTI y variantes del modelo de GTI
│   ├── clasificacion_kc/  Clasificación del cielo / índice de claridad kc
│   ├── urucon/            Trabajo URUCON (GHI/GTI medidas vs LCIM)
│   └── utils/             Utilidades generales y solares (incluye programas_Agustin)
│
├── equipos/               Modelado de equipos
│   ├── inversor/          Ajuste del modelo de inversor, análisis de entradas DC
│   ├── modulos/           Validación del modelo CEC de los módulos
│   ├── transformador/     Cuentas del transformador
│   ├── utils/             utils_equipos.py, utils_param_inv.py
│   └── obsoletos/
│
├── modelo_planta/         Modelo de la planta completa (GTI -> módulos -> inversor -> planta)
│   └── diagnostico/       Diagnóstico de sub/sobre-estimación del modelo
│
├── planta_real/           Análisis de los datos medidos de la planta
│   ├── filtrado/          Filtrado de potencia del medidor y de inversores
│   ├── potencia/          Análisis de potencia, factor de carga, mapas de calor
│   ├── pr/                Performance ratio (real y modelado)
│   ├── disponibilidad/    Disponibilidad de inversores
│   └── correlacion_recurso_potencia/
│
├── escenarios/            Escenarios sintéticos de nubosidad
│   ├── generar_escenario*.py, animar_escenario_*.py, analisis_escenarios.py, ver_inversores.py
│   ├── simulacion/        Simulación de la planta sobre los escenarios
│   ├── postproceso/       Tablas y gráficas de los análisis 1, 1b y 2
│   ├── figuras_tesis/     Figuras esquemáticas para el documento
│   └── series/            Series de escenarios generadas (entrada de la simulación)
│
├── topologia/             Topografía del terreno y disposición de mesas
├── pruebas/               Scripts de prueba
│
├── imagenes/              Figuras generadas, por tema (ignorado salvo las ya versionadas)
└── resultados/            Tablas y métricas generadas, por tema
```

## Rutas

Ningún script usa rutas relativas al directorio desde donde se ejecuta: todas
salen de `rutas.py`, así que cualquier script se puede correr desde cualquier
carpeta (`python planta_real/pr/implementar_analisis_PR_real.py`, desde VS Code, etc.).

Cada script en una subcarpeta empieza con:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[N]))  # raíz del proyecto
import rutas
```

y después usa, por ejemplo:

```python
pd.read_csv(rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv")
pd.read_csv(rutas.TEMPERATURAS)
fig.savefig(rutas.carpeta(rutas.IMAGENES / "planta_real" / "pr") / "pr_mensual.png")
```

Los imports entre módulos del proyecto son siempre absolutos desde la raíz
(`from modelo_planta.planta_completa import planta_completa`,
`from recurso_solar.utils.utils_general import calcular_metricas`, ...).
