# Picado de fases sísmicas en Colombia con un encoder-decoder

Ejercicio introductorio de arquitecturas **encoder-decoder**. Vamos a enseñarle a una red neuronal a encontrar, dentro de un sismograma, el instante exacto en que llegan las ondas **P** y **S** de un sismo, usando datos reales de la Red Sismológica Nacional de Colombia.


---

## 1. El problema, en palabras simples

Cuando ocurre un sismo, del foco salen dos tipos de ondas principales:

- **Onda P (primaria):** es la más rápida y llega primero. Comprime y estira el suelo en la dirección en que viaja.
- **Onda S (secundaria):** es más lenta y llega después. Sacude el suelo de forma perpendicular a la dirección de viaje.

Cada estación sismológica registra el movimiento del suelo en **3 componentes**: vertical (Z), norte-sur (N) y este-oeste (E). El resultado es un **sismograma**, que son tres series de tiempo muestreadas a 100 Hz (100 valores por segundo).

```
 Z  ~~~~~~~~~~~~~~~|\/\/\/\/\/\~~~~~~~~|\/\/\/\/\/\/\/\/\/\~~~~~~~
 N  ~~~~~~~~~~~~~~~|/\/\/\~~~~~~~~~~~~~~|/\/\/\/\/\/\/\/\/\/\/\~~~~
 E  ~~~~~~~~~~~~~~~|\/\/~~~~~~~~~~~~~~~~|\/\/\/\/\/\/\/\/\/\/\~~~~~
                   ^                    ^
                 llega P              llega S
```

**Picar una fase** significa marcar el instante exacto de esas llegadas. Con los tiempos de P y S de varias estaciones se calcula **dónde** fue el sismo, a **qué profundidad** y con **qué magnitud**. Hoy, en Colombia, buena parte de ese picado lo hacen o revisan analistas humanos del Servicio Geológico Colombiano (SGC). Es un trabajo lento, y por eso vale la pena automatizarlo.

## 2. ¿Por qué un encoder-decoder?

Queremos una respuesta **en cada instante de tiempo**: para cada una de las 3001 muestras de la ventana, la red debe decir qué tan probable es que ahí llegue una P, una S, o que sea solo ruido.

Entonces la entrada y la salida tienen la **misma longitud**:

| | Forma | Significado |
|---|---|---|
| Entrada | `3 × 3001` | Z, N, E durante 30 s |
| Salida | `3 × 3001` | P(onda P), P(onda S), P(ruido) en cada muestra |

Es exactamente el mismo problema que la **segmentación de imágenes**, donde se clasifica cada píxel, solo que aquí en 1D: se clasifica cada instante de tiempo. La arquitectura clásica para eso es el encoder-decoder, y en particular la **U-Net**.

### Las piezas

```
 entrada 3×3001
      │
 ┌────▼─────┐                                          ┌──────────┐
 │ Conv 1D  │─────────── skip connection ─────────────►│ Conv 1D  │──► salida 3×3001
 └────┬─────┘                                          └────▲─────┘     (softmax)
      │ ↓ reduce resolución                     ↑ aumenta   │
 ┌────▼─────┐                                          ┌────┴─────┐
 │ Conv 1D  │─────────── skip connection ─────────────►│ Conv 1D  │
 └────┬─────┘                                          └────▲─────┘
      │ ↓                                                 ↑ │
 ┌────▼─────┐                                          ┌────┴─────┐
 │ Conv 1D  │─────────── skip connection ─────────────►│ Conv 1D  │
 └────┬─────┘                                          └────▲─────┘
      │ ↓                                                 ↑ │
      └──────────────────► cuello de botella ─────────────┘
          ENCODER                                   DECODER
```

- **Encoder (el que "comprime"):** aplica convoluciones y va reduciendo la resolución temporal. En cada nivel la señal se vuelve más corta pero con más canales. Así aprende **qué** hay en la señal: "esto parece el inicio de un sismo".
- **Cuello de botella:** es la representación más compacta. Tiene poca resolución en el tiempo, pero mucha información abstracta.
- **Decoder (el que "reconstruye"):** sube la resolución de vuelta hasta 3001 muestras, para recuperar **dónde** exactamente ocurre cada cosa.
- **Skip connections:** conectan cada nivel del encoder con su par en el decoder. Sin ellas, el decoder tendría que adivinar los detalles finos que se perdieron al comprimir. Con ellas recupera la precisión temporal, que aquí es crítica porque un error de 0.5 s en la P mueve la ubicación del sismo varios kilómetros.
- **Softmax final:** en cada instante convierte las 3 salidas en probabilidades que suman 1.

El modelo que usamos, **PhaseNet** (Zhu & Beroza, 2019), es literalmente una U-Net 1D aplicada a sismogramas.

## 3. ¿Cómo se ven las etiquetas?

Un humano marca un solo instante, por ejemplo "la P llegó en la muestra 1500". Pero entrenar contra un único 1 rodeado de 2999 ceros es muy difícil para la red. Por eso la etiqueta se "suaviza" con una **campana gaussiana** centrada en el picado:

```
 P(onda P)  ____________/\____________________________
 P(onda S)  ________________________/\________________
 P(ruido)   ‾‾‾‾‾‾‾‾‾‾‾‾\/‾‾‾‾‾‾‾‾‾‾\/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾  (= 1 − P − S)
```

La red se entrena con **entropía cruzada** entre su salida y estas curvas. Para hacer una predicción, se busca el máximo de la curva de P o de S y, si supera un umbral (0.3), ese instante es el picado.

## 4. ¿Por qué Colombia?

Los modelos preentrenados que vamos a usar aprendieron con datos de California, Italia u otras regiones. Colombia es sismológicamente muy distinta:

- **Nido de Bucaramanga:** uno de los lugares con mayor concentración de sismos de profundidad intermedia (~150 km) del mundo.
- **Subducción del Pacífico:** la placa de Nazca se mete bajo Sudamérica.
- **Sismicidad cortical** en las fallas de los Andes, y **señales volcánicas** (Nevado del Ruiz, Galeras…).

**La pregunta del ejercicio:** ¿cuánto empeora un modelo entrenado en otro lugar al usarlo en Colombia, y cuánto se recupera si lo reentrenamos con datos colombianos (*fine-tuning*)? ¿Funciona igual en todos los regímenes tectónicos?

## 5. Estructura del repo

```
.
├── README.md
├── requirements.txt
├── descargar_datos.py      # baja eventos + formas de onda y arma el dataset
└── entrenar_phasenet.py    # fine-tuning y evaluación por régimen tectónico
```

## 6. Datos

| Qué | Dónde | Para qué |
|---|---|---|
| Formas de onda, red **CM** | Servicios FDSN ([red CM](https://www.fdsn.org/networks/detail/CM), DOI 10.7914/SN/CM) | Entrada de la red |
| Picados manuales P/S | Catálogo del SGC, exportado en QuakeML | Etiquetas |
| Catálogo de sismicidad | [Consulta experta del SGC](http://bdrsnc.sgc.gov.co/paginas1/catalogo/Consulta_Experta_Seiscomp/consultaexperta.php) | Explorar eventos |
| Picados automáticos ya publicados | [SeisMonitor in Colombia](https://seismonitor.readthedocs.io/en/latest/dataset.html) (CM, 2016–2022) | Comparación y punto de partida |

> ⚠️ La consulta pública del catálogo da ubicación y magnitud, pero normalmente **no** trae los tiempos P/S por estación. Para las etiquetas hay que pedirle al SGC una exportación en QuakeML con picados.

## 7. Cómo correrlo

Se recomienda Google Colab con GPU.

```bash
pip install -r requirements.txt

# 1) Arma el dataset (prueba pequeña primero)
python descargar_datos.py --quakeml eventos_sgc/*.xml --max-eventos 50

# 2) ¿Qué tan bien funciona el modelo "de afuera" sin tocarlo?
python entrenar_phasenet.py --datos datos_cm --pesos stead --solo-evaluar

# 3) Fine-tuning con datos colombianos
python entrenar_phasenet.py --datos datos_cm --pesos stead --epocas 30

# 4) Entrenado desde cero, para comparar
python entrenar_phasenet.py --datos datos_cm --pesos ninguno --epocas 30
```

Los resultados quedan en `resultados/metricas_*.csv`.

### Métricas

- **Precisión:** de los picados que hizo la red, ¿cuántos eran reales?
- **Recall:** de los picados reales, ¿cuántos encontró?
- **F1:** media armónica de las dos anteriores.
- **Residuo (s):** diferencia entre el picado de la red y el del analista. Un picado cuenta como correcto si |residuo| ≤ 0.5 s.

Todo se reporta por fase (P/S) y por régimen tectónico.

> Nota: la división train/dev/test se hace **por evento**, no por traza. Si un mismo sismo quedara en train y en test, la red "ya lo habría visto" y las métricas saldrían infladas. A esto se le llama *fuga de datos* (data leakage).

## 8. Ejercicios propuestos

1. **Visualiza.** Grafica 5 sismogramas con sus etiquetas gaussianas y las predicciones del modelo. ¿Dónde se equivoca?
2. **Baseline vs. fine-tuning.** Llena una tabla con el F1 de P y S antes y después. ¿Mejora más la P o la S? ¿Por qué crees?
3. **Por régimen.** ¿En cuál falla más el modelo de afuera: Bucaramanga, Pacífico o cortical?
4. **Sin skip connections.** Toma la U-Net, elimina las skip connections y reentrena. ¿Qué pasa con el residuo? Este experimento muestra para qué sirven.
5. **Ancho de la gaussiana.** Prueba `SIGMA = 5, 20, 50`. ¿Cómo cambia la precisión temporal?
6. **Cambia de modelo.** Repite con `sbm.EQTransformer`, que es un encoder-decoder con atención. ¿Vale la pena la complejidad extra?
7. **Pocas etiquetas.** Haz fine-tuning con el 10 %, 25 % y 50 % de los datos de entrenamiento. ¿Cuántos datos colombianos hacen falta?

## 9. Lecturas

### Para entender encoder-decoders (empieza aquí)
1. **Ronneberger, O., Fischer, P., & Brox, T. (2015).** *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597). La U-Net original. Lee la sección 2 y mira la figura 1: PhaseNet es esto mismo, pero en 1D.
2. **Long, J., Shelhamer, E., & Darrell, T. (2015).** *Fully Convolutional Networks for Semantic Segmentation.* CVPR. [arXiv:1411.4038](https://arxiv.org/abs/1411.4038). La idea de predecir "una etiqueta por píxel" con una red puramente convolucional.
3. **Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J.** *Dive into Deep Learning*, cap. 7 (CNN) y 10 (encoder-decoder). [d2l.ai](https://d2l.ai). Libro gratuito con código, para repasar bases.

### Los modelos que usamos
4. **Zhu, W., & Beroza, G. C. (2019).** *PhaseNet: a deep-neural-network-based seismic arrival-time picking method.* Geophysical Journal International, 216(1), 261–273. [doi:10.1093/gji/ggy423](https://doi.org/10.1093/gji/ggy423) · [arXiv:1803.03211](https://arxiv.org/abs/1803.03211). **Lectura principal.**
5. **Mousavi, S. M., Ellsworth, W. L., Zhu, W., Chuang, L. Y., & Beroza, G. C. (2020).** *Earthquake transformer—an attentive deep-learning model for simultaneous earthquake detection and phase picking.* Nature Communications, 11, 3952. [doi:10.1038/s41467-020-17591-w](https://doi.org/10.1038/s41467-020-17591-w). Un encoder con varios decoders y atención.

### Herramientas y datos
6. **Woollam, J., et al. (2022).** *SeisBench—A Toolbox for Machine Learning in Seismology.* Seismological Research Letters, 93(3), 1695–1709. [doi:10.1785/0220210324](https://doi.org/10.1785/0220210324). La librería que usamos.
7. **Münchmeyer, J., et al. (2022).** *Which Picker Fits My Data? A Quantitative Evaluation of Deep Learning Based Seismic Pickers.* JGR: Solid Earth, 127. [arXiv:2110.13671](https://arxiv.org/abs/2110.13671). Compara los pickers en muchos datasets; de aquí sale la metodología de evaluación.
8. **Mousavi, S. M., Sheng, Y., Zhu, W., & Beroza, G. C. (2019).** *STanford EArthquake Dataset (STEAD).* IEEE Access, 7. [doi:10.1109/ACCESS.2019.2947848](https://doi.org/10.1109/ACCESS.2019.2947848). El dataset global con el que se preentrenó el modelo.

### Colombia
9. **Castillo, E., Siervo, D., & Prieto, G. A. (2024).** *Colombian Seismic Monitoring Using Advanced Machine-Learning Algorithms.* Seismological Research Letters, 95(5), 2971–2985. [doi:10.1785/0220240036](https://doi.org/10.1785/0220240036). EQTransformer aplicado a la red CM (2016–2022). **Es el antecedente directo de este ejercicio.**
10. **Castillo Taborda, E. D. (2022).** *Monitoreo de la actividad sísmica del territorio colombiano usando aprendizaje profundo.* Tesis de Maestría en Geofísica, UNAL Bogotá. [repositorio.unal.edu.co/handle/unal/83173](https://repositorio.unal.edu.co/handle/unal/83173). En español; usa PhaseNet y EQTransformer sobre la red CM.
11. **Montejo, J., Arcila, M., & Zornosa, D. (2023).** *Integrated Seismic Catalog for Colombia.* Boletín Geológico, 50(1). [doi:10.32685/0120-1425/bol.geol.50.1.2023.665](https://doi.org/10.32685/0120-1425/bol.geol.50.1.2023.665). Contexto de la sismicidad del país.

### Panorama general (opcional)
12. **Mousavi, S. M., & Beroza, G. C. (2022).** *Deep-learning seismology.* Science, 377(6607), eabm4470. [doi:10.1126/science.abm4470](https://doi.org/10.1126/science.abm4470). Revisión de todo lo que se está haciendo con deep learning en sismología.

**Orden sugerido para leer:** 1 → 4 → 6 → 9 → 5. El resto, según curiosidad.

---

## Créditos de datos

Las formas de onda provienen de la Red Sismológica Nacional de Colombia, operada por el Servicio Geológico Colombiano:

> Servicio Geológico Colombiano (1993). *Red Sismológica Nacional de Colombia* [Data set]. International Federation of Digital Seismograph Networks. https://doi.org/10.7914/SN/CM
