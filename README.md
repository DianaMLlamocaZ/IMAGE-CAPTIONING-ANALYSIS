# IMAGE CAPTIONING - ANALYSIS

## 1) <ins>DESCRIPCIÓN</ins>
En este repositorio, implementé dos modelos de *Image Captioning* utilizando *Inception V3* como extractor de características en PyTorch.
- El "modelo 1" **(inject architecture)** utiliza un *encoder model* como extractor de características visuales de la imagen generando el *image embedding*, y un *decoder model* que toma ese *embedding* visual como paso inicial para generar el *caption*.
  
- El "modelo 2" **(merge architecture)**, en cambio, emplea dos *encoder models* para procesar cada tipo de dato de manera independiente:
    - *Encoder:* Utiliza el modelo *InceptionV3* para procesar la imagen y generar el *image embedding*, y una *GRU* exclusivamente de procesamiento de texto que produce el *sentence embedding*.
    - *Decoder:* El decoder suma ambos *embeddings* y utiliza el vector resultante para generar el *caption*.   


El objetivo de la implementación se enfoca en evaluar y comparar dos enfoques sobre la generación de captions:
- 1\) El impacto de la modificación de hiperparámetros y el diseño de la arquitectura del modelo.
- 2\) El análisis del efecto de la frecuencia de palabras y su aplicación mediante Class Weights.
  
Además, utilicé estrategias de *decoding* como *Greedy Approach*, *Vanilla Beam Search* con normalización por longitud y *Diverse Beam Search*, evaluadas a través de la métrica *BLEU Score*.

----

## 2) <ins>DATASET</ins>
- El *dataset* utilizado fue **Flickr 8k Dataset**, disponible en *Kaggle*.
- El conjunto de datos contiene 8091 imágenes, cada una anotada con 5 *captions*.


### <ins>2.1) DIVISIÓN DE DATOS</ins>
#### - ESTRATEGIA
La división de datos se realizó en base a la cantidad de imágenes para evitar *Data Leakage*, el cual podía haber ocurrido si la partición recaía sobre el total de *captions*.

#### - DISTRIBUCIÓN DE SPLITS
Las particiones se distribuyeron de la siguiente manera:

<div align="center">

|    Split   | Porcentaje | Imágenes | Captions |
|:----------:|:----------:|:--------:|:--------:|
|    Train   |     70%    |   5564   |   28320  |
| Validation |     20%    |   1618   |   8090   |
|    Test    |     10%    |    809   |   4045   |

<small>**NOTA:** A cada imagen le corresponde 5 *captions*.</small>

</div>

----

## 3) <ins>PREPROCESAMIENTO DE DATOS</ins>

### <ins>3.1) IMAGEN</ins>
El preprocesamiento de las imágenes se realizó de acuerdo al modelo *Inception V3*, y se describe a continuación:

#### 1) **Resize 299**:
  - Redimensionado del lado más pequeño de la imagen para mantener el *ratio* ancho*alto.
  
#### 2) **Center Crop 299**:
  - Recorte central de la imagen para obtener una matriz cuadrada sin alterar el *ratio*.
  
#### 3) **Conversión a tensor**:
  - Transformación de imágenes PIL a tensores de PyTorch.
  
#### 4) **Normalización**:
  - Aplicación de normalización usando *mean*=[0.485,0.456,0.406] y *std*=[0.229,0.224,0.225] sobre los tres canales de la imagen, adaptado al modelo *Inception V3*.

<p align="center">
  <sub>Preprocesamiento de imágenes</sub>
</p>

<p align="center">
  <img src="./Images/PreprocesamientoImagen.jpg">
</p>

====

### <ins>3.2) CAPTIONS</ins>

#### <ins>3.2.1) VOCABULARIO</ins>
- El vocabulario está compuesto por palabras que tienen una frecuencia de aparición mayor o igual a cinco en el conjunto de datos de entrenamiento.
- El vocabulario se encarga de mapear cada palabra con su ID Token.
- Se asignan valores predeterminados para los tokens especiales:<br>
        ```{"<pad>": 0, "<unk>": 1, "<start_seq>": 2, "<end_seq>": 3}```
- Tamaño final del vocabulario: 2463

#### <ins>3.2.2) PREPROCESAMIENTO DE CAPTIONS</ins>
El preprocesamiento de *captions* comprende las etapas de normalización de texto y su conversión a secuencia de ID Tokens como *input* para el *decoder*:

- Conversión a minúsculas
- Eliminación de signos de puntuación
- Limpieza de espacios al inicio y fin del *caption* preprocesado.
- Mapeo del *caption* preprocesado (*string*) a una secuencia de *ID Tokens* (tensor numérico).<br>

<p align="center">
  <sub>Preprocesamiento de captions</sub>
</p>

<p align="center">
  <img src="./Images/PreprocesamientoSecuencia.jpg">
</p>


> **NOTA**:<br>
> - Si una palabra se encuentra en el *caption* preprocesado y NO en el vocabulario, se le asigna el token "\<unk>".<br>
> - Cada tensor numérico de *ID Tokens* inicia y finaliza con los tokens "<start_seq>" y "<end_seq>", respectivamente.

----

## 4) <ins>ARQUITECTURA</ins>

### <ins>4.1) MODELO 1 - INJECT ARCHITECTURE</ins>

- **Encoder**:
    - Utiliza el modelo *Inception V3*, como extractor de características, para generar el *embedding* de la imagen.<br>
- **Decoder**:
    - El *decoder* toma como *hidden state* inicial el *embedding* de la imagen generada por el *encoder* y genera el *caption* iterativamente, actualizando el *hidden state* en cada paso.

A continuación, se describe cada componente detalladamente: 

#### <ins>4.1.1) ENCODER</ins>
- Primero, se congelan todas las capas del modelo *Inception V3*, ya que se utiliza únicamente como *feature extractor* para generar los *embeddings* de las imágenes.
  
- Se remueve la última capa de clasificación del modelo, y se cambia por una *Identity Layer* que mantiene las 2048 dimensiones resultantes de la transformación de la capa anterior.
  
- Se conecta la *Identity Layer* a una capa lineal que mapea las 2048 dimensiones a '*embed_img_size*' dimensiones, donde '*embed_img_size*' se definió con un valor de 256.

<p align="center">
  <sub>Arquitectura del Encoder</sub>
</p>

<p align="center">
  <img src="./Images/EncoderLast.jpg" width=600>
</p>

> **NOTA:** El *embedding* de la imagen debe tener la misma cantidad de dimensiones que el *embedding* de cada palabra.

====

#### <ins>4.1.2) DECODER</ins>
##### <ins>4.1.2.1) CAPAS:</ins>
- ***Embedding Layer***:
    - **Función:** Convertir el tensor de secuencia de *ID tokens* a tensores de secuencia de *embeddings*.
      
    - **Input Size:** Tamaño del vocabulario --> 2463
  
    - **Output Size:** '*emb_text_size*' --> Definido con un valor de 256<br>

> **NOTA:** El *embedding* de la imagen ('*embed_img_size*') y el *embedding* de cada palabra ('*emb_text_size*') tienen el mismo valor porque se concatenan sobre la dimensión de secuencia (dim=1) antes de pasar a la capa GRU.

---
    
- ***GRU***:
    - **Función:** Generar el *caption* actualizando iterativamente su *hidden state*.
      
    - **Input Size:** '*embed_img_size*' o *'emb_text_size'* (tienen el mismo valor).
      
    - **Hidden Size:** '*hidden_size*' --> Definido con un valor de 128 y 256 (misma arquitectura, diferentes hiperparámetros).
        
> **NOTA:** La generación de *captions* es iterativa y a nivel de palabra, iniciando con el *embedding* de la imagen como tensor inicial en el *time step* 0. 

---

- ***Classification Layer***:
    - **Función**: Predicción de la siguiente palabra en la generación del *caption*.

    - **Input Size:** '*hidden_size*' --> 128 o 256 (diferentes hiperparámetros).
 
    - **Output Size:** Tamaño del vocabulario --> 2463

> **NOTA:** La generación de *captions* es a nivel de palabra. En ese sentido, la capa de clasificación tiene 2463 neuronas, correspondientes a las palabras del vocabulario.

<p align="center">
  <sub>Arquitectura del Decoder</sub>
</p>

<div align="center">
  <img src="./Images/Decoder.jpg">
</div>


##### <ins>4.1.2.2) FLUJO DE GENERACIÓN DE *CAPTIONS*:</ins>
- **Dinámica temporal ('n' pasos)**:
    - Para cada *caption*, el proceso se ejecuta mediante un bucle iterativo de 'n' pasos, donde 'n' representa la cantidad de pasos definidos en la inferencia, o la longitud máxima entre todos los *captions* si se utiliza procesamiento en *batches* para el entrenamiento.
 
- **Paso inicial (t=0)**:
    - Se utiliza el *embedding* de la imagen como el *input* inicial de la capa GRU para establecer el contexto visual y realizar la predicción del primer *token* (que corresponde al token '\<start_seq>' debido a la forma de inferencia definida en la implementación).

- **Propagación y actualización de memoria**:
    - Para t>0, la GRU procesa el *input* actual y actualiza su *hidden state*, manteniendo la memoria activa desde t=0 hasta el paso actual para la generación del *caption*.

- **Criterio de terminación**:
    - **Inferencia:**
        - Las iteraciones continúan de forma secuencial hasta que el modelo prediga el token '\<end_seq>' o si alcanza el límite máximo de pasos definidos.
    - **Entrenamiento:**
        - El bucle se ejecuta durante los 'n' pasos, que representa la longitud máxima entre todos los *captions* del *batch*, aplicando un manejo de *padding* en la función de pérdida (*ignore_padding*) para evitar que el *padding token* afecte el cálculo del gradiente en las secuencias.

<p align="center">
  <sub>Generación de captions (decoder): entrenamiento - inferencia</sub>
</p>

<div align="center">
  <img src="./Images/DecoderCaptions.jpg">
</div>

----

### <ins>4.2) MODELO 2 - MERGE ARCHITECTURE</ins>

- **Encoder:**
  - Utiliza dos *encoders* individuales para ambos tipos de datos:
    - Imagen: *Inception V3*
    - Texto: *GRU*

- **Decoder:**
  - Suma ambos *embeddings* (imagen y texto) y genera el *caption*

#### <ins>4.2.1) ENCODERS</ins>
- **Imagen:** Utiliza las mismas configuraciones del [*encoder* del modelo 1](#411-encoder).

- **Texto:**
  - **Embedding Layer:**
    - Convierte la secuencia de ID *tokens* a una secuencia de *embeddings*.
  - **GRU:**
    - Procesa la secuencia de *embeddings* y genera un vector de contexto.
  - **Linear Projection:**
    - Proyecta el vector de contexto a una dimensión de igual tamaño que el *image embedding*, definido con un valor de 256.


#### <ins>4.2.2) DECODER</ins>

##### <ins>4.2.2.1) CAPAS</ins>
- **Multimodal Layer:**
  - En cada *timestep* se suman los *embeddings* de imagen y texto, y se proyectan a un espacio latente multimodal de 128 dimensiones

- **Classification Layer:**
  - Toma el *embedding* multimodal y lo utiliza para predecir la siguiente palabra del *caption* a generarse.
  
<p align="center">
  <sub>Arquitectura conjunta - Merge model (encoders, decoder)</sub>
</p>

<p align="center">
  <img src="./Images/ArchitectureMerge.JPG" width=600>
</p>

#### <ins>4.2.2.2) FLUJO DE GENERACIÓN DE CAPTIONS
  - A diferencia del modelo 1 (*inject architecture*), en el modelo actual se procesa, de manera individual, cada tipo de dato (imagen y texto); es decir, utiliza dos *encoders*.
  - El *decoder*, en cambio, proyecta el *embedding* suma resultante a un espacio latente de 128 dimensiones, que se utiliza, posteriormente, en la generación del *caption*
  - A continuación, se muestra el diagrama de generación de *captions* del modelo actual:
    
<p align="center">
  <sub>Generación de captions - Merge model (encoders, decoder)</sub>
</p>

<div align="center">
  <img src="./Images/Timesteps_MergeArchitecture.JPG" width=600>
</div>

----

## 5) <ins>DATASET</ins>
Se creó un *custom dataset*, utilizando la clase predeterminada de PyTorch.

- **Almacenamiento (en \_\_init_\_\):**
    - Carga y almacena, en dos listas, los ID de las imágenes y los *captions*.
      
- **Valores de retorno (en \_\_getitem_\_\):**
    - Preprocesa la imagen y el *caption* con las [funciones de preprocesamiento de datos definidas](#3-preprocesamiento-de-datos).
    - Retorna el tensor de la imagen y el tensor de secuencia de ID Tokens del *caption*, listos para utilizarse en el *Encoder* y *Decoder*.

----

## 6) <ins>DATALOADER</ins>
Se utiliza la clase *DataLoader* de PyTorch para permitir el entrenamiento mediante *batches*, empleando la función auxiliar *collate_fn*:

- **Función:**
    - Permite el entrenamiento paralelo en *batches*.
      
- **Alineación de secuencias (*collate_fn*):**
    - 1\) Se calcula la longitud exacta, de cada tensor de *caption* dentro del *batch*, para determinar la longitud máxima de secuencia.
      
    - 2\) Para cada muestra en el *batch*, se obtiene la diferencia entre la longitud máxima y el tamaño de su *caption*.
      
    - 3\) Se genera un tensor de ceros, equivalente a la diferencia calculada, que se concatena al tensor original de la muestra para aplicar *padding* si la secuencia actual es menor a la longitud máxima detectada en el *batch*.

----

## 7) <ins>ENTRENAMIENTO</ins>
El entrenamiento optimiza conjuntamente los parámetros de ambos modelos.

#### 7.1) <ins>ESTRATEGIA DE SECUENCIA Y TEACHER FORCING:</ins>

- ***Timestep* (t=0):**
  - Modelo 1 - Inject Architecture:
    - Al inicio del bucle iterativo, el tensor de la imagen se concatena como el primer elemento de la secuencia de entrada (dim=1), estableciendo el contexto visual como primer paso (*step*) en la *GRU Layer*.
  - Modelo 2 - Merge Architecture:
    - Se procesa el tensor de la imagen y el token inicial *(<start_token>)* en el primer paso, generando 2 *embeddings* individuales. Posteriormente, el vector suma resultante se proyecta a un espacio latente de 128 dimensiones para generar el *caption*, y así, sucesivamente, para cada *timestep*.
    
- **Implementación de *teacher forcing*:**
    - Durante la fase de entrenamiento, el modelo no utiliza sus propias predicciones anteriores como entrada para el siguiente paso. En cambio, se utiliza la estrategia *teacher forcing* para utilizar directamente los *embeddings* del *caption* real en cada paso del bucle para estabilizar el aprendizaje y convergencia.
 
- **Criterio de terminación:**
    - El bucle se ejecuta durante '*seq_length-1*' pasos. Esto evita que el *token* *'\<end_seq>'* se procese como *input* para generar un paso posterior, permitiendo que el *decoder* aprenda a predecir cuándo finalizar la generación del *caption*.
  

#### 7.2) <ins>FUNCIÓN DE PÉRDIDA Y PADDING:</ins>
- **Cálculo de logits:**
    - En cada iteración, el *hidden state* de la *GRU Layer* pasa por la capa de clasificación para generar *logits* (que representa la distribución de probabilidad no normalizada) sobre el espacio total del vocabulario (2463 clases/palabras).<br>
      Los tensores resultantes se concatenan y permutan a las siguientes dimensiones:<br>
      <div align="center">
        
      ```[batch_size,vocab_size,sequence_length]```
      
      </div>
      
      para evaluarse de forma multidimensional utilizando la *Cross Entropy Loss Function* de PyTorch.

- **Ignore index - Loss function:**
    - Debido a que las secuencias en un mismo *batch* contienen diferentes longitudes, se utiliza la técnica *padding* para permitir el entrenamiento paralelo.<br> Con la finalidad de evitar que el modelo calcule gradientes sobre estos valores 'vacíos', se emplea el parámetro "*ignore_index=0*" en la *Cross Entropy loss function*, haciendo referencia al *padding token* para que no afecte el entrenamiento.

----

## 8) <ins>INFERENCIA</ins>
En la etapa de inferencia, es decir, generación de *captions*, se utilizaron los tres siguientes enfoques: *Greedy Approach*, *Vanilla Beam Search* (normalizado por longitud) y *Diverse Beam Search*.

### 8.1) <ins>GREEDY APPROACH</ins>
- En cada paso de generación, se selecciona el *token* con mayor probabilidad hasta que se prediga el *<end_seq> token*.

<p align="center">
  <img src="./Images/GreedySearch.jpg" width=400>
</p>

====

### 8.2) <ins>VANILLA BEAM SEARCH (*length normalization*)</ins>

#### 8.2.1) <ins>PROBABILIDAD CONJUNTA</ins>
- Beam Search se basa en la probabilidad conjunta de eventos dependientes. Es decir, en la multiplicación de las probabilidades en cada paso de generación del *caption* (secuencia).
  
<p align="center">
  <img src="./Images/ProbabilidadConjunta.JPG" width=400>
</p>

---

#### 8.2.2) <ins>BEAM SEARCH</ins>

- En cada paso *‘t’* se seleccionan las *'n'* (*beam width*) secuencias con mayor probabilidad conjunta a partir de los candidatos, generando los *active beams* (*beams* activos):

<p align="center">
  <img src="./Images/BeamSearch.jpg" width=400>
</p>

 > **NOTA:** Este proceso finaliza cuando se ejecutan los ‘T’ pasos máximos permitidos o cuando el modelo genere simultáneamente el *token "<end_seq>"* sobre los *beams* activos.

---

#### 8.2.3) <ins>PRODUCTORIA A SUMATORIA</ins>

- Dado que la probabilidad es un número de rango [0-1], a medida que la secuencia sea de mayor longitud, la probabilidad conjunta de la secuencia tenderá a cero, lo que puede generar problemas de estabilidad numérica.

- En ese caso, en vez de utilizar la notación de multiplicación para representar la probabilidad conjunta, se utilizarán logaritmos, cambiando la productoria a una sumatoria:

<table align="center" style="border: none;">
  <tr>
    <td align="center" style="vertical-align: middle; border: none;">
      <img src="./Images/Productoria_ProbabilidadConjunta.JPG" width="350" height="120" style="object-fit: contain;" />
    </td>
    <td align="center" style="vertical-align: middle; border: none;">
      <img src="./Images/Sumatoria_ProbabilidadConjunta.JPG" width="350" height="120" style="object-fit: contain;" />
    </td>
  </tr>
  <tr>
    <td align="center" style="vertical-align: top; border: none; font-size: 0.9em; padding-top: 8px;">
      <b>Figura A:</b> Productoria de probabilidades (rango [0-1]).
    </td>
    <td align="center" style="vertical-align: top; border: none; font-size: 0.9em; padding-top: 8px;">
      <b>Figura B:</b> Sumatoria en el espacio logarítmico (valores negativos).
    </td>
  </tr>
</table>

> **NOTA:** La variable ‘X’ representa el *embedding* de la imagen. Es decir, la probabilidad conjunta de la secuencia está condicionada tanto por el *image embedding* como por la secuencia base (los *tokens* generados en los pasos anteriores).

---

#### 8.2.4) *<ins>LENGTH NORMALIZATION</ins>*

- Finalmente, sobre los *beams* completos se aplica normalización por longitud. Este paso es fundamental, ya que a medida que una secuencia se extiende, su probabilidad conjunta disminuye debido a la multiplicación con valores en un rango de [0-1].<br>

- En el espacio logarítmico, esto se traduce en valores cada vez más negativos (alejándose del valor 0 que representa la máxima probabilidad).
De esta manera, al normalizar la probabilidad conjunta por la longitud de la secuencia, se reduce el sesgo hacia oraciones más cortas: 

<p align="center">
  <img src="./Images/NormalizacionLongitud.jpg" width=400>
</p>

> **NOTA:** Como se visualiza en la gráfica, al normalizar la probabilidad conjunta por su longitud, la secuencia 5 (*S5*) obtiene una puntuación mayor que la secuencia 4 (*S4*) sin importar el *length*.


<h3 align="center" style="font-size: 1.17em; font-weight: bold;">
--> Esta lógica del algoritmo <i>Beam Search</i> y normalización fueron integradas conjuntamente en la inferencia del modelo para la generación de <i>captions</i>
</h3>

----

## 9) <ins>MÉTRICA DE EVALUACIÓN: *BLEU SCORE*</ins>

----

## 10) <ins>MODELO ENTRENADO INICIAL</ins>
- Inicialmente, se entrenó el modelo de *inject architecture* con los siguientes hiperparámetros:

<div align="center">
  
| **Hiperparámetros** | **Valor** |
|:-------------------:|:---------:|
|    embed_img_size   |    256    |
|  embed_caption_size |    256    |
|     hidden_size (GRU)    |    128    |
|      num_layers (GRU)     |     1     |
|    l_r_img_model    |    1e-5   |
|    l_r_dec_model    |    5e-4   |
|    épocas máximas   |    100    |
|    Early Stopping   |     Sí    |

</div>

- **Encoder:**
    - **Capas:** *Inception V3* --> *Linear Layer*
    - ***Output dimensions* (respectivamente):** 2048 dims --> 256 dims
      
- **Decoder:**
    - **Capas:** *Embedding Layer* --> *GRU Layer* --> *Classification Layer*
    - ***Output dimensions* (respectivamente):** 256 dims --> 128 dims --> 2463 dims

----

## 11) <ins>DISEÑO EXPERIMENTAL</ins>

### 11.1) <ins>*BEAM SEARCH*: *CAPTIONS GENERADOS*</ins>


### 11.2) <ins>*LOGITS*: *CLASIFFICATION LAYER*</ins>
- Dado que el algoritmo *Beam Search* generaba *captions* similares, cambiando únicamente las palabras al final de la oración, se decidió visualizar los valores numéricos de la distribución de probabilidad de la capa de clasificación, obteniendo los siguientes resultados: 

<p align="center">
  <img src="./Images/Logits_No_Temperature.JPG">
</p>


> **NOTA:** De la gráfica, se observó que el modelo asignó probabilidades muy altas a ciertas palabras durante la generación de *captions* del *Beam Search*:<br>

<table align="center" style="border: none; width: 100%;">
  <tr>
    <td align="left" style="vertical-align: top; border: none; width: 50%; padding-right: 15px; border-right: 1px solid #d0d7de;">
      <b>Paso inicial (t=1)</b><br>
      • <b>65%</b> - Índice de la palabra 48<br>
      • <b>7%</b> - Índice de la palabra 41<br>
      • <i>...y así sucesivamente</i>
    </td>
    <td align="left" style="vertical-align: top; border: none; width: 50%; padding-left: 15px;">
      <b>Paso siguiente (t=2)</b><br>
      • <b>26%</b> - Índice de la palabra 27<br>
      • <b>20%</b> - Índice de la palabra 28<br>
      • <i>...y así sucesivamente</i>
    </td>
  </tr>
</table>

--> **OBSERVACIÓN:** Esto ocasiona que el algoritmo *Beam Search* continúe eligiendo la misma secuencia solo por tener una mayor probabilidad conjunta, evitando considerar otras ramas de secuencias.



### 11.3) <ins>PROBLEMA ENCONTRADO: PROBABILIDAD ALTA SOBRE CIERTOS *TOKENS*</ins>

- Debido al motivo anterior (probabilidades altas sobre ciertos *tokens*), se decidió utilizar un factor de escala '*temperature*' sobre los *logits*, antes de que se normalicen a un rango [0-1] (probabilidades) mediante la *SoftMax Function*, para uniformizar la distribución de probabilidad de la capa de clasificación y visualizar el efecto que tiene sobre las *captions* generadas del algoritmo *Vanilla Beam Search* con normalización por longitud:<br>

#### **11.3.1) <ins>SOLUCIÓN 1: *TEMPERATURE* - *SOFTMAX FUNCTION*</ins>**

- **FÓRMULA:**

<p align="center">
  <img src="./Images/Softmax-Temperature.JPG" width=400>
</p>

> **NOTA:** Mientras mayor sea el valor de *temperature*, más uniforme se vuelve la distribución de probabilidad, lo que incrementa la aleatoriedad entre diversos *tokens* y reduce las magnitudes altas de probabilidad.


- **APLICACIÓN:**
  - Se empleó un valor de *temperature*=5 sobre los logits antes de convertirse a probabilidad, logrando 'uniformizar' la distribución

<p align="center">
  <img src="./Images/Logits_No_Temperature.JPG" width=350> <img src="./Images/Logits_SI_Temperature.JPG" width=350>
</p>

<p align="center">
  <sub> Figura: (izquierda) Probabilidades sin temperature. (derecha) Probabilidades con temperature.</sub>
</p>


- **OBSERVACIÓN:**
  - Si bien la *temperature* uniformizó las probabilidades del modelo, las secuencias generadas por el algoritmo *Beam Search* continuaron generando pequeñas diferencias al final de cada *caption*, no habiendo diversidad en las secuencias generadas.<br>
  
  - Ante dicha situación, se evaluaron dos enfoques para identificar cuál de ellos tiene un mayor impacto en la generación y diversidad de *captions* del algoritmo *Beam Search*:<br>
    - [1\) Influencia de la arquitectura del modelo](#12-arquitectura-del-modelo)
    - [2\) Impacto de los *Class Weights* en las palabras](#13-class-weights-sobre-las-palabras)
    - [Resultados](#144-resumen-de-resultados-en-el-conjunto-de-validación)
    
---

## 12) <ins>ARQUITECTURA DEL MODELO</ins>

Con la finalidad de identificar si la arquitectura del modelo impacta en el rendimiento general y en la diversidad de las secuencias generadas del algoritmo *Beam Search*, se entrenó y comparó la misma arquitectura utilizando diferentes hiperparámetros:

### 12.1) <ins>HIPERPARÁMETROS</ins>
<div align="center">

| **Hiperparámetros**   | **Modelo inicial (Inject Arch.)** | **Modelo 2 (Inject Arch.)** |
|-----------------------|--------------------|--------------|
| embed_img_size        | 256                | 256          |
| embed_caption_size    | 256                | 256          |
| **hidden_size (GRU)** | **128**            | **256**      |
| num_layers (GRU)      | 1                  | 1            |
| l_r_img_model         | 1e-5               | 1e-5         |
| l_r_dec_model         | 5e-4               | 5e-4         |
| Early Stopping        | Sí                 | Sí           |

</div>

<div align="center">

| **Hiperparámetros**   | **Merge Modelo (Merge Arch.)** |
|-----------------------|--------------------|
| embed_img_size        | 256                |
| embed_text_size       | 512                |
| hidden_size (GRU)     | 128                |
| shape_img_proj        | 256                |
| comb_mult_proj        | 128                |
| num_layers (GRU)      | 1                  |
| l_r_img_model         | 1e-5               | 
| l_r_dec_model         | 5e-4               |
| Early Stopping        | Sí                 |

</div>

### 12.2) <ins>EVALUACIÓN</ins>

#### 12.2.1) <ins>RENDIMIENTO GENERAL</ins>

- Rendimiento general de la calidad sintáctica de la secuencia generada sobre las *captions* de referencia en el *dataset* de validación:

<div align="center">
  
| Estrategia de decodificación           | Métrica BLEU | Modelo inicial | Modelo 2 | Merge Modelo (Merge Arch.) |
|----------------------------------------|--------------|----------------|----------|---------------------|
| *Greedy Search*                        | BLEU-1       | 0.4185         | 0.4949   | 0.5015              |
| *Greedy Search*                        | BLEU-2       | 0.2577         | 0.3163   | 0.3192              |
| *Greedy Search*                        | BLEU-3       | 0.1553         | 0.1975   | 0.1931              |
| *Greedy Search*                        | BLEU-4       | 0.0946         | 0.1233   | **                  |
| *Vanilla Beam Search* (*beam width*=4) | BLEU-1       | 0.4642         | 0.5343   | 0.5191              |
| *Vanilla Beam Search* (*beam width*=4) | BLEU-2       | 0.2784         | 0.3457   | 0.3343              |
| *Vanilla Beam Search* (*beam width*=4) | BLEU-3       | 0.1740         | 0.2227   | 0.2118              |
| *Vanilla Beam Search* (*beam width*=4) | BLEU-4       | 0.1111         | 0.1445   | **                  |

</div>

- **Resultados:**
  - El "modelo 2" tuvo mejor rendimiento que el modelo inicial.
  - Aumentar las dimensiones del *hidden state* permitió mayor rendimiento general. 
  - El modelo con *merge architecture* presentó mayor rendimiento que el modelo inicial, pero similar al modelo 2.

> **NOTA:**
> Para la evaluación de las *captions* generadas mediante el algoritmo *Vanilla Beam Search*, se seleccionó la secuencia generada con mayor probabilidad conjunta para cada imagen y se evaluó el desempeño global sobre todo el *dataset* de validación.


#### 12.2.2) <ins>DIVERSIDAD DE *CAPTIONS* GENERADOS</ins>

- Cuantifica la diversidad de *captions* generados sobre cada imagen, en el *dataset* de validación, a través de la métrica *Self BLEU-Score*:

<div align="center">
  
| Estrategia de decodificación           | Métrica SELF - BLEU SCORE | Modelo inicial | Modelo 2 | Merge Modelo (Merge Arch.)  |
|----------------------------------------|---------------------------|----------------|----------|-----------------------------|
| *Vanilla Beam Search* (*beam width*=4) | SELF BLEU-1               | 0.8845         | 0.8704   | 0.8909                      |
| *Vanilla Beam Search* (*beam width*=4) | SELF BLEU-2               | 0.8618         | 0.8395   | 0.8649                      |
| *Vanilla Beam Search* (*beam width*=4) | SELF BLEU-3               | 0.8385         | 0.8145   | 0.8438                      |
| *Vanilla Beam Search* (*beam width*=4) | SELF BLEU-4               | 0.8152         | 0.7873   | **                          |

</div>

- **Resultados:**
  - El "modelo 2" obtuvo mayor diversidad en los *captions* generados, sobre el *dataset* de validación, que el modelo inicial y el *merge model*.

> **NOTA:** Mientras más cercano a 0 sea el valor de la métrica *Self BLEU-Score*, más diversos son los *captions* generados sobre cada imagen en el *dataset* de validación. 

---

## 13) <ins>*CLASS WEIGHTS* SOBRE LAS PALABRAS</ins>

Dado que el modelo continuaba generando las mismas secuencias con variaciones únicamente al final del *caption*, se optó por asignar *class weights* a las palabras, en base a su frecuencia de aparición, sobre la *loss function*

### 13.1) <ins> VISUALIZACIÓN DE *TOKENS* PREDICHOS CON PROBABILIDAD MÁS ALTA</ins>

#### 13.1.1) <ins>DIFERENCIA DE LOGARITMOS DE SECUENCIAS</ins>
- Con la finalidad de visualizar los *tokens* a los que el modelo asigna una probabilidad alta en comparación a otros (sesgo), se realizó la **comparación por secuencias** utilizando la **diferencia de sus logaritmos** de aquellas *sequences* que comparten una **raíz común**, a excepción del último *token*:

<div align="center">
  <img src="./Images/ProbabilidadesDiferenciaSecuencia.jpg" width=400>
</div>

- **¿Por qué se utilizó la diferencia de logaritmos entre secuencias de la misma raíz para identificar a los *tokens* con alta probabilidad?**
  - Porque la resta de las secuencias termina siendo la diferencia de log-probabilidades entre los *tokens* condicionales (último *token* de cada secuencia):
    
  $$
  \Delta \log P_{\text{seq}} = (\log P_{\text{raíz}} + \log P_{\text{token}_1}) - (\log P_{\text{raíz}} + \log P_{\text{token}_2})
  $$
  
  $$
  \Delta \log P_{\text{seq}} = \log P_{\text{token}_1} - \log P_{\text{token}_2}
  $$

  - En ese sentido, y utilizando las propiedades de logaritmos, la diferencia de las secuencias en términos logarítmicos se reduce matemáticamente a una razón de probabilidades:

  $$
  \Delta \log P_{\text{seq}} = \log P_{\text{token}_1} - \log P_{\text{token}_2} = \log \left( \frac{P_{\text{token}_1}}{P_{\text{token}_2}} \right)
  $$

- **Valor numérico (umbral) seleccionado para la diferencia de logaritmos**
  - Se tomaron únicamente los *tokens* cuya diferencia entre secuencias (que comparten una misma raíz a excepción del último *token*) es mayor o igual a 0.8:
  
$$
\Delta \log P_{\text{seq}} \ge 0.8
$$

  - Utilizando la fórmula logarítmica anterior:

$$
\log \left( \frac{P_{\text{token}_1}}{P_{\text{token}_2}} \right) \ge 0.8
$$


  - Aplicando la función exponencial en ambos lados de la inecuación:  

$$
e^{\log \left( \frac{P_{\text{token}_1}}{P_{\text{token}_2}} \right)} \ge e^{0.8}
$$

$$
\frac{P_{\text{token}_1}}{P_{\text{token}_2}} \ge e^{0.8} \approx 2.225
$$


- **Interpretación**
  - Un umbral de diferencia de 0.8 entre logaritmos de secuencias implica que el *token* 1 es, al menos, 2.225 veces más probable que el *token* 2.
  - Esto permite cuantificar el sesgo del modelo hacia ciertos *tokens* y explicar, de manera indirecta, la falta de *diversidad* entre *captions* durante la generación de secuencias.


#### 13.1.2) <ins>*TOKENS* CON PROBABILIDAD ALTA</ins>
- A continuación, se muestra la gráfica de los *tokens* que presentan una probabilidad significativamente mayor (2 veces mayor) respecto a otros, durante la generación de *captions* de una imagen de la *data* de validación.<br>
  Para ello, se utilizó el valor 0.8 como umbral entre la diferencia de los logaritmos de secuencias; es decir, *tokens* con probabilidad 2 veces mayor:

<div align="center">
  <img src="./Images/Tokens.JPG" width=350>
</div>

<p align="center">
  <sub>Frecuencia de aparición de <em>tokens</em> con probabilidad 2 veces mayor durante la generación del <em>caption</em> de muestra</sub>
</p>

====

### 13.2) <ins>ANÁLISIS EXPLORATORIO DE DATOS (EDA)</ins>
- Con el objetivo de visualizar si los *tokens* con 'mayor probabilidad' tienen una frecuencia de aparición alta en el *dataset* de entrenamiento, se realizó el análisis exploratorio de datos que permite visualizar las palabras más frecuentes en dicho conjunto de datos, obteniendo los siguientes resultados:

<div align="center">
  <img src="./Images/PalabrasFrecuentes.JPG" width=450>
</div>

- **Interpretación:**
    - Curiosamente, las palabras (*tokens*) a las que el modelo asigna una probabilidad alta son las que presentan una mayor frecuencia de aparición en la *data* de entrenamiento.

====

### 13.3) <ins>ASIGNACIÓN DE *CLASS WEIGHTS* A LAS PALABRAS</ins>
- Para comprobar numéricamente si el modelo está sesgado hacia las palabras frecuentes, se les asignó 'pesos', a cada una, generados a través de la siguiente fórmula:

<div align="center">
  <img src="./Images/ClassWeights.JPG" width=350>
</div>

> **NOTA:**<br>
> - MaxFrec: Valor máximo de frecuencia absoluta registrado entre todos los *tokens* del vocabulario de la *data* de entrenamiento.
> - Frec *i*: Frecuencia de aparición del *token* de índice *i*

- **Hiperparámetro alfa:** Controla la magnitud de los pesos.
  - **alfa = 1**: Sin escala (los *tokens* poco frecuentes pueden tener pesos desbalanceados).
  - **alfa = 0**: Normaliza los pesos reduciendo la magnitud.
  - **alfa cercano a 0**: Asigna un peso constante de 1 a todas las palabras (no normalización).
  - **Rango óptimo [0.2,0.5]**: Normaliza los pesos equilibradamente sin perder la magnitud.

- **Consideraciones:**
  - El peso de los *tokens* especiales se estableció en 1.
  - Para evitar pesos con valores *outliers*, los pesos iniciales se dividieron entre su media aritmética (manteniendo su magnitud), evitando desestabilización durante el entrenamiento.

====

### 13.4) <ins>EVALUACIÓN</ins>

#### 13.4.1) <ins>RENDIMIENTO GENERAL</ins>
- Rendimiento general de la calidad sintáctica de la secuencia generada sobre las *captions* de referencia en el *dataset* de validación, utilizando ***class weights*** sobre las palabras con **alfa=0.2**:

<div align="center">
  
| Estrategia de decodificación                                         | Métrica BLEU | Modelo inicial | Modelo 2 |
|----------------------------------------------------------------------|--------------|----------------|----------|
| *Greedy Search* y *Class Weight* (*alfa=0.2*)                        | BLEU-1       | 0.4768         | 0.5042   |
| *Greedy Search* y *Class Weight* (*alfa=0.2*)                        | BLEU-2       | 0.2908         | 0.3183   |
| *Greedy Search* y *Class Weight* (*alfa=0.2*)                        | BLEU-3       | 0.1745         | 0.1944   |
| *Greedy Search* y *Class Weight* (*alfa=0.2*)                        | BLEU-4       | 0.1044         | 0.1196   |
| *Vanilla Beam Search* (*beam width*=4) y *Class Weight* (*alfa=0.2*) | BLEU-1       | 0.4661         | 0.4883   |
| *Vanilla Beam Search* (*beam width*=4) y *Class Weight* (*alfa=0.2*) | BLEU-2       | 0.2807         | 0.2983   |
| *Vanilla Beam Search* (*beam width*=4) y *Class Weight* (*alfa=0.2*) | BLEU-3       | 0.1751         | 0.1877   |
| *Vanilla Beam Search* (*beam width*=4) y *Class Weight* (*alfa=0.2*) | BLEU-4       | 0.1098         | 0.1173   |

</div>

#### 13.4.2) <ins>DIVERSIDAD DE *CAPTIONS* GENERADOS</ins>
- Cuantifica la diversidad de *captions* generados sobre cada imagen, en el *dataset* de validación, utilizando ***class weights*** sobre las palabras con **alfa=0.2**, a través de la métrica *Self BLEU-Score*: 

<div align="center">

| Estrategia de decodificación                                         | Métrica SELF - BLEU SCORE | Modelo inicial | Modelo 2 |
|----------------------------------------------------------------------|---------------------------|----------------|----------|
| *Vanilla Beam Search* (*beam width*=4) y *Class Weight* (*alfa*=0.2) | SELF BLEU-1               | 0.8464         | 0.8523   |
| *Vanilla Beam Search* (*beam width*=4) y *Class Weight* (*alfa*=0.2) | SELF BLEU-2               | 0.8169         | 0.8246   |
| *Vanilla Beam Search* (*beam width*=4) y *Class Weight* (*alfa*=0.2) | SELF BLEU-3               | 0.7912         | 0.7998   |
| *Vanilla Beam Search* (*beam width*=4) y *Class Weight* (*alfa*=0.2) | SELF BLEU-4               | 0.7623         | 0.7703   |
  
</div>

----

## 14) <ins>COMPARACIÓN DE ENFOQUES Y RESULTADOS</ins>

Con la finalidad de interpretar los resultados obtenidos e identificar qué enfoque tuvo mayor impacto en la diversidad de generación de *captions*, se realizó la comparación entre ambos métodos en la *data* de validación:

### 14.1) <ins>MODELOS E HIPERPARÁMETROS</ins>

<div align="center">

| **Hiperparámetros**   | **Modelo inicial** | **Modelo 2** |
|-----------------------|--------------------|--------------|
| embed_img_size        | 256                | 256          |
| embed_caption_size    | 256                | 256          |
| **hidden_size (GRU)** | **128**            | **256**      |
| num_layers (GRU)      | 1                  | 1            |
| l_r_img_model         | 1e-5               | 1e-5         |
| l_r_dec_model         | 5e-4               | 5e-4         |
| Early Stopping        | Sí                 | Sí           |

</div>

<div align="center">

| **Hiperparámetros**   | **Merge Modelo (Merge Arch.)** |
|-----------------------|--------------------|
| embed_img_size        | 256                |
| embed_text_size       | 512                |
| hidden_size (GRU)     | 128                |
| shape_img_proj        | 256                |
| comb_mult_proj        | 128                |
| num_layers (GRU)      | 1                  |
| l_r_img_model         | 1e-5               | 
| l_r_dec_model         | 5e-4               |
| Early Stopping        | Sí                 |

</div>

====

### 14.2) <ins>RENDIMIENTO GENERAL</ins>

#### 14.2.1) <ins>*GREEDY SEARCH*<ins>

<div align="center">

| Estrategia de decodificación   | Métrica BLEU | Modelo inicial<br>(Sin Class Weight) | Modelo 2<br>(Sin Class Weight) | Modelo inicial<br>(Con Class Weight 0.2) | Modelo 2<br>(Con Class Weight 0.2) |
|--------------------------------|:------------:|:------------------------------------:|:------------------------------:|-------------------------------------------|-------------------------------------|
| *Greedy Search*                | BLEU-1       | 0.4185                               | 0.4949                         | 0.4768                                    | 0.5042                              |
| *Greedy Search*                | BLEU-2       | 0.2577                               | 0.3163                         | 0.2908                                    | 0.3183                              |
| *Greedy Search*                | BLEU-3       | 0.1553                               | 0.1975                         | 0.1745                                    | 0.1944                              |
| *Greedy Search*                | BLEU-4       | 0.0946                               | 0.1233                         | 0.1044                                    | 0.1196                              |
  
</div>


#### 14.2.2) <ins>*BEAM SEARCH*<ins>

<div align="center">
  
| Estrategia de decodificación   | Métrica BLEU | Modelo inicial (Sin Class Weight) | Modelo 2 (Sin Class Weight) | Modelo inicial (Con Class Weight 0.2) | Modelo 2 (Con Class Weight 0.2) |
|--------------------------------|:------------:|:------------------------------------:|:------------------------------:|-------------------------------------------|-------------------------------------|
| *Beam Search* (*beam width*=4) | BLEU-1       | 0.4642                               | 0.5343                         | 0.4661                                    | 0.4883                              |
| *Beam Search* (*beam width*=4) | BLEU-2       | 0.2784                               | 0.3457                         | 0.2807                                    | 0.2983                              |
| *Beam Search* (*beam width*=4) | BLEU-3       | 0.1740                               | 0.2227                         | 0.1751                                    | 0.1877                              |
| *Beam Search* (*beam width*=4) | BLEU-4       | 0.1111                               | 0.1445                         | 0.1098                                    | 0.1173                              |

</div>

> **NOTA:** Valores más altos indican mejor rendimiento en alineación semántica y precisión del *caption* generado de mayor probabilidad conjunta respecto a los *captions* de referencia.

====

### 14.3) <ins>DIVERSIDAD DE *CAPTIONS* EN CADA ENFOQUE</ins>
- Con la finalidad de cuantificar la diversidad de *captions* generados para cada imagen del *dataset* de validación, se utilizó la métrica *Self BLEU-Score*:

<div align="center">

| Métrica SELF-BLEU Score |  Sin Class Weights | Sin Class Weights | Con Class Weights (*alfa*=0.2) | Con Class Weights (*alfa*=0.2) |
|-------------------------|:------------------:|:-----------------:|:------------------------------:|:------------------------------:|
|       **Modelos**       | **Modelo inicial** |    **Modelo 2**   |       **Modelo inicial**       |          **Modelo 2**          |
| SELF-BLEU 1 (*beam width*=4)             | 0.8845             | 0.8704            | 0.8464                         | 0.8523                         |
| SELF-BLEU 2 (*beam width*=4)            | 0.8618             | 0.8395            | 0.8169                         | 0.8246                         |
| SELF-BLEU 3 (*beam width*=4)           | 0.8385             | 0.8145            | 0.7912                         | 0.7998                         |
| SELF-BLEU 4 (*beam width*=4)            | 0.8152             | 0.7873            | 0.7623                         | 0.7703                         |
  
</div>

> **NOTA:** A menor valor, mayor diversidad entre los *beams* de *captions* generados para cada imagen.

====

### 14.4) <ins>RESUMEN DE RESULTADOS EN EL CONJUNTO DE VALIDACIÓN</ins>

#### 14.4.1) <ins>EFECTO DE LA COMPLEJIDAD ARQUITECTÓNICA EN LA CALIDAD DEL *CAPTION*</ins>

- **GREEDY SEARCH:**
  - El **modelo 2** sin *class weight*, de mayor complejidad arquitectónica que utiliza 256 dimensiones para la representación del *hidden state*, presentó *mejor rendimiento* en la *métrica BLEU-Score* empleando el enfoque *Greedy*, en comparación al *modelo inicial*.

- **BEAM SEARCH:**
  - El **modelo 2** sin *class weight* presentó, de igual manera, *mejor rendimiento* en la *métrica BLEU-Score* en comparación al *modelo inicial* utilizando el algoritmo *Beam Search*.

- **SELF BLEU-SCORE:**
  - El **modelo 2** sin *class weight* obtuvo menor valor en la métrica *SELF-BLEU Score* que el *modelo inicial*, indicando cuantitativamente la reducción de la similitud entre los *captions* generados para cada imagen.

- **RESULTADOS:**
  - La complejidad arquitectónica del modelo influyó, significativamente, en la mejora de la calidad sintáctica y en la diversidad de *captions* generados para cada imagen.


#### 14.4.2) <ins>IMPACTO DEL *CLASS WEIGHT* SEGÚN LA ESTRATEGIA DE DECODIFICACIÓN</ins>

- **GREEDY SEARCH:**
  - **Modelo inicial:**
    - El **modelo inicial**, de menor complejidad arquitectónica, presentó mejoras significativas en la métrica *BLEU-Score* al utilizar *class weights* con la estrategia de decodificación *Greedy Search* en comparación a sí mismo sin *class weights*.
    - El **modelo inicial** con *class weights* obtuvo similar rendimiento en la métrica *BLEU-Score* que el **modelo 2** sin *class weights*.

  - **Modelo 2:**
    - El **modelo 2** no presentó mejoras significativas en la métrica *BLEU-Score* al utilizar *class weights* con la estrategia de decodificación *Greedy Search*.
   
  - **Resultados:**
    - La aplicación de *class weights* posibilita que la arquitectura de menor complejidad alcance, de manera similar, el rendimiento del modelo más complejo en la decodificación *Greedy*. En cambio, en arquitecturas más complejas, su efecto es neutro.


- **BEAM SEARCH:**
  - **Modelo inicial:**
    - El **modelo inicial** no presentó mejoras significativas al utilizar *class weights* con la estrategia de decodificación *Beam Search* en comparación a sí mismo sin *class weights*, pues las métricas *BLEU-Score* fueron casi constantes al comparar ambos enfoques.

  - **Modelo 2:**
    - El **modelo 2** presentó, incluso, un rendimiento más bajo al utilizar *class weights* con la estrategia de decodificación *Beam Search* en comparación a sí mismo sin *class weights*

  - **Resultados:**
    - En arquitecturas más complejas, el uso de *class weights* puede alterar el rendimiento del modelo, disminuyendo los valores de la métrica *BLEU-Score* al combinarse con la estrategia de decodificación *Beam Search*, a diferencia del enfoque *Greedy*.


#### 14.4.3) <ins>DIVERSIDAD ENTRE LOS *CAPTIONS* GENERADOS</ins>

Para evaluar la diversidad de secuencias, se generaron 4 *captions* para cada imagen (*beam width*=4) del *dataset* de validación, calculando el *SELF BLEU-Score* sobre las variantes producidas.

- **Modelo inicial**:
  - El **modelo inicial** necesitó de la aplicación de *class weights* para generar *captions* diversos sobre una misma imagen.

- **Modelo 2:**
  - El **modelo 2**, al utilizar *class weights*, no presentó una reducción significativa en la métrica *SELF BLEU-Score* en comparación a sí mismo sin *class weights*.
 
- **Resultados:**
  - El modelo de menor complejidad arquitectónica necesitó de la aplicación de *class weights* para generar *captions* más diversos, mientras que el modelo de mayor complejidad obtuvo más diversidad de manera inherente sin *class weights*.


#### 14.4.4) <ins>CONCLUSIÓN METODOLÓGICA</ins>

- La arquitectura más simple (**modelo inicial**) necesitó de la aplicación de *class weights* para ganar diversidad, mientras que el modelo más complejo (**modelo 2**) logró mayor diversidad de manera inherente.
