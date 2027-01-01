[English](GUIDE.md) · **Español**　 | 　[Portada](../README.es.md) · [Galería](GALERIA.md) · [Diseño](REGLAS.md) · [Instalaciones](INSTALACIONES.md)

# Guía completa

Todas las opciones del generador, con lo que hace cada una. Para empezar, basta con la [portada](../README.es.md).

## Idioma de la aplicación y de los archivos

Con **Generador de mapas.bat** se abre la versión en español. Con **Map Generator.bat**, la inglesa. Usa el selector de la cabecera para cambiar de idioma conservando los ajustes. El menú de la carpeta permite que los archivos sigan el idioma de la interfaz o usen uno fijo. El navegador recuerda la preferencia si permite almacenamiento local. Sin una opción explícita ni una preferencia guardada, la aplicación lee el idioma del navegador. La traducción funciona sin conexión.

| Uso | English | Español |
|---|---|---|
| Instalador | `Install.bat` | `Instalar.bat` |
| Lanzador | `Map Generator.bat` | `Generador de mapas.bat` |
| Proyectos del navegador | `my_maps/` | `mis_mapas/` |
| Proyectos de la consola | `output/` | `salida/` |
| Plano | `map.jpg` | `plano.jpg` |
| Informe | `report.json` | `informe.json` |
| Repetición | `replay.json.gz` | `obra.json.gz` |
| Registro y lámina | `index.csv`, `overview.jpg` | `registro.csv`, `lamina.jpg` |
| Diagnósticos | `diagnostics/` | `diagnosticos/` |
| Inspección sin conexión | `traversability.html`, `traversability.json` | `transitabilidad.html`, `transitabilidad.json` |
| Resultados del banco | `regression-…/results.json` | `banco-…/resultado.json` |

La biblioteca admite las dos convenciones a la vez. No necesitas convertir los proyectos antiguos. El idioma de los archivos se aplica al nombre automático. Si escribes un nombre, se respeta con las reglas de Windows descritas más abajo. Para comparar dos exportaciones, usa el mismo nombre explícito en carpetas distintas, ya que el nombre influye en los identificadores del proyecto.

Las claves internas del informe, los identificadores de receta, las capas, las referencias de recursos y las rutas de Workbench como `Worlds/` y `addon.gproj` se mantienen estables para que funcionen también los mapas y las automatizaciones anteriores. La interfaz traduce los datos al mostrarlos. Los topónimos conservan el carácter local del paisaje.

![Editor de paisajes en español](../fotos/gallery/coast-es.jpg)

Para una primera prueba elige Costas e islas, Archipiélago, 2 km y semilla 28. En **Ambiente** marca **Sin dependencias** y desactiva la malla para probar sin Workbench. Puedes seguir la generación, consultar el resultado en **Mis mapas** y abrir **Ver cómo se hizo**. La maqueta previa es una estimación del relieve. Los edificios y los objetos se colocan durante la generación. Si no está disponible la vista 3D, usa el plano.

## Con órdenes

Abre PowerShell en la carpeta del programa. Si has usado `Instalar.bat`, activa primero el entorno con `.\.venv\Scripts\Activate.ps1`. También puedes sustituir `python` por `.\.venv\Scripts\python.exe` en los ejemplos sin activar el entorno.

```powershell
python -m mapgen nuevo --entorno montana --variante "gran valle" --semilla 12
```

El mapa aparece en `salida/Montana_GranValle_12`. Medido en un i9-13900KF con 64 GB de memoria y otros programas en marcha; un paisaje con muchos pueblos tarda más que uno vacío:

| Lado | Tiempo | Memoria | Disco | Malla de la IA |
|---|---|---|---|---|
| 2 km | 1 a 4 min | menos de 4 GB | 50 MB | 1 min |
| 3 km | 3 a 7 min | menos de 4 GB | 100 MB | 2 min |
| 4 km | 2 a 5 min | 4 GB | 200 MB | 3 a 4 min |
| 6 km | 8 a 19 min | 6 GB | 400 MB | 7 min |
| 8 km | 35 min | 12 GB | 760 MB | 11 min |
| 10 km | 43 min | 16 GB | 1,1 GB | 17 min |

La malla ocupa en disco casi otro tanto. El mapa se traza una sola vez: lo que la revisión encuentra mal se arregla en su sitio. Al hacer varios mapas a la vez la memoria se suma: con el juego abierto conviene bajar `--a-la-vez`.

Varios mapas a la vez:

```powershell
python -m mapgen lote --entornos todos --semillas 1-3
```

Lista de entornos y variantes:

```powershell
python -m mapgen entornos
```

Hace falta Python 3.12 con lo que pide `requirements.txt`. El juego no tiene que estar abierto.

Las órdenes en español crean por defecto los archivos en español. Se aceptan las opciones `--idioma es` o `--idioma en` para la consola y la interfaz, y `--idioma-archivos es` o `--idioma-archivos en` para las salidas. Las dos opciones pueden combinarse. La [referencia inglesa](GUIDE.md#commands) recoge los nombres equivalentes de los ajustes y los paisajes.

| Español | English | Uso |
|---|---|---|
| `interfaz` | `ui` | Abre la aplicación local. Admite `--puerto 8471` y `--sin-navegador`. |
| `entornos` | `regions` | Lista las regiones y los paisajes. |
| `nuevo` | `new` | Genera un proyecto. |
| `lote` | `batch` | Genera varios proyectos. |
| `registro` | `index` | Actualiza el CSV y la lámina. |
| `malla` | `navmesh` | Calcula la navegación de uno o más mapas. |
| `transitabilidad` | `traversability` | Inspecciona un mapa en modo de lectura. |
| `banco` | `regression` | Compara los mundos con las referencias. |

```powershell
python -m mapgen interfaz --idioma es --idioma-archivos en
python -m mapgen nuevo --entorno montana --variante "gran valle" --semilla 12 --sin-malla --idioma-archivos en
```

El segundo ejemplo genera `output/Mountain_GreatValley_12` si la carpeta está libre. Si automatizas la repetición con la lista estable `receta.argv`, añade `--idioma-archivos en` para obtener los nombres en inglés.

## Entornos

| Entorno | Variantes | Lo que lo distingue |
|---|---|---|
| `templado` | bocage costero, valle fluvial, llanura cerealista, media montaña | Pueblos con huertas y setos, praderas, bosque mixto, paseo fluvial en algunos pueblos |
| `arido` | oasis, mesas y cañones, piedemonte, erg, desierto costero | Poblados de adobe, palmerales, cauces secos, regadío pegado al agua |
| `montana` | gran valle, dos valles y un puerto, altiplano, alpino, sierra al mar | Aldeas escalonadas, bancales, choperas, pistas con revueltas |
| `tropical` | delta, selva de valles, costa de manglar, ciudad de la selva | Arrozales inundados, casas sobre pilotes, plantaciones, selva cerrada, manglar |
| `sabana` | llanura de acacias, cerros de granito, gran río | Hierba seca, acacias y baobabs, tierra roja, chozas y villas coloniales |
| `mediterraneo` | calas, colinas interiores, isla | Pueblos claros apiñados, olivar en bancales, viñedo, garriga |
| `artico` | fiordo, tundra de lagos, taiga nevada | Nieve según altura y orientación, lagos, bosque boreal ralo |
| `costero` | archipiélago, rías y acantilados, marismas y dunas | Puertos, embarcaderos, dunas, islotes con su desembarcadero |
| `urbano` | ciudad del río, ciudad portuaria, cuenca industrial | Bloques y barrios, polígonos, terminal de contenedores, ferrocarril |

Si no se indica variante, la elige la semilla. Dos semillas del mismo entorno cambian la costa, el relieve, los ríos, la red de caminos, los pueblos, los cultivos y los materiales. La misma semilla en otro entorno o variante da también otra comarca.

## Opciones

| Opción | Para qué |
|---|---|
| `--semilla N` | Entero de 0 a 2147483647. Cambia el mapa entero |
| `--nombre NOMBRE` | Nombre de carpeta para `nuevo`. Se normaliza para Windows y admite hasta 60 caracteres |
| `--traza N` | Trazado inicial de caminos y pueblos para `nuevo`. Empieza en 0 |
| `--tamano 4096` | Lado en metros; múltiplo de 256, desde 2048. En un mapa menor de 4096 el desnivel baja en proporción |
| `--salida carpeta` | Dónde se escribe; por defecto, `salida` |
| `--solo-base` | Usa solo piezas del juego, sin paquetes de Workshop |
| `--fijar parametro=valor …` | Impone un parámetro; el resto lo decide el entorno |
| `--intentos N` | Trazados que se prueban si queda un fallo sin arreglo. Si no se dice, uno: los fallos se arreglan en su sitio y, si alguno se resistiera, `informe.json` dice cuál y dónde. Con más de uno se conserva el relieve, cambian caminos y pueblos y se entrega el mejor |
| `--sin-malla` | Solo el mapa, sin la malla de navegación de la IA |
| `--malla` | Exige la malla: si no sale, la orden acaba con error |
| `--a-la-vez N` | En `lote`, mapas en paralelo (máximo 4). Si un proceso se corta a medias, ese mapa se repite solo |

Parámetros que se pueden fijar:

| Parámetro | Significado | Parámetro | Significado |
|---|---|---|---|
| `relief` | Desnivel en metros | `ways` | Km de vía por km² |
| `sea_side` | Lado del mar. `auto` deja decidir al entorno. Se puede fijar `n`, `s`, `e`, `o`, `isla` o `interior` | `nuclei_km2` | Pueblos por km² |
| `forest` | Parte de la tierra con árboles (0–0,85) | `biggest` | Edificios del pueblo mayor (entero de 10 a 1500) |
| `crops` | Parte cultivada (0–0,7) | `scattered` | Casas de campo por km² |
| `river` | Ancho del río principal | `plots` | Abundancia de huertas |
| `crags` | Peñascos por km² | `detail` | Cantidad de detalle pequeño |
| `silueta` | Forma del relieve: `colinas`, `llanura`, `valle`, `dos valles`, `cerros`, `piedemonte` o `mesas`. No en deltas, fiordos ni archipiélagos, que tienen la suya | `trazado` | Calles de los pueblos: `calle`, `malla`, `apiñado`, `escalonado`, `canal`, `recintos`, `aldea` o `disperso` |
| `playas` | Anchura de las playas: `1` la habitual, `0` ninguna, hasta `3` | `separacion` | Distancia entre casas: `1` la habitual, de `0.4` a `1.8` |
| `lindes` | Cierre de las fincas: `muro`, `seto`, `arboles`, `mixto` o `nada` | `plazas`, `arbolado` | Plazas y parques, y árboles entre las casas: `1` lo habitual, hasta `3` |
| `granjas`, `cabanas` | Cuántas: `1` lo habitual, `0` ninguna, hasta `3` | `ruinas`, `ermitas`, `miradores`, `canteras` | Igual, hasta `4` |
| `rank_exp` | Reparto de los pueblos: cerca de `0.2`, todos parecidos; cerca de `1.6`, uno manda | `guerra` | Daños de guerra, de `0` a `1` |
| `valles`, `montanas`, `rios`, `encuentro`, `brazos`, `lagos`, `acantilados` | Relieve y agua a medida: ver el apartado siguiente | `nieve` | `ninguna`, `poca`, `media`, `mucha` o el tanto por ciento; solo en ártico y montaña |
| `hora` | `amanecer`, `mañana`, `mediodía`, `tarde`, `ocaso` o `noche`, según la latitud y el mes | | |
| `remate_recto` | `si`: extremos de acera con el canto recto junto a la calzada. Por defecto, el arco sale de la calzada | `suelos` | Suelos distintos por cada 64 m: `7`, el habitual, o `5`, algo más ligero de pintar |

```powershell
python -m mapgen nuevo --entorno templado --variante "valle fluvial" --semilla 5 --fijar forest=0.5 biggest=120
```

Con una `x` delante, el número multiplica lo que el paisaje traería por sí mismo: `forest=x1.5` es la mitad más de bosque, sea una isla o una sierra. Va de `x0.2` a `x3` y no mueve los demás parámetros. 

Fijar un parámetro no baraja el resto. Con la misma semilla, otro `forest` deja en su sitio carreteras, calles y casas, y `militar=0` quita las bases sin mover los pueblos que no tenían una al lado. Lo que sí cambia al quitar lo militar es el entorno de cada base: rodeos, solares que ocupaba y algunas granjas y caminos cercanos.

## Relieve y agua a medida

![Acantilados, bifurcaciones, ríos que convergen, valles y lagos, fotografiados en el motor](../fotos/relieve_y_agua.jpg)

![El apartado Relieve con tres valles y seis ríos que convergen](../fotos/aplicacion_relieve.jpg)

| Parámetro | Valores | Qué hace |
|---|---|---|
| `valles` | `1` a `5` | Cuántos valles mayores. Con mar, bajan a él |
| `montanas` | `1` a `8` | Cuántas montañas, cada una con su cima. Si no se fija `relief`, el desnivel sube lo necesario para que lo sean |
| `rios` | `0` a `8` | Cuántos ríos, contando los afluentes |
| `encuentro` | `juntos` o `sueltos` | `juntos`: ríos y valles acaban en uno solo. `sueltos`: cada uno por su lado. Sin fijarlo, lo decide la semilla |
| `brazos` | `0` a `5` | Bifurcaciones: el río se parte y se vuelve a juntar, o llega al mar por dos bocas. En un delta, los brazos en que se reparte |
| `lagos` | `1` a `8`, `si` o `no` | Cantidad exacta o presencia. `si` pide lagos según el relieve y se cumple con al menos uno natural. Los embalses se cuentan aparte |
| `acantilados` | `no`, `pocos`, `bastantes` o `muchos` | Costa cortada a pico y, tierra adentro, escarpes de roca. `no` tiende la costa hasta el agua |

```powershell
python -m mapgen nuevo --entorno montana --variante "gran valle" --semilla 43 --fijar valles=3 rios=6 encuentro=juntos
```

El agua corre siempre cuesta abajo, así que no todo cabe en todas partes: en 2 km hay sitio para unas pocas cosas a la vez y en una costa corta un río puede no tener por dónde venir. Se hace lo que admite el relieve y `informe.json` dice, en `orografia`, cuántos han salido de verdad. En `acantilados` son el tanto por ciento de costa a pico y los escarpes de tierra adentro; en `encuentro`, los ríos que acaban en el mismo y los que hay. Un delta solo admite `brazos`; las islas pequeñas, ni valles ni bifurcaciones; y donde los cauces van secos no hay lagos ni brazos.

## Carácter de la comarca

Por encima del entorno y de la variante, cada semilla saca una clase de poblamiento. Es lo que hace que dos valles templados no se parezcan.

| Carácter | Qué cambia |
|---|---|
| `equilibrada` | La más frecuente. Valores medios, con su propio margen |
| `ciudad` | Un núcleo mayor el doble de grande y muy apretado, con más bloques, plazas, parques y mercados; el resto, pequeño |
| `villas` | Pocos pueblos, compactos y parecidos entre sí, con el campo casi vacío |
| `frondosa` | Más bosque, que llega hasta las casas, y pueblos bajo los árboles |
| `caseríos` | Pueblos pequeños y sueltos y muchas casas de campo |
| `huerta` | Más labor y muchas más huertas |
| `obrera` | Zona industrial y subestación aseguradas, pueblos grandes y apretados |
| `solitaria` | Extremo. Uno o dos pueblos en todo el mapa y casi ningún camino |
| `silenciosa` | Extremo. Dos o tres aldeas en un valle tranquilo, con poco tráfico y poca tropa |
| `aldeas` | Extremo. Muchos pueblos pequeños y parecidos, sin ninguna villa grande |
| `densísima` | Extremo. Una sola ciudad de manzanas cerradas, con más calles, más altura y menos solares |
| `frente` | Extremo. Zona de guerra: casas hundidas, cascotes, vehículos quemados y cráteres |

Alrededor de tres de cada diez semillas dan uno de los cinco extremos.
Se impone con `--fijar caracter=ciudad`. El entorno decide cuáles son posibles: en el desierto no sale `frondosa`, ni en `urbano` sale `caseríos`. Lo que se fije a mano manda sobre el carácter.

## Estación del año

`--fijar estacion=otoño` impone la época: `primavera`, `verano`, `otoño` o `invierno`. Sin fijarla, la eligen el entorno y la semilla. Cambian los cultivos, el color de cada especie, lo que hay en los patios y, con nieve, las varas y los paravientos de las carreteras.

## Lugares singulares

`--fijar castillo=si` pone un castillo en ruinas siempre que haya un alto donde quepa; `castillo=no` lo impide. Sin fijarlo, sale en la mitad de los mapas que lo admiten, y nunca más de uno. Usa solo piezas del juego.

`--fijar presa=si` busca una cerrada estrecha con un valle ancho detrás y hace un embalse: dique de tierra, camino por la coronación, torre de tomas y el río que sale al pie. Sin fijarlo, sale en tres de cada diez mapas de 3 km o más que tienen un valle así. Donde no lo hay, no se fuerza. Usa solo piezas del juego.

## Obra civil grande

| Parámetro | Valores | Qué pone |
|---|---|---|
| `puertos` | `auto`, `no`, `industrial`, `escalonado`, `deportivo` o `ambos` | Puerto industrial con grúas y acopios, el mismo en tres niveles donde la costa sube, o puerto deportivo con paseo, pantalanes y pescadores |
| `industria` | `auto`, `no`, `si` o cuántas | Zonas industriales con sus empresas, grúas y naves |
| `mercancias` | `auto`, `no` o `si` | Estación de mercancías con haz de vías, muelles y grúas pórtico |
| `electricidad` | `auto`, `no`, `si`, `pequeña`, `mediana` o `grande` | Subestaciones y las líneas que las unen con los pueblos |

## Instalaciones militares

Cada mapa tiene una guarnición, un rival y un despliegue acorde a su superficie. El sitio, la planta y el contenido de cada instalación los deciden la semilla y el terreno.

| Instalación | Qué puede salir |
|---|---|
| Observatorio | 8 planteamientos, según caiga en cumbre, cresta, ladera, bosque o camino; se elige por lo que ve |
| Observatorio en cota | Puesto en una cresta con vistas a un valle, un cruce o un pueblo; abrigo y aparcadero ocultos detrás, con pista a cubierto |
| Control de carretera | 5 planteamientos, en recta y a la entrada de algo |
| Campamento | 4 planteamientos, apartado y sin muros |
| COP y FOB | 6 formas de recinto y un oficio: patrulla, enlace, apoyo de fuegos, logística, aviación… |
| Cuartel | Guarnición permanente con barracones, calles y plaza de armas |
| Aeropuerto | Pista de avanzada, aeródromo o base aérea; 19 plantas, con calles interiores y camino de ronda |
| Puerto naval | Apostadero o base naval; espigones, muelle ancho o dársena |
| Isla fortificada | Guarnición que ocupa una isla natural y sigue su relieve: murallas de hormigón en uno o dos niveles, batería, centinelas y muelle en la cala abrigada |

Se ajustan con `--fijar`:

| Parámetro | Valores |
|---|---|
| `militar` | Cantidad: `0` ninguna, `1` la de las referencias, más de `1` para más |
| `bando` | `US`, `URSS` o `FIA`; vacío, lo decide el entorno |
| `aeropuerto` | `auto`, `no`, `pista`, `aeródromo` o `base` |
| `puerto_naval` | `auto`, `no`, `apostadero` o `base` |
| `isla_fortificada` | `auto`, `no` o `si` |
| `atalayas` | Observatorios en cota: `auto`, `no` o cuántos |
| `fob`, `cop`, `op`, `controles`, `campamentos` | Cuántos de cada: `auto` o un número. Si no hay sitio para todos, salen los que quepan |

```powershell
python -m mapgen nuevo --entorno costero --semilla 40 --tamano 5120 --fijar aeropuerto=base puerto_naval=base isla_fortificada=si
```

Lo que se pide elige sitio antes que lo que el mapa añade por su cuenta. Si no cabe, se prueba una clase menor; si tampoco, hasta 4 km de lado se prueban otros repartos de pueblos y caminos sobre el mismo relieve; y si en ninguno cabe, el mapa sale sin esa instalación y el informe lo dice. El puerto y la isla necesitan costa. Una base aérea encaja mejor en mapas de 5 km o más.

Con `militar=0` se desactivan los puestos, observatorios, aeropuertos militares, puertos navales e islas fortificadas. La página retira los pedidos incompatibles al pasar a cero. La consola, los lotes y la API rechazan combinaciones contradictorias antes de calcular el terreno.

## Guardar y repetir un mapa

Cada petición reserva una carpeta sin utilizar y escribe los archivos en una zona provisional. Si el nombre está ocupado, el programa añade un sufijo como `_2`. Los espacios y signos se convierten en guiones bajos y se omiten las tildes. Las reservas distinguen los trabajos aunque solo cambien las mayúsculas. Se rechazan nombres vacíos tras normalizarlos y nombres reservados de Windows.

La orden del campo `orden` en `informe.json` está preparada para PowerShell. Para automatizar la repetición utiliza la lista `receta.argv` detrás de `python -m mapgen`. Contiene la variante efectiva, el trazado elegido, los ajustes y el modo de malla. Para obtener también los mismos identificadores del proyecto usa la misma versión del generador, sus dependencias, el mismo nombre y una carpeta de salida nueva. Añade `--salida otra_carpeta` a la orden. El tiempo y el identificador de ejecución cambian en cada informe.

En **Mis mapas**, **Usar sus ajustes** comprueba la receta antes de aplicarla. Los tamaños que solo admite la consola se repiten con la orden del informe. En un valor automático que supera el margen manual, el botón de la ficha permite fijar explícitamente el límite. El plano y la comparación admiten las flechas y las teclas + y −. Puedes plegar la ficha y alternar entre la escala común y el encuadre completo.

**Qué cambiaría al repetir** compara los ajustes almacenados con los que resuelve el generador actual. Las recetas antiguas pueden distinguir la semilla solicitada de la efectiva. La página usa la efectiva para recuperar el paisaje y conserva el trazado registrado al alternar la malla. Entre versiones, o sin una receta completa, puede haber diferencias aunque coincidan los valores comparables. Los informes antiguos se mantienen intactos.

La ficha y la comparación muestran las densidades solicitadas por km² junto a los recuentos del mapa. Las tarjetas identifican la carpeta y la fecha del informe. En móvil, al elegir una tarjeta se muestra el plano o la maqueta. **Volver a la lista** recupera la tarjeta seleccionada. La comparación mantiene el centro y la escala al redimensionar. Con **Misma escala**, una distancia ocupa los mismos píxeles en ambos planos.

**Comprobar archivos** verifica el contenido contra el manifiesto de publicación. La lista comprueba primero los recursos esenciales. Al abrir la ficha se realiza la lectura completa en segundo plano, de un mapa cada vez. Si has trabajado en World Editor, una modificación puede ser intencionada. La comprobación no sobrescribe los archivos.

Los campos con errores conservan el texto al cambiar de apartado o plegar el panel. Para generar, corrige el campo señalado o restablece su ajuste. Las integraciones deben enviar `malla` y `solo_base` como booleanos JSON. En el lote, los intervalos se procesan por orden de petición sin repetir semillas y se acota la cola al paralelismo elegido.

En `nuevo`, el código 0 indica una generación sin defectos detectados. El 1 señala un error del programa, el 2 una petición inválida, el 3 un mapa publicado con defectos pendientes, el 4 un problema de escritura y el 5 un fallo de la malla exigida. En este último caso el mapa publicado sigue disponible. El lote indica con el código 1 que hubo fallos entre sus trabajos.

## Qué se obtiene

En la carpeta de salida:

- `registro.csv`: qué entorno, variante, semilla y orden produce cada mapa. Con esa línea se vuelve a generar.
- `lamina.jpg` reúne las vistas aéreas. Las generaciones desde el navegador actualizan el CSV sin volver a dibujar la lámina. Para actualizar ambos ejecuta `python -m mapgen registro --salida mis_mapas`. Si un informe está dañado, se omite y la página identifica la carpeta afectada.
- Una carpeta por mapa:
  - `addon.gproj`: el proyecto que se abre en Workbench.
  - `Worlds/<mapa>/`: el terreno y los objetos, repartidos en capas con nombre (Edificios, Cercados, Muelle, Árboles…).
  - `Worlds/<mapa>/Mapa/`: el mapa táctico, geometría y fondo.
  - `Worlds/GameMaster/` y `Missions/`: escenario de Game Master para probarlo.
  - `plano.jpg`: vista aérea, con cada instalación militar rotulada y del color de su bando.
  - `informe.json`: parámetros, paquetes usados, estación, castillo e instalaciones militares con sus coordenadas, edificios, puentes y resultado de la auditoría. En `balance`, lo que se pidió, lo que se colocó y lo que se descartó, con el motivo; en `programa`, la huella de la versión que hizo el mapa.

## Abrirlo en Workbench

1. En el lanzador de Arma Reforger Tools, añadir el `addon.gproj` del mapa y abrirlo.
2. Si el entorno usa paquetes de Workshop, tenerlos descargados. `informe.json` dice cuáles en `paquetes`.
3. En World Editor, abrir `Worlds/<mapa>/<mapa>.ent`.

## Mapa táctico (tecla M)

Cada mapa nuevo trae ya el mapa del juego, el mismo para jugadores y para Game Master. No hay que activarlo ni hacer nada en Workbench: se escribe con el terreno.

- **Fondo de alta resolución**: 4096 píxeles hasta 5 km de lado y 8192 en los mayores, entre 0,5 y 1,25 m por píxel. Relieve sombreado, bosques, cultivos, caseríos, playas y agua.
- **Geometría**: carreteras, calles, caminos, sendas, pistas de aterrizaje, edificios, cercas, árboles, ríos, lagos, tendidos y cimas.
- **Nombres**: pueblos, montes, ríos, lagos y bosques, en la lengua que pega con el paisaje. Aeropuertos, puertos, cuarteles, castillos y aserraderos llevan el rótulo del juego, traducido al idioma de cada jugador. Los puestos de campaña (FOB, COP, OP y controles) no se rotulan: eso toca averiguarlo jugando.
- **Al alejar el zoom** siguen a la vista edificios, carreteras, caminos, pueblos y puntos de referencia, y las curvas de nivel no cambian de sitio.

Para lograrlo, el mapa lleva cuatro ajustes en `Configs/Map/`. Valen mientras el addon esté cargado, también si a la vez se juega en otro terreno. Si no se quieren, basta con borrar esa carpeta: el mapa táctico sigue funcionando, con el zoom de serie.

La ficha indica si se encuentra la cartografía en la ruta actual. Si un mapa histórico carece de ella y quieres incorporarla, conserva el proyecto y genera una versión nueva en otra carpeta.

## Malla de navegación de la IA

Sin malla, los soldados de la IA no saben por dónde andar. Cada mapa nuevo la calcula al terminar el terreno, con el propio Workbench y sin tocar nada. Para no hacerla, quita la casilla «Calcular la malla para la IA» o usa `--sin-malla`. En un mapa ya hecho está el botón de su ficha, o esta orden:

```powershell
python -m mapgen malla mis_mapas/Montana_GranValle_12
```

- Hacen falta Arma Reforger Tools instalado y los paquetes de Workshop que use el mapa. El juego y el Workbench tienen que estar cerrados: si no lo están, la aplicación espera a que los cierres. Si se cierra la aplicación antes, la malla queda sin hacer y se pide desde la ficha del mapa. `nuevo` y `lote` no esperan: dejan el mapa completo y dicen la orden para calcularla después.
- Durante el cálculo se abre una ventana del Workbench, minimizada, que se cierra sola.
- Salen tres capas, las mismas que usa Everon: soldados, vehículos y trayectos largos. Quedan en `Worlds/GameMaster/Navmeshes/`, ya enlazadas en el escenario de Game Master.
- El cálculo se realiza sobre una copia. Si se cancela o falla, se conserva la malla anterior. Al sustituir una malla previa, el programa guarda su carpeta y la capa enlazada en `.respaldo-…` junto al mapa. Si encuentra enlaces ajenos al generador o una entidad de IA personalizada que no reconoce, interrumpe el cálculo.
- **Íntegra según sus índices** indica que las teselas de cada capa concuerdan con las referencias del índice de Workbench, y que los archivos, enlaces y geometría coinciden con el manifiesto de navegación v2. La ficha muestra los avisos del motor. El recorrido de una patrulla requiere una prueba en partida.
- **Erosión de navegación** corresponde a `Could not prepare erode` en Workbench. Describe una operación de la malla de IA. El relieve visible permanece intacto al calcularla. El registro identifica la capa, pero puede omitir la ubicación de la tesela. El número de avisos por sí solo no permite saber si una vía queda cortada.
- Los mapas nuevos reciben pequeños afloramientos en laderas sin rellanos y un ajuste de los arcenes en pistas forestales muy encajadas. Para aplicar estos cambios a un mapa anterior, genera la misma receta en otra carpeta y conserva el original. La orden `malla` por sí sola mantiene la geometría existente.
- Una malla sin manifiesto o con un inventario antiguo figura como **Anterior sin verificar**. Puedes mantenerla. Solo se reconstruye cuando lo solicitas. Si el motor produce un formato desconocido, se detiene la instalación y se conserva la anterior.
- Si se interrumpe la instalación aparece **Recuperar copia anterior**. Cierra el editor antes de usarlo. La siguiente petición de cálculo también recupera la operación pendiente antes de continuar. Si has cambiado los archivos durante la interrupción, revisa el respaldo indicado. Los archivos `.lock` son reutilizables y el sistema libera el bloqueo al terminar el proceso.
- Si después se mueven edificios o muros en World Editor, hay que volver a calcularla.

## Transitabilidad y recorridos de inspección

Al terminar una malla nueva, la interfaz y la orden de generación lanzan el diagnóstico en otro proceso. El informe queda en una carpeta nueva de `diagnosticos`. También se puede abrir **Transitabilidad ↗** desde la ficha de un mapa o analizar una publicación previa con la orden siguiente.

```powershell
python -m mapgen transitabilidad mis_mapas/Sonda --salida diagnosticos
```

![Cruces de Sonda para infantería](../fotos/gallery/travel-es.jpg)

Abre `transitabilidad.html` para alternar entre soldados y vehículos, revisar las coordenadas y acercarte a un tramo. `transitabilidad.json` conserva las cifras por vía y los intervalos sin cobertura del eje, con índices desde cero y extremo final excluido. El diagnóstico lee los recursos publicados y comprueba su integridad. Rechaza escribir dentro del proyecto del mapa. Una malla ausente, antigua o desactualizada queda sin evaluar. En un mapa íntegro se puede consultar el recorrido visual incluso sin malla. La orden devuelve 0 si se evaluaron ambos perfiles y 2 si no se pudo completar la medición. Los puntos por revisar no implican por sí mismos un defecto.

La versión admitida de la superficie es VAND 11, en teselas de 24 m. La inspección proyecta nueve puntos transversales cada 25 cm o menos sobre los polígonos, con margen vertical de 1,25 m. Usa dos metros a cada lado del eje en calzadas y hasta dos en tableros. Los senderos usan 90 cm. Los portales entre teselas requieren solape de al menos un centímetro y una diferencia de cota de hasta 25 cm en el centro del solape. Se omiten los saltos y otros enlaces especiales. El perfil BTRlike no se exige en sendas y pasarelas. La malla de largo alcance se valida como parte de la publicación, sin usarla para rellenar huecos de los otros perfiles.

Se señalan huecos persistentes de 4 m, o de 1 m en tableros, estrechamientos de al menos 6 m con solo una o dos muestras cubiertas por sección y cambios de sector sin continuidad transversal observada. El porcentaje de cobertura incluye los extremos de la vía. La lista de incidencias excluye las franjas exteriores donde ya no cabe una tesela completa. La conectividad se estima sobre la superficie de mayor área. Una isla separada, un recinto cerrado o un camino estrecho pueden ser deliberados. Los accesos a pueblos e instalaciones se buscan a 20 y 30 m respectivamente, con tolerancia vertical de 1,5 m sobre el terreno. En los edificios se muestrean los perímetros a 1 y 3 m de su caja. Para cada puente se comprueba la conexión local y se busca una alternativa tras retirar las conexiones que cruzan el centro del tablero. Puede incluir campo abierto.

Para distinguir los problemas de una ladera de los de un puente, el informe indica el ancho nominal del tablero, la cercanía al límite exterior o el desnivel lateral. Este último es la mediana de la diferencia absoluta de altura entre dos puntos a seis metros del eje, uno a cada lado. Las cotas relativas de los márgenes izquierdo y derecho se miden desde el terreno bajo el eje siguiendo el sentido de la vía. Dos valores positivos indican un camino encajado y dos negativos sugieren un terraplén. Se omiten las secciones donde la medición saldría del mapa. El valor orienta la inspección y no determina por sí solo si un vehículo pasa. En el JSON, `sin_franja` recoge todos los intervalos sin cobertura en las nueve posiciones, incluso los breves. En cada aviso de hueco o estrechamiento, `muestras` indica el inicio incluido y el final excluido. Para comparar intervalos entre versiones comprueba antes que la vía y sus posiciones de muestreo coinciden.

En **Inspección visual** hay puntos con coordenadas X/Z y rumbo desde el norte. Las visitas al bosque buscan una agrupación de árboles visible desde una vía. Para mirar un huerto se busca el borde de un grupo de cultivos reales. Se descartan líneas de visión próximas a edificios, vallas, señales y otros obstáculos, además de las que corta el relieve. El cálculo usa los orígenes de las piezas y márgenes aproximados. Puede quedar algún elemento oculto. Si falta un encuadre adecuado se omite la visita. Conviene repetir la visita con la misma hora, clima y campo de visión, a pie y en ambos sentidos. La prueba de puertas, maniobras, combate y comportamiento efectivo de la IA corresponde al juego.

### Vegetación sobre el pavimento de los puentes

En **Pueblos → Puentes de hormigón** elige **Despejar la calzada**. En la línea de órdenes añade `limpiar_tableros=si` a `--fijar`. La receta guarda el ajuste. Por defecto se conserva el suelo original. Al variar el paisaje al azar este ajuste no se activa por sí solo.

La opción reduce la hierba procedural donde el suelo alcanza el tablero y aprovecha un pavimento compacto solo si los bloques que comparten cada nodo ya lo admiten. No desplaza edificios, objetos ni carreteras. Puede cambiar la textura al pie de una rampa y el fondo del mapa táctico. Las pasarelas de madera quedan fuera. Comprueba los dos accesos desde la calzada y desde la ribera. Para comparar con una publicación anterior usa otra carpeta de salida y conserva la misma receta, nombre y trazado.

## Banco de regresión

```powershell
python -m mapgen banco --listar
python -m mapgen banco --caso Sonda --caso Delta
python -m mapgen banco --a-la-vez 2
python -m mapgen banco --caso Sonda --con-malla
python -m mapgen banco --con-malla
python -m mapgen banco --desde ruta/a/proyectos --caso Sonda
```

Las 36 recetas cubren todas las variantes de los nueve entornos, con los recursos de serie. El banco regenera en directorios temporales independientes y deja en `diagnosticos` un `resultado.json` con el progreso, las diferencias y el coste de cada caso. Con `--desde` se leen proyectos de la misma receta y nombre sin regenerar ni recalcular su malla. Si se solicita navegación, los proyectos deben incluirla ya. Se puede cambiar el directorio de resultados con `--salida`.

En `mapgen/data/banco/mundos.json`, las referencias de contenido proceden de `d4e5ac178c2d` y las de navegación de `ec6d8d55e914`. Se comparan las firmas de los recursos, cada capa, los mapas tácticos, el terreno, el gestor de IA con enlaces normalizados, las métricas de auditoría y riqueza y la distribución espacial en celdas de 128 m. Los tiempos de generación anteriores y el pico de memoria observado en la primera reproducción sirven de orientación. El doble de tiempo o un aumento del 25 % de memoria generan una nota. El equipo y la carga simultánea influyen en esas cifras. Las mediciones de memoria corresponden al proceso del generador, sin Workbench.

Las exportaciones en inglés guardan en `plano_referencia_sha256` la huella del mismo plano con los rótulos originales. La verificación de integridad comprueba el JPG entregado en inglés. La comparación histórica utiliza la rotulación original sobre el mismo fondo para evitar que una traducción parezca un cambio de mapa.

La pasada ordinaria mide el contenido de los 36 mundos. Con `--con-malla` también se evalúan las 11 referencias de navegación con Workbench 1.9.0.42, en serie. Se puede acotar la ejecución a los casos marcados «con malla». Son motivo de revisión bloqueante una versión diferente del motor, más avisos, una pérdida de superficie superior al 1 %, una caída de 16 muestras o más en una vía, la pérdida de un paso, desvío o acceso registrado y los huecos nuevos o que crecen más de 50 cm. Para emparejar huecos se admiten 2 m de diferencia en la ubicación sobre la misma vía. En la pista forestal de Sonda se exigen los 388 puntos de control. Las variaciones menores de las métricas de navegación quedan registradas.

La salida 0 significa que todas las comprobaciones solicitadas pasaron. La salida 1 indica diferencias o casos fallidos y la 2 una petición inválida o un requisito previo ausente. Comprueba el campo `completo` en caso de interrupción. Ninguna orden actualiza las referencias. Si un cambio de diseño es intencionado, compara primero los mapas y las vistas a pie, documenta las diferencias y conserva la procedencia de la nueva referencia antes de sustituirla bajo control de versiones.

## Paquetes de Workshop

Cada entorno usa las piezas que mejor le van. Los paquetes se citan como dependencia, sin copiar nada, y solo si el mapa los necesita. Con `--solo-base` el mapa sale sin ellos, con menos carácter local; la auditoría rechaza el mapa si se cuela una sola pieza ajena. Un paquete tampoco se pide por un trasto suelto: si solo aporta unos pocos objetos pequeños o una nave corriente, se usan los del juego.

Antes de publicar un mapa conviene leer la licencia de cada paquete que use.

## Cómo trabaja

1. **Entorno.** La semilla elige forma del relieve, clima, materiales y costumbres de construcción.
2. **Relieve y agua.** Erosión, ríos que bajan siempre, lagos, nivel del mar y peñascos.
3. **Pueblos y red viaria.** Los pueblos se sitúan donde se puede llegar; si a uno no llega la carretera, se busca otro sitio. Se buscan rutas con radio de giro real. Cada vía sigue la ladera antes que abrir una zanja, y los puentes van donde el río es estrecho, recto y con entrada por ambos lados.
4. **Despliegue militar.** Aeropuerto, puerto e isla se reservan antes que los caminos secundarios; después, bases, controles, observatorios y campamentos. Cada proyecto se dibuja varias veces, se puntúa y se le busca el sitio que menos tierra mueve. Para que una base solo altere su entorno, el programa traza antes la misma comarca sin ellas y repite sus carreteras, calles, granjas y caminos allí donde caben.
5. **Trazado de los pueblos.** Calles según el terreno, solares, muros, aceras según el contexto, plazas, muelles y paseos.
6. **Campo.** Parcelas, cultivos, setos, bosque, monte y orillas.
7. **Auditoría y reparación.** Se comprueba cada pareja de piezas cercanas y se corrige lo que falle donde está: se tiende un puente, se abre una curva, se suaviza una rasante o se levanta un muro. Es la red de seguridad: lo normal es que casi todo nazca bien, porque portones, cercas, bancos y troncos comprueban su sitio antes de ponerse. El mapa no se vuelve a trazar por un fallo; solo si el programa se interrumpe a medias, y el motivo queda en el registro.

La auditoría vigila, entre otras cosas: solapes, vallas dobles, piezas en la calzada o en el cauce, rocas en el aire o con un hueco detrás, objetos despegados de la fachada, muros con rendijas o de dos materiales, ríos que no desembocan bien, remates de acera del revés, embarcaderos altos, secos o sin acceso, calzadas montadas, caminos pintados sobre otra calzada, muros en la calzada o en mitad del adoquín, andenes o piezas en vilo, vías sueltas, zanjas, rampas imposibles, aceras enterradas o con saltos sin motivo, tierra que atraviesa un muelle o deja un foso detrás, vías que cierran un brazo de agua con un terraplén y curvas tan cerradas que la calzada se pliega sobre sí misma.

En lo militar vigila además que las cercas estén enteras, que un camión llegue de la carretera al interior, que ninguna obra corte una vía ajena y que ninguna casa o tapia entre en un recinto.

Las reglas y su evidencia están en [REGLAS.md](REGLAS.md). Las instalaciones militares, los aeropuertos y los puertos, en [INSTALACIONES.md](INSTALACIONES.md). Fotos en el motor:

- [Instalaciones militares](../fotos/instalaciones_militares.jpg)
- [Puertos, estación de mercancías, industria y electricidad](../fotos/grandes_obras_civiles.jpg)
- [Ciudad densa, plazas, parques y mercados](../fotos/sitios_publicos.jpg)
- [Estaciones del año](../fotos/estaciones.jpg)
- [Castillos en ruinas](../fotos/castillos.jpg)
- [El mismo pueblo a cuatro horas del día](../fotos/horas_del_dia.jpg)

Planos: [27 de los 33 paisajes con la misma semilla](../fotos/planos_27_variantes.jpg).

## Pruebas

Ejecuta `python tests/verificar.py` para pasar todos los archivos `test_*.py` en una copia temporal, cada uno en un proceso independiente. La prueba `test_entrega.py` cubre reservas simultáneas, fallos de escritura y de malla, informes dañados, validación, trazados, evaluación de encargos y reutilización de configuraciones. La batería completa genera varios mapas y requiere tiempo y memoria suficientes.

Desde un repositorio con Git, `python tools/distribuir.py entrega.zip` prepara el paquete a partir de los archivos del proyecto registrados en Git, con el contenido actual del disco. Comprueba los módulos y ejecuta las pruebas de publicación, mapa táctico, transitabilidad, mobiliario e idiomas tras extraer el ZIP en una carpeta vacía. El destino debe ser un archivo nuevo. Los mapas personales quedan fuera del paquete.

Como comprobación opcional, con Node.js, Playwright Core y su navegador Chromium disponibles, ejecuta `node tests/navegador.cjs http://127.0.0.1:8471` frente a una instancia local que muestre al menos dos mapas con plano. La prueba abre perfiles temporales, comprueba los mandos y simula la pérdida y recuperación de WebGL sin generar mapas.

Con la misma instancia, `node tests/languages.cjs http://127.0.0.1:8471` comprueba los dos idiomas, la independencia de los nombres, la conservación de los valores y las anchuras de pantalla de 320 a 1440 píxeles. La solicitud de generación se simula.

Para comparar una exportación real en ambos idiomas, ejecuta `python tests/language_exports.py Sonda`. Puedes sustituir Sonda por otro nombre exacto de `python -m mapgen banco --listar`. La prueba genera dos copias temporales sin Workbench y compara sus recursos, medidas, inspección y referencia.

Para ejecutar una sola prueba puedes usar las órdenes siguientes.

```powershell
python tests/test_encuentros.py
```

```powershell
python tests/test_jerarquia.py
```

```powershell
python tests/test_remates.py
python tests/test_umbral.py
```

```powershell
python tests/test_paquetes.py
python tests/test_interfaz.py
python tests/test_vivo.py
python tests/test_malla.py
```

```powershell
python tests/test_auditoria.py
```

```powershell
python tests/test_mapa.py
```

```powershell
python tests/test_comarca.py
```

```powershell
python tests/test_militar.py
```

```powershell
python tests/test_terreno.py
```

```powershell
python tests/test_orografia.py
```

```powershell
python tests/test_compilado.py
```

```powershell
python tests/test_estabilidad.py
```

```powershell
python tests/test_suelo.py
```

```powershell
python tests/test_portones.py
```

```powershell
python tests/test_semilla.py
```

```powershell
python tests/test_tactico.py
```

- `test_i18n` comprueba los 33 paisajes, las recetas en ambos idiomas, los archivos, el catálogo y el informe sin conexión.
- `test_mobiliario` comprueba orientación, uso de los asientos, reubicación y grupos intencionados.
- `test_transito` comprueba las mediciones de navegación y las referencias del banco.
- `test_encuentros`: que ninguna calzada quede encima de otra y los cruces sean limpios.
- `test_jerarquia`: que la clase de las vías no se interrumpa, que no haya lazos inútiles y que el firme no tenga escalones.
- `test_pasos`: un brazo de mar estrecho o una garganta entre dos bahías tienen sitio de puente, el estribo sigue la rasante de su vía, una horquilla se abre sin mover sus cabos y la pared que no se puede tender recibe su muro. También los estrechos del borde y de playas bajas, el puente a la salida de un lago, la isla fortificada, los hilos eléctricos con su apoyo, el ramal que se queda corto, el que sube a plomo, las salidas del mapa y los controles lejos del agua.
- `test_primera`: ocho mapas enteros que antes obligaban a volver a empezar, ahora con un solo trazado y sin fallos. Tarda unos minutos.
- `test_auditoria`: siembra defectos en un mapa correcto y exige que se detecte cada uno por separado y que se reparen.
- `test_umbral`: nada delante de una puerta, el portón enfrente del garaje, las papeleras separadas, el río que mana de debajo del terreno y las cumbres sin punta.
- `test_suelo`: ningún suelo se corta en línea recta entre bloques, los dos lados de cada borde guardan lo mismo en los dos formatos, el pavimento sale intacto, lo pintado se parece a lo pedido, ninguna esquina se queda sin suelo común y las matas de un bosque de otoño caben en las 32 que dibuja el motor.
- `test_portones`: en todos los paisajes, con paquetes y sin ellos, cada cercado tiene portón y puerta de su misma hechura, medidos con la hoja puesta; el muro llega hasta el marco sin dejar luz, y un portón que no pega se reconoce. Con un estorbo en cualquier punto de la fachada, el portón sale agarrado a sus dos muros o no sale; dos cercas no corren pegadas, un banco nuevo solo entra donde cabe y un tronco caído descansa en el suelo.
- `test_tactico`: el mapa de la tecla M se lee entero, cada vía y cada edificio están en su sitio en las seis capas de zoom, nada se pierde ni salta al alejarse, y dos exportaciones dan los mismos bytes.
- `test_semilla`: la misma semilla en dos procesos distintos da el mismo mapa, capa por capa, y otro trazado conserva el relieve.
- `test_variedad`: los extremos salen y lo son de verdad, el embalse no pierde agua y los paisajes mezclados tienen lo que promete su nombre.
- `test_mapa`: admite entorno y variante, por ejemplo `python tests/test_mapa.py costero "archipiélago"`. Misma semilla, mismo mapa; semillas distintas, mapas distintos; puentes, agua y aceras correctos, y ningún trasto repetido de más.
- `test_comarca`: la misma semilla con cuatro caracteres distintos. Los pueblos apretados lo están más que los caseríos, los frondosos tienen más árboles, hay plazas, parques y mercados, y ningún trasto se repite más de lo que admite su cuota.
- `test_militar`: dibuja sobre el papel todas las plantas de aeropuerto, puertos, islas, bases y puestos, con paquetes y sin ellos. Ningún muro con rendija ni sacos sueltos en un claro, entrada en todos los recintos, portón ancho, calles libres, portones de hangar despejados, pistas que ningún camino cruza, cercas que no cortan calles y plantas distintas. Tarda alrededor de un minuto.
- `test_remates`: cabos y esquinas de las aceras, curvas sin cuñas abiertas y taludes que se sostienen.
- `test_paquetes`: con `--solo-base` no entra ninguna pieza de fuera, la opción no deja rastro en el mapa siguiente y un trasto suelto no obliga a descargar un paquete.
- `test_interfaz`: la página ofrece, ni más ni menos, las opciones y los límites que entiende el programa; las ideas se pueden pedir tal cual; lo que anuncia antes de generar es lo que usa el mapa; otra web no puede usarla y dos mapas nunca se pisan; y si el programa se actualiza con la aplicación abierta, arranca de nuevo ella sola.
- `test_malla`: el escenario queda bien enlazado con su malla, una hecha a mano se respeta y, si el Workbench falla, falta un paquete o se cancela, el mapa queda como estaba. Con `--de-verdad` y la carpeta de un mapa la calcula entera sobre una copia.
- `test_vivo`: el mapa sale idéntico, fichero a fichero, se esté viendo la obra o no, y lo que se cuenta llega hasta el mapa terminado.
- `test_terreno`: pone explanadas y casas en terraza sobre laderas de todas las inclinaciones y levanta relieves enteros. Ningún terreno cortado a escuadra, ningún cantil enterrado y ningún valle que acabe en un paredón. También siembra islotes pegados a tierra y comprueba que la costa vecina no cambia.
- `test_orografia`: los ríos, brazos, lagos, valles, montañas y acantilados que se piden están en el terreno; los que convergen acaban en uno; ningún brazo va pegado a su río ni ningún lago se derrama.
- `test_compilado`: seis procesos a la vez en una copia sin nada compilado. Ninguno estropea el código compilado de los demás. Un proceso que el sistema mata a media faena se repite solo.
- `test_estabilidad`: el mismo mapa tal cual, con `militar=0` y con otro bosque. Las carreteras, los caminos y los pueblos que no tienen una base al lado se quedan donde estaban.

## Carpetas

| Carpeta | Contenido |
|---|---|
| `mapgen/` | El generador |
| `mapgen/data/` | Medidas y catálogo de piezas; no contiene mapas de terceros |
| `docs/` | Esta guía y las reglas de diseño |
| `fotos/` | Las imágenes de la documentación |
| `tests/` | Pruebas |
