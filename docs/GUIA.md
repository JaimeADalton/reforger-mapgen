# Guía completa

Todas las opciones del generador, con lo que hace cada una. Para empezar, basta con la [portada](../README.md).

## Con órdenes

Todo lo que hace la aplicación se puede pedir también desde una ventana de PowerShell, en la carpeta del programa:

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
| `--semilla N` | Cambia el mapa entero |
| `--tamano 4096` | Lado en metros; múltiplo de 256, desde 2048. En un mapa menor de 4096 el desnivel baja en proporción |
| `--salida carpeta` | Dónde se escribe; por defecto, `salida` |
| `--solo-base` | Usa solo piezas del juego, sin paquetes de Workshop |
| `--fijar parametro=valor …` | Impone un parámetro; el resto lo decide el entorno |
| `--intentos N` | Trazados que se prueban si queda un fallo sin arreglo. Si no se dice, uno: los fallos se arreglan en su sitio y, si alguno se resistiera, `informe.json` dice cuál y dónde. Con más de uno se conserva el relieve, cambian caminos y pueblos y se entrega el mejor |
| `--malla` | Al terminar, calcula también la malla de navegación de la IA |
| `--a-la-vez N` | En `lote`, mapas en paralelo (máximo 4). Si un proceso se corta a medias, ese mapa se repite solo |

Parámetros que se pueden fijar:

| Parámetro | Significado | Parámetro | Significado |
|---|---|---|---|
| `relief` | Desnivel en metros | `ways` | Km de vía por km² |
| `sea_side` | Lado del mar: `n`, `s`, `e`, `o`, `isla` o vacío | `nuclei_km2` | Pueblos por km² |
| `forest` | Parte de la tierra con árboles (0–1) | `biggest` | Edificios del pueblo mayor |
| `crops` | Parte cultivada (0–1) | `scattered` | Casas de campo por km² |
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
| `lagos` | `1` a `8`, `si` o `no` | Cuántos lagos, cada uno con su orilla. `si`: muchos y menudos, según el relieve |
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

## Qué se obtiene

En la carpeta de salida:

- `registro.csv`: qué entorno, variante, semilla y orden produce cada mapa. Con esa línea se vuelve a generar.
- `lamina.jpg`: vista aérea de todos los mapas de la carpeta.
- Una carpeta por mapa:
  - `addon.gproj`: el proyecto que se abre en Workbench.
  - `Worlds/<mapa>/`: el terreno y los objetos, repartidos en capas con nombre (Edificios, Cercados, Muelle, Árboles…).
  - `Worlds/GameMaster/` y `Missions/`: escenario de Game Master para probarlo.
  - `plano.jpg`: vista aérea, con cada instalación militar rotulada y del color de su bando.
  - `informe.json`: parámetros, paquetes usados, estación, castillo e instalaciones militares con sus coordenadas, edificios, puentes y resultado de la auditoría. En `balance`, lo que se pidió, lo que se colocó y lo que se descartó, con el motivo; en `programa`, la huella de la versión que hizo el mapa.

## Abrirlo en Workbench

1. En el lanzador de Arma Reforger Tools, añadir el `addon.gproj` del mapa y abrirlo.
2. Si el entorno usa paquetes de Workshop, tenerlos descargados. `informe.json` dice cuáles en `paquetes`.
3. En World Editor, abrir `Worlds/<mapa>/<mapa>.ent`.

## Malla de navegación de la IA

Sin malla, los soldados de la IA no saben por dónde andar. Se calcula con el propio Workbench, sin tocar nada: la casilla «Calcular la malla para la IA» al generar, el botón del mismo nombre en la ficha de un mapa ya hecho, `--malla` con `nuevo` y `lote`, o esta orden:

```powershell
python -m mapgen malla mis_mapas/Montana_GranValle_12
```

- Hacen falta Arma Reforger Tools instalado y los paquetes de Workshop que use el mapa. El juego y el Workbench tienen que estar cerrados: si no lo están, la aplicación espera.
- Durante el cálculo se abre una ventana del Workbench, minimizada, que se cierra sola.
- Salen tres capas, las mismas que usa Everon: soldados, vehículos y trayectos largos. Quedan en `Worlds/GameMaster/Navmeshes/`, ya enlazadas en el escenario de Game Master.
- Si se cancela o algo falla, el mapa queda como estaba. Una malla hecha a mano no se toca.
- Si después se mueven edificios o muros en World Editor, hay que volver a calcularla.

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

- `test_encuentros`: que ninguna calzada quede encima de otra y los cruces sean limpios.
- `test_jerarquia`: que la clase de las vías no se interrumpa, que no haya lazos inútiles y que el firme no tenga escalones.
- `test_pasos`: un brazo de mar estrecho o una garganta entre dos bahías tienen sitio de puente, el estribo sigue la rasante de su vía, una horquilla se abre sin mover sus cabos y la pared que no se puede tender recibe su muro. También los estrechos del borde y de playas bajas, el puente a la salida de un lago, la isla fortificada, los hilos eléctricos con su apoyo, el ramal que se queda corto, el que sube a plomo, las salidas del mapa y los controles lejos del agua.
- `test_primera`: ocho mapas enteros que antes obligaban a volver a empezar, ahora con un solo trazado y sin fallos. Tarda unos minutos.
- `test_auditoria`: siembra defectos en un mapa correcto y exige que se detecte cada uno por separado y que se reparen.
- `test_umbral`: nada delante de una puerta, el portón enfrente del garaje, las papeleras separadas, el río que mana de debajo del terreno y las cumbres sin punta.
- `test_suelo`: ningún suelo se corta en línea recta entre bloques, los dos lados de cada borde guardan lo mismo en los dos formatos, el pavimento sale intacto, lo pintado se parece a lo pedido, ninguna esquina se queda sin suelo común y las matas de un bosque de otoño caben en las 32 que dibuja el motor.
- `test_portones`: en todos los paisajes, con paquetes y sin ellos, cada cercado tiene portón y puerta de su misma hechura, medidos con la hoja puesta; el muro llega hasta el marco sin dejar luz, y un portón que no pega se reconoce. Con un estorbo en cualquier punto de la fachada, el portón sale agarrado a sus dos muros o no sale; dos cercas no corren pegadas, un banco nuevo solo entra donde cabe y un tronco caído descansa en el suelo.
- `test_semilla`: la misma semilla en dos procesos distintos da el mismo mapa, capa por capa, y otro trazado conserva el relieve.
- `test_variedad`: los extremos salen y lo son de verdad, el embalse no pierde agua y los paisajes mezclados tienen lo que promete su nombre.
- `test_mapa`: admite entorno y variante, por ejemplo `python tests/test_mapa.py costero "archipiélago"`. Misma semilla, mismo mapa; semillas distintas, mapas distintos; puentes, agua y aceras correctos, y ningún trasto repetido de más.
- `test_comarca`: la misma semilla con cuatro caracteres distintos. Los pueblos apretados lo están más que los caseríos, los frondosos tienen más árboles, hay plazas, parques y mercados, y ningún trasto se repite más de lo que admite su cuota.
- `test_militar`: dibuja sobre el papel todas las plantas de aeropuerto, puertos, islas, bases y puestos, con paquetes y sin ellos. Ningún muro con rendija ni sacos sueltos en un claro, entrada en todos los recintos, portón ancho, calles libres, portones de hangar despejados, pistas que ningún camino cruza, cercas que no cortan calles y plantas distintas. Tarda alrededor de un minuto.
- `test_remates`: cabos y esquinas de las aceras, curvas sin cuñas abiertas y taludes que se sostienen.
- `test_paquetes`: con `--solo-base` no entra ninguna pieza de fuera, la opción no deja rastro en el mapa siguiente y un trasto suelto no obliga a descargar un paquete.
- `test_interfaz`: la página ofrece, ni más ni menos, las opciones y los límites que entiende el programa; las ideas se pueden pedir tal cual; lo que anuncia antes de generar es lo que usa el mapa; otra web no puede usarla y dos mapas nunca se pisan.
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
