[English](FACILITIES.md) · **Español**　 | 　[Portada](../README.es.md) · [Galería](GALERIA.md) · [Guía](GUIA.md)

# Instalaciones militares, aeropuertos y puertos: patrones y reglas

**[M]** = medido en los mapas de referencia. **[I]** = visto en sus láminas y fotos. **[D]** = decisión de diseño, sin medida que la respalde.

Todo lo que sigue lo aplica el programa solo, a partir de una semilla. De los mapas ajenos se guardan estadísticas y nombres de piezas, nunca una composición.

| Muestra | Cuánto |
|---|---|
| Instalaciones estudiadas una a una | 508 en 18 mapas: 142 OP, 79 trincheras, 52 controles, 48 casas fortificadas, 23 COP, 20 campamentos, 12 zonas de instrucción, 8 FOB y 124 sin clasificar |
| Campos de vuelo | 20 en 14 mapas |
| Puertos con grúa | 10 mapas |

Los tipos se asignan por tamaño y forma, porque los mapas no los rotulan. Grupos grandes hay pocos: las cifras de FOB salen de 8 sitios.

## 1. Tamaño y contenido

Percentiles 20 / mediana / 80, sobre 53 bases con HESCO, torre o helipuerto [M]:

| | Pequeña (<2 000 m², 15) | Media (2 000–8 000 m², 29) | Grande (>8 000 m², 9) |
|---|---|---|---|
| Superficie m² | 545 / 1 069 / 1 802 | 2 482 / 3 800 / 4 788 | 11 096 / 14 475 / 27 624 |
| Piezas defensivas y logísticas | 21 / 31 / 58 | 39 / 62 / 137 | 157 / 246 / 560 |
| Altura sobre el entorno a 300 m | −4 / 0 / 24 | −2 / 0 / 30 | −3 / 0 / 30 |
| Desnivel interior m | 0 / 2 / 5 | 0 / 1 / 6 | 0 / 2 / 6 |
| Visión | .20 / .23 / .33 | .21 / .29 / .39 | .17 / .44 / .62 |
| Distancia a casa m | 15 / 73 / 291 | 19 / 29 / 145 | 23 / 48 / 187 |

Presencia en % de bases (número mediano cuando hay):

| Pieza | Pequeña | Media | Grande |
|---|---|---|---|
| HESCO | 60 (18) | 76 (33) | 89 (153) |
| Sacos | 80 (18) | 62 (13) | 78 (14) |
| Torre | 33 (2) | 38 (1) | 67 (2) |
| Muro en T / obstáculos | – | 41 (15) | 67 (30) |
| Barrera de control | 7 | 17 (1) | 67 (1) |
| Barracón | – | 34 (2) | 67 (5) |
| Tienda | 27 (4) | 31 (5) | 56 (3) |
| Red de camuflaje | 27 (1) | 41 (1) | 56 (3) |
| Munición | 27 (2) | 7 (8) | 56 (5) |
| Combustible | 7 | 7 (3) | 67 (2) |
| Helipuerto | 13 (1) | 28 (1) | 33 (1) |
| Alambre | 13 (51) | 28 (16) | 33 (21) |

- Relación largo/ancho: 1,32 / 1,58 / 2,35. Una base casi nunca es cuadrada.
- Posición relativa (0 = borde, 1 = centro): alambre .02, torre .10, HESCO .12, control .15, barracón .25, mando .30, tienda .33, helipuerto .39, munición .45.
- Distancias medianas, con muestra muy corta (3–7 bases): combustible–barracón 57 m, combustible–tienda 37, munición–barracón 35, helipuerto–tienda 39, helipuerto–sanidad 36, radio–mando 28. **Munición–tienda da 5 m**: las referencias no la separan; separarla es [D].

### Medidas de las instalaciones estudiadas una a una [M]

| | OP | Control | Campamento | COP | FOB |
|---|---|---|---|---|---|
| Superficie m² (p25 / mediana / p75) | 55 / 155 / 418 | 179 / 470 / 1 370 | 1 230 / 1 610 / 1 940 | 2 730 / 4 100 / 5 100 | 10 200 / 11 100 / 17 500 |
| Distancia a la instalación igual más próxima | 75 / 129 / 416 m | 92 / 262 / 1 420 m | – | 1 150 / 1 350 / 2 480 m | – |
| Vía más próxima | 10 / 27 / 60 m | sobre ella | – | 11 / 27 / 62 m | asfalto a 90 / 146 / 804 m |
| Despejado alrededor | – | – | – | unos 20 m | unos 40 m; glacis de 40–80 m |

## 2. Cómo se compone una instalación

Medianas de los sitios de referencia, con percentiles 10 y 90. Son los márgenes con los que el programa puntúa cada proyecto (`data/composicion.json`, `critica.py`).

| Medida | OP | Control | Campamento | COP | FOB |
|---|---|---|---|---|---|
| Piezas por 100 m² | 3,8 / 13 / 52 | 1,5 / 5,6 / 16 | 0,6 / 2,5 / 15 | 1,2 / 3,0 / 9,7 | 0,6 / 1,7 / 12 |
| Modelos distintos | 2 / 5 / 13 | 3 / 8 / 18 | 5 / 13 / 35 | 5 / 17 / 45 | 14 / 19 / 75 |
| Suelo ocupado | .13 / .42 / .97 | .12 / .31 / .73 | .06 / .40 / .84 | .08 / .28 / .64 | .15 / .29 / .50 |
| Lado del mayor claro, m | 0,7 / 4,9 / 12 | 3 / 11 / 20 | 3 / 16 / 28 | 14 / 24 / 41 | 23 / 37 / 48 |
| Muro que divide por dentro | 0 / 0 / .02 | 0 / 0 / .31 | 0 / .33 / .56 | .21 / .40 / .64 | .36 / .49 / .69 |
| Luz entre paños de un mismo muro, m | 0 / 0 / 1,0 | 0 / 0 / .9 | 0 / 0 / .1 | 0 / 0 / 1,3 | 0 / 0 / 0 |
| Piezas sueltas, sin apoyo ni compañía | 0 / 0 / .7 | 0 / .17 / .44 | 0 / 0 / .33 | 0 / .14 / .43 | 0 / .05 / .63 |

Lo que enseñan estas medidas y las láminas:

1. **Un muro es continuo.** La luz mediana entre paños es cero en todos los tipos. Un hueco solo se justifica con una puerta, una torre o una caseta que lo cierre.
2. **Nada se deja en medio porque sí.** Las piezas se apoyan en un muro o forman un corro. Los sacos dan forma a un puesto, un alvéolo o una esclusa.
3. **Cuanto mayor la base, más se divide.** En una FOB, la mitad del muro está dentro: separa oficios y crea calles y patios.
4. **El vacío está ordenado.** Un claro grande sirve para algo: maniobrar, aterrizar o formar. Lo demás se reparte junto a los muros.
5. **Pocas familias, muchos modelos.** Cada sitio usa dos o tres familias dominantes y varios modelos de cada una; no mezcla de todo.
6. **El suelo cuenta el uso** [I]. Tierra bajo las tiendas y en los caminos pisados, hierba en los rincones, grava en el helipuerto y rodadas donde pasan vehículos.

## 3. Reglas por instalación

### Observatorio (OP)
- **Sitio** [I][D]: se elige por lo que ve: un cruce, un puente, un pueblo o la carretera de una base. Las visuales se comprueban sobre el terreno.
- **Planteamiento según el lugar** [D]: en cumbre, claro amurallado o torre; en cresta, línea quebrada; en ladera, terraza, nido o casamata; en bosque, nido o claro; junto al camino, caseta o torre. Son ocho en total.
- **Forma** [M][I]: 55–420 m², siguiendo el borde del terreno; nunca una caja sobre una ladera.
- **Acceso** [D]: vereda a pie que llega por la espalda y acaba en la linde.

### Observatorio en cota
- **Sitio** [D]: una cresta desde la que se domina un valle, un cruce o un pueblo. Se descarta la que obliga a quebrar el rellano más de un 20 %.
- **Tres rellanos** [D]: delante, en la cresta militar, el puesto con un nido en cada flanco; detrás, en la contrapendiente, el abrigo; más abajo, el aparcadero. Entre rellanos queda sitio para que ningún talud pise al siguiente. El muro de uno y el del otro se separan hasta que cabe una persona: menos de 1,05 m cuenta como rendija.
- **Acceso** [D]: la pista sube por donde menos se la ve desde el objetivo.
- **Vistas** [D]: se tala el cono de visión donde el bosque taparía al vigía, y la tala se detiene a 55 m de las casas: los árboles de alamedas, parques y patios no se tocan. Si la pista no llega, el puesto no se levanta.

### Control de carretera
- **Sitio** [D]: recta con visión y poca pendiente, a la entrada de un pueblo, en la cabeza de un puente, junto a un cruce o en el camino de una base. Al menos 620 m entre controles.
- **Planteamientos** [I]: portal de dos nidos enfrentados, patio de registro, herraduras corridas, curva e isla central.
- **Paso** [M]: la calzada se estrecha al tresbolillo, pero un camión siempre cabe. Un control solo puede ocupar la vía que controla: si corta otra, cambia de lado o de sitio.

### Campamento
- **Sitio** [D]: sin muros, apartado de la carretera, a media ladera o en el fondo de un valle.
- **Planteamientos** [I]: calle de dos hileras, arco contra el lindero, cuadro con mástil e hilera única. Cada servicio lleva su pantalla.
- **Centinelas** [D]: un nido que cae fuera de la explanada se excava en la cuesta, con un rellano de 4,4 m de radio. El que guarda el camino de un observatorio se allana a la cota del camino, no en lo alto de su desmonte.

El vivaque se orienta con el rumbo que trae la pista en sus últimos 25 m, no con el de su último metro. Si aun así su propia pista lo cruza, ese sitio se descarta.

### Puesto avanzado (COP) y base (FOB)
- **Sitio**: se proyectan tres bases distintas y se prueban en todo el mapa con dieciséis rumbos. Gana la pareja de planta y terreno que menos tierra mueve, con vía cerca y separación entre bases.
- **Contorno** [I]: patio, terraza, anillo, cadena de recintos, franja (solo COP) o cuadrantes (solo FOB). El largo de cada lado se ajusta al módulo del muro para que cierre sin rendijas.
- **Oficio** [D]: control de ruta, patrulla, enlace, apoyo de fuegos, logística, aviación, mando… Decide qué se dobla y qué falta; con el sitio, forma la identidad de la base.
- **Reparto**: cada función toma un tramo de frente de muro con su propio alvéolo. Pesan las distancias entre funciones: combustible a más de 52 m de donde se duerme, radio junto al mando, quema lejos de todo.
- **Claros**: los que quedan grandes entre calles se vuelven manzanas, con un tabique y servicios a ambas caras.
- **Frentes** [D]: tiendas, mando, cocina, depósitos y servicios se cierran por delante con un murete que nace en el tabique del lado y muere en la entrada. Hay una sola entrada, de 2 m, o del ancho de la cisterna en el depósito de combustible. Los tabiques se prolongan hasta el murete. Un trozo de menos de 8 m que no toque otro muro, una tienda o un búnker se retira.

[Ver fotografías de instalaciones militares](../fotos/instalaciones_militares.jpg).
- **Torres** [M]: en esquinas, dentro del muro, una por cada 85 m.
- **Puerta** [M][I]: 7–9 m libres, freno, guardia y pantalla.
- **Cinturón exterior** [D]: acaba donde la ladera pasa de 17°, porque una celda de tierra no se tiene en pie en ella. Queda el tramo seguido más largo; si no llega a 16 m, ninguno.
- **Mínimos**: un COP sin dormitorio o sin mando se descarta. Una FOB necesita además suministros y vehículos; un cuartel, barracón y vehículos.

### Aeropuerto
Medido en 20 campos [M]:

| Elemento | Medida |
|---|---|
| Pista | 421–1 721 m de largo; 20, 40 o 60 m de ancho; menos del 1 % de pendiente en 17 de 20 |
| Rodaje paralelo | a 70, 84 o 94 m; 20 m de ancho |
| Luces blancas / azules | cada 20–30 m / cada 10–30 m |
| Trazos del eje | cada 40–60 m |
| Paso de cebra del umbral / número / zona de toma | a 7–55 / 26–45 / 110–220 m del extremo |
| Línea de espera | a 33–43 m del borde |
| Fachada de hangares / torre / refugios | a 110–160 / 100–120 / 135–200 m del eje |
| Separación de hangares | 35–55 m |
| Cerca lejana / torres de vigilancia | a 25–45 m del borde / una cada 240 m |

- **Tres clases**: pista de avanzada (420–560 m), aeródromo (600–950) y base aérea (900–1 300).
- **Diseños distintos de verdad** [I]. En las referencias hay ramales sinuosos hasta una plataforma apartada, lazos con refugios, plataformas a los dos lados, pistas cruzadas y campos con todo en un extremo. El programa tiene doce plantas y cuatro relaciones entre pista y servicios (frontal, sesgada, de costado y escalonada):

| Clase | Plantas |
|---|---|
| Base aérea | fila, islas, dispersa, cruzada, dos orillas, horquilla, lazo |
| Aeródromo | las mismas y ramal |
| Pista | central, cabeza, apartada, paseo |

[Ver ejemplos de aeropuertos](../fotos/aeropuertos.jpg).

- **Carreteras de dentro**: la de acceso sigue hasta la plataforma, una calle une los servicios por detrás de los hangares y un camino de ronda bordea la cerca. Llevan bordillo y farolas en las bases permanentes. Ninguna muere pegada a un muro: si llega demasiado cerca, se acorta.
- **Empalmes**: la ronda y los caminos de tierra entran de frente en la calle y acaban en el primer contacto. El acceso, la calle y sus enlaces no se recortan nunca. En la pista de tierra son también de tierra.
- **Paso libre**: ningún mueble, farola o torre pisa una calle de dentro. Lo que la roza se quita, con lo que llevara encima. La cerca deja siempre dentro la media calzada y el grueso del muro; una planta que no lo cumple se descarta.
- **Cuarteles permanentes** [D]: la calle sigue recta desde la puerta, así que no llevan la pantalla de sacos que en otras bases tapa la vista del patio. Tras despejar las calles, todo muro que se haya abierto se vuelve a cerrar.
- **Pistas** [D]: ningún camino cruza una pista. La ronda y los ramales rodean su cabecera; sí pueden cruzar una calle de rodaje. Un ramal acaba en el primer camino que toca: no sigue pintado encima de él.
- **Portones** [D]: nada queda delante de la boca de un hangar en 26 m. Los postes de luz van entre edificio y edificio, y en el puerto, en la esquina del tinglado.
- **Terreno**: explanada con rasante propia, de 1 % como máximo, y taludes que se pierden en la ladera. La explanada incluye la antepuerta: 40 m si la entrada es en zigzag, 14 m si no. El camino de acceso la recorre a la cota de la puerta, sin hundirse entre los muros. Nada civil entra en el recinto.
- **Cuidado del pavimento** [I]: hierba en juntas y bordes, matas contra vallas y edificios; nunca en la franja de la pista.

### Puerto naval
- **Sitio**: el frente de costa donde el terreno ya está a la altura del muelle y el agua cae cerca, a mano de un pueblo.
- **Tres plantas** [I]: espigones, muelle ancho con grúas a las dos bandas y dársena interior. Una escollera curva cierra las tres. Entre el agua de la dársena y cualquier calle quedan 14 m, los del muelle y el arcén; si no caben, el puerto lleva espigones.
- **Medidas** [M]: coronación a unos 2,2 m y fondo típico de −5 (el programa usa 2,3 y −5,1); cajones de 20 m; espigones cada 40 m; grúas cada 45–117 m sobre raíles a 10,5 m; escalas cada 50 m.
- **Bandas desde el agua** [M]: raíles y grúas, contenedores en manzanas, tinglados, calle y cuarteles. La calle siempre queda libre para un camión.

### Isla fortificada
- **La isla existe antes** [D]: la talla el mismo proceso que el resto del relieve, con cara brava y cara mansa y en cinco hechuras. La fortificación solo la lee y la ocupa.
- **Referencias** [M]: Zimnitrita (9993, 898), 12,5 ha con rellanos entre 8,6 y 41 m; Golden Gate (5076, 3616) y Worthy (2614, 1891).
- **Planta** [I]: el recinto mayor va en el rellano más ancho y su muro sigue la curva de nivel. Si queda monte encima, una ciudadela menor con el mando.
- **Murallas** [M][D]: en 7 234 muros de contención medidos, el desnivel típico va de 2,4 a 5,1 m, con un 10 % por encima de 18. Los lienzos bajan hasta el suelo, con pretil, casamatas y bastiones de hormigón. Se comprueba que no se vea luz por ninguna junta ni haya hueco al pie.
- **Costa** [I]: se desembarca en la cala más abrigada de la banda de tierra. La batería mira a mar abierto y una senda une los puestos de centinela.
- **Puerta** [D]: a la isla se sube por una rampa y no llegan camiones, así que su entrada lleva fortines o cuerpo de guardia, nunca zigzag. Los dientes de dragón de la playa acaban donde empieza el muelle, que se cierra con su propio parapeto. Ni los pertrechos de la ronda ni los dientes de dragón pisan el hueco o el camino, aunque este gire nada más salir.

### Puertos civiles
- **Industrial** [M]: factoría cerrada, dos hileras de parcelas y una explanada con grúas sobre carril, a 5,5 m a cada lado del eje. La mercancía se acopia por géneros.
- **Escalonado** [M]: solo donde la costa ya sube. En Worthy (303, 1672) el muelle está a 2,3 m y los rellanos a unos 5,9, 10–14 y 18–20 m. Una rampa baja de nivel a nivel, y se ataja por escaleras. Cada salto es un muro de carga continuo.
- **Deportivo** [I]: abierto al pueblo, con paseo arbolado, terrazas, rincón de pescadores, rampa y pantalanes de madera.

### Estación de mercancías
- **Medidas** [M]: en Zimnitrita (12604, 700), hasta 27 vías paralelas. Ejes a 4,3–6,5 m, 9,6–10,6 con andén y 25–28 con calle de servicio.
- **Composición** [I]: la línea suelta una aguja y una escalera de agujas reparte las vías. Cada banda tiene un trabajo: tinglados, contenedores bajo pórtico, graneles, madera o cisternas.
- **Tinglado** [M]: la cubierta corrida abriga a la vez la última vía y el muelle, con vagones y mercancía debajo. La cerca se abre 6,6 m para el ramal y pisa la falda de su balasto.

### Zona industrial
- **Medidas** [M]: 166 zonas, la más densa con 326 piezas por hectárea. El 98 % cierra con panel de hormigón de 6 m y el 43 % usa malla alta.
- **Composición** [I][D]: calles, manzanas y empresas con frente, portón, nave y patio. El oficio de la zona decide qué empresas hay. La mercancía se apila por géneros junto a la cerca.
- **Calles** [D]: espina, te, ele o anillo. Toda calle enlaza con la de la puerta y toda parcela tiene una calle delante; si no, el proyecto se desecha.

### Subestación eléctrica
- **Medidas** [M]: 77 estaciones con 1–14 pórticos, uno cada 13 m y filas cada 20–24. El edificio de mando queda a unos 28 m.
- **Composición** [I][D]: bloque de pórticos con cerca propia, patio de barras, mando y repuesto. La alta tensión llega por la espalda, y de allí salen las líneas a los pueblos. Hay versiones pequeñas en bases e industrias.

## 4. Orden de generación
1. Aeropuerto, puerto e isla, con el relieve recién hecho y la red principal trazada.
2. FOB, COP, controles, observatorios y campamentos, de lo que más sitio pide a lo que menos.
3. Caminos de acceso, granjas y sendas; al final, las calles interiores de cada recinto.
4. Pueblos y campos, que respetan los lindes militares.

Delante de la puerta de un aeropuerto, un puerto, una zona industrial, una estación de mercancías o una subestación caben la recta de entrada y su curva, y por un lado al menos se puede seguir 70 m sin acercarse a menos de 34 m de un río ni de 20 m de la vía [D]. El acceso se busca desde las carreteras más próximas y, si esas quedan al otro lado del agua, también desde las de su propia orilla. El sitio solo vale si por tierra o por un puente posible se llega desde un pueblo sin dar un rodeo de más de 1,6 veces la distancia, más 500 m. La carretera entra a la cota de la explanada: si la rampa de los últimos 70 m pasa del 13 % en asfalto o del 17 % en tierra, se prueba otra salida. Si no se encuentra a la primera, se repite la búsqueda cuando ya están trazados los caminos del campo. Las demás carreteras guardan 17 m con el recinto y 21 m con el río; donde no caben las dos distancias, van por medio. Un puerto se separa 70 m de cualquier otro recinto, medidos a sus lados y no a sus esquinas: su puerta no puede dar al costado de una pista. Un sitio cuya puerta mira a una ladera de más del 34 % se descarta.

La separación entre instalaciones se mide de obra a obra, no de entrada a entrada: 70 m para un observatorio y 90 m para un campamento o una base.

Distancias mínimas al contorno del aeropuerto, el puerto o la isla, y no a su puerta: 130 m una base, 60 m un observatorio, 45 m un control y 220 m un campamento [D].

Presencia por mapa: una guarnición, su rival y una cantidad proporcional a la superficie. Se ajusta con `militar` (0 = nada), `bando`, `aeropuerto`, `puerto_naval`, `isla_fortificada` y `atalayas`.

## 5. Lo que se comprueba siempre

El proyecto se puntúa sobre el papel y se descarta si incumple un mínimo. Después se revisa ya puesto en el mapa:

| Fallo | Qué significa |
|---|---|
| Terreno cortado a escuadra | La explanada, o cualquier otra obra, no se funde con la ladera: queda un escalón recto en el borde de lo que se tocó |
| Instalación encima de otra | Dos recintos se pisan |
| Muro militar incompleto, con rendija, en el aire, enterrado o volcado | La cerca no está entera o no sigue el suelo |
| Instalación mermada | Más de tres piezas del proyecto no cupieron al bajarlo al terreno |
| Acceso a desnivel | La carretera llega a la puerta más de 2,2 m por encima o por debajo de la explanada |
| Enser militar volcado | Una mesa, un bidón o una pila de cajas quedó en un talud |
| Vía cortada por una obra militar | Una pieza invade una calzada que no es la suya |
| Vía dentro de un recinto militar | Una carretera ajena cruza la base |
| Acceso militar cegado | Un camión no llega de la carretera al interior |
| Vía doblada sobre sí misma | El acceso vuelve por donde vino |
| Obra civil en recinto militar | Una casa, tapia o huerto entra en la base |
| Pieza con zona de partida | Una pieza dibuja su cilindro de base sobre el mapa |
| Camino que no lleva a nada | Un camino sale, da la vuelta y regresa sin servir a nadie |

Dos exigencias no se negocian al dibujar: **ningún muro con rendija** y **un portón de 5,5 m o más de paso real**. Un proyecto que incumple una de ellas no cuenta y se dibuja otro. Los búnkeres de la puerta se pegan a la cara del muro, y ningún saco de relleno entra en los 3,7 m a cada lado del eje.

Cada muro se asienta con su propio grueso: un parapeto de sacos no se hunde en una ladera como si midiera lo que un HESCO. Un parapeto bajo se inclina con la ladera, hasta 16°; un muro alto se queda a plomo. Si el suelo cede a mitad de la pieza, el muro baja con él, y el alambre no se tiende sobre un cantil. La inclinación se calcula desde el origen de cada pieza, que en un HESCO de cinco celdas no está en el centro. Un HESCO con más de 20° de vuelco es un fallo.

Si una cerca de labor tropieza con el parapeto de una base, se quita la cerca: el parapeto no se abre. Al terminar el mapa se repasa el pie de todos los muros militares, y el paño bajo el que cedió la tierra baja con ella.

A todo recinto se entra andando, por un hueco de 1,2 m o más. Si un murete, al rematarse, cierra la entrada, pierde un paño: el que deje paso sin abrir una rendija en otro sitio.

Los caminos que se trazan después pasan al menos a 4 m de una instalación. El suelo de cada instalación se reserva antes de levantar la primera casa: ninguna obra civil lo allana ni lo excava. Ninguna vía civil empalma con la puerta de una instalación ni dentro de su claro: se une a la red fuera de él.

`tests/test_militar.py` repite estas comprobaciones sobre el papel, sin generar el mapa: 19 aeropuertos, 8 puertos e islas, 36 bases y 36 puestos por semilla, con paquetes y sin ellos. También exige que a todo recinto se entre andando y que no queden sacos sueltos en un claro.

Además rige toda la auditoría general: solapes, piezas en el aire, muros mezclados y pasos cerrados.

## 6. Medidas de detalle [M]

### Puertas y controles
41 barreras sobre vía con al menos 3 piezas de fortificación a menos de 30 m (p20 / mediana / p80). Plantas de 15 entradas: `instalaciones_entradas.png` (amarillo barrera, naranja HESCO, rojo torre, blanco bloques; una marca = 10 m). Las dos de Zimnitrita que aparecen no son militares.

- **Anchura libre entre obstáculos fijos en la barrera**: 8 / 17,5 / 20,5 m. En las puertas de base cerradas por muro es de **7–9 m** (Fallujah 7,5 · 8,5 · 8,5 · 8,75; Bergamo 7 · 8). La barrera del juego mide 8,7 m.
- **Punto más estrecho a ±12 m**, en 30 entradas distintas: 5,7 / 8,5 / 11,4 m. Cuenta también las calzadas con obstáculos sueltos.
- **Tramo encajonado (≤ 12 m de ancho)**: 4 / 10 / 20 m de largo; en Kunar hay un pasillo entre HESCO de unos 50 m [I].
- **Segunda barrera a menos de 60 m**: 56 %; separación 10 / 22 / 43 m.
- **Qué hay a menos de 30 m** (% y distancia mediana): garita 66 %, 7,7 m; bloques 66 %, 17 piezas, 4,8 m; sacos 54 %, 6,7 m; foco 46 %, 10 m; HESCO 32 %, 13 m; torre 22 %, normalmente 2, 13 m.

Seis secuencias reales que sirven de modelo [I]:
1. **Esclusa**: dos barreras a 22 m, carril entre dos filas de bloques, torre en la primera (Fallujah 3352, 785).
2. **Doble carril**: entrada y salida a los lados de un puesto central, bloques en abanico, una torre a cada lado (Fallujah 3457, 3274).
3. **Control avanzado**: dos puestos de sacos enfrentados a 50 m de la puerta, bloques alternados entre ambos, puerta de 7,5 m y pasillo de muros en T (Fallujah 444, 1462).
4. **Puerta en profundidad**: tres barreras seguidas entre dos torres, a 14 y 26 m de la primera (Bergamo 5912, 6194).
5. **Embudo**: bloques en curva que cierran hacia dos torres pegadas a la calzada (Bergamo 3796, 3915).
6. **Control en carretera**: sentidos separados por un parapeto continuo de sacos, dos barreras por sentido a unos 25 m, bloques en ambos bordes (Serhiivka 5666, 7985).

### Torres
27 de 53 bases tienen dos o más. Entre vecinas: 23 / 44 / 77 m (se omiten las parejas a menos de 15 m, que son conjuntos de puerta). Perímetro por torre: 63 / 85 / 108 m. Distancia al borde: 0 / 2,3 / 8 m.
**Regla:** una torre por cada ~85 m de perímetro, 2–3 m por dentro del muro, y dos en la puerta en bases grandes.

### Muelles
Cota de la cara superior sobre el nivel 0, que se toma como mar. Contrastada con el terreno bajo las grúas; se descartan Bergamo y Golden Gate, cuya referencia de altura es ambigua.

| Mapa | Muelle de hormigón | Fondo mediano a 20 m |
|---|---|---|
| Mogadishu (sin contraste con grúa) | 2,2 m | −3,0 m |
| Worthy | 2,3 m | −12,1 m |
| Zimnitrita | 2,9 m | −4,7 m |
| Novka | 4,7 m | −20,5 m |
| Chernarus | 5,5 m | −7,1 m |

- Pantalanes de madera largos: 0,85–1,65 m (Gogland, Congo, Novka, Worthy).
- **Regla:** muelle comercial a 2,2–3 m, o 4,5–5,5 en puertos grandes; pantalán a 0,8–1,6. Fondo de 4,5 m o más junto al muelle de carga.

### Vías y playas de vías
- Entre ejes de vías paralelas: Zimnitrita 4,3 / 4,7 / 5,1 m; Chernarus 4,6 / 5,3 / 8,2.
- Fuera de estaciones lo normal son 1–2 vías; máximo en ±60 m: 16 en Zimnitrita y 6 en Chernarus.
- Raíles de grúa: siempre a **10,5 m** entre sí (Novka, Worthy, Zimnitrita).

### Hangares y refugios de aviones
- Refugio de aviones: 47 × 59 × 13 m. Separación mediana entre refugios: 55–88 m en Belleau, Texas, Serhiivka, Zimnitrita, Mogadishu y Anizay.
- Distancia a pista o rodaje: Zimnitrita 50 m, Mogadishu 63, Belleau 112. En Serhiivka el ramal pavimentado llega hasta la puerta (1–7 m).
- Orientación: paralelos en Serhiivka y Mogadishu; girados 60–85° en Belleau, Texas y Chernarus. Ambas son válidas.
- Hangar militar: 44 × 38 × 18 m, a 44–58 m del siguiente y normalmente en paralelo. Almacén-búnker: 11 × 7–10 m, en filas cada 9–15 m.

## 7. Piezas y origen [M]

| Familia | Juego base | Alternativa o paquete |
|---|---|---|
| HESCO | **No existe** | `BigHBarrier4` (8,8 × 2,6 × 2,5 m), ArmaTerrainCore. Solo base: `Sandbag_01_wall_solid_burlap` (3 × 1,2 × 2,3 m) |
| Muro en T y bloque de hormigón | **No existe** entre los modelos buscados | `CNCBlock_T` (1,8 × 0,5 × 3,1), `CNCBlock` (2,6 × 0,4 × 0,8), ArmaTerrainCore. Solo base: `RoadBlock_01`, `Dragonsteeth_*`, `CzechHedgehog_*` y muros de hormigón |
| Vías férreas | **Solo en ruina** | RailEnfusionRedux u otro paquete. Los raíles de grúa `HarborRail_01` sí son base |
| Sacos, alambre, redes | Sí, de sobra | – |
| Torres, garitas, barreras | Sí: `GuardTower_01`, `GuardTower_USSR_01_*`, `GuardHouse_01/02/03`, `BarGate_01` | – |
| Tiendas, barracones, helipuertos | Sí, versiones US, USSR y FIA | – |
| Morteros | Sí: `MortarPlacement_S_*` | – |
| Hangares, refugios, torres de control, radares, luces de pista | Sí | – |
| Muelles, norays, grúas, contenedores, depósitos | Sí | – |

El modo «solo juego base» puede generar todas las instalaciones: cambia el HESCO por muro alto de sacos y deja el puerto sin playa de vías en uso.

### Piezas que no se usan
Traen lógica de partida y dibujan una zona o activan un servicio: `LivingArea_*`, `Tent_Barracks_*`, `Tent_CommandPost_*`, `Headquarters_*`, `VehicleMaintenance_*`, `VehicleService_*`, `PersonnelService_*`, `Helicopter_*`, `GuardTower_S_*`, `Bunker_S_*`, `Antenna_S_*`, `Helipad_L_*`, `Helipad_Lights_*` y la composición `ControlTower_USSR_01`.

Otras 67 piezas se usan con su zona de servicio apagada, aunque la lleven en una pieza interior.

## 8. Límites que quedan
- FOB: 8 sitios medidos. Vinh Thanh no está extraído.
- Los sectores de tiro no se pueden medir desde las piezas: siguen siendo [D].
- La anchura libre se mide con la caja de cada pieza y puede quedarse algo corta en formas irregulares.
- Entre las piezas disponibles solo hay barcos hundidos: los muelles quedan sin buques atracados.
- La [malla de navegación](GUIA.md#malla-de-navegación-de-la-ia) se calcula con Workbench. El acceso geométrico y los resultados de la inspección deben contrastarse en una partida.
