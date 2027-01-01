[English](DESIGN.md) · **Español**　 | 　[Portada](../README.es.md) · [Galería](GALERIA.md) · [Guía](GUIA.md)

# Reglas de diseño extraídas de los mapas de referencia

Evidencia de 18 mapas (Vinh Thanh aún no se había descargado) y los terrenos oficiales de Everon y Kolguyev. Se contrastaron 87 hipótesis; quedan 48 reglas.

## Qué cuenta como patrón

- **La unidad de evidencia es el mapa.** Diez mil árboles de un mismo autor son una sola opinión.
- **Cada hipótesis compite contra un modelo de azar** que conserva lo demás: misma densidad, misma distancia a la vía o misma mezcla de modelos.
- **Placebo:** se repite la prueba con todos los objetos desplazados en bloque. Si el efecto sobrevive, era un artefacto.
- **Muchas hipótesis a la vez** producen coincidencias; se corrige con Benjamini-Hochberg al 5 %.
- **Constante:** la apoya al menos el 85 % de los mapas. **Frecuente:** al menos el 60 %.

## Comprobación del conjunto

Cada mapa se puntuó con umbrales calculados sin él. En las reglas que relacionan objetos y terreno, los mapas reales obtienen 0,88 de mediana (mínimo 0,50) y los mismos mapas desplazados 0,06 (máximo 0,33). La lista de reglas sí se eligió con todos los mapas, así que la separación real puede ser algo menor.

El índice mide **coherencia**, no calidad: su relación con la valoración del Workshop es débil (ρ = 0,34, p = 0,17).

## Qué distingue a los mejores mapas

Con 18 mapas no se puede demostrar. De 230 rasgos, 15 parecen significativos y por azar saldrían 10. La correlación más alta es 0,63 y el azar llega a 0,77 una de cada veinte veces (p global = 0,55). Por eso ninguna regla se apoya en la valoración.

## Superficies

| Patrón | Qué hará el generador | Observado / azar | Mapas | Confianza |
|---|---|---|---|---|
| Los cultivos ocupan lo más llano. | Cultivo por idoneidad de pendiente. | 0,34 / 0,50 | 11 de 12 | alta |
| El suelo cambia bajo los árboles y ese cambio acaba con ellos. | Pintar suelo forestal según la distancia al tronco: mitad del efecto a 7 m, nada a 16 m. | 0,59 / 0,01 | 11 de 12 | alta |
| La roca y el canchal afloran donde hay pendiente, incluso a igual altitud. | Probabilidad de roca según la pendiente, con ruido. | 0,67 / 0,50 | 12 de 17 | media |

## Vegetación

| Patrón | Qué hará el generador | Observado / azar | Mapas | Confianza |
|---|---|---|---|---|
| Las especies forman rodales: cada 64 m domina una o dos (1,9 efectivas de mediana). | Repartir especies por rodales, no árbol a árbol. | 0,60 / 0,46 | 18 de 18 | alta |
| Los árboles nunca tienen todos el mismo tamaño. | Escala media 0,97 y central 0,84–1,04. | 0,12 / 0,00 | 18 de 18 | alta |
| El borde del bosque es un manto denso de arbustos, 9 veces más que dentro. | Orla de arbusto de 0 a 8 m. | 211,98 / 34,54 | 9 de 9 | media (valor de fábrica) |
| Los arbustos no nacen dentro de los troncos. | Exclusión de 1 m. | 0,02 / 0,06 | 17 de 18 | alta |
| Un árbol grande deja 1,5 veces más hueco a su alrededor que uno joven. | Radio de exclusión según la talla. | 4,98 / 3,34 | 15 de 16 | alta |
| Troncos y tocones están dentro del bosque, no en el prado. | Solo bajo arbolado, creciente hacia el interior. | 0,65 / 0,30 | 14 de 15; en contra: texas | alta |
| Lo mismo ocurre en el bosque generado. | Igual que a mano. | 0,06 / 0,13 | 11 de 12 | media (valor de fábrica) |
| La orla de arbustos también se ve midiendo la masa real. | Igual que la anterior. | 0,96 / 0,20 | 9 de 10 | media (valor de fábrica) |
| Dentro del rodal todavía hay grupitos de la misma especie. | Segunda escala de agrupación, de 10 a 20 m. | 0,67 / 0,60 | 16 de 18; en contra: congo | alta |
| Casi nadie planta troncos a menos de 1,5 m, tampoco a mano. | Distancia mínima dura; más allá, posiciones irregulares. | 0,04 / 0,10 | 11 de 13 | media |
| Los árboles grandes empiezan unos metros más adentro. | Primeros 4 m sin árboles grandes; máximo a 6–8 m. | 82,73 / 123,64 | 7 de 9 | media (valor de fábrica) |

## Vías

| Patrón | Qué hará el generador | Observado / azar | Mapas | Confianza |
|---|---|---|---|---|
| El asfalto sube menos de la mitad de lo que subiría un trazado al azar por la misma ladera. | Coste de ruta que castiga la pendiente con fuerza en asfalto, menos en tierra y poco en senderos. | 0,04 / 0,09 | 16 de 16 | alta |
| La calzada está explanada: conserva solo el 4 % de la inclinación lateral de la ladera. | Excavar y rellenar una plataforma plana y enlazarla con taludes. | 0,00 / 0,12 | 16 de 16 | alta |
| El camino de tierra conserva cerca del 19 % de la inclinación lateral: plataforma estrecha e imperfecta. | Plataforma de unos 2 m a cada lado, más irregular. | 0,02 / 0,10 | 17 de 17 | alta |
| Una vía sin salida termina en algo: el 73 % acaba a menos de 40 m de una construcción, frente al 27 % de un punto cualquiera de la red. | Ningún final de vía sin destino: granja, mirador, puesto, cantera o embarcadero. | 0,73 / 0,27 | 17 de 17 | alta |
| También está explanada, con más variación entre mapas. | Plataforma como la del asfalto. | 0,02 / 0,07 | 10 de 10 | alta |
| La pista forestal conserva el 30 % de la inclinación lateral. | Plataforma estrecha. | 0,02 / 0,04 | 8 de 8 | media |
| Los caminos de tierra también buscan la curva de nivel, pero toleran más rampa. | Mismo coste con menor peso. | 0,05 / 0,08 | 16 de 17 | alta |
| Los cruces tienden al ángulo recto: 70 % por encima de 60°, frente a 46 % por azar. | Girar los últimos 20 m de la vía secundaria hacia la perpendicular. | 0,70 / 0,46 | 15 de 18 | media |
| Las vías de hormigón y adoquín suben la mitad que un trazado al azar. | Mismo trato que el asfalto. | 0,03 / 0,05 | 8 de 10 | media |
| Hasta el sendero evita la línea de máxima pendiente, aunque admite rampas fuertes. | Coste de pendiente bajo. | 0,08 / 0,14 | 11 de 14 | media |
| El sendero apenas se explana: conserva la mitad de la inclinación. | Rebaje mínimo de menos de 2 m. | 0,12 / 0,18 | 11 de 14 | media |
| Las vías ocupan las zonas suaves del relieve. | Resultado del coste de pendiente; se comprueba, no se fuerza. | 0,39 / 0,50 | 14 de 18; en contra: serhiivka | media |
| La pista forestal sube dos tercios de lo que subiría al azar. | Coste de pendiente intermedio. | 0,04 / 0,04 | 6 de 8 | media |
| Ligera preferencia por el terreno bajo. | Coste pequeño por circular sobre crestas. | 0,45 / 0,50 | 12 de 18 | media |

## Edificios

| Patrón | Qué hará el generador | Observado / azar | Mapas | Confianza |
|---|---|---|---|---|
| El 80 % de los edificios junto a una vía está alineado con ella; por azar sería el 26 %. | Orientar por la tangente de la vía con error típico de pocos grados y un 15–20 % libre. | 0,80 / 0,26 | 18 de 18 | alta |
| Los vecinos de una misma calle comparten orientación (76 % frente a 16 %). | La orientación se decide por tramo de calle, no por edificio. | 0,76 / 0,16 | 17 de 17 | alta |
| Además el solar se aplana: su pendiente es el 40 % de la del entorno. Son dos efectos distintos. | Explanada bajo el edificio con transición suave hasta unos 25 m. | 2,05 / 5,01 | 17 de 18 | alta |
| El mismo mueble reaparece en la misma posición respecto al mismo modelo de casa. | Conjuntos de patio reutilizables por tipo de edificio, con variación. | 0,07 / 0,01 | 15 de 17 | alta |
| El autor elige sitios llanos, incluso comparando con otros puntos a igual distancia de la vía. | Idoneidad por pendiente media en 45 m. | 0,25 / 0,50 | 15 de 18 | media |
| El vecino repite modelo el doble de lo que daría el azar dentro del núcleo. | Tramos cortos de casas iguales en vez de sorteo casa a casa. | 0,16 / 0,07 | 12 de 17; en contra: novka | media |
| La distancia a la calle se parece entre vecinos, aunque el efecto es moderado. | Un retranqueo por tramo más una variación individual de unos 3 m. | 6,53 / 8,65 | 11 de 17 | media |
| Los edificios se acercan a los cruces. | Sembrar los núcleos en cruces y crecer desde ahí. | 0,40 / 0,50 | 11 de 18 | media |

## Detalle

| Patrón | Qué hará el generador | Observado / azar | Mapas | Confianza |
|---|---|---|---|---|
| Los objetos junto a una casa heredan su orientación (42 % frente a 11 %). | Cuatro de cada diez objetos alineados; el resto con giro libre. | 0,42 / 0,11 | 17 de 17 | alta |
| Los objetos van en grupos: 1,8 veces más parejas a menos de 2 m que el azar. | Colocar por conjuntos de 2 a 6 piezas, nunca sueltos y uniformes. | 0,56 / 0,29 | 17 de 17 | alta |
| El 70 % del detalle está junto a vías o edificios, que ocupan el 21 % del terreno. | Presupuesto de detalle por cercanía a donde pasa el jugador. | 0,70 / 0,21 | 17 de 18 | alta |
| Las señales miran al tráfico. | Señal a 4–6 m del eje, perpendicular a la marcha. | 0,59 / 0,22 | 12 de 14 | alta |
| Las farolas acompañan a las calles. | Farolas a 4–7 m del eje solo dentro de los núcleos. | 0,65 / 0,10 | 13 de 16; en contra: gogland | media |
| Las señales se concentran cerca de los cruces. | Señal por cruce, curva cerrada y entrada de pueblo. | 0,27 / 0,50 | 10 de 14 | media |

## Rocas

| Patrón | Qué hará el generador | Observado / azar | Mapas | Confianza |
|---|---|---|---|---|
| Ninguna roca invade una vía. | Exclusión dura en calzada. | 0,00 / 0,01 | 18 de 18 | alta |
| Las rocas aparecen en grupos. | Grupos de 3 a 8 con reparto de tamaños. | 0,71 / 0,34 | 17 de 18; en contra: congo | alta |
| Las rocas grandes son las que de verdad marcan la pendiente. | Tamaño de roca ligado a la pendiente. | 0,74 / 0,50 | 11 de 14 | media |
| Las rocas prefieren la pendiente, con un efecto suave. | Densidad creciente con la pendiente, sin vaciar el llano. | 0,61 / 0,50 | 13 de 18; en contra: novka | media |

## Cercados

| Patrón | Qué hará el generador | Observado / azar | Mapas | Confianza |
|---|---|---|---|---|
| La mitad de los muros está a menos de 25 m de un edificio, cuando esa franja es el 4 % del terreno. | Cercar parcelas; el máximo de muro está a 3–8 m de la pared. | 0,50 / 0,04 | 18 de 18 | alta |
| El 63 % de los muros es paralelo o perpendicular al edificio (azar: 11 %). | El cercado hereda la orientación de la casa. | 0,63 / 0,11 | 18 de 18 | alta |

## Reglas de obra

Estas reglas no salen de contar objetos en las referencias. Son condiciones de construcción que el generador cumple y la auditoría comprueba en cada mapa. Las medidas de piezas se tomaron en el motor.

### Relieve y planta

| Regla | Valor |
|---|---|
| La ladera se derrumba hasta su ángulo de reposo. Lo que queda más empinado es roca vista. | Reposo medio de 34,5° ± 5,5°, entre 25° y 68° |
| Una ladera que se derrumba no deja un montón de arena. Cae hacia sus barrancos, que ahondan y le dejan estribos, y la cresta que queda en filo se gasta hasta ser un lomo. | Ni conos ni pirámides: en una sierra de 1050 m pedidos, de 17 cumbres en punta a ninguna. Pierde entre un 2 y un 4 % de altura |
| Todo cortado se viste de roca, salvo junto a una vía. | Desnivel de más de 5 m en 6 m |
| Un mapa pequeño tiene menos desnivel, en proporción a su lado. | La mitad en un mapa de 2 km que en uno de 4 km |
| Cada isla tiene planta propia. | Cinco tipos: espinazo, media luna, dos lóbulos con istmo, tres puntas y maciza con golfos |
| Cada costa de tierra firme cambia de sitio, giro y curvatura. | Entre el 8 y el 36 % del mapa es mar; una de cada tres dobla una esquina |
| Una vega rasa junto al mar es marisma, con caños y carrizo, y no un prado vacío. Quedan fuera los climas secos y el delta, que se cultiva. | Llanos de más de 4 ha a menos de 2,8 m sobre el mar y a menos de 620 m de la orilla |
| Un islote se asienta en el fondo sin tocar la tierra vecina ni levantar el mar que lo rodea. | La costa próxima conserva su cota al centímetro; el talud se hunde bajo el fondo antes de llegar al borde del trozo tallado |
| La orilla de un delta es irregular a escala de decenas de metros: barras, entrantes y lagunas sin forma de círculo. | Ondas de 420 y 130 m, hasta unos 30 m de vaivén |
| La misma semilla en otro entorno es otra comarca. | El azar depende de semilla, entorno y variante |
| La misma semilla da el mismo mapa en cada arranque del programa, también en lo que toca la reparación. | `test_semilla`: dos procesos, capa por capa |
| Cada pueblo, calle, casa y parcela tiene su propio azar, sacado de la semilla y del sitio donde está. | Nada depende de cuántas cosas se colocaron antes: si una cambia, sus vecinas siguen igual |
| Lo militar elige sitio antes que las calles y las casas, pero solo altera lo que toca. | El programa traza primero la misma comarca sin bases y luego repite sus carreteras, calles, granjas y caminos allí donde caben; junto a una base rodea, recorta o rellena |

El ángulo de reposo se ajustó con la parte de la tierra que supera cada pendiente en las referencias:

| Mapa | > 30° | > 40° | > 50° | > 60° |
|---|---|---|---|---|
| Kunar | 44 % | 15,6 % | 4,7 % | 1,1 % |
| Bergamo | 31 % | 15 % | 2,9 % | 0,4 % |
| Novka | 25 % | 13,5 % | 6,4 % | 2,8 % |
| Worthy | 20 % | 12,6 % | 7,8 % | 4,2 % |
| Generado, gran valle | 53 % | 16 % | 3,5 % | 1,0 % |
| Generado, media montaña | 47 % | 13 % | 2,4 % | 0,6 % |

### Pueblos

**Carácter de la comarca.** Con la misma vara, las referencias van de 4 a 23 casas y de 6 a 180 árboles por hectárea de pueblo, con el vecino a 10–33 m. El programa daba siempre 5–6 casas y 15–24 árboles. Ahora cada semilla saca un perfil (`mapgen/caracter.py`) que mueve la separación, el tamaño, el arbolado y la vida pública.

**Trama de la ciudad apretada.** Con menos de 0,8 de separación el pueblo se construye de otra manera: abre más callejones y más cerca del centro, para que salgan manzanas; se llena de dentro afuera en vez de estirarse por las carreteras; y al final edifica los solares que quedaron entre dos casas con las fachadas estrechas de su paleta. La misma casa no se repite entre vecinas inmediatas salvo que no quepa otra. En el banco de medida, la ciudad pasa de 7 a 8–11 casas por hectárea.

**Sitios públicos.** Además de la plaza mayor hay 14 trazas de plazuela, parque y mercado (`mapgen/espacios.py`). El tamaño del pueblo, su oficio y el carácter deciden cuántas y cuáles; no gastan más de una quinta parte de la fachada de las calles, y lo que ocupa mucho se va a las afueras.

**Surtido.** En el mapa de referencia típico no hay un solo cubo junto a las casas, y en ninguno los bidones pasan del 14 % de ellas. El programa ponía cubos en el 96 % y bidones en el 80 %. Cada familia de trastos tiene ahora una cuota (`mapgen/surtido.py`); cuando se agota, sale otra pieza que cuadre con quien vive allí.

| Regla | Valor |
|---|---|
| Si a un sitio no llega la red de carreteras, ahí no hay pueblo: se veta y se elige otro. | Radio vetado de 380 m, hasta cinco intentos |
| En un islote no hay pueblo. | Tierra de 35 ha como mínimo, o la mitad de la isla mayor |
| Un solar cercado contiene enteros sus edificios. Si no cabe la linde, queda abierto. | — |
| En la ciudad, un bloque de pisos es ancho y casi nunca cabe a la primera. Se le busca sitio en los metros siguientes, a él o a otro más estrecho, y si no lo hay ese tramo se llena de casas. | 25 m de calle. Solo en ciudades y en los pueblos de lo árido y la montaña, donde un bloque tiene de 15 a 20 m de frente. En los europeos llega a 39 m y ocuparía los patios |
| Donde el ayuntamiento no pone hidrantes, buzones ni jardineras, la calle la amuebla la gente: carretón, té a la puerta, alfombras o vasijas en venta, coche viejo, tendedero, olla al fuego. | 15 escenas en lo árido y la montaña, 12 en el trópico (`street.VIDA`). Cada pueblo se inclina por unas |
| Las tiendas, las fincas, el hospital y la fonda del puerto son de la región: soportales y tiendas con balcón en el trópico, bloques con toldos y ambulatorio en lo árido y la montaña. | Ningún comercio centroeuropeo fuera de Europa salvo con `--solo-base` |
| Una escena de calle no se monta en un talud. | Pendiente máxima del 11 % |
| Dos papeleras no están una al lado de otra, aunque las pongan escenas distintas. Una casa saca un cubo, no tres. | 14 m entre papeleras; 4 m entre un cubo y cualquier otro |
| Lo que va encima de una mesa, un palé o una caja descansa en ella, no a la altura del terreno. La auditoría señala lo «apilado sin apoyo» y la reparación lo quita. | 12 cm de holgura |
| En un país seco, la huerta verde está pegada al agua; lejos quedan secano, barbecho y rastrojo. | El verde pierde fuerza en unos 85 m desde la orilla (`huertas.REGADÍO`) |

### Mobiliario urbano

El planificador lee juntas las capas de calle, parque, detalle y muelle una vez asentado el terreno. Conserva la identidad de cada composición para distinguir, por ejemplo, un corro alrededor de una hoguera de dos bancos puestos por separado. Toma la dirección local del bordillo, paseo, fachada o arcén. En una curva, cada grupo se ajusta al tramo donde descansa.

- Una pieza con referencia de alineación se revisa si se desvía más de 3°. Un banco puede estar torcido aunque no tenga otro cerca.
- Se comprueban las huellas orientadas y una franja de 75 cm de fondo ante el 79 % central del asiento para las piernas y la maniobra de levantarse.
- Antes de renunciar a una colocación se intenta ajustar o desplazar el conjunto por el frente útil. En destino se vuelven a comprobar apoyos, suelo, puertas, paso, orientación y relación con los demás objetos.
- El plan no consume números aleatorios ni altera el relieve. Una segunda auditoría geométrica permite revertir las propuestas relacionadas si un cambio introduce un defecto. Si no queda una solución válida, se recupera la disposición anterior y se anotan los puntos por revisar en `mobiliario`.

[Seis comparaciones y dos conjuntos intencionados](GALERIA.md#mobiliario-urbano).

### Vías

| Regla | Valor |
|---|---|
| La ruta se busca con radio de giro real, así que las revueltas que propone caben en el terreno. | Pasos de 16 a 36 m; giro máximo de 45° por paso en carretera y camino, 67° en pista |
| Rampa máxima habitual. | Asfalto 12 %, calle 16 %, camino y pista 20 %, sendero 36 % |
| Desmonte o terraplén máximo en el eje. Un camino que pide más no se hace: se busca otro sitio. | Asfalto 7 m, camino 5 m, pista 4,5 m, calle 4 m, sendero 2,5 m |
| La rasante reparte la obra por igual entre cortar y rellenar. | Media de las dos envolventes de rampa máxima |
| Donde el trazo pide zanja, la vía se corre hacia la curva de nivel. | Hasta 45 correcciones de 3 m como mucho |
| Una vía no cierra un brazo de agua con un terraplén: o lo cruza por un puente o lo rodea. | Un dique con agua a los dos lados es defecto |
| Por mar abierto no se tiende una carretera. Las salidas del mapa se eligen donde se llega por tierra o por un puente posible. | Más de 90 m de agua seguidos sin sitio de puente |
| Una vía principal que trazada de ida pide zanja se traza también de vuelta: las curvas entran por otro lado. | — |
| Una revuelta no se cierra más que la calzada que lleva: por debajo de su radio el borde interior se dobla sobre sí mismo. La horquilla se abre en su sitio, sin mover los cabos. | Radio mínimo: 9,5 m en asfalto, 6 m en pista, 5,5 m en calle y camino, 2,4 m en sendero |
| Si no hay otra traza, se admite una rampa fuerte con la obra justa. | Asfalto y calle 24 %, camino 34 %, pista 38 % |
| Una vía que se quita se lleva su zanja: el terreno vuelve a su estado natural. | — |
| Ninguna calzada va encima de otra: la menor cede y se une por el lateral. | Contacto máximo, el de un cruce bien hecho |
| Un camino de labor va de una vía a otra o acaba en un sitio: granja, cabaña, ermita, mirador. Si no hay sitio al que llegar, no se hace, y lo que sobra tras el último cruce se recorta. | Cero cabos sin destino |
| El ramal que acaba a unos metros de otra vía se alarga hasta su eje, para que las dos calzadas se toquen y compartan cota. | A menos de 7 m, salvo que ya la haya cruzado |
| Dos caminos que se siguen de frente y solo separa un sendero se encuentran en medio de él, sin quiebro. | — |
| Un camino no sale y vuelve al mismo punto sin servir a nadie. Antes de darlo por malo se prueban otras salidas. | Hasta cuatro salidas; entre la ida y la vuelta, 46 m de media |
| Si una carretera sube a una horquilla dando la vuelta, ninguna otra la ataja de brazo a brazo monte arriba. | Se quita el tramo de asfalto de menos de 70 m y más del 20 % de cuesta que hunde a la que sigue, si por la horquilla se llega con menos de 420 m de rodeo (`jerarquia.atajos`) |
| Toda la red está unida. Una orilla que separa el mar sale del mapa por su lado o tiene embarcadero. | Cero vías sueltas |
| La clase de una vía no se interrumpe: desde cualquier asfalto se llega a la carretera por asfalto, desde cualquier camino por camino o mejor, y desde cualquier pista por pista o mejor. | Cero tramos sueltos de su clase |
| Cada destino pide una vía. Si no la tiene, el trecho que falta sube de clase; solo ese trecho, no la vía entera. | Polígono, puerto y estación, asfalto; granja, cantera y faro, camino; aserradero y repetidor, pista. Se busca hasta 1.100 m por asfalto y 900 m por camino o pista |
| Para subir de clase cuenta la cuesta que quedará con el firme hecho, no la del monte. | Vale el repecho que se salva moviendo hasta 2,5 m de tierra |
| Un camino que no sirve a nadie toma la clase de lo que lo rodea, y el que acaba en un mirador, una ruina o un puesto de caza no pasa de pista. | — |
| Un sendero que cruza el agua o el tren a pie, sin puente ni paso, no sube nunca de clase. | — |
| Un ramal corto que rodea un trozo de campo y vuelve a la red sin servir a nadie se quita. | Vuelta entera de menos de 430 m, fuera de los pueblos |
| Entre dos cruces muy juntos y a cota muy distinta no se traza una calle: se quita si la red sigue unida sin ella. | Rampa de más del 27 % en calle, 36 % en camino y 41 % en pista |
| Dos calzadas que corren pegadas van casi a la misma cota: entre ellas no caben ni el talud ni el muro. En plena ladera se quedan a dos alturas, con su muro. | Hueco de menos de 8 m; la menor se mueve hasta 2,4 m, y a partir de 4 m se deja a dos alturas |
| Con el firme ya hecho se repasa toda la red. El tramo entre dos cruces que no admite ninguna rasante buena se quita, si por otra vía de su clase se llega a los dos cabos. | Tramo de hasta 120 m; rodeo de hasta 420 m |
| Si el que sube a plomo hasta otra vía hace falta, se une a ella más allá, donde pasa a una altura a la que se llega rodando. Conserva sus cruces, su puente y el resto del trazo, y solo se cambia si deja menos defectos que antes. | Hasta 170 m más allá; curvas de 9,5 m de radio como poco |
| Dos vías que se quedaron a unos pasos se unen, si entre ellas cabe el empalme. | Entre 9 y 34 m |
| El firme se rehace con la red ya cerrada, sin mover ningún trazo. La rasante une las cuestas con curvas suaves, sin escalones. | Ondas de más de 130 m en asfalto, 75–80 m en calle y camino, 70 m en pista y 28 m en sendero |
| La calzada es llana de lado a lado, con su arcén. | Arcén de 1,8 m; más de un 20 % de caída lateral a lo largo de 8 m es un fallo |
| Un ramal sale a ras de la vía a la que llega, hasta pasar su arcén. En un cruce en aspa, la menor pasa a ras de la mayor. | Más de un 30 % de quiebro en 4 m es un fallo |
| Donde queda un quiebro se ensayan varios acuerdos y se pone el que mejor deja todas las vías del cruce. Si ninguno mejora, no se toca. | Hasta 2 m de tierra movida |
| Una vía no vuelve a pasar a su propia vera: se ataja por el cruce. Un camino de labor que pisa un arroyo sin puente se traza por otro lado o se quita. | Rodeo de más de 36 m a menos de 3,5 m de sí misma |

### Puentes

| Regla | Valor |
|---|---|
| Se cruza donde el río es recto, estrecho, con orillas a cota parecida y lejos de confluencias y meandros. | Cauce de hasta 74 m; desnivel entre orillas menor de 3,6 m |
| El puente es perpendicular a la corriente y apoya los dos estribos en tierra. | Desvío máximo del eje de la vía, 4,2 m |
| No quedan medios puentes. La vía que muere encima de uno retrocede hasta la orilla y el puente desaparece. | — |
| Dos puentes no se amontonan. | 85 m entre sitios |
| Un brazo de mar estrecho también se cruza, con un puente de varios vanos. Vale la garganta corta entre dos bahías, y una orilla con risco: el tablero sale a la cota de la baja y la vía sube enfrente en desmonte. Vale también el estrecho pegado al borde del mapa, si se cruza a lo largo de él, y a falta de otra cosa el de playas bajas. | Hasta 130 m de agua y 12 m del tablero al fondo; a más de 20 m del borde |
| El puente mide el agua que hay de verdad, no el ancho teórico del cauce: a la salida de un lago el río es más ancho. | Se mide en el relieve, de orilla a orilla |
| En un puente, en su cabeza o al borde del agua no se monta ningún control militar: su patio cegaría el cauce. | 38 m |
| La isla fortificada es suya entera: se llega por su muelle, y ningún puente, camino o paraje ajeno la pisa. | 24 m de agua alrededor |
| Un sendero cruza por una pasarela de madera sobre pilotes. | Hasta 46 m |
| Si la entrada pide zanja o queda pegada a una cuesta, se prueba otro sitio. | Hasta 7 intentos |
| El estribo solo mueve la tierra de su propia vía y sigue su rasante: no añade una rampa encima de la cuesta. | Rampa de 25 m si la vía no trae cota; en un arroyo empieza donde acaba el agua |

### Muelles y embarcaderos

| Regla | Valor |
|---|---|
| El tablero queda entre el suelo peatonal y el agua. | De 0,42 a 0,70 m sobre el agua junto a un muelle |
| Desde un muelle alto se baja por una escalera que toca el tablero. | Obligatoria si el paseo queda más de 0,3 m por encima |
| Lo corriente es ir pegado y en paralelo a la orilla; solo algunos entran en el agua. | Peso 4,2 frente a 0,6–1,2 del resto |
| Un embarcadero está sobre el agua. | Al menos el 55 % de su huella si va pegado, el 32 % si no |
| En un arroyo que baja deprisa no se atraca. | Sin embarcadero si el agua cae más de 30 cm en ese tramo |
| En un meandro más cerrado que el propio río, la orilla interior queda como playa natural, sin muro. | Donde el trazo del muro avanza menos del 35 % que el del río |
| En un cauce seco no hay barcas, embarcaderos ni norays. Un muro de paseo nace de un talud de arena que baja al lecho llano, sin picos ni socavones. | La arena sube 25 cm sobre la cota de aguas y se acaba a 2,4 m del muro |
| Un paseo se pavimenta con losas enrasadas con la coronación del muro. Bancos, farolas y norays apoyan en ellas. | Losas de 3,9 × 1,9 m, una hilada tras el muro |
| Muro, losas y baranda bajan con el río. Puestos a nivel, el paseo sería una escalera. | Hasta un 12 % de pendiente; más de 3,5 cm entre dos losas es un fallo |
| Dos obras de muelle que se tocan comparten altura. | Manda el paseo grande; si no lo hay, la más larga |
| De una barandilla vieja no queda un trozo suelto entre dos huecos. | Tramo mínimo, 6,4 m |
| No todos los pueblos de río tienen muelle y paseo. | Lo decide el carácter del pueblo |
| Un muelle no se arrima al terraplén del tren, que lo enterraría. | A más de 12 m de la vía |
| Ningún pico de tierra atraviesa el muro ni queda foso detrás. Si la malla no da para las dos caras, manda la que se ve. | Tierra asomando: 35 cm como mucho. Hueco tras el muro: 90 cm a 1,3 m del eje. El fondo se hunde 2,8 m como mucho, y solo pasa de ahí en los nodos donde, si no, la tierra atravesaría el muro. Los tramos seguidos de un muelle se calculan a la vez |
| Al pie de un muro de mar no se pinta fondo marino, porque trae algas que treparían por la junta hasta el pavimento. | Franja de unos 3 m en limo, con piedras y sin plantas |
| En lo pavimentado de un muelle no crece carrizo ni queda una roca en mitad del paso. | Entre el muro y el borde interior del paseo |
| Los rodales de ribera (choperas, saucedales) solo se dan cerca del agua; en una ladera seca gana otra especie. | Centro del rodal a menos de 130 m del río o 90 m de un lago |
| Los árboles escasean en cuesta y desaparecen en la pared. En las referencias, a 50–55° queda la mitad y a más de 60° casi ninguno. Los que quedan se hunden lo que cae el suelo bajo el tronco. | Todos hasta 38°, la mitad a 52°, ninguno a 64° |
| Una calle pavimentada llega hasta la calzada de la otra, sin franja de tierra en medio. La malla del motor se deshace en su último metro, así que se mete ese metro bajo la otra. | 0,95 m |
| La hierba escarchada solo crece junto a la nieve. | — |
| Ninguna vía se dibuja sobre la calzada de otra de distinto firme. La que acaba en un costado, o de lado contra el cabo de otra, muere en el borde, y la menor que cruza se interrumpe de borde a borde. | Solape admitido: 1 m. Entre dos vías de igual rango y distinto firme, la primera pasa entera |
| El último tramo de una vía no puede ser mucho más corto que el anterior: la curva del motor se pliega sobre sí misma. | Primer y último paso de 3,6 m o más |
| El contorno de una lámina de agua no se pisa a sí mismo: donde se estrecha hasta tocarse, se parte en dos láminas. | 0 cruces |
| El adoquín de la orilla de una calle se para en el primer muro: no pasa detrás ni rodea su punta. Donde hay adoquín no crecen matas, salvo al pie de un muro. | 1,25 m a cada lado de la calzada; 4 m en atrios |
| Un andén descansa en la explanada de la vía, con el zócalo enterrado y las rampas hacia fuera. | Piso a 1,03 m de la explanada, unos 25 cm sobre el carril |
| Si otra obra rebaja después el pie de un andén, la tierra sube lo justo hasta el zócalo; el andén no se mueve. | Hueco admitido: 3 cm |
| El andén y su edificio van en seco. Si un cauce corre pegado a ese lado de la vía, el apeadero pasa al otro lado o a otra recta. | A más de 12 m del agua en los 28 m contiguos a la vía |
| Ninguna pieza queda por encima del suelo en toda su huella, tampoco un edificio cuyo modelo empieza por encima de su origen. | Hueco admitido: 15 cm |
| Un embarcadero viejo se vence, pero la punta sigue a flote. | Hasta 3,5°, y siempre 12 cm sobre el agua |

### Aceras

Cada tramo, de cruce a cruce, elige su solución según la pendiente, los accesos y el tipo de calle.

| Solución | Cuándo |
|---|---|
| Acompaña la calzada | Paseos, barrios residenciales, pendiente suave y todo vado de garaje |
| Peldaños de 10 a 19 cm | Casco antiguo y pueblo de montaña |
| Losa inclinada con peldaño | Cuando a nivel saldría un escalón de más de 19 cm |
| Andén elevado sobre muro | Donde el suelo del lado de las casas está alto losa a losa, no solo de media; rampa en los dos cabos |
| Rebaje | En el cabo que da a un cruce |

En una curva cerrada, la acera usa las losas curvas del juego y el bordillo no hace pico. Por dentro de una curva tan cerrada que ninguna losa la dobla, la acera acaba antes de la esquina, con su remate, y sigue pasada. En las esquinas, el pavimento que cierra la cuña también es redondeado. La acera termina a la altura del cruce, sin tierra encima del remate, y un árbol que ya estuviera en su sitio se quita.

La acera llega hasta la calle que la corta. Todas las losas de un tramo se alargan o se encogen lo mismo para que los dos cabos caigan en su sitio, sin una losa de otra medida al final. El margen es de un 18 % a la baja y un 20 % al alza. Un cabo que se queda a más de 1,7 m de la calle, sin nada que lo impida, es un defecto. Donde un objeto se llevó las últimas losas, el hueco se pavimenta como la calle hasta la esquina: antes ese cabo suelto obligaba a trazar de nuevo el mapa entero.

Un salto entre losas sin una de estas causas es un defecto. También lo es una losa con más de 20 cm de aire debajo: donde dos calles se bifurcan a distinta cota, cada acera excava solo la tierra que le queda más cerca, y el hueco que quede bajo una losa se rellena. Si no se puede rellenar, la losa no se pone.

El arco del remate de una acera sale siempre de la calzada y se va hacia atrás, como en 9 de cada 10 remates de los 9 mapas de referencia. La cuña que queda entre el arco y la calzada se pavimenta como la calle, para que la acera no parezca suelta. Ese pavimento tiene prioridad en su bloque de terreno, que solo admite siete suelos. Con `--fijar remate_recto=si` se usa la pieza espejo: canto recto junto a la calzada y arco por detrás.

Las losas se tocan. En curva se abren solo lo justo para no montarse, y el remate se arrima a la última. En Gran Valle 3, 375 de 383 juntas miden menos de 12 cm y solo 4 quedan entre 12 cm y 1,9 m; el resto son pasos.

En la franja de la acera manda la cota de la losa: la explanada de la casa se corta en su borde trasero. Una losa con más del 30 % de la cara bajo tierra es un defecto.

### Confluencias

| Regla | Valor |
|---|---|
| Ningún cauce corre como una regla. Donde va recto más de lo que pide su ancho se le dan dos vaivenes, uno largo y otro corto que va y viene. En un barranco son leves. | Ondas de 32 y 12 veces el ancho; vaivén de 1,9 y 0,7 anchos |
| Un afluente llega hasta el eje del río mayor y entra en ángulo, aguas abajo. | De 29° a 43° en los mapas probados |
| Deja de correr al lado del río mayor en cuanto se le acerca. | Más de 55 m con una franja de tierra de menos de 9 m entre los dos es defecto |
| Las dos láminas se encuentran a la misma cota. El río mayor remansa a su afluente. | Más de 20 cm de diferencia es defecto |
| Las orillas se funden en curva, el espolón se redondea en una lengua baja de grava y el agua se abre en abanico. | Radio de 11 a 30 m según los dos anchos |
| Un río no empieza en un corte recto: mana al pie de unos bloques, en un regato que tarda unos pasos en ganar su ancho. La lámina de agua sale de debajo del terreno. | 38 m hasta el ancho entero; la lámina entra 4,6 m bajo la ladera (`mapgen/cauce.py`) |
| Lo que hay en la orilla lo decide el agua: bloques donde baja deprisa; carrizo, helecho y sauce donde se remansa; y tramos limpios entre medias. Cada margen va por su cuenta. | Rápido a partir del 6–20 % de pendiente. Unas 45–90 piedras por cada 100 m de río |
| Todo río acaba en otro río, en el mar, en un lago o en el borde del mapa. Un brazo de delta termina al salir a mar abierto: no excava el fondo ni parte los islotes. | Sin excepciones. Al mar llega enrasado: más de 35 cm de escalón es defecto |
| Entre los brazos de un delta corren caños, no canales trazados a regla. Cada uno va de un cauce al siguiente, o de un cauce al mar, y serpentea. | A más de 110 m de la costa, salvo en su boca. Ningún río ni caño corre recto más de unos 300 m |
| El agua llega casi llana a su boca y se empina hacia la cabecera, como un torrente. Un arroyo nace en su ladera, no en el fondo de un pozo. | Del 2 % junto al mar al 13 % a los 900 m; en un afluente, del 3 % al 15 % a los 600 |

### Valles, explanadas y taludes

| Regla | Valor |
|---|---|
| La ladera que talla un río se empina al alejarse del agua hasta encontrar la montaña. Ningún valle acaba en un paredón. | Pendiente de 66 % al empezar y 300 % desde unos 74 m de la vega; el alcance crece con el río |
| Al pie de una montaña tan alta que la ladera tallada no la alcanza, la talla muere antes del límite, con el grano del monte. | Pendiente máxima de esa franja: 340 % más la del propio monte |
| La ladera tallada conserva parte del grano de la montaña y no corre paralela al agua. | 60 % del relieve menudo, ±3,5 m; el ancho varía entre −24 % y +34 % |
| Entre dos ríos, y entre dos tramos de un recodo empinado, manda el valle más bajo. El suelo no salta de una vega a la otra. | Se compara por tramos de 25 m de río; un escalón de más de 2,5 m en la talla es defecto |
| Donde dos brazos de un recodo van tan juntos que cada uno guarda su orilla, el desnivel se reparte en una cuesta por los dos lados. | Hasta 30 m a cada lado; ni el lecho ni la orilla se mueven, y la mota conserva la altura que sujeta el agua |
| El río que corre más alto que el llano vecino va entre motas. La mota nace siempre en la ribera y muere pronto: no rellena la ladera de otra vertiente ni la que hay detrás de una loma. En un mapa con lagos las motas siguen ahí: el fondo del lago solo manda dentro del lago. | Cae un 9 % los primeros 20 m y cada vez más deprisa: 34 m a los 130. Ninguna orilla queda por debajo del agua |
| Todo lo que se aplana (bases, casas en terraza, canteras) usa un talud que arranca tendido y se empina. | A 7 m empieza a empinarse; a 25 m ya es casi vertical, así que un cantil sigue siendo cantil |
| Ninguna obra deja el terreno cortado a escuadra. Todas escriben el relieve por la misma función, que mide el salto en el borde de lo que toca. | Más de 25 cm es defecto. Además se repasa el relieve terminado: un escalón de más de 80 cm que siga la misma fila de la malla 90 m también lo es, y el banco menor que deja un derrumbe se reparte en la ladera |
| Ninguna vía pasa por dentro de una cantera, un corral o un aserradero, tampoco las que se trazan después. | 46 m alrededor del centro del tajo |
| Un camino de labor que vuelve pegado a sí mismo, o que solo cabe cruzando un tajo, no se da de alta: se prueba otro. | Separación mínima entre la ida y la vuelta: 1,7 anchos de vía |
| Lo que una vía asoma tras cruzar a otra no lleva a nada y se recorta en el cruce. | Hasta 16 m, salvo que haya un destino |
| Ningún camino nace en mitad de un puente, y no se abre un puente cuyo tablero no quede a la altura de la calle que ya pasa por su boca. | Diferencia máxima: 35 cm |
| Ninguna vía entra torcida en un puente. | En todo el largo del vano, a menos de 2,8 m de su eje |
| La explanación de la vía llega hasta el tablero, sin mella entre el último punto del camino y el estribo. | Escalón medido: 0–1 cm |
| Una vía nueva no obliga a otra a meterse en el agua para cederle el paso. | Se busca otro trazado |
| Una vía que se vuelve a trazar llega adonde iba la anterior: si acababa en la puerta de una instalación, hasta la puerta. Una obra grande, pero dentro de lo admitido, no es motivo para quitar un camino. | A menos de 8 m del cabo original; se quita solo si pasa del 97 % del límite |
| Al unir una vía con otra o soldar dos tramos, no puede salirse de su puente: el camino se traza por otro sitio y la carretera principal conserva sus tramos originales. | Ningún punto a menos de 6,5 m del agua fuera de un puente |
| El talud de una vía sigue la ladera por la que pasa hasta encontrar el terreno. No se corta a unos metros con una pared de tierra. | Algo más tendido o más empinado según la ladera, hasta 135 %, con el pie redondeado |
| La tierra junto a casas, calles y trincheras se tiende hasta un talud que se sostiene, salvo que la sujete un muro. En los bancales sin muro, el escalón es un ribazo. | Un corte de más de 1,6 m en una sola casilla, a lo largo de 6 casillas, es defecto |
| Un arrozal en cuesta baja en bandas que siguen la curva de nivel, cada una con su lámina de agua. En llano se reparte en tablas rectas. | Escalón de 50 a 95 cm, con una mota de 34 cm |
| Las instalaciones tienen su propio relieve: el suavizado de taludes no entra en ellas ni junto a la muralla de una isla, y el suelo de su ciudadela tampoco se mueve al rematar un talud vecino. | A 12 m de su recinto y a 30 m de una muralla |
| Al pie de una muralla, por fuera, la tierra no rebosa la coronación: el talud de la ladera empieza más atrás. | 2,4 m de franja, 10 cm por encima de la coronación como mucho |
| Un muro militar que queda en vilo o hundido se arregla con el suelo, no quitándolo: se le tiende una cama y se vuelve a posar. | Solo bajo las piezas señaladas, con 2,5 m de transición; después se repasa todo otra vez |
| Una senda que cruza un terraplén se amolda al talud; no lo corta. | No tiene firme que guardar: si estorba para tender la tierra, se mueve con ella |
| El camino que sube por una isla muerde el monte sin dejar un diente de tierra. | Un corte de menos de 2,4 m se tiende en dos casillas; de 4,4 m en adelante sube a 140 % |
| Un paquete de terceros solo entra en el paisaje que lo tiene asignado. Ártico, costa, mediterráneo, bocage y media montaña no llevan ninguno; el del ferrocarril, solo si hay vía. | La auditoría rechaza cualquier pieza de otro paquete |
| La explanada en lo alto de un cantil no derrama tierra hasta el pie: por ese lado el talud se empina. | 7 m de relleno antes de empinarse |
| Una pista que corre junto a otra vía queda a nivel de lado a lado. | Pendiente lateral de 20 % como mucho |
| El trozo menor que una losa entre el cabo de una acera y la calle se pavimenta. | Hasta 3,6 m |
| Las explanadas civiles también acaban en talud. Una plaza o un patio sin muro cede sus últimos metros si no hay casas cerca. | 7 m por fuera, 5 m por dentro |
| Un muro de contención no pisa una acera ya trazada, y junto al tren no se hacen bancales. | — |
| La estación de viajeros se arrima al andén. Si el edificio grande no cabe, se prueba con uno menor, una taquilla o una marquesina. | — |
| La cantera excava hacia el monte. Cerca de una vía ajena conserva su talud y solo rellena un poco por debajo. | Relleno máximo: 3,2 m |
| La cuesta de un acceso se mide desde la carretera de la que sale, no solo en su propia rasante. Si no se sube, la instalación busca otra entrada u otro sitio. | 36 % como mucho en un camino de tierra y 28 % en asfalto |
| La explanada de una instalación manda sobre su acceso: el camino llega a la cota de la explanada, no al revés. | La puerta y los sacos terreros quedan sobre suelo llano |
| Un muro de sacos o de hormigón militar sigue la cuesta suave, pero no se vence. Cada nido de centinela tiene su propio rellano. | Más de 11° de inclinación es defecto. La reparación le hace la cama con la pala y lo vuelve a posar, sea cual sea la cuesta |
| Bajo una acera elevada, junto a la calzada no se rellena, pero la tierra del lado de las casas sí se rebaja: si no, taparía la losa. | Franja de 2,4 m desde el borde de la calzada |
| Un peñasco es un frente de roca con lomo redondeado: es más alto en el centro, muere en sus dos puntas y sus costados se recogen hacia atrás. | La altura sube a lo largo del 42 % del frente desde cada punta |
| Un corte del terreno que no contiene un muro se tiende. | Hasta que la ladera queda en 49° o menos, sin mover vías, casas ni muros |
| Donde no cabe el talud, porque arriba y abajo hay calzada, acera o casa, se levanta un muro de contención que sigue el escalón, con baranda si por arriba pasa gente. Entre dos aceras que se juntan va en cuña con ellas y, si no cabe, la de arriba se apoya en él. | Desde 1,3 m de escalón; dos hiladas si pasa de lo que da una pieza |
| Si la vía va pegada al mar y en tierra no cabe el talud, el pie del terraplén entra en el agua, como una escollera. | Solo rellena; no baja el fondo |
| La cuenca de un lago pedido muere en la ladera: lo rebajado y lo recrecido se van perdiendo hasta que no cambia nada. | 60 celdas alrededor de la orilla |
| El foso que queda tras un paseo se rellena resolviendo a la vez la altura de todos los nudos de la malla. Donde la malla no llega, una segunda hilada de muro enterrada lo cierra. | La tierra no asoma por encima de la coronación |

### Edificios, fachadas y conjuntos

| Regla | Valor |
|---|---|
| Lo que va junto a una casa toca su pared de verdad, no el límite exterior del modelo. | En el 48 % de las fachadas medidas la pared está a más de 0,5 m del límite; en el 19 %, a más de 1,5 m. Son 325 edificios medidos en el motor cada 0,5 m |
| Un objeto se arrima solo donde hay muro y va recto. | Menos de 32 cm de diferencia a lo largo del objeto. A más de 85 cm de la pared es defecto |
| Los conjuntos afganos traen un basamento de unos 7,65 m, abierto por un lado. En llano, el patio va a ras de suelo. En ladera, el lado abierto mira al monte y queda enterrado. | Basamento a la vista: 5 m como máximo |

### Terreno, muros y rocas

| Regla | Valor |
|---|---|
| Las rocas grandes se tumban contra el monte y se hunden hasta que su espalda queda dentro de la tierra: solo asoma la cara. Donde no lo consigue ninguna inclinación, no se pone roca. | De 0 a 72° de vuelco. Más de 1 m de espalda al aire es defecto |
| Un cercado es de un solo material de punta a punta, y también el solar entero. El frente solo cambia si casa con el resto, como la reja sobre muro. | Los vecinos copian el material en 3 de cada 4 casos: cambia por grupos de casas |
| Un portón de coches tiene sitio detrás para que entre un coche. Si da contra una casa, se corre por la fachada o pasa a ser una puerta de peatones. | 3,8 m libres detrás; 1,3 m en la de peatones |
| De cada edificio se sabe dónde tiene las puertas, hacia dónde abren y si pasa un coche. | Leído de los modelos: 486 edificios (`mapgen/data/vanos.json`, que hace `analysis/vanos.py`) |
| Delante de una puerta no se pone nada, ni una maceta ni una mata, y lo mismo en la senda que va de ella a la calle. El sitio se reserva al levantar la casa. | 1,5 m ante una puerta; 3,4 m ante un garaje; senda de 0,9 m a pie y de 2 m para el coche |
| El portón de la cerca se abre enfrente del garaje, y la cancela enfrente de la puerta de casa: siempre si están a menos de 2,6 m, y tres de cada cuatro veces si hay jardín por medio. | Entre 0 y 5 puertas tapadas por mapa donde había de 25 a 317, y ninguna por muebles ni plantas. Lo que se cuele es defecto: «puerta tapada» |
| Una farola no se planta contra un tronco, ni un columpio junto a una hoguera. | 1,4 m y 5 m |
| Un tronco caído descansa en el suelo a todo lo largo. Si queda como un puente sobre una hondonada, gira hasta apoyarse; si no hay postura buena, ahí no cae. | Ningún punto de apoyo a más de 10 cm del suelo |
| Cuando el pueblo cambia sus bancos por los de otro modelo, el nuevo solo entra si cabe donde estaba el viejo. | Se mide su planta contra casas, muros y todo lo que tenga alrededor |
| Lo que se pone o se corre con el campo ya plantado no aplasta matas: se arrancan las que quedan debajo. | Bancos, postes y lo que se aparta de una entrada |
| Un cercado no deja rendijas. En cuesta, cada paño se alarga lo que la inclinación le quita en planta. | Medido en el motor: ningún hueco de más de 15 cm en tramos rectos hasta 22° en los 17 tipos de cerca, salvo uno de 20 cm en la reja de forja a 22° |
| Una farola, una señal o un poste no parten un muro: se apartan a un lado y el muro sigue. | Repaso final de cada cercado: cierra los huecos de 12 cm a 1,95 m alargando los paños vecinos, con una pieza corta o con una mata |
| El último paño, si no cabe justo, se monta sobre el anterior. En las esquinas, un muro entra hasta el centro del otro. | 3,5 cm por la cara de dentro |
| El portón mide lo que su hueco. | Una o dos hojas, según el paso |
| El portón y la puerta de peatones son de la misma hechura que su cercado: madera con madera, malla con malla de su color, chapa vieja con chapa vieja, y en un muro de obra, un arco o unos pilares de su mismo revoco o una cancela de reja. Si el ancho no cabe, se pone el estrecho de la misma familia. Una verja de medio metro o un muro de piedra caído se cruzan por un claro, sin hojas. | Las parejas salen de los mapas oficiales y se han visto una a una en el motor. La auditoría cuenta como fallo un portón de otra hechura |
| Un portón va entre muros y los toca por los dos lados. Vale para todos, también los metálicos y los que dan a una calle. Se decide antes de ponerlo: se prueba el sitio, y si un lado quedaría suelto se corre por la fachada o se pone el modelo estrecho de la misma familia. | Hasta 2,4 m el de coches y 5 m el de peatones, de 10 en 10 cm. Si no hay sitio, la entrada queda abierta |
| Una puerta no se abre contra una pared ni contra una farola, y la fachada se cierra la última, con los muros de los lados ya en pie. | 95 cm libres delante de una pared; 50 cm de un poste |
| Dos cercas no corren pegadas: ni la de un parque junto a la de la casa, ni un bancal junto a otro muro, ni un remate. | Menos de 1,85 m de separación durante más de 1,45 m |
| Donde la reparación quita un paño que chocaba, los muros vecinos se prolongan hasta el obstáculo. Si vuelve a chocar, ahí no se pone nada más. | A menos de 3 m del centro o de los cabos del paño quitado |
| Un muro empieza donde empieza su cuerpo, no el zócalo que vuela por la base. | Medido con rayos en el motor (`analysis/cercas.py`): en el muro alto afgano son 64 cm de diferencia |
| Dos cercados vecinos se tocan: cuando se siguen, en una T y en las esquinas. | Se cierran los huecos de hasta 1,95 m, salvo donde pasa una calle o un camino |
| Rocas y tocones se hincan hasta su línea de tierra. El modelo trae entre un tercio y la mitad de raíz por debajo: esa parte no debe verse. | Ningún canto de la línea de tierra a más de 10 cm sobre el suelo. En las 550.715 rocas redondeadas medidas en 17 mapas, la mediana va a ras |
| La piedra tiene el color de la roca del entorno. | Tinte tomado del material del terreno |
| Los muros con cimiento siguen la ladera inclinándose o a escalones. | Hasta 11° |
| En curva, el muro de contención se cierra por la cara vista. | Solape trasero, enterrado, de hasta 0,3 m |
| Un muro de contención corona a ras de la tierra que sujeta. Si no sujeta nada, sobra. | Sobresale por detrás 35 cm; más de 90 cm es defecto. Entre muros de calle, el desnivel sujeto típico es de 2 a 2,7 m |
| En cuesta, el muro se levanta con piezas cortas para que los escalones sean pequeños. | Piezas de 4 m si la pendiente pasa del 6 %; de 8 m si no |
| Un trozo de cerca solo en mitad del campo no cierra nada: se retira. Se respeta el que cierra un corral, sigue a otra cerca o a un seto, o está junto a una casa. | Menos de 24 m de cerca, sin otra a 6 m ni casa a 26 m |
| Un bancal no se queda en dos piedras sueltas. | Tramos de cuatro muros como mínimo |
| El muro de bancal corona a ras de la tierra que sostiene y sus extremos mueren en el ribazo. Junto a él no se labra: queda una franja de hierba. | 7 cm sobre el bancal; los últimos 7 m bajan 75 cm |
| El pavimento cubre solo suelo tendido. | Pendiente menor de unos 19° |
| Dos farolas no se pegan, ni una farola a un poste del tendido. | 6,5 m y 6 m como mínimo |
| Un hilo eléctrico se apoya donde toca. En una loma lleva su poste, y si en la recta no cabe, se pone algo apartado. Un río o un barranco se salvan; un brazo de mar no: la línea viene por otro lado. | 5 m libres sobre el suelo; 370 m de vano como mucho en alta tensión y 220 m en media |
| En una calle o un muelle, palmeras derechas y de una sola especie por pueblo. Las de tronco tumbado, solo en orilla natural y vencidas hacia el agua, o sueltas en el palmeral. | Tumbada: copa desplazada más del 20 % de la altura. Derecha a menos de 9 m de la calzada |
| El nivel del mar no deja llanuras a ras de agua. | Lo llano a menos de 0,35 m sobre el mar y mayor de 1,5 ha pasa a ser mar |

| Una tapia fina no sostiene tierra: detrás de ella el desnivel se tiende en talud. Si no hay sitio para el talud, va un muro de contención. | Asoma de 1,2 a 2,2 m sobre el suelo de delante, con la coronación seguida. Menos de 50 cm a la vista es defecto |
| Ningún solar se queda sin entrada: lo que tape el paso se aparta. | Se mira cada portón y cada hueco de cada solar |
| Un solar rodeado de vecinos, o que no da a ninguna calle, tiene su puerta en una cerca medianera o por el lado del campo. Una entrada abierta nunca se cierra: si no cabe donde estaba, se corre o se estrecha. | Se corre hasta 5 m; no baja de 1,3 m |
| A la isla se sube rodando. El camino sale del muelle por detrás, no por la explanada ni por la orilla que se draga; un ramal nace donde de verdad se separa del camino principal; y si no hay longitud para la subida, se elige otro portón. | 24 % de rampa como mucho en el proyecto; con más del 34 % ya construido, se elige otro trazado |
| Entre dos murallas de una isla se rellena solo donde las dos se miran. Tierra sin muro que la sujete es defecto. | 40 m² como mucho; con más, se elige otra isla |
| El suelo que se ve es el que toca: ni pavimento en recta por el campo, ni nieve sobre las huertas, ni fondo del mar en una ladera seca. | Más de 120 m² es defecto. Se mira lo pintado, no lo previsto |
| Una calleja no puede estropear el cruce de otra que ya estaba bien. | Al trazarla se vuelven a medir los encuentros vecinos |
| Una calleja no mueve tierra: va por encima de lo que allanaron los solares. Se le mide la pendiente, no la obra. | Pendiente hasta el 34 % |
| Lo que está suelto por fuera de una base no pisa el arcén de una vía ajena, aunque la vía se trace después. | 90 cm desde la calzada |

### Estaciones y clima

| Regla | Valor |
|---|---|
| Cada mapa tiene su época. De ella salen lo sembrado, el color del arbolado y lo que se deja fuera de casa. | `estacion`: primavera, verano, otoño o invierno |
| Cada especie vira a su tiempo, antes en lo alto y por corros. | El modelo de otoño mide lo mismo que el de verano: nada deja de encajar |
| Donde hay nieve no hay tomates, ni macetas en flor, ni sombrillas abiertas. | Se aplica a cada pieza, esté donde esté. Lo que quede es defecto |
| Con el país nevado no queda hoja verde cerca de la nieve. Con nieve solo en las cumbres, el valle sigue en su época. | A partir del 22 % de suelo nevado |
| En tierra nevada, los abedules se pelan por corros. | La mitad sobre la nieve; uno de cada cuatro fuera de ella |
| Las vías nevadas llevan varas en los arcenes y, donde el campo está abierto, filas de paravientos. | Varas a tresbolillo cada 24 a 34 m; filas de 9 a 34 bastidores, a 11–16 m de la vía y todas del lado del viento |

### Monte, solares y lugares singulares

| Regla | Valor |
|---|---|
| El bosque tiene edades: repoblado cerrado, latizal, monte maduro y rodal viejo con claros. | Cada rodal toma la suya; cambian lo espeso, el tamaño de los pies, la madera muerta y lo que crece debajo |
| Un patio se reparte en rincones según el oficio, la época y el país, unidos a la puerta por una senda. | Primero se mide lo que queda libre de paredes, cercas, pasos y taludes |
| Donde una pieza admite sustituta, sale primero la que el pueblo aún no repite: el agua en bidón, bañera, pilón o lecheras; la leña en rollos, astillas o cajas. Si no hay sustituta, la función manda. | Ninguna familia pasa de su cuota con holgura (`mapgen/repetidos.py`) |
| Al cambiar una pieza por otra, la nueva cumple la misma función. | Una silla no ocupa el sitio de un bidón de riego |
| Ningún trasto menudo cansa. | En las referencias, ninguno aparece en más de una cuarta parte de las casas |
| Un castillo en ruinas como mucho por mapa, y no en todos. No se allana el cerro: el patio queda a la cota de la puerta y la ladera cae por fuera. | El cimiento baja 7,5 m: se admite hasta 6,8 m de caída y 5 m de subida. Cada uno tiene su uso: excursión, restauración, rebaño, acampada u olvido |
| Un embalse solo se hace donde el valle lo pide: cerrada de 34 a 190 m con al menos 220 m de cola. | El agua no puede escapar por otro sitio ni llegar al borde del mapa. Se decide antes que los pueblos, que nacen sabiendo que está ahí |
| Ningún lago pasa de 90 puntos en su contorno. | Con 96 el motor lo llena; con 131 lo deja seco y no avisa |
| Un tronco grueso ocupa lo que ocupa. | El baobab, 2 m de radio: ninguna cerca lo atraviesa |
| La ciudad densísima abre calles hasta llenar su círculo y edifica todo su tamaño; los demás pueblos, el 60 %. | En la misma comarca, 280 casas frente a 122 de la ciudad corriente |

### Lo que se estudió y no se hizo

Solo la primera fila está medida; las demás son decisiones de diseño.

| Idea | Por qué no |
|---|---|
| Poner la plaza en el cruce más central de la red | En 44 pueblos el centro no cambiaba en ninguno |
| Repartir la decoración con los porcentajes de las referencias como cuota | Iguala los pueblos entre sí: los porcentajes sirven de tope, no de objetivo |
| Calcular vistas y secuencias de llegada | Encarece mucho cada mapa para ordenar lo que el relieve ya da por sí solo, y empuja a repetir la misma llegada |
| Vaciar solares a propósito | El vacío ya sale del oficio, de la época y del terreno |

## Creencias razonables que los datos no apoyan

«No existe» significa que el efecto es pequeño en todos los mapas; «sin pruebas», que los datos no permiten decidir.

| Creencia | Resultado | Efecto mediano (0 = azar) | Rango entre mapas |
|---|---|---|---|
| El bosque crece en las zonas altas | No existe | +0,020 | -0,10 a +0,06 |
| El bosque ocupa las laderas y deja el llano | No existe | +0,024 | -0,06 a +0,11 |
| Hay más bosque en la ladera norte | No existe | -0,001 | -0,05 a +0,06 |
| Las coníferas aumentan con la altitud | No existe | +0,007 | -0,03 a +0,05 |
| Las viviendas se ordenan por distancia al centro | No existe | -0,009 | -0,04 a +0,01 |
| Los anexos se acumulan en las afueras | No existe | -0,003 | -0,03 a +0,02 |
| Los servicios ocupan el centro | Sin pruebas | -0,029 | -0,19 a +0,07 |
| La industria va a las afueras | Sin pruebas | +0,030 | -0,01 a +0,06 |
| El anexo va detrás de la casa | Sin pruebas | +0,044 | -0,10 a +0,12 |
| Lo militar busca el punto alto | Sin pruebas | +0,005 | -0,05 a +0,14 |
| Los pueblos buscan el agua (descontando que ya buscan las vías) | Sin pruebas | -0,048 | -0,16 a +0,02 |
| Al pie de las rocas grandes hay piedras pequeñas | No existe | -0,004 | -0,05 a +0,05 |

El generador trata estos puntos como libertad de diseño, no como obligación.

## Errores míos corregidos durante el análisis

- **Edificios inflados.** Paneles, rampas y mobiliario contaban como edificios: en Bérgamo eran 2 960 y son 907.
- **Borde del bosque.** La «rampa de 40 m» era mi ventana de suavizado. Medido sobre los polígonos reales, el borde es un manto de unos 8 m.
- **Separación regular entre árboles.** No existe más allá de la distancia mínima; el índice anterior comparaba con una densidad mal estimada.
- **Cruces.** Uno de cada cinco era el empalme de dos tramos de la misma vía.
- **Separación entre pueblos.** Es la misma que tendrían puntos al azar sobre la red viaria: no es una regla.

- **Mezquitas y bloques de 36 cm.** El programa reconocía las plantas por la segunda letra del nombre (`t_`, `b_`, `p_`). También la llevan `A_Mosque…` y `5_Floor…`: contaban como una mata y cualquier cosa podía ponerse encima, sin que la auditoría lo viera. En la cuenca industrial con semilla 71 había 1.457 cruces entre edificios con «0 fallos». Ahora decide la clase de la pieza, y una prueba mide la huella de todos los edificios y muros del catálogo.

### La hora es la del sol

El gestor del tiempo del juego trae una longitud de 71° y horario de verano. Sin cambiarlos, en un mapa mediterráneo de julio amanecía a la 1:16 y anochecía a las 15:36. Cada mapa fija ahora longitud 0, huso 0 y sin horario de verano: el sol sale a las 5:00 y se pone a las 19:20, y la hora del parámetro `hora` es la que se ve. Lo vigila `tests/test_interfaz.py`.

La densidad de la niebla no se ofrece como ajuste: multiplicada por 30 no cambia la imagen, porque manda el tiempo atmosférico del juego.

### Un mando tiene que notarse

Antes de ofrecer un ajuste nuevo se generaron 18 mapas de 3 km, dos comarcas con ocho juegos de valores extremos y el mapa sin tocar. Solo entró lo que cambia el mapa a la vista:

| Mando | De | A |
|---|---|---|
| `granjas` 0 → 2,5 | 0 | 23–35 granjas |
| `lindes` muro → seto | 6.354 tramos de muro | 166 de muro y 14.744 de seto |
| `arbolado` 0,3 → 2,5 | 26–43 | 93–99 árboles por hectárea de pueblo |
| `plazas` 0 → 2,5 | 0 | más de 16 plazas, parques y mercados |
| `playas` 0,3 → 2,5 | 3,2 | 9,6 hectáreas de playa |
| `separacion` 0,4 → 1,8 | 7–11 | 1–4 casas por hectárea en el centro |
| `rank_exp` 0,5 → 1,5 | segundo pueblo, 68 casas | segundo pueblo, 36 casas |

Los números absolutos (`fob`, `cop`, `op`, `controles`) salieron exactos en todos; los observatorios en cota se piden aparte, con `atalayas`. Quedó fuera la silueta «lomas suaves»: no se distinguía de las colinas.

### El relieve se pide antes de que llueva

Los valles y las montañas que se piden se ponen en el levantamiento del terreno, antes de la erosión. Los talla la misma lluvia que a los demás, así que tienen barrancos, collados y laderas, y no la forma de un molde. Los lagos, al revés, se abren al final: cada uno en un rellano, con su orilla y su umbral, y el río que pasa por allí entra y sale de él.

### Un río necesita de dónde venir

Para sacar más ríos no basta con bajar el listón de lo que se llama río: salían hilos de agua que nacían en mitad de la ladera. Los que faltan entran desde fuera, por los sitios donde el borde del mapa baja hacia dentro, y traen el agua de su cuenca. Si se pide que converjan, solo valen las entradas cuya agua acaba en el río mayor, y el relieve abre los valles que la llevan.

### Un río no muere en un charco

En las vegas a ras de mar quedaban charcos por debajo de cero que contaban como mar: un río podía acabar en uno, tierra adentro. Ya no cuentan los de menos de 4.000 m² que quedan a más de 60 metros del mar de verdad. De 49 mapas sin pedir nada, 48 quedaron idénticos.

### Una bifurcación deja una isla

El brazo sale en ángulo agudo, siguiendo la corriente, y entre él y el río queda tierra con cuerpo, de 13 metros o más. Solo va por la vega llana, donde el agua puede de verdad elegir camino; en una ladera no se fuerza. Tampoco cruza un lago.

### El acantilado sigue la costa

La primera versión decidía los acantilados por manchas de ruido sobre el terreno, y salían mesetas con cantos sin relación con la orilla. Ahora se decide en la orilla y se lleva tierra adentro. Los escarpes interiores siguen una curva de nivel y se pierden por los dos lados; la ladera de alrededor queda tan lisa como estaba.

### Lo pedido elige primero

Un puerto pedido podía quedarse sin sitio porque lo había ocupado antes algo que el mapa añadía por su cuenta. Ahora lo pedido va delante, y si con esos pueblos no cabe se prueba otro reparto en el mismo relieve, antes de levantar las casas. Lo que no cabe en ninguno se dice.

### Mirar no es tocar

La obra en directo la cuenta un observador aparte, que mira el mapa cada cuatro décimas sin escribir en él ni gastar un solo número del azar. Es la condición para poder enseñarla: si verla cambiara el resultado, la misma semilla dejaría de dar el mismo mapa. `test_vivo` lo comprueba fichero a fichero. El relieve a medio tallar se enseña con su altura verdadera y con las laderas que se tendrían en pie (40°): estirado hasta el desnivel pedido, como se hacía, un mapa de 1200 m sacaba agujas que el acabado no tiene. Además solo crece: sale de una mesa llana y la cumbre enseñada nunca baja ni pasa de la definitiva.

Montañas altas (`terrain.porte`). La altura de una cresta es su media anchura por la pendiente que aguanta, así que estirar una sierra muy troceada solo da paredes que luego se derrumban: pidiendo 1200 m en 4 km salían 703. Cuando se pide más desnivel del que alcanza la sierra de siempre (450 m en 4 km), los ríos muerden menos, hasta la quinta parte, y los macizos salen más anchos: 940-1040 m pidiendo 1050 con las mismas pendientes (p80 39°, p95 48°; Kunar, 38° y 50°). Por debajo de esa quinta parte las laderas salen lisas como tejados. Solo actúa si el desnivel se ha fijado, y el mando ofrece hasta donde se llega en cada tamaño (650 m en 2 km, 1050 en 4, 1200 desde 8).

 Si la cumbre se queda corta de lo pedido, el boceto lo dice.

### Lo anunciado se cumple

La maqueta enseña el relieve antes de generar. Si el trazado salía con un defecto sin arreglo, el segundo intento cambiaba la semilla entera y el mapa acababa siendo otro: en `mapas_v3`, 18 de 33. Ahora el azar del relieve y el de los caminos van por separado, así que otro trazado conserva el relieve, la costa y el carácter.

### Se arregla, no se repite

Volver a tirar los dados arreglaba un fallo sin entenderlo: el mapa entero se tiraba por una rampa o por un puente que faltaba, y el siguiente podía salir con otro. Con un solo trazado fallaba uno de cada cinco. Se buscó la causa de cada fallo y ahora cada uno tiene su arreglo en el sitio donde aparece. Ningún umbral de la auditoría se ha aflojado para conseguirlo; al contrario, vigila dos cosas más: la calzada plegada y el terraplén que cierra un brazo de agua. Solo se afinó una excepción que ya existía: el escalón que queda bajo la fachada de una casa lo sujeta su zócalo, y ahora se mira con la planta entera de la casa y no solo con su centro.

### Los suelos se mezclan por franjas

Pintar los suelos era el momento de más memoria: todas las capas del mapa a la vez, varias veces repetidas. Ahora se mezclan por franjas y se suelta lo que ya no hace falta. En cuatro paisajes el resultado es el mismo celda a celda con la mitad de memoria, y es lo que permite los mapas de 10 km con el juego instalado en el mismo equipo.

### Un suelo no se corta: se deshace

El terreno se guarda en bloques de 64 m, y cada bloque lleva una lista corta de suelos. Cada uno elegía los suyos sin mirar al de al lado: el que estaba en uno y faltaba en el otro acababa en línea recta, y eso pasaba en 7 de cada 100 téxeles de borde. En los mapas oficiales, en ninguno.

| Regla | Cómo |
|---|---|
| Caben siete suelos por bloque, no cinco | El Workbench ofrece dos formatos: 8 bits por suelo (cinco) o 5 bits (siete). Se usa el segundo, como tres de los mapas de referencia. Con `--fijar suelos=5` se vuelve al primero, algo más ligero de pintar |
| Los bloques eligen mirando a sus vecinos | Se queda fuera lo que menos se nota, contando lo que hay que deshacer en cada borde. Donde se juntan cuatro bloques, al menos un suelo es de los cuatro, también si se piden pocos suelos por bloque |
| Lo que el vecino no lleva se deshace antes de llegar | Deja paso a su pariente más cercano en un frente irregular de 3 a 14 m |
| El borde es de los dos | La última fila de téxeles de un bloque y la primera del siguiente son el mismo sitio y dicen lo mismo |
| La frontera es dibujo, no degradado | Un suelo entra en otro a manchas de uno a varios metros: matas en la hierba, grano en la tierra, grietas en la piedra. En cuesta las manchas se estiran ladera abajo |
| Lo pavimentado no se toca | Ni el asfalto, ni el hormigón, ni el adoquín, ni el firme de un camino: solo cambia su orilla |
| Las matas que se juntan caben en lo que dibuja el motor | El juego dibuja a la vez 32 modelos de mata como mucho, contando los bloques que hay 160 m a la redonda, y los que pasan de ahí no salen. En los mapas oficiales nunca se juntan más de 33. Donde la hierba es de otoño o está agostada, la hojarasca toma las matas de esa hierba y no otras propias |

La auditoría da por defecto cualquier corte recto de 8 m o más.

### Malla de navegación

| Dato | Valor |
|---|---|
| Capas | Soldados, vehículos y trayectos largos, como Everon |
| Mapa de 2 km | 1 min, 55 MB |
| Mapa de 4 km | 3 min, 77 MB |
| Comprobado en el motor, mapa de 2 km | 90 de 90 puntos de calle cargados y alcanzables, a pie y en vehículo |

El Workbench la calcula sin nadie delante con `-wbModule=NavmeshGeneratorMain -run -autogenerate`. Solo cambia la capa de la IA del escenario de Game Master y añade los archivos. No se ha comprobado con soldados de la IA andando en una partida.

### Mapa táctico

El fichero `.topo` se descifró con Everon, Arland y catorce mapas de Workshop, leídos hasta el último byte: vías y agua con seis niveles de detalle, edificios, árboles, tendidos y cimas. El eje norte va invertido, salvo en los iconos de edificio.

| Dato | De serie | Aquí |
|---|---|---|
| Edificios visibles hasta | 4 m por píxel | siempre |
| Carreteras secundarias hasta | 8 m por píxel | siempre |
| Nombres de pueblo hasta | 8 m por píxel | siempre |
| Ancho de una carretera lejana | el real, se pierde | crece por capas, nunca más de 1,6 veces de una a otra |
| Fondo de Everon | 3,1 m por píxel | de 0,5 a 1,25 m por píxel |

Cada nivel de reducción del fondo se dibuja para su escala, no se obtiene encogiendo el anterior: así, a lo lejos, un caserío sigue siendo un grupo de casas y no una mancha gris.

Comprobado leyendo los ficheros escritos y dibujándolos como hace el juego. No se ha visto todavía dentro del motor.

## Límites

- Novka usa un formato de superficies antiguo sin descifrar del todo; no cuenta en esas pruebas.
- En Anizay solo se conoce la huella del 21 % de los modelos de edificio.
- Las piezas interiores de los prefabs no se analizan.
- Las entidades de Everon y Kolguyev están en binario: de ellos solo se usan relieve y superficies.
- Los mapas comparten herramientas y modelos oficiales, así que no son del todo independientes. Las reglas marcadas como «valor de fábrica» salen del generador de bosques oficial.
