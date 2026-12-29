# Generador de mapas para Arma Reforger

**Elige un paisaje, pulsa un botón y recorre una comarca que hace unos minutos no existía.** Relieve, ríos, carreteras, pueblos con sus calles y patios, cultivos, bosques y bases militares, listos para abrir en el World Editor.

![Pueblo nevado junto a un río, generado entero por el programa](fotos/portada.jpg)

Todo sale de reglas y de un número, la semilla: no hay que colocar ni retocar nada a mano. Cambia la semilla y tendrás otra comarca. Repítela con los mismos ajustes y volverá la misma.

## Míralo crecer

![La aplicación levantando un mapa: relieve, agua, caminos, pueblos, campo y repaso](fotos/en_directo.gif)

La lluvia talla el relieve, corren los ríos, los caminos buscan paso y brotan las casas. Aquí va a cámara rápida: en directo dura lo que tarda el mapa, y cada uno guarda su película para volver a verla.

## 9 regiones, 33 paisajes

<table>
<tr>
<td align="center" width="33%"><img src="fotos/paisaje_templado.jpg" alt="Campo templado"><br><b>Campo templado</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_arido.jpg" alt="Mesas y cañones"><br><b>Desierto y mesas</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_montana.jpg" alt="Pueblo de montaña entre dos valles"><br><b>Montaña</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="fotos/paisaje_tropical.jpg" alt="Delta tropical"><br><b>Trópico</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_sabana.jpg" alt="Sabana"><br><b>Sabana</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_mediterraneo.jpg" alt="Isla mediterránea"><br><b>Mediterráneo</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="fotos/paisaje_artico.jpg" alt="Fiordo"><br><b>Ártico</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_costero.jpg" alt="Rías y acantilados"><br><b>Costa e islas</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_urbano.jpg" alt="Cuenca industrial"><br><b>Ciudad e industria</b></td>
</tr>
</table>

Cada región tiene su arquitectura, sus cultivos y su vegetación. Además, cada semilla saca un carácter: comarcas de grandes ciudades, valles silenciosos, caseríos dispersos o un frente de guerra con las casas hundidas.

## Detalle a pie de calle

<table>
<tr>
<td align="center" width="50%"><img src="fotos/calle_ribera.jpg" alt="Paseo junto al río con bancos y flores"></td>
<td align="center" width="50%"><img src="fotos/calle_plaza.jpg" alt="Calle adoquinada que lleva a una plaza"></td>
</tr>
<tr>
<td align="center" width="50%"><img src="fotos/calle_barcas.jpg" alt="Barcas varadas en la orilla"></td>
<td align="center" width="50%"><img src="fotos/calle_patio.jpg" alt="Patio con portal de obra"></td>
</tr>
</table>

Plazas, mercados, parques, embarcaderos, huertos y patios con vida. Antes de entregar cada mapa, el programa lo revisa pieza a pieza: que nada flote, que ningún muro corte una calle, que todos los ríos desemboquen bien. Lo que falla se arregla solo y, si algo no tiene arreglo, la ficha del mapa lo dice.

## Dibuja tu geografía

![Acantilados, bifurcaciones, ríos que convergen, valles y lagos](fotos/relieve_y_agua.jpg)

Pide hasta 8 ríos, 5 bifurcaciones, 8 lagos, 5 valles y 8 montañas, con acantilados o sin ellos. Decide si los ríos van cada uno por su lado o se juntan en uno solo. La maqueta en 3D se rehace a cada cambio, antes de generar nada.

![El apartado Relieve de la aplicación](fotos/aplicacion_relieve.jpg)

## Un sitio donde combatir

<table>
<tr>
<td align="center" width="33%"><img src="fotos/militar_base_desierto.jpg" alt="Base avanzada en el desierto"><br><b>Bases avanzadas</b></td>
<td align="center" width="33%"><img src="fotos/militar_isla_fortificada.jpg" alt="Isla fortificada"><br><b>Islas fortificadas</b></td>
<td align="center" width="33%"><img src="fotos/militar_base_nieve.jpg" alt="Base en la nieve"><br><b>Puestos en la nieve</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="fotos/militar_base_selva.jpg" alt="Base en la selva con torre de vigilancia"><br><b>Bases en la selva</b></td>
<td align="center" width="33%"><img src="fotos/obra_industria.jpg" alt="Zona industrial con silos"><br><b>Zonas industriales</b></td>
<td align="center" width="33%"><img src="fotos/obra_embalse.jpg" alt="Embalse con su dique"><br><b>Embalses</b></td>
</tr>
</table>

Observatorios que de verdad dominan el valle, controles de carretera, cuarteles, 19 plantas de aeropuerto y bases navales. Tú decides cuántos y de qué bando: Estados Unidos, URSS o FIA. Cada mapa trae ya un escenario de Game Master para probarlo.

## Empezar

1. Instala [Python 3.12](https://www.python.org/downloads/) y marca «Add python.exe to PATH».
2. Descarga este repositorio con **Code → Download ZIP** y descomprímelo.
3. Haz doble clic en `Instalar.bat`. Solo hace falta la primera vez.
4. Haz doble clic en `Generador de mapas.bat`. La aplicación se abre en tu navegador.

Elige un paisaje y pulsa **Generar mapa**. Nada más es obligatorio: lo que no toques lo decide la semilla. El programa trabaja en tu propio equipo y no necesita que el juego esté abierto.

![Mis mapas, con buscador y ficha de cada uno](fotos/mis_mapas.jpg)

### Tamaños

Medido en un i9-13900KF con 64 GB de memoria y otros programas en marcha:

| Lado | Tiempo | Memoria | Disco | Malla de la IA |
|---|---|---|---|---|
| 2 km | 1 a 4 min | menos de 4 GB | 50 MB | 1 min |
| 3 km | 3 a 7 min | menos de 4 GB | 100 MB | 2 min |
| 4 km | 2 a 5 min | 4 GB | 200 MB | 3 a 4 min |
| 6 km | 8 a 19 min | 6 GB | 400 MB | 7 min |
| 8 km | 35 min | 12 GB | 760 MB | 11 min |
| 10 km | 43 min | 16 GB | 1,1 GB | 17 min |

### Abrir el mapa en el juego

Necesitas Arma Reforger Tools, que se instala desde Steam.

1. En su lanzador, añade el `addon.gproj` de la carpeta del mapa y ábrelo.
2. En el World Editor, abre `Worlds/<mapa>/<mapa>.ent`.

Algunos paisajes usan piezas de paquetes de Workshop. La ficha del mapa dice cuáles, y tienes que tenerlos descargados. Si prefieres no depender de ninguno, marca «Solo piezas del juego base».

La casilla de la malla de la IA hace que los soldados sepan por dónde andar. La calcula el propio Workbench, sin que tengas que tocar nada.

## Así se ven desde arriba

<table>
<tr>
<td align="center" width="50%"><img src="fotos/plano_10km.jpg" alt="Plano de un mapa de 10 km"><br><b>Bocage costero, 10 km de lado</b></td>
<td align="center" width="50%"><img src="fotos/plano_rios_convergen.jpg" alt="Plano de un mapa con seis ríos que convergen"><br><b>Tres valles y seis ríos que acaban en uno, 4 km</b></td>
</tr>
</table>

## Lo que conviene saber

- En un mapa de 2 km no cabe todo lo que se puede pedir. La ficha dice cuánto se ha hecho de lo pedido.
- La malla de la IA se calcula en todos los tamaños, pero todavía no se ha probado con soldados en una partida.
- Está probado en Windows 11. La aplicación está en español.
- Si vas a publicar un mapa, lee antes la licencia de cada paquete de Workshop que use.

## Más información

- [Guía completa](docs/GUIA.md): todas las opciones, las órdenes de consola, cómo trabaja por dentro y las pruebas.
- [Reglas de diseño](docs/REGLAS.md) e [instalaciones militares, aeropuertos y puertos](docs/INSTALACIONES.md).
- Más fotos: [bases](fotos/instalaciones_militares.jpg), [plantas de aeropuerto](fotos/aeropuertos.jpg), [puertos e industria](fotos/grandes_obras_civiles.jpg), [plazas y mercados](fotos/sitios_publicos.jpg), [estaciones del año](fotos/estaciones.jpg), [castillos](fotos/castillos.jpg), [horas del día](fotos/horas_del_dia.jpg) y [planos de 27 paisajes](fotos/planos_27_variantes.jpg).

## Licencia

El código es libre, con [licencia MIT](LICENSE): puedes usarlo, modificarlo y compartirlo si conservas el aviso de autoría. La licencia no alcanza a las piezas del juego ni a las de los paquetes de Workshop, que siguen las condiciones de sus autores.

---

Proyecto de aficionado, sin relación con Bohemia Interactive. Arma Reforger y sus piezas son de Bohemia Interactive, y las de los paquetes de Workshop, de sus autores. Este repositorio no incluye modelos ni mapas de nadie: solo cita las piezas por su nombre e identificador.
