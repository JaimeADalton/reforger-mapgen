[English](README.md) · **Español**　 | 　[Guía](docs/GUIA.md) · [Galería](docs/GALERIA.md) · [Descarga](https://github.com/JaimeADalton/reforger-mapgen/releases/latest)

# Generador de mapas para Arma Reforger

Elige un paisaje y una semilla para crear una comarca que puedas recorrer en el World Editor. Verás cómo los ríos tallan los valles, las carreteras buscan un paso entre las colinas y los pueblos crecen en torno a sus plazas. Cada mapa incluye un escenario de Game Master y un mapa táctico para la partida.

![Pueblo nevado junto al río generado con la aplicación](fotos/portada.jpg)

## Tu primer mapa

1. Instala [Python 3.12](https://www.python.org/downloads/) en Windows y marca **Add python.exe to PATH**.
2. [Descarga la versión bilingüe](https://github.com/JaimeADalton/reforger-mapgen/releases/latest) o el [ZIP con el código fuente](https://github.com/JaimeADalton/reforger-mapgen/archive/refs/heads/main.zip). Descomprímelo en una carpeta donde puedas guardar archivos.
3. Haz doble clic en **Instalar.bat**. Se creará un entorno de Python local en `.venv`.
4. Haz doble clic en **Generador de mapas.bat**. Mantén abierta la consola mientras trabajas en el navegador.
5. Para una primera prueba elige **2 km**, marca **Ambiente → Sin dependencias** y desmarca **Calcular la malla para la IA**. Pulsa **Generar mapa**. Encontrarás el proyecto en **Mis mapas**.

En la barra superior puedes elegir **Español** o **English**. El botón de la carpeta permite escoger por separado el idioma de los archivos nuevos. Se conservan los mapas existentes y los nombres que escribas. La traducción funciona sin conexión y sin cuentas.

![El archipiélago en la vista previa del editor de paisajes](fotos/gallery/coast-es.jpg)

### Abrir el proyecto en Arma Reforger Tools

Instala Arma Reforger Tools desde Steam. Abre la carpeta desde **Mis mapas**, añade `addon.gproj` al lanzador de Workbench y carga `Worlds/<nombre>/<nombre>.ent` en el World Editor. Si la ficha indica dependencias de Workshop, descárgalas antes de abrir el proyecto.

Para que la IA pueda desplazarse, cierra el juego y Workbench y pulsa **Calcular la malla para la IA** en la ficha. Esta opción viene activada por defecto para los mapas nuevos cuando están disponibles las herramientas. La [guía de navegación](docs/GUIA.md#transitabilidad-y-recorridos-de-inspección) explica cómo comprobar cruces, accesos y avisos.

## Míralo crecer

![El generador levanta el mapa paso a paso](fotos/gallery/generation-es.jpg)

La maqueta cambia mientras ajustas la geografía. Sigue en directo la erosión, los caminos, las casas, la vegetación y el repaso final. Abre la ficha de un mapa guardado y pulsa **Ver cómo se hizo** para repetir la secuencia.

## Nueve regiones y 33 paisajes

<table>
<tr>
<td align="center" width="33%"><img src="fotos/paisaje_templado.jpg" alt="Europa templada"><br><b>Europa templada</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_arido.jpg" alt="Desiertos y cañones"><br><b>Desiertos y cañones</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_montana.jpg" alt="Alta montaña"><br><b>Alta montaña</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="fotos/paisaje_tropical.jpg" alt="Deltas tropicales"><br><b>Deltas tropicales</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_sabana.jpg" alt="Sabana africana"><br><b>Sabana africana</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_mediterraneo.jpg" alt="Mediterráneo"><br><b>Mediterráneo</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="fotos/paisaje_artico.jpg" alt="Fiordos árticos"><br><b>Fiordos árticos</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_costero.jpg" alt="Costas e islas"><br><b>Costas e islas</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_urbano.jpg" alt="Ciudad e industria"><br><b>Ciudad e industria</b></td>
</tr>
</table>

Cada región tiene sus propios edificios, cultivos y vegetación. Un mismo paisaje puede dar lugar a una ciudad industrial, caseríos dispersos, un valle silencioso o una línea de frente. Para repetirlo, conserva la semilla, la traza, los ajustes y la versión del generador.

## Dibuja tu geografía

![Tres valles con seis ríos que se juntan en la sección de agua](fotos/gallery/water-es.jpg)

Puedes pedir hasta ocho ríos, cinco brazos, ocho lagos, cinco valles y ocho cumbres. Decide si los ríos confluyen o desembocan por separado. El generador comprueba qué cabe en el terreno. La ficha distingue las peticiones cumplidas de las incidencias pendientes.

## A pie de calle

<table>
<tr>
<td align="center" width="50%"><img src="fotos/calle_ribera.jpg" alt="Paseo junto al río"><br><b>Paseo junto al río</b></td>
<td align="center" width="50%"><img src="fotos/calle_plaza.jpg" alt="Plaza del pueblo"><br><b>Plaza del pueblo</b></td>
</tr>
<tr>
<td align="center" width="50%"><img src="fotos/calle_barcas.jpg" alt="Barcas en la orilla"><br><b>Barcas en la orilla</b></td>
<td align="center" width="50%"><img src="fotos/calle_patio.jpg" alt="Patio amurallado"><br><b>Patio amurallado</b></td>
</tr>
</table>

La planificación del mobiliario tiene en cuenta los objetos de distintas capas. Los bancos siguen el bordillo, el paseo o la fachada más cercanos. El generador reserva espacio para levantarse y busca otro sitio para el conjunto antes de descartar una pieza.

<table>
<tr>
<td align="center" width="50%"><img src="fotos/gallery/promenade-before.jpg" alt="Antes · bancos que se estorban"><br><b>Antes · bancos que se estorban</b></td>
<td align="center" width="50%"><img src="fotos/gallery/promenade-after.jpg" alt="Después · alineación con el bordillo"><br><b>Después · alineación con el bordillo</b></td>
</tr>
</table>

En esta reconstrucción de una escena guardada, el banco delantero se desplaza seis metros por el paseo. [Ver el destino de ambos bancos y más comparaciones](docs/GALERIA.md#mobiliario-urbano).

## Instalaciones civiles y militares

<table>
<tr>
<td align="center" width="33%"><img src="fotos/militar_base_desierto.jpg" alt="Base avanzada"><br><b>Base avanzada</b></td>
<td align="center" width="33%"><img src="fotos/militar_isla_fortificada.jpg" alt="Isla fortificada"><br><b>Isla fortificada</b></td>
<td align="center" width="33%"><img src="fotos/militar_base_nieve.jpg" alt="Puesto en la nieve"><br><b>Puesto en la nieve</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="fotos/militar_base_selva.jpg" alt="Torre en la selva"><br><b>Torre en la selva</b></td>
<td align="center" width="33%"><img src="fotos/obra_industria.jpg" alt="Zona industrial"><br><b>Zona industrial</b></td>
<td align="center" width="33%"><img src="fotos/obra_embalse.jpg" alt="Presa y embalse"><br><b>Presa y embalse</b></td>
</tr>
</table>

Elige Estados Unidos, URSS o FIA. Ajusta la presencia militar y pide controles de carretera, observatorios, campamentos, aeropuertos o bases navales. Hay 19 plantas de aeropuerto. [Consulta las reglas de emplazamiento y distribución](docs/INSTALACIONES.md).

## Compara e inspecciona

![Dos mapas guardados a la misma escala con sus diferencias](fotos/gallery/compare-es.jpg)

Busca por paisaje o estación en cualquiera de los dos idiomas. **Comprobar archivos** coteja el proyecto con el inventario de la exportación. **Qué cambiaría al repetir** compara los ajustes guardados con los del generador actual. Si un nombre ya está ocupado, el siguiente mapa se guarda en una carpeta nueva, como `Sierra_2`.

<table>
<tr>
<td align="center" width="50%"><img src="fotos/plano_10km.jpg" alt="Bocage costero · 10 km"><br><b>Bocage costero · 10 km</b></td>
<td align="center" width="50%"><img src="fotos/plano_rios_convergen.jpg" alt="Tres valles y seis ríos · 4 km"><br><b>Tres valles y seis ríos · 4 km</b></td>
</tr>
</table>

## Desde la consola

Tras instalar el programa, abre PowerShell en su carpeta y prueba estas órdenes.

```powershell
.\.venv\Scripts\python.exe -m mapgen entornos
.\.venv\Scripts\python.exe -m mapgen nuevo --entorno montana --variante "gran valle" --semilla 43 --tamano 4096 --solo-base --sin-malla --fijar valles=3 rios=6 encuentro=juntos
```

Las órdenes en español crean archivos en español por defecto. Añade `--idioma-archivos en` para obtener nombres en inglés y mantener la consola en español. La [guía completa](docs/GUIA.md) recoge todas las opciones.

## Tamaños y tiempos

Mediciones de ejemplo en un i9-13900KF con 64 GB de memoria y otros programas abiertos. Las necesidades cambian con la semilla y los ajustes.

| Lado | Tiempo | Memoria | Disco | Malla de la IA |
|---|---|---|---|---|
| 2 km | 1 a 4 min | menos de 4 GB | 50 MB | 1 min |
| 3 km | 3 a 7 min | menos de 4 GB | 100 MB | 2 min |
| 4 km | 2 a 5 min | 4 GB | 200 MB | 3 a 4 min |
| 6 km | 8 a 19 min | 6 GB | 400 MB | 7 min |
| 8 km | 35 min | 12 GB | 760 MB | 11 min |
| 10 km | 43 min | 16 GB | 1,1 GB | 17 min |

Probado en Windows 11. En los mapas pequeños puede faltar espacio para algunas peticiones. Conviene comprobar el comportamiento de la IA en una partida incluso después de pasar las pruebas automáticas de geometría y navegación.

## Documentación

- [Guía de uso y solución de problemas](docs/GUIA.md)
- [Galería y comparaciones del antes y el después](docs/GALERIA.md)
- [Estudio de los mapas de referencia y reglas de diseño](docs/REGLAS.md)
- [Aeropuertos, instalaciones militares y puertos civiles](docs/INSTALACIONES.md)
- [Documentación en inglés](README.md)

## Licencia

La [licencia MIT](LICENSE) se aplica al código. Antes de publicar un mapa, consulta las condiciones de cada paquete de Workshop. Las piezas del juego y las de Workshop pertenecen a sus respectivos autores. Este repositorio las referencia por nombre e identificador y no incluye modelos ni mapas de terceros.

Proyecto de aficionados, sin vinculación con Bohemia Interactive.
