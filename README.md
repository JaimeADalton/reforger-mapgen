**English** · [Español](README.es.md)　 | 　[Guide](docs/GUIDE.md) · [Gallery](docs/GALLERY.md) · [Download](https://github.com/JaimeADalton/reforger-mapgen/releases/latest)

# Map Generator for Arma Reforger

Choose a landscape, set a seed and generate a playable region for the World Editor. Watch rivers carve valleys, roads wind around hills and towns grow around their squares. Each export includes a Game Master scenario and an in-game tactical map.

![A generated snow-covered village on a river](fotos/portada.jpg)

## Your first map

1. Install [Python 3.12](https://www.python.org/downloads/) on Windows. Select **Add python.exe to PATH**.
2. [Download the bilingual release](https://github.com/JaimeADalton/reforger-mapgen/releases/latest) or [get the source ZIP](https://github.com/JaimeADalton/reforger-mapgen/archive/refs/heads/main.zip). Extract it to a writable folder.
3. Double-click **Install.bat**. It sets up a local Python environment in `.venv`.
4. Double-click **Map Generator.bat**. Keep the console open while you work in the browser.
5. For a first run, choose **2 km**, select **Atmosphere → Base game only** and clear **Build AI navmesh**. Click **Generate map**. Your project will appear in **My maps**.

Switch between **English** and **Español** in the header. The folder button next to it sets the language for new filenames independently. Existing maps and names you type are preserved. No translation service or account is required.

![English landscape editor with the Archipelago terrain preview](fotos/gallery/coast-en.jpg)

### Open it in Arma Reforger Tools

Install Arma Reforger Tools through Steam. Open the map folder from **My maps**, add `addon.gproj` in the Workbench launcher and load `Worlds/<name>/<name>.ent` in World Editor. Download any Workshop dependencies listed on the map’s details panel.

For AI movement, close the game and Workbench and select **Build AI navmesh** in the map details. It is also enabled by default for new maps when the tools are available. The [navigation guide](docs/GUIDE.md#ai-navigation) explains how to inspect crossings, access and warnings.

## Watch a map take shape

![Towns and roads appearing during a live build](fotos/gallery/generation-en.jpg)

The 3D preview updates as you change the terrain. During generation you can follow erosion, roads, houses, vegetation and final checks. Open a saved map and select **Replay generation** to watch it again.

## Nine regions, 33 landscapes

<table>
<tr>
<td align="center" width="33%"><img src="fotos/paisaje_templado.jpg" alt="Temperate Europe"><br><b>Temperate Europe</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_arido.jpg" alt="Deserts and canyons"><br><b>Deserts and canyons</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_montana.jpg" alt="High mountains"><br><b>High mountains</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="fotos/paisaje_tropical.jpg" alt="Tropical deltas"><br><b>Tropical deltas</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_sabana.jpg" alt="African savanna"><br><b>African savanna</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_mediterraneo.jpg" alt="Mediterranean"><br><b>Mediterranean</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="fotos/paisaje_artico.jpg" alt="Arctic fjords"><br><b>Arctic fjords</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_costero.jpg" alt="Coasts and islands"><br><b>Coasts and islands</b></td>
<td align="center" width="33%"><img src="fotos/paisaje_urbano.jpg" alt="City and industry"><br><b>City and industry</b></td>
</tr>
</table>

Each region has its own architecture, crops and vegetation. The same landscape can produce a dense industrial city, scattered farmsteads, a quiet valley or a war-damaged front line. Keep the seed, layout, generator version and settings to reproduce a result.

## Design the terrain

![Three valleys and six rivers converging in the Water panel](fotos/gallery/water-en.jpg)

Request up to eight rivers, five branches, eight lakes, five valleys and eight peaks. Choose whether rivers merge or stay separate. The generator checks what can fit. Map details show what was placed and any outstanding issues.

## At street level

<table>
<tr>
<td align="center" width="50%"><img src="fotos/calle_ribera.jpg" alt="Riverside promenade"><br><b>Riverside promenade</b></td>
<td align="center" width="50%"><img src="fotos/calle_plaza.jpg" alt="Village square"><br><b>Village square</b></td>
</tr>
<tr>
<td align="center" width="50%"><img src="fotos/calle_barcas.jpg" alt="Fishing boats"><br><b>Fishing boats</b></td>
<td align="center" width="50%"><img src="fotos/calle_patio.jpg" alt="Walled courtyard"><br><b>Walled courtyard</b></td>
</tr>
</table>

Street furniture is planned across layers. Benches follow the local kerb, path or façade. The planner checks space to stand up and tries moving a group before giving up a placement.

<table>
<tr>
<td align="center" width="50%"><img src="fotos/gallery/promenade-before.jpg" alt="Before · obstructed seats"><br><b>Before · obstructed seats</b></td>
<td align="center" width="50%"><img src="fotos/gallery/promenade-after.jpg" alt="After · aligned with the kerb"><br><b>After · aligned with the kerb</b></td>
</tr>
</table>

In this reconstruction of a saved scene, the front bench moves six metres along the promenade. [See both seats and more comparisons](docs/GALLERY.md#street-furniture).

## Civilian and military sites

<table>
<tr>
<td align="center" width="33%"><img src="fotos/militar_base_desierto.jpg" alt="Forward base"><br><b>Forward base</b></td>
<td align="center" width="33%"><img src="fotos/militar_isla_fortificada.jpg" alt="Fortified island"><br><b>Fortified island</b></td>
<td align="center" width="33%"><img src="fotos/militar_base_nieve.jpg" alt="Winter outpost"><br><b>Winter outpost</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="fotos/militar_base_selva.jpg" alt="Jungle watchtower"><br><b>Jungle watchtower</b></td>
<td align="center" width="33%"><img src="fotos/obra_industria.jpg" alt="Industrial estate"><br><b>Industrial estate</b></td>
<td align="center" width="33%"><img src="fotos/obra_embalse.jpg" alt="Dam and reservoir"><br><b>Dam and reservoir</b></td>
</tr>
</table>

Choose US, Soviet or FIA forces, set their presence and request checkpoints, observation posts, camps, airfields or naval bases. The generator includes 19 airfield layouts. [Explore the siting and layout rules](docs/FACILITIES.md).

## Compare and inspect

![Two saved maps at the same scale with differences highlighted](fotos/gallery/compare-en.jpg)

Search by landscape or season in either language. **Check files** compares the export with its manifest. **What would change on a rerun** compares the saved settings with the current generator. New projects get a unique folder, such as `Sierra_2`, if a name is taken.

<table>
<tr>
<td align="center" width="50%"><img src="fotos/plano_10km.jpg" alt="Coastal bocage · 10 km"><br><b>Coastal bocage · 10 km</b></td>
<td align="center" width="50%"><img src="fotos/plano_rios_convergen.jpg" alt="Three valleys, six rivers · 4 km"><br><b>Three valleys, six rivers · 4 km</b></td>
</tr>
</table>

## Command line

From the project directory, after running the installer, try the following in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m mapgen regions
.\.venv\Scripts\python.exe -m mapgen new --region mountain --landscape "great valley" --seed 43 --size 4096 --base-only --no-navmesh --set valleys=3 rivers=6 confluence=merge
```

English commands use English file names by default. For example, `--file-language es` writes Spanish filenames while the console stays in English. See the [full option reference](docs/GUIDE.md).

## Size and time

These example timings were measured on an i9-13900KF with 64 GB RAM while other programs were running. Actual requirements vary with the seed and settings.

| Side | Generation | RAM | Disk | Additional navmesh time |
|---|---|---|---|---|
| 2 km | 1–4 min | under 4 GB | 50 MB | 1 min |
| 3 km | 3–7 min | under 4 GB | 100 MB | 2 min |
| 4 km | 2–5 min | 4 GB | 200 MB | 3–4 min |
| 6 km | 8–19 min | 6 GB | 400 MB | 7 min |
| 8 km | 35 min | 12 GB | 760 MB | 11 min |
| 10 km | 43 min | 16 GB | 1.1 GB | 17 min |

Tested on Windows 11. Small maps may not fit every request. Automated geometry and navigation checks do not replace playtesting with AI.

## Documentation

- [User guide and troubleshooting](docs/GUIDE.md)
- [Gallery and before/after comparisons](docs/GALLERY.md)
- [Design research and placement rules](docs/DESIGN.md)
- [Airfields, military facilities and civilian ports](docs/FACILITIES.md)
- [Spanish documentation](README.es.md)

## Licence

The [MIT licence](LICENSE) covers the code. Review the terms of each Workshop dependency before publishing a map. The game and Workshop assets belong to their respective owners. This repository references resources by name and ID and contains no third-party maps or models.

This is an independent fan project unaffiliated with Bohemia Interactive.
