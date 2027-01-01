**English** · [Español](GUIA.md)　 | 　[Home](../README.md) · [Gallery](GALLERY.md) · [Design](DESIGN.md) · [Facilities](FACILITIES.md)

# User guide

[First map](#first-map) · [Languages and filenames](#languages-and-filenames) · [Commands](#commands) · [Settings](#settings) · [Saved projects](#saved-projects) · [Workbench](#workbench-and-game-master) · [AI](#ai-navigation) · [Inspection](#traversability) · [Regression tests](#regression-tests)

## First map

1. Install Python 3.12 on Windows and enable **Add python.exe to PATH**. Extract the [release ZIP](https://github.com/JaimeADalton/reforger-mapgen/releases/latest) in a writable location. Run **Install.bat**. It checks the Python version, installs the packages from `requirements.txt` into `.venv` and verifies the main modules and language catalogue.
2. Open **Map Generator.bat**. Keep the console window open. The app runs on the computer hosting the files. A browser tab shows the editor.
3. Pick **Coast and islands → Archipelago**. Set the size to **2 km** and seed to **28**. Under **Atmosphere**, choose **Base game only**. Clear **Build AI navmesh** for a test without Workbench. Select **Generate map**. Changing the seed changes the region. Untouched settings follow the seed.
4. Watch the build or return to the editor. Open **My maps**, select the new card and review its requests, remaining issues and navigation status independently. Use **Replay generation** to see how a recorded map was made.

![The archipelago in the editor](../fotos/gallery/coast-en.jpg)

The terrain preview is an estimate. The build places roads, buildings and individual objects later. If the browser cannot draw the 3D view, use the 2D plan. Undo and redo let you try several alternatives. A field with an error keeps its text when you change panels. Correct it or reset that setting to generate.

See [example timings](../README.md#size-and-time). A busy town takes longer than empty country. Allow roughly another map’s worth of disk space for navigation, plus working space for temporary copies. Concurrent jobs share CPU and add up in memory.

## Languages and filenames

Choose **English** or **Español** in the header. The folder menu controls new files. Let it follow the interface or choose a separate language. The two launchers open their respective languages. Without an explicit language the browser uses its saved preference or its own language, with English as the fallback. Private browsing may discard preferences.

| Use | English | Español |
|---|---|---|
| Installer | `Install.bat` | `Instalar.bat` |
| Launcher | `Map Generator.bat` | `Generador de mapas.bat` |
| Browser projects | `my_maps/` | `mis_mapas/` |
| Command-line projects | `output/` | `salida/` |
| Plan | `map.jpg` | `plano.jpg` |
| Report | `report.json` | `informe.json` |
| Build replay | `replay.json.gz` | `obra.json.gz` |
| Index and overview | `index.csv`, `overview.jpg` | `registro.csv`, `lamina.jpg` |
| Diagnostics | `diagnostics/` | `diagnosticos/` |
| Offline inspection | `traversability.html`, `traversability.json` | `transitabilidad.html`, `transitabilidad.json` |
| Regression results | `regression-…/results.json` | `banco-…/resultado.json` |

The library reads both naming conventions. Switching languages keeps existing folders, map names, recipes and user edits. Automatic names use the selected file language. Names you type still go through the same Windows filename rules. A project with a different name has different resource identifiers. Use the same explicit name in separate folders when comparing exports.

The editor shows translated labels for machine-readable settings. JSON field names, recipe identifiers, named engine layers, resource paths such as `Worlds/`, and `addon.gproj` stay stable so older scripts, maps and Workbench links remain usable. Place names reflect the region. In-game labels can also follow the player's game language.

## Commands

Open PowerShell in the extracted folder. Activate the environment with `.\.venv\Scripts\Activate.ps1` or replace `python` below with `.\.venv\Scripts\python.exe`. The game can stay closed.

```powershell
python -m mapgen --lang en --help
python -m mapgen ui --lang en --port 8471
python -m mapgen regions
python -m mapgen new --region mountain --landscape "great valley" --seed 12 --no-navmesh
python -m mapgen batch --regions temperate,coastal --seeds 1-3 --jobs 2 --base-only --no-navmesh
python -m mapgen index --output my_maps
```

The example with seed 12 writes to `output/Mountain_GreatValley_12` when the name is free. English commands default to English filenames, Spanish commands to Spanish. Add `--lang es` to change the console or initial UI language. Use `--file-language en` or `--file-language es` to override the file language separately. Both switches work with either set of commands. Add `--help` to an individual command for its arguments.

| English | Español | Purpose |
|---|---|---|
| `ui` | `interfaz` | Start the local app. Use `--no-browser` to open the displayed address yourself. |
| `regions` | `entornos` | List region IDs and landscapes. |
| `new` | `nuevo` | Generate a single map. |
| `batch` | `lote` | Queue combinations of regions, landscapes and seeds. |
| `index` | `registro` | Refresh the CSV and contact sheet for an output folder. |
| `navmesh` | `malla` | Build navigation for one or more project folders. |
| `traversability` | `transitabilidad` | Read a project and write a separate inspection report. |
| `regression` | `banco` | Check maps against saved references. |

### Regions and landscapes

Use the ID for `--region` and quote a multiword `--landscape`. For example, `--region coastal --landscape "marshes and dunes"`.

| ID | Landscapes |
|---|---|
| `temperate` | coastal bocage, river valley, grain plain, uplands |
| `arid` | oasis, mesas and canyons, foothills, sand sea, coastal desert |
| `mountain` | great valley, two valleys and a pass, high plateau, alpine, coastal mountains |
| `tropical` | delta, jungle valleys, mangrove coast, jungle city |
| `savanna` | acacia plain, granite hills, great river |
| `mediterranean` | coves, inland hills, island |
| `arctic` | fjord, lake tundra, snowy taiga |
| `coastal` | archipelago, inlets and cliffs, marshes and dunes |
| `urban` | river city, port city, industrial basin |

### Generation options

| Option | Meaning |
|---|---|
| `--region`, `--landscape` | Default region is temperate. Leave the landscape out for a seeded choice. |
| `--seed` | Integer from 0 to 2147483647. Default 1. |
| `--name` | Single-project folder name, up to 60 characters after normalisation. |
| `--layout` | Initial road and settlement layout, starting at 0. |
| `--size` | Side in metres, a multiple of 256 starting at 2048. Default 4096. Smaller maps scale down the elevation range. |
| `--output` | Output folder. Use a fresh folder to reproduce the same project name. |
| `--base-only` | Only base game resources. |
| `--set` | One or more space-separated key=value pairs. Use a decimal point. |
| `--attempts` | Default 1. If a layout issue remains after local repairs, additional attempts reuse the terrain and keep the best layout. |
| `--no-navmesh`, `--navmesh` | Skip navigation or make success mandatory. Omit both to try when possible. |
| `--regions`, `--landscapes` | Batch lists separated by commas, or `all`. Quote the whole list if it contains spaces. |
| `--seeds`, `--jobs` | Batch ranges and lists such as `1-3,7`. Overlaps are deduplicated in request order. Use 1–4 jobs, default 3. |

## Settings

Try changing one value at a time with the same seed. A forest override preserves roads and settlements. Disabling the military frees its sites and can change nearby paths, detours and farms. Some requests compete for the same space. The report records what fit.

```powershell
python -m mapgen new --region temperate --landscape "river valley" --seed 5 --set forest=0.5 biggest=120
python -m mapgen new --region mountain --landscape "great valley" --seed 43 --set valleys=3 rivers=6 confluence=merge
```

### Terrain and water

![Relief and three converging valleys](../fotos/gallery/relief-en.jpg)

| Key | Accepted values and effect |
|---|---|
| `relief`, `crags` | 20–1200 metres of elevation range, 0–6 rock outcrops per km². |
| `landform` | `hills`, `plain`, `valley`, `two_valleys`, `isolated_hills`, `foothills`, `mesas`. Special landscapes such as deltas, fjords and archipelagos have their own shapes. |
| `sea_side` | `auto`, `north`, `south`, `east`, `west`, `island` or `inland`. |
| `beaches`, `cliffs` | Beach width 0–3, normal 1. Cliffs can be `no`, `few`, `several` or `many`. Inland cliffs become escarpments. |
| `valleys`, `mountains` | 1–5 major valleys and 1–8 distinct summits. Leave relief automatic to allow the required height. |
| `rivers`, `river` | 0–8 rivers including tributaries. Main river width control 0.5–5. |
| `confluence`, `branches` | `merge` or `separate`. Set 0–5 splits that rejoin downstream or reach separate mouths. In deltas these are distributaries. |
| `lakes` | `no`, `yes` for one or more natural lakes, or a target from 1 to 8. Reservoirs are counted separately. |
| `surfaces`, `straight_end` | 3–7 surface types per 64 m block. 7 is standard, 5 reduces painting work. Use `straight_end=yes` for straight pavement ends. |

Water needs a downhill route. A narrow coastal strip may have no room upstream for another river. Check `orografia` in the report for the measured count, cliff coverage and shared outlets. The [photographs](GALLERY.md) show how these controls translate into scenery.

### Settlements, fields and detail

| Key | Meaning |
|---|---|
| `ways`, `nuclei_km2`, `scattered` | 2–16 km of routes, 0.1–3 settlements and 0–30 detached rural houses per km². |
| `biggest`, `rank_exp` | Largest settlement 10–1500 buildings, whole numbers only. Near 0.2 settlements are similar in size. Near 1.6 one dominates. |
| `streets` | `main_street`, `grid`, `compact`, `terraced`, `canal`, `compounds`, `village` or `scattered`. |
| `spacing`, `squares`, `street_trees` | House spacing 0.4–1.8. Squares and parks, trees between houses 0–3. Normal 1. |
| `forest`, `crops` | Fractions of dry land covered by trees (0–0.85) or crops (0–0.7). Leave space for roads and settlements. |
| `boundaries` | `wall`, `hedge`, `trees`, `mixed` or `open`. |
| `plots`, `detail` | Kitchen gardens 0–4, small details 0–3. |
| `farms`, `cabins` | Relative abundance 0–3. |
| `ruins`, `chapels`, `viewpoints`, `quarries` | Relative abundance 0–4. |
| `war_damage` | 0–1, from intact to extensive damage. |

For `relief`, `forest`, `crops`, `river`, `crags`, `plots`, `ways`, `scattered`, `nuclei_km2`, `biggest` and `detail`, prefix a number with `x` to scale the seeded choice. The range is `x0.2` to `x3`. For example, `forest=x1.5` requests 50% more forest than the landscape would otherwise have.

### Regional character

The seed chooses a compatible pattern. To force a choice use `--set character=city`. Individual overrides take priority. Availability depends on the region. Desert landscapes exclude wooded character and urban ones exclude farmsteads.

| Value | Settlement pattern |
|---|---|
| `balanced` | The most common choice, with moderate variation. |
| `city` | Roughly double the main town, with blocks, squares, parks and markets. Smaller satellites. |
| `market_towns` | A few compact, similarly sized towns and open countryside. |
| `wooded` | Forest reaches the houses. Trees shade the streets. |
| `farmsteads` | Small, loose settlements and many country houses. |
| `market_gardens` | More arable land and much more horticulture. |
| `industrial` | An industrial estate and substation, large compact settlements. |
| `remote` | One or two settlements and very few routes. |
| `quiet` | Two or three hamlets, little traffic and a small military presence. |
| `hamlets` | Many small settlements of similar size. |
| `high_density` | A continuous city with taller buildings, more streets and few vacant lots. |
| `front_line` | Collapsed houses, rubble, burnt vehicles and craters. |

The last five account for about three seeds in ten. For seasonal variation choose `season=spring`, `summer`, `autumn` or `winter`. Crops, species colours, yards and roadside snow markers follow the season. In arctic and mountain settings, `snow` accepts `none`, `light`, `moderate`, `heavy` or a whole percentage from 0 to 90. Set `time` to `dawn`, `morning`, `noon`, `afternoon`, `dusk` or `night`. Solar time depends on latitude and month.

### Landmarks and civil engineering

- `castle=yes` looks for a suitable hilltop. Automatic selection places at most one ruined castle on roughly half of eligible maps. Use `no` to exclude it.
- `dam=yes` needs a narrow gorge with a wide valley upstream. The earth dam has a crest road, intake tower and downstream outlet. Automatic selection targets about three in ten suitable maps at least 3 km across. Both landmarks use base game assets.
- `ports` accepts `auto`, `no`, `industrial`, `terraced`, `marina` or `both`. Terraced ports step up a rising shore in three levels. Marinas include a promenade, pontoons and fishing activity.
- `industry` accepts `auto`, `no`, `yes` or a count up to 99. `freight` accepts `auto`, `no` or `yes` for a rail yard with loading docks and gantry cranes.
- `substation` accepts `auto`, `no`, `yes`, `small`, `medium` or `large`. Power lines connect substations and towns.

### Military sites

```powershell
python -m mapgen new --region coastal --seed 40 --size 5120 --set airfield=base naval_port=base fortified_island=yes
```

| Key | Values |
|---|---|
| `military` | 0–2. Zero disables military sites. One uses the reference density. |
| `faction` | `US`, `USSR` or `FIA`. Leave out for a regional choice. |
| `airfield` | `auto`, `no`, `airstrip`, `airfield` or `base`. |
| `naval_port` | `auto`, `no`, `patrol` or `base`. |
| `fortified_island` | `auto`, `no` or `yes`. |
| `lookouts` | `auto`, `no`, `yes` or 0–4 elevated posts. |
| `fob`, `cop`, `op` | `auto` or 0–3 forward bases, 0–5 combat outposts and 0–6 observation posts. |
| `checkpoints`, `camps` | `auto` or 0–5 of each. |

Requested sites choose first. A smaller class can fit where a large one cannot. On maps up to 4 km the planner can also explore alternative road and settlement layouts on the same terrain. If no site works, the report records the shortfall. Navy sites require a coast. Allow 5 km or more for an air base. Setting military presence to zero clears incompatible requests in the UI. CLI and API requests with contradictions fail before terrain generation. See [site layouts](FACILITIES.md).

## Saved projects

The app reserves a new folder for each request and stages the export in a temporary location. A duplicate becomes `Sierra_2`, even when only case differs. Spaces and punctuation turn into underscores. Accents are removed. A name that becomes empty or matches a reserved Windows device is rejected.

| File or directory | What to look for |
|---|---|
| `addon.gproj` | Project to add to the Workbench launcher. |
| `Worlds/<name>/` | World, terrain and named object layers. |
| `Worlds/<name>/Mapa/` | Tactical map geometry and background. |
| `Worlds/GameMaster/`, `Missions/` | Scenario for testing and navigation links. |
| `map.jpg` | Bird’s-eye view, with military sites coloured by faction. |
| `report.json` | Settings, dependencies, coordinates, measurements, checks and repeat command. |
| `replay.json.gz` | Recorded build when available. |

**My maps** reads summaries first. The details panel checks a full manifest in the background, one project at a time. **Check files** is read-only. A changed file may be an intentional World Editor edit. A damaged report is skipped by indexing and identified in the library. Browser builds refresh the CSV. Use `python -m mapgen index --output my_maps` to refresh both the CSV and the overview.

**Use these settings** checks the recipe before applying it. If an automatic value exceeds a manual limit, the interface offers to set the limit explicitly. Use the report command for sizes available only from the console. **What would change on a rerun** compares saved and resolved settings. Legacy recipes may have distinct requested and effective seeds. The effective seed recovers the landscape. Incomplete recipes and version differences can still change a map.

**Comparison** shows densities per km² alongside counts. Use arrow keys and +/− on the plans. Collapse details for more space. **Same scale** makes one metre the same number of pixels in each view. On a phone, **Back to list** returns to the selected card.

![Library and project details](../fotos/gallery/library-en.jpg)

### Reproduce a map

Copy the PowerShell command in `orden`. For a script pass the array `receta.argv` after `python -m mapgen` and add `--file-language en` for English paths. The canonical arguments keep their stable identifiers. Use the same version, dependencies, name, effective seed, layout and overrides in a fresh `--output` folder. Runtime and job IDs vary. `programa` records the version fingerprint. `balance` lists requests, placements and reasons for omissions. API clients must supply JSON booleans for `malla` and `solo_base`.

| Exit code of `new` | Meaning |
|---|---|
| 0 | Exported with no outstanding geometry defects. |
| 1 | Unexpected program error. |
| 2 | Invalid request. |
| 3 | Map published with unresolved defects. |
| 4 | Could not write or publish files. |
| 5 | Required navmesh failed. The published project is still available. |

A batch returns 1 if any job fails. Interrupted workers can retry the same map. Read the corresponding log for details.

## Workbench and Game Master

Install Arma Reforger Tools in Steam. Download the Workshop packs listed under `paquetes` in the report. Add `addon.gproj` in the launcher and open `Worlds/<name>/<name>.ent` in World Editor. The Game Master scenario is included.

A pack is referenced only when needed. A few props or a generic shed can be replaced with base game pieces to avoid an extra download. **Base game only** keeps the export independent of Workshop packs and the audit checks for stray dependencies. Some regional variety depends on those packs. Check each author’s terms before sharing a map.

### Tactical map

Press **M** in the game. Both players and Game Master get the shaded background, roads, buildings, fences, power lines, water, vegetation and contour detail. The background is 4096 pixels up to 5 km and 8192 on larger maps. The map shows local names and game labels for major landmarks. Temporary combat sites stay unmarked for discovery during play.

Four zoom settings under `Configs/Map/` also affect other worlds while the addon is loaded. To use the standard zoom, keep a backup and omit that directory in your custom copy. File checks can then flag the intentional change. For older maps without tactical resources keep the original and make a new export in another folder.

## AI navigation

Close the game and Workbench. Install the project dependencies. Choose **Build AI navmesh** on the project or run the following command using your actual folder.

```powershell
python -m mapgen navmesh output/Mountain_GreatValley_12
```

- The browser queue can wait for the game and editor to close. If the app exits, the project stays available and you can request navigation again. The generation commands can finish with the map and give the command to run later. Use `--navmesh` to require success.
- Workbench runs minimised and closes automatically. Infantry, vehicle and long-range resources go in `Worlds/GameMaster/Navmeshes/` with links from Game Master.
- The build uses a copy. Cancellation or failure preserves the previous installation. Replacement saves the old directory and linked layer in a sibling backup named `.respaldo-…`. Unknown links and customised AI entities stop the operation.
- Verification covers Workbench tile indexes, files, links and geometry in the version 2 navigation manifest. Earlier or unverified meshes can be kept. Unsupported formats stop installation. After an interruption close the editor and select **Restore backup**. A new build also checks for an interrupted installation. If files changed manually during the interruption, inspect the backup. A remaining lock file can be reused after the process ends.
- The Workbench warning `Could not prepare erode` refers to processing the navigation surface. This operation preserves the visible terrain. The engine can identify a layer without locating the tile. Check the affected routes before drawing conclusions.
- Rebuild navigation after moving walls or buildings. Rebuilding the mesh preserves existing geometry. To apply new terrain, shoulder or placement rules, repeat the recipe in a new folder.

## Traversability

Successful navigation builds launch a separate diagnostic. Use the inspection link in **My maps**, or run this against a saved project.

```powershell
python -m mapgen traversability my_maps/Sonda --output diagnostics
```

Open `traversability.html` in the new diagnostic folder. It works offline and has its own language selector. Switch between infantry and vehicles, choose a bridge or access point and select its marker. Zoom in and inspect nearby alternatives. The diagnostic verifies the published files and refuses to write inside the project. Without a current verified mesh you can still explore visual inspection points on an intact map. Exit 0 means both profiles were assessed. Exit 2 means the measurement could not be completed. Review points need interpretation.

![Inspecting six bridges on Sonda](../fotos/gallery/travel-en.jpg)

### What the measurements mean

- The reader supports VAND 11 surfaces in 24 m tiles. Nine samples per cross-section are projected every 25 cm or less with 1.25 m vertical tolerance. Roads use 2 m on each side, decks up to 2 m and trails 90 cm. Adjacent tile portals need at least 1 cm of overlap and at most 25 cm height difference at the overlap midpoint. Jumps and special links are excluded. The vehicle profile is optional on footpaths and footbridges. The long-range layer is verified separately.
- A persistent gap starts at 4 m on land or 1 m on a bridge deck. A bottleneck has only one or two covered samples per section over at least 6 m. Sector changes with no observed transverse link are flagged. The main sector has the greatest area. Islands, fences and narrow trails can explain disconnected sectors.
- Coverage includes endpoints. The issue list excludes outer strips without a complete tile. Side slope is estimated from the median absolute height difference between positions 6 m left and right of the route. Two positive margins suggest a cutting. Two negative margins suggest an embankment. Cross-sections outside the map are omitted.
- In `traversability.json`, intervals use zero-based start-inclusive, end-exclusive indices. `sin_franja` includes all intervals lacking coverage in all nine positions, even short gaps. `muestras` records the affected interval. Compare intervals only on matching routes and sampling positions.
- Visual inspection points provide X/Z and a heading from north. They target real stands of trees and the edges of crop clusters. Approximate visibility checks account for terrain, buildings, fences and signs. Check the result in World Editor and try important routes in a live game.

### Grass on concrete bridges

Under **Towns → Concrete bridges**, choose **Clear the roadway** or add `clear_bridge_decks=yes` to `--set`. It is off by default and random variations leave it off. This reduces procedural grass where terrain meets a deck and applies compact pavement where adjoining blocks support it. Buildings, objects and roads stay in place. Ramp textures and the tactical background can change. Wooden footbridges are excluded. Inspect both approaches from road and riverbank.

## Regression tests

```powershell
python -m mapgen regression --list
python -m mapgen regression --case Sonda --case Delta
python -m mapgen regression --jobs 2
python -m mapgen regression --case Sonda --with-navmesh
python -m mapgen regression --with-navmesh
python -m mapgen regression --from path/to/projects --case Sonda
```

The 36 recipes cover all 33 landscapes in nine regions with base assets. Each run creates a fresh directory. `results.json` records progress, differences and cost. Default runs use temporary exports. Use 1–6 jobs for content checks. `--from` reads matching names and recipes without regenerating or rebuilding navigation. Supply existing meshes when requesting that check. Use `--output` to change the destination.

The [reference file](../mapgen/data/banco/mundos.json) records content version `d4e5ac178c2d` and navigation version `ec6d8d55e914`. Checks cover resource signatures, layers, tactical maps, terrain, the AI manager with normalised links, audit and diversity metrics, and spatial distribution in 128 m cells. More than twice the reference time or a 25% memory increase prompts a performance review.

English exports store the checksum of the same aerial plan with the original labels in `plano_referencia_sha256`. The integrity check verifies the actual English JPEG. The historical comparison uses the original labels on the same terrain so translated lettering does not register as a map change.

With `--with-navmesh`, 11 navigation cases use Workbench 1.9.0.42 one at a time. When filtering by case, use those marked with a navmesh. Blocking differences include a different engine version, more engine warnings, area loss above 1%, a drop of 16 or more samples on a route, loss of a recorded crossing, detour or access, a new gap or growth above 0.5 m. Gap matching allows 2 m position tolerance on the same route. Sonda’s forest track requires all 388 control points. Smaller metric changes are recorded.

Exit 0 means all requested checks passed, 1 means a difference or failed case and 2 means an invalid request or missing prerequisite. Check `completo` after interruption. Commands leave references untouched. Before accepting a deliberate design change, inspect the affected worlds at street level and document its provenance under version control.

## Generation and testing

The seed determines relief, drainage, climate, building customs and materials. The generator connects reachable settlements, reserves large facilities before minor tracks, fits streets and plots, then adds farmland, forest and shore detail. Local checks cover clearances, intersections, gates, façades, piers, unsupported objects, gradients, river mouths and truck access. Repairs act at the site. See [design evidence](DESIGN.md) and [facilities](FACILITIES.md).

Run `python tests/verificar.py` for the Python suite in a temporary copy. It runs each test file in a fresh process. Several tests build complete worlds. Individual tests also run directly, for example `python tests/test_i18n.py`.

| Focus | Test modules in `tests/` |
|---|---|
| Determinism, layout variation and first-pass generation | `test_semilla`, `test_estabilidad`, `test_primera`, `test_mapa` |
| Roads, crossings, pavements and access | `test_encuentros`, `test_jerarquia`, `test_pasos`, `test_remates`, `test_umbral` |
| Fault injection, furniture, gates and surfaces | `test_auditoria`, `test_mobiliario`, `test_portones`, `test_suelo` |
| Regions, facilities, terrain and water | `test_comarca`, `test_variedad`, `test_militar`, `test_terreno`, `test_orografia` |
| Navigation, tactical resources and dependencies | `test_malla`, `test_transito`, `test_tactico`, `test_paquetes` |
| Packaging, concurrency, live view, controls and languages | `test_entrega`, `test_compilado`, `test_vivo`, `test_interfaz`, `test_i18n` |

Run `python tests/language_exports.py Sonda` to generate two temporary projects without Workbench and compare all engine resources, measurements, inspection data and the stored reference across languages. Substitute any exact case name from `python -m mapgen regression --list`.

With Node.js, Playwright Core and its Chromium browser available, run these against a local app showing at least two maps with plans. They use temporary browser profiles. The language test intercepts the build request.

```powershell
node tests/navegador.cjs http://127.0.0.1:8471
node tests/languages.cjs http://127.0.0.1:8471
```

From a Git checkout, `python tools/distribuir.py release.zip` collects current contents of tracked project files, extracts a test copy and checks its imports, publication, tactical map, navigation, furniture and language handling. Specify a new destination. Personal projects are excluded.

The generator lives in `mapgen/`. Measured data and resource catalogues live in `mapgen/data/`. Documentation and images are in `docs/` and `fotos/`. The English display catalogue is `mapgen/data/interfaz/en.json`. Keep source IDs and placeholder numbers stable when updating translations.
