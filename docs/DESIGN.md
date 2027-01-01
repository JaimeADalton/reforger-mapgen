**English** · [Español](REGLAS.md)　 | 　[Home](../README.md) · [Guide](GUIDE.md) · [Gallery](GALLERY.md) · [Facilities](FACILITIES.md)

# Design evidence and construction rules

This guide separates measurements from decisions about how to build a playable world. It covers the reference study, its counterexamples, field measurements and the constraints that drive the generator. The [Spanish engineering notes](REGLAS.md) include the detailed history of individual adjustments.

## Evidence

The study used 18 community maps and the official terrains Everon and Kolguyev. Vinh Thanh was unavailable during the analysis. It tested 87 hypotheses and retained 48 rules.

- A map counts as one unit of evidence. Ten thousand trees by the same author are one observation about style.
- For each claim a random comparison holds relevant alternatives such as density, distance from a road or model mixture constant.
- A placebo translates all objects together. A result that survives that shift can be a measurement artefact.
- Benjamini–Hochberg correction uses a 5% false discovery rate. Consistent patterns occur on at least 85% of maps and frequent patterns on at least 60%.
- Thresholds were scored with the test map held out. Median object-to-terrain coherence was 0.88 on real maps (minimum 0.50) and 0.06 after translation (maximum 0.33). Rule selection still used the whole sample, so the separation can be optimistic.

Coherence has a weak relationship to Workshop rating (ρ = 0.34, p = 0.17). Among 230 features, 15 looked significant and about 10 would be expected by chance. The strongest correlation was 0.63. Chance reached 0.77 in one run out of twenty (global p = 0.55). Ratings therefore carry no weight in these design choices.

## Measured patterns

Each pair of measurements belongs to its row. Units vary with the feature being tested. “Engine default” marks effects also found in the stock forest generator. The map column records the supporting subset and known contrary examples.

### Surfaces

| Observation and design response | Observed / random | Maps | Confidence |
|---|---|---|---|
| Crops favour the flattest ground. Weight crop placement by slope. | 0.34 / 0.50 | 11 of 12 | High |
| Forest soil follows trunks. Reduce its effect by half at 7 m and to zero at 16 m. | 0.59 / 0.01 | 11 of 12 | High |
| Scree and rock increase with slope even at equal elevation. Vary the probability locally. | 0.67 / 0.50 | 12 of 17 | Medium |

### Vegetation

| Observation and design response | Observed / random | Maps | Confidence |
|---|---|---|---|
| One or two species dominate a 64 m stand (median effective count 1.9). Choose species by stand. | 0.60 / 0.46 | 18 of 18 | High |
| Vary tree scale around 0.97 with a central range of 0.84–1.04. | 0.12 / 0.00 | 18 of 18 | High |
| Forest edges have nine times as many shrubs as the interior. Create a 0–8 m fringe. | 211.98 / 34.54 | 9 of 9 | Medium (valor of fábrica) |
| Keep shrubs at least 1 m from trunks. | 0.02 / 0.06 | 17 of 18 | High |
| Large trees need about 1.5 times the space of young trees. Vary exclusion by size. | 4.98 / 3.34 | 15 of 16 | High |
| Place logs and stumps under trees, increasing towards the interior. | 0.65 / 0.30 | 14 of 15, contrary result in texas | High |
| Use the same understorey rule in generated forest. | 0.06 / 0.13 | 11 of 12 | Medium (valor of fábrica) |
| The shrub fringe also appears when measured against actual forest cover. | 0.96 / 0.20 | 9 of 10 | Medium (valor of fábrica) |
| Add same-species groups on a second scale of 10–20 m within stands. | 0.67 / 0.60 | 16 of 18, contrary result in congo | High |
| Keep trunks at least 1.5 m apart and vary the remaining distances. | 0.04 / 0.10 | 11 of 13 | Medium |
| Reserve the first 4 m of an edge for smaller trees. Large trees peak at 6–8 m. | 82.73 / 123.64 | 7 of 9 | Medium (valor of fábrica) |

### Roads and paths

| Observation and design response | Observed / random | Maps | Confidence |
|---|---|---|---|
| Paved routes climb less than half as steeply as random ones. Apply the strongest grade penalty to asphalt. | 0.04 / 0.09 | 16 of 16 | High |
| Paved roads retain only 4% of hillside cross-slope. Cut and fill a level platform with graded edges. | 0.00 / 0.12 | 16 of 16 | High |
| Dirt roads retain about 19%. Use an irregular shelf roughly 2 m on either side. | 0.02 / 0.10 | 17 of 17 | High |
| Give dead ends a destination. 73% finish within 40 m of a structure, compared with 27% of network points. | 0.73 / 0.27 | 17 of 17 | High |
| Other hard surfaces also have level beds, with more variation between maps. | 0.02 / 0.07 | 10 of 10 | High |
| Forest tracks retain 30% of cross-slope. Keep a narrower bed. | 0.02 / 0.04 | 8 of 8 | Medium |
| Dirt tracks follow contours with a smaller penalty for climbing. | 0.05 / 0.08 | 16 of 17 | High |
| 70% of intersections exceed 60°. Turn the last 20 m of a minor road towards the perpendicular where possible. | 0.70 / 0.46 | 15 of 18 | Medium |
| Concrete and cobbled routes climb about half as steeply as random routes. Apply the asphalt cost. | 0.03 / 0.05 | 8 of 10 | Medium |
| Even footpaths avoid the steepest fall line. Use a mild grade cost. | 0.08 / 0.14 | 11 of 14 | Medium |
| Footpaths retain half the cross-slope. Limit grading to a strip under 2 m. | 0.12 / 0.18 | 11 of 14 | Medium |
| Routes occupy gentle terrain. Check this as an outcome of the routing cost. | 0.39 / 0.50 | 14 of 18, contrary result in serhiivka | Medium |
| Forest tracks climb about two thirds as steeply as a random path. Use intermediate cost. | 0.04 / 0.04 | 6 of 8 | Medium |
| Allow a slight preference for lower ground by penalising ridge travel. | 0.45 / 0.50 | 12 of 18 | Medium |

### Buildings

| Observation and design response | Observed / random | Maps | Confidence |
|---|---|---|---|
| Orient buildings to the street tangent within a few degrees. Leave 15–20% free. | 0.80 / 0.26 | 18 of 18 | High |
| Neighbours share orientations. Choose a bearing for the street section. | 0.76 / 0.16 | 17 of 17 | High |
| A building pad retains 40% of surrounding slope. Ease the transition over about 25 m. | 2.05 / 5.01 | 17 of 18 | High |
| Vary reusable courtyard groups by building model and relative position. | 0.07 / 0.01 | 15 of 17 | High |
| Buildings favour gentle ground even at equal road distance. Assess mean slope over 45 m. | 0.25 / 0.50 | 15 of 18 | Medium |
| Neighbours repeat models twice as often as chance. Use short runs where the local palette allows. | 0.16 / 0.07 | 12 of 17, contrary result in novka | Medium |
| Choose a setback per street section and vary individual houses by about 3 m. | 6.53 / 8.65 | 11 of 17 | Medium |
| Buildings gather at junctions. Grow settlements from crossings. | 0.40 / 0.50 | 11 of 18 | Medium |

### Detail

| Observation and design response | Observed / random | Maps | Confidence |
|---|---|---|---|
| About four in ten nearby props inherit the building orientation. | 0.42 / 0.11 | 17 of 17 | High |
| Pairs within 2 m occur about 1.8 times as often as random. Compose groups of 2–6 pieces. | 0.56 / 0.29 | 17 of 17 | High |
| Roads and buildings occupy 21% of the land but attract 70% of details. Weight detail by player proximity. | 0.70 / 0.21 | 17 of 18 | High |
| Face signs towards traffic, 4–6 m from the centreline. | 0.59 / 0.22 | 12 of 14 | High |
| Put streetlights inside settlements, 4–7 m from the centreline. | 0.65 / 0.10 | 13 of 16, contrary result in gogland | Medium |
| Use signs near junctions, sharp bends and town approaches. | 0.27 / 0.50 | 10 of 14 | Medium |

### Rocks

| Observation and design response | Observed / random | Maps | Confidence |
|---|---|---|---|
| Keep rocks out of carriageways. | 0.00 / 0.01 | 18 of 18 | High |
| Group 3–8 rocks of different sizes. | 0.71 / 0.34 | 17 of 18, contrary result in congo | High |
| Increase the size of major rocks with slope. | 0.74 / 0.50 | 11 of 14 | Medium |
| Raise rock density gradually on steeper ground and keep some on plains. | 0.61 / 0.50 | 13 of 18, contrary result in novka | Medium |

### Fences

| Observation and design response | Observed / random | Maps | Confidence |
|---|---|---|---|
| Half the walls lie within 25 m of a building, only 4% of the land. Enclose plots, with peak density at 3–8 m. | 0.50 / 0.04 | 18 of 18 | High |
| 63% of walls are parallel or perpendicular to buildings. Inherit the house orientation. | 0.63 / 0.11 | 18 of 18 | High |

## Construction rules

These are implementation choices. Numerical tolerances in this section are useful when inspecting a generated map. They are distinct from the statistical evidence above.

### Relief and coastline

Slope relaxation uses a variable angle of repose around 34.5° ± 5.5°, bounded between 25° and 68°. A height change above 5 m in 6 m needs exposed rock. A 2 km landscape has half the elevation range of a 4 km one. Continental coasts vary in extent, typically with 8–36% sea. Coastal flats larger than 4 ha below 2.8 m need drainage or marsh treatment. Delta edges use irregular 420 and 130 m waves with up to about 30 m of lateral variation.

Proportion of terrain steeper than each threshold in the original comparison

| Map | > 30° | > 40° | > 50° | > 60° |
|---|---|---|---|---|
| Kunar | 44% | 15.6% | 4.7% | 1.1% |
| Bergamo | 31% | 15% | 2.9% | 0.4% |
| Novka | 25% | 13.5% | 6.4% | 2.8% |
| Worthy | 20% | 12.6% | 7.8% | 4.2% |
| Generated great valley | 53% | 16% | 3.5% | 1.0% |
| Generated uplands | 47% | 13% | 2.4% | 0.6% |

Start with the requested relief before erosion. Shape the catchment as well as the channel. The river needs an upstream source and a continuous downhill outlet. A split needs enough separation for visible land between the branches. Coastal cliffs track the moving shoreline.

### Towns and neighbourhoods

In very dense layouts with spacing under 0.8, open more alleys near the centre, form blocks and fill from the inside out. Narrow façades fill intermediate plots. Prefer a different neighbouring model where one fits. In the measured dense city, central density rose from 7 to 8–11 houses per hectare. Public spaces use 14 arrangements in addition to the main square.

An unreachable town triggers a search away from the unsuitable site, with a 380 m exclusion radius and up to five attempts. A small islet needs enough connected land for a settlement. Urban apartment blocks need roughly 25 m of street. Keep street scenes on grades up to 11%. Objects placed on furniture need 12 cm of clearance. In dry regions irrigated greenery fades within about 85 m of the water.

### Street furniture

The planner reads the final street, park, detail and quay layers together. Composition IDs distinguish shared seating at a fire, table or stop from accidental duplication. Local geometry provides the kerb, path, wall or shoulder direction. A straight line through the whole group would misalign furniture on a bend.

- For eligible pieces, flag angular errors above 3° relative to the local target. A seat can be misaligned even with no neighbour.
- Check oriented footprints and the central 79% of a seat’s width for 75 cm in front. This reserves room for legs and getting up.
- Separate ordinary street bins by about 14 m and household bins from other waste containers by about 4 m where those rules apply. Designated service groups have their own checks.
- Try adjusting the group or moving it along the usable frontage. Recheck support, surface, doors, paths, other furniture and orientation at the destination. The planner uses no extra random draws and leaves terrain untouched.
- Run the geometry audit again. Undo affected linked proposals together if a move introduces an error. If a valid solution cannot be published, retain the previous valid arrangement and record the outstanding review points under `mobiliario`.

[See six examples and two deliberate groups](GALLERY.md#street-furniture).

### Routes

Find routes in steps of 16–36 m, with a road turn of at most 45° per step. Where a straight line would gouge the hillside, shift locally in steps up to 3 m. Avoid more than 90 m of uninterrupted open water without a viable crossing.

| Route | Usual maximum grade | Centreline cut or fill | Minimum bend radius |
|---|---|---|---|
| Asphalt | 12% | 7 m | 9.5 m |
| Street | 16% | 4 m | 5.5 m |
| Dirt road | 20% | 5 m | 5.5 m |
| Track | 20% | 4.5 m | 6 m |
| Footpath | 36% | 2.5 m | 2.4 m |

Exceptionally constrained routes may reach 24% for asphalt and streets, 34% for dirt roads or 38% for tracks. Upgrade approaches to serve destinations such as ports and freight terminals. Remove redundant loops, short dead spurs and switchbacks that fold the roadway onto itself. Connect nearby compatible endpoints and preserve route class through junctions.

Regrade after the network is connected. Keep side roads flush with the parent road. A grade break above 30% in 4 m requires attention. Where parallel roads have under 8 m of clearance, test a local displacement of the smaller route. Inspect the 1.8 m shoulders and the terrain around hairpins. Check actual intersection geometry and prevent a road surface from continuing underneath another.

### Bridges

Prefer straight, narrow reaches away from confluences. The river screen uses a channel up to 74 m wide and a bank-height difference under 3.6 m. Cross near the perpendicular with up to 4.2 m deviation from the route axis. Keep crossing candidates 85 m apart. Narrow sea arms can span up to 130 m of water with depth and approach checks. Footbridges can span up to 46 m.

Keep junctions away from bridgeheads and preserve water around a fortified island. Test alternative approaches if a cut or a steep ramp is required. Move only the earth needed by the abutment. Check that the road stays within 2.8 m of the deck axis throughout the span. [Bridge grass treatment](GUIDE.md#grass-on-concrete-bridges) is an opt-in surface adjustment.

### Quays, piers and pavements

- Place the pier deck 0.42–0.70 m above water beside a quay. Where the promenade is more than 0.3 m above the pier, provide a step down. Prefer a parallel attachment. Water should cover at least 55% of the footprint for an attached pier or 32% for a projecting one.
- Avoid a water drop above 30 cm along a pier. Omit boats and landing stages in dry channels. Old piers may list by up to 3.5° while keeping 12 cm above water.
- Use a course of 3.9 × 1.9 m slabs behind a promenade wall. Follow grades up to 12%, check steps over 3.5 cm and keep useful remaining rail segments at least 6.4 m long. Leave a silt strip at a seawall. Riparian stands belong within reach of actual water.
- Match residential paving and driveway crossings to road level. Use 10–19 cm steps in old and mountain districts, inclined slabs for larger differences, ramps at raised ends and dropped kerbs at crossings.
- Adjust a run of slabs together from −18% to +20% so both ends meet the connecting streets. An unobstructed end more than 1.7 m short, over 20 cm of air underneath or more than 30% of a slab face buried are defects. On bends, open joints only as much as required to prevent overlap. In one great valley sample, 375 of 383 joints were under 12 cm.

### Drainage, grading and foundations

Use meanders at 32 and 12 times channel width. A tributary reaches the parent centreline. Join both surfaces with a difference below 20 cm and round the banks with an 11–30 m radius. Remove narrow slivers of land between streams running together for over 55 m. Taper headwaters over 38 m. Water must reach another river, a lake or sea. At a sea outlet a mismatch above 35 cm is a defect. Limit lake outlines to 90 points because longer polygons can fail silently in the engine.

Valley sides retain about 60% of the original small-scale relief. Compare nearby river sections over 25 m and soften ridges between bends while keeping water levels. Flat sites need a transition into the existing hill. A local boundary jump above 25 cm or a grid-aligned step above 80 cm extending 90 m warrants repair. Keep routes clear of quarry cuts. Rice terraces use 50–95 cm steps with a 34 cm bund. Build retaining walls where there is insufficient room for a natural slope. Constrain artificial cuts without moving established roads or buildings.

### Façades, walls, vegetation and utilities

Use measured walls and openings. Check the frontage over the whole object. A change above 32 cm can indicate a recess or missing wall. The opening catalogue covers 486 buildings. Reserve 1.5 m outside ordinary doors and 3.4 m at garages. A vehicle gate needs 3.8 m behind it, a pedestrian gate 1.3 m. Match gate and fence material. Protect access routes when closing gaps.

Avoid double fences less than 1.85 m apart over 1.45 m. Close small gaps without blocking an entrance. Follow slopes with foundations, up to 11° where appropriate. Avoid a floating rear face on rock outcrops. Logs, stones and stumps need support to within 10 cm at ground contact. Thin trees progressively above 38° and stop at 64°. Size solid trunks by species. A baobab can require 2 m of radius.

Keep streetlights at least 6.5 m apart. Support wires at changes of direction and retain 5 m of ground clearance. Keep pavement on gentle ground. Inspect the surface actually painted beneath yards and paths after other works finish.

### Climate, ground materials and landmarks

Solar position follows latitude and month. Seasons alter crops, undergrowth, species colour and yard details. At 22% snow cover the landscape changes to winter foliage. Snow poles alternate at 24–34 m spacing. A ruined castle requires a defensible crest and enough depth for foundations. A reservoir requires a sealed basin with a single viable dam site and a downstream outlet.

The high-detail surface budget is seven materials per 64 m block. Choose with neighbouring blocks in mind. Four blocks meeting at a corner need a common material. Blend a disappearing material into a compatible one over an irregular 3–14 m front. Shared edge texels describe the same location and must agree. Keep road surfaces intact. A straight cut of 8 m or more is an audit defect. Limit nearby ground clutter combinations because the engine draws at most 32 models together within the surrounding 160 m.

### Measurable control effects

Examples from the design study, with the other inputs held fixed

| Change | Before | After |
|---|---|---|
| Farms 0 → 2.5 | None | 23–35 farms |
| Walls → hedges | 6,354 wall segments | 166 wall and 14,744 hedge segments |
| Street trees 0.3 → 2.5 | 26–43 | 93–99 trees per town hectare |
| Squares 0 → 2.5 | None | More than 16 squares, parks and markets |
| Beaches 0.3 → 2.5 | 3.2 ha | 9.6 ha |
| Spacing 0.4 → 1.8 | 7–11 | 1–4 central houses per hectare |
| Rank exponent 0.5 → 1.5 | 68 houses in the second town | 36 houses in the second town |

### Reproducibility and engine checks

Requested features reserve space before optional ones. Viewing a build must leave its random stream and exported geometry unchanged. The audit checks nearby pairs, ground contact and route continuity and repairs local problems. Use the [regression suite](GUIDE.md#regression-tests) to compare content, density, spatial distribution, map layers and navigation.

The original 2 km navigation trial took around a minute and 55 MB. A 4 km run took about three minutes and 77 MB. A sample of 90 street points loaded and was reachable in the engine. A patrol still needs a playtest. The [tactical map](GUIDE.md#tactical-map) keeps buildings, secondary roads and place names visible across zoom levels with a 0.5–1.25 m per pixel background.

## Hypotheses the data did not support

| Claim | Result | Median effect | Range between maps |
|---|---|---|---|
| Forest favours high ground | No effect found | +0.020 | -0.10 to +0.06 |
| Forest favours hillsides over plains | No effect found | +0.024 | -0.06 to +0.11 |
| Forest favours north-facing slopes | No effect found | -0.001 | -0.05 to +0.06 |
| Conifers increase at altitude | No effect found | +0.007 | -0.03 to +0.05 |
| Housing follows distance from the centre | No effect found | -0.009 | -0.04 to +0.01 |
| Outbuildings cluster on the outskirts | No effect found | -0.003 | -0.03 to +0.02 |
| Services occupy the centre | Inconclusive | -0.029 | -0.19 to +0.07 |
| Industry occupies the outskirts | Inconclusive | +0.030 | -0.01 to +0.06 |
| Outbuildings stand behind houses | Inconclusive | +0.044 | -0.10 to +0.12 |
| Military sites prefer higher terrain | Inconclusive | +0.005 | -0.05 to +0.14 |
| Towns seek water after controlling for roads | Inconclusive | -0.048 | -0.16 to +0.02 |
| Small stones group below large rocks | No effect found | -0.004 | -0.05 to +0.05 |

## Corrections and limits

Earlier counts included panels, ramps and furniture as buildings. Correcting this reduced Bergamo from 2,960 buildings to 907. The apparent 40 m forest edge came from smoothing. Actual polygons showed an 8 m fringe. Tree spacing beyond the minimum was irregular. One apparent junction in five joined sections of the same road. Settlement spacing was consistent with sampling along the road network.

A name-based classifier once assigned a shrub footprint to certain mosques and apartment blocks. In the industrial basin at seed 71 that concealed 1,457 intersections. The classifier now uses asset classes. The test suite checks building and wall footprints.

Novka’s older surface format limits surface tests. Building footprints are known for only 21% of Anizay models. The analysis excludes internal prefab parts. For Everon and Kolguyev only terrain and surfaces were used. Common models and tools limit the statistical independence of the sample.
