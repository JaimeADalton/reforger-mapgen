"""Decoración con sentido: composiciones de autor y su reparto por solar, según quién vive y a qué se dedica.

Formato: nombre [VAR=op1,op2] | pieza u v giro marcas ; …
  u   a lo largo de la pared (m), v separación de la pared hasta el borde de la pieza (en las libres, centro)
  giro 0 = de espaldas a la pared, mirando afuera; r = al azar
  ?p probabilidad · xN repetida pegada · ^ encima de la anterior · /g apoyada con g grados · @s escala · a/b/c variantes"""
import re

import numpy as np

from .core import bil, has, near
from .lots import inside
from . import umbral
from .solid import CERCA, EDIFICIO, OBJETO, POSTE, ROCA, SUELO, TRONCO, box, fachada, foot, kind, quad, rot
from .site import bear

TEXTO = """
# --- patio de granja
remolque | BoatTrailer_01 0 0 0; HayBale_01 0 5.2 r; Bucket_01 1.9 1.2 r; Tire_Stack_USSR_02 -2.3 -1.4 r; Pallet_01 2.6 -2.2 r ?.7
# --- fondo de calle
coche aparcado | S105_wreck_static/S1203_wreck_static/UAZ452_wreck_static 0 0 0; Litter_01_small 1.9 .8 r ?.6; Cardboard_05 -1.8 -1.2 r ?.4
poste de avisos | MessageBoardSmall_01_pole_frame_filled_V2/MessageBoardSmall_01_pole_frame_filled_V3/MessageBoard_01_filled_V3/MessageBoard_02_filled_V1 0 .1 0; BenchWooden_03 2.4 .1 0; TrashBin_02 -2.2 .1 0; Litter_01_small -.6 1.4 r ?.6
# --- junto a la pared
leñera | WoodPile_02_A/WoodPile_02_B 0 .08 0 x3; WoodHolder_01 3.4 .1 0 ?.7; LogChopping_01 .6 2.3 r; WoodKindling_01 1.5 2.2 r; WoodKindling_01 -.3 2.7 r ?.6; Crate_Firewood_01 -1.2 1.9 r; c_branches_debris_sparse_01 .5 2.8 r; Broom_01 -1.5 .3 0 /9 ?.5
leña justa | WoodPile_02_end_A 0 .08 0; WoodPile_02_A/WoodPile_02_B 1.4 .08 0; WoodKindling_Crate_01 -1. .15 r; WoodKindling_01 .4 1.6 r; Bucket_01 -1.5 .2 r
troncos | WoodPile_01_A/WoodPile_01_B 0 .3 90; LogChopping_01 2.4 2.9 r; WoodLog_01_A -.5 2.7 88; WoodKindling_01 3.2 3. r; TableSaw_01 -4.4 .4 0; c_branches_debris_large_01 1. 3.3 r
bidones | BarrelMetal_01_blue 0 .1 r; BarrelMetal_01_rust .86 .12 r; BarrelMetal_01_grey/BarrelMetal_01_grey_open 1.72 .1 r ?.7; Jerrycan_01 .4 1.1 r; Jerrycan_01 .8 1.15 r ?.6; Bucket_01 -.7 .2 r; Tire_Stack_USSR_02 -1.6 .2 r ?.5
agua de lluvia | BarrelMetal_01_blue_open 0 .05 r; WateringCan_01 .8 .15 r; WateringCan_01 .75 .75 r ?.4; Bucket_02 -.65 .15 r; Bucket_01 -.6 .65 r ?.5; FlowerpotFlowers_01_tagetes_orange 1.3 .15 r; FlowerpotFlowers_01_tagetes_yellow 1.65 .2 r ?.6
banco de casa C=red,pink,white | BenchStreet_02/BenchWooden_02_Worn/BenchWooden_02_Painted 0 .15 0; FlowerpotPelargonia_01_%C 2.05 .08 180; FlowerpotPelargonia_01_%C -2.05 .08 180; FlowerpotFlowers_01_begonia_%C 1.45 .75 r; FlowerpotFlowers_01_begonia_white -1.45 .75 r ?.6; TrashBinAnimal_01 3.2 .1 0 ?.2
banco sencillo | BenchWooden_01/BenchWooden_03 0 .1 0; FlowerpotFlowers_01_tagetes_orange 1.1 .15 r; FlowerpotFlowers_01_begonia_pink 1.5 .2 r; BasketWicker_01 -1.2 .15 r; Broom_01 -1.9 .3 0 /9; BeerBottle_01_group .2 .85 r ?.4
macetas C=red,pink,white | FlowerpotPelargonia_01_%C 0 .06 180; FlowerpotPelargonia_01_%C 1.55 .06 180; FlowerpotFlowers_01_begonia_%C -1. .1 r; FlowerpotFlowers_01_begonia_white -1.42 .14 r; FlowerpotFlowers_01_tagetes_yellow -1.2 .55 r; WateringCan_01 2.7 .15 r
aperos | Wheelbarrow_01 0 .15 270; RakeManure_01 1.9 .3 0 /9; Broom_01 2.7 .3 0 /9 ?.7; Bucket_01 1.5 .8 r; SackUniversal_01 -1.7 .1 0; WoodenBoxCluttered_04/WoodenBoxCluttered_05 -2.6 .15 r; WateringCan_01 -2.5 .75 r ?.6; LawnMower_01 3.9 .1 0 ?.35
escalera | LadderWooden_01 0 .5 0 /9; PaintCan_01 .7 .2 r; PaintCan_01 1. .35 r ?.6; Bucket_02 -.7 .3 r; Cardboard_02 .2 1.5 r
pintura | StepladderWooden_01_Open 0 .3 0; PaintCan_01 .75 .3 r; PaintCan_01 1. .6 r; Crate_Paint_01 -.8 .3 r; Bucket_01 -.85 .85 r; Cardboard_01 0 1.6 r; PaintCan_01 .1 2.3 r ?.5
cubos | TrashBin_02 0 .1 0; BoxWooden_01/Bucket_01 .8 .15 r ?.4; Bucket_02/BasketLaundry_01 -.72 .15 r ?.35; Litter_01_small .3 1. r; GarbageGeneric_01_sparse -.8 1.1 r ?.6; CardboardBox_05 1.5 .15 r ?.4
butano | GasTank_01_red 0 .08 r; GasTank_01_blue .42 .08 r; GasTank_01_rusty .84 .1 r ?.7; BoxWooden_01 -.65 .1 0; BasketWicker_01_wood -1.3 .12 r ?.5
cacharros | FridgeSmall_01 0 .12 0; WashingMachine_01 .95 .12 0; Stove_01 -1. .12 0; Bathtub_02/Bathtub_01 .1 1.6 80; Cardboard_Pile_05 2. 1.4 r; Bucket_01 1.8 .3 r; Tire_Stack_USSR_02 -2. .3 r
tertulia vieja | Sofa_01 0 .2 0; BoxWooden_01 0 1.7 r; LitterInterior_01_vodka_V1 0 0 r ^; ChairOld_02 1.6 1.7 200; BarrelMetal_01_rust 2.2 .2 r; BeerBottle_01_group -.7 1.6 r; LitterInterior_USSR_01_newspaper_V1 -1.6 1.4 r; GarbageGeneric_01_sparse 1.2 2.7 r
perrera | DogHouse_01 0 .2 0; LitterInterior_USSR_01_bowl .8 1.1 r; LitterInterior_USSR_01_bowl 1. .7 r; Bucket_01 -.9 .3 r; Tire_Stack_USSR_02 -1.8 .4 r ?.4; SackUniversal_01 1.7 .1 0
conejeras | Hutch_01 0 .12 0; Bucket_01 2.1 .3 r; HayBale_01_square_small 2.9 .2 90; SackUniversal_01 -2.4 .1 0; Bucket_02 1.2 1.6 r ?.6; Broom_01 -3.1 .3 0 /9 ?.5; WoodenBoxCluttered_05 -2.3 .8 r
gallinero | Henhouse_01 0 .3 0; Trough_01 .4 2.3 90; HayBale_01_square_small -2.7 .3 10; Bucket_01 2.5 2.1 r; BarrelMetal_01_blue_open 2.5 .3 r; SackUniversal_01 -3.7 .15 0 ?.6; Bucket_02 -1.4 2. r
heno al resguardo | HayBale_01_square_small 0 .1 0 x4; HayBale_01_square_small .4 1.35 4 x2; RakeManure_01 -1.2 .3 0 /9; SackUniversal_01 3.9 .1 0 ?.6; Bucket_01 2.4 1.5 r
lecheras | MilkCan_01 0 .12 r x4; MilkCan_01 .2 .6 r x2; BenchWooden_03 -1.6 .1 0; Bucket_02 0 0 r ^; Bucket_01 -2.8 .2 r; SackTruck_01 2.5 .15 0
banco de taller | TableWorkshop_01 0 .1 0; ToolBox_02_lightblue .2 0 12 ^; GasWelder_01 -1.4 .15 0; AirCompressor_01 -2.6 .15 0; HydraulicCarJack_01 1.1 .3 0; Jerrycan_01 1.6 .2 r; Stool_01 .1 1.3 r; Cardboard_04 -.5 2.3 r; PaintCan_01 2. .3 r ?.6
carpintero | Workbench_02 0 .1 0; ToolBox_02_lightblue -.7 0 8 ^; PaintCan_01 .6 .05 r ^; SackTruck_01 1.8 .15 0; TableSaw_01 -2.3 .3 0; BoxWooden_01 2.6 .15 r; WoodenBoxCluttered_05 2.6 .6 r ?.6; PlankPile_01_Medium .5 2.6 90 ?.5
ruedas | Tire_UAZ469_pile_01 0 .15 r; Tire_Stack_USSR_02 .95 .2 r; TireTractor_01_single -1.4 .15 0; HydraulicCarJack_01 .5 1.35 r; TirePile_01_small 2.7 .3 r ?.55; Tire_M151A2 -.6 1.7 r ?.5
piezas | VehicleGarbage_01_pile_small 0 .3 r; VehicleGarbage_01_pile_medium 1.9 .3 r; EngineCrane_01 -1.4 .3 0; S105_wheel_01 -.7 .35 r; ToolBox_02_lightblue .2 1.7 r; BarrelMetal_01_grey -2.4 .15 r; Cardboard_03 -.7 2.2 r; Jerrycan_01 -2.1 1.1 r
obra | BrickPile_01_Large 0 .2 0; BrickPile_01_Medium 1.1 .2 0; SackUniversal_01_Pile 2.9 .2 0; ConcreteMixer_01 .4 2.1 40; Bucket_01 1.9 2.1 r; Bucket_02 2.1 2.6 r ?.6; Pallet_01 -1.2 .2 90; Wheelbarrow_01 -1.7 1.6 20; BrickPileOld_01_Small -3.2 .3 r ?.5
tablones | PlankPile_01_Medium/PlankPile_01_Large 0 .2 90; Pallet_01 3.2 .2 0; SackTruck_01 -3. .15 0; WoodKindling_01 2.9 1.7 r; BoxWooden_01 -3.7 .2 r ?.5
palés | Pallet_01_Pile 0 .15 0; PalletPile_Stacked_01 1.2 .15 0 ?.6; Pallet_01 -1.1 .12 0; WoodenPalletBox_01/WoodenPalletBox_01_Wood 2.5 .15 0; CrateWooden_01_plain -2.3 .2 0; Cardboard_Pile_06 .2 1.9 r
cajas C=red,blue | CrateWooden_02_1x1x1 0 .12 0; Crate_01_red/Crate_01_yellow 1. .15 0; Crate_01_green/Crate_01_white 0 0 4 ^; Crate_01_orange/Crate_01_brown 1.75 .15 0; CardboardBox_01/CardboardBox_03 -.95 .15 r; CardboardBox_04 -1.55 .2 r ?.6; Cardboard_Pile_04 .3 1.4 r
leche y pan | Crate_01_white 0 .1 0 x2; Crate_Bottles_01 -.75 .1 0; BasketWicker_01 -1.4 .12 r; CarrierFood_01 1.6 .1 r
setas y cestas | BasketWicker_01_wood 0 .1 r; BasketWicker_01 .8 .15 r; Bucket_02 -.6 .12 r; BenchWooden_03 -1.9 .1 0; BasketLaundry_01 1.6 .15 r ?.5
rueda vieja | Cartwheel_01 0 .25 0 /9; FlowerpotFlowers_01_tagetes_orange .95 .2 r; FlowerpotFlowers_01_begonia_red -.95 .2 r; MilkCan_01 1.45 .2 r; FlowerpotFlowers_01_tagetes_yellow 0 0 r ^ ?.5; p_echium_vulgare_0s -1.5 .3 r
cuadro | ElectricCabinet_01 0 .06 0; p_urtica_dioica_0s .8 .1 r; Litter_01_small -.9 .4 r ?.4
contenedor | GarbageContainer_01 0 .15 0; GarbageContainer_01 1.8 .15 0 ?.6; Cardboard_Pile_03/Cardboard_Pile_01 .3 1.7 r; GarbageGeneric_01_plentiful -1.4 .5 r; CardboardBox_02 -1.35 .2 r; Litter_01_long .5 3. r; Junk_01_single_mattress 3.8 .4 r ?.25
# --- junto a la cerca
colmenas | Beehive_01_blue 0 .5 0; Beehive_01_yellow 1.3 .55 4; Beehive_01_green 2.6 .5 -5; Beehive_01_red 3.9 .55 0 ?.8; Beehive_01_small_blue -1.3 .5 0 ?.7; Beehive_01_stack 5.7 .4 0 ?.5; Bucket_02 1.9 1.7 r; BoxWooden_01 -2.3 .5 r; p_echium_vulgare_0s .6 1.6 r; p_echium_vulgare_0s 3.2 1.8 r; c_achillea_millefolium_01 2. 2.4 r
compost | HayPile_01_green 0 .3 r @.8; RakeManure_01 1.9 .35 0 /9; Wheelbarrow_01 2.6 1. 25 ?.6; Bucket_01 -1.8 .5 r; p_urtica_dioica_0s -2. .3 r; p_urtica_dioica_0s 2.5 .2 r; c_fallen_leaves_01 .2 3. r
alfombras | CarpetFrame_01_green/CarpetFrame_01_red 0 .8 0; Stool_01 1.9 1.1 r; BasketLaundry_01 -1.9 1. r; Broom_01 2.3 .35 0 /9 ?.4
trastero | Junk_01_pile_small 0 .3 r; Bathtub_01 2.9 .4 r; FridgeSmall_01 -2.4 .3 r; BarrelMetal_01_rust -3.2 .3 r; TireTractor_01_single 4. .4 r; Junk_01_single_planks 1. 3.4 r ?.5; p_artemisia_vulgaris_0s 1.9 .4 r; p_urtica_dioica_0s -1.6 .4 r; p_arctium_lappa_0s 3.4 1.5 r
colchón y tablas | Junk_01_single_planks 0 .3 88; Junk_01_single_mattress 3.8 .4 r; Junk_01_single_carpet -2.9 .3 90; Cardboard_Pile_02 1.2 2.9 r; p_urtica_dioica_0s 2.4 .3 r; p_carduus_acanthoides_0s -1.8 2. r
frambuesas | b_rubus_idaeus_0s 0 .5 r x1; b_rubus_idaeus_1s 1. .5 r; b_rubus_idaeus_0s 2. .55 r; b_rubus_idaeus_1s 3. .5 r; b_rubus_idaeus_0s 4. .5 r; b_rubus_idaeus_0s -1. .5 r; b_rubus_idaeus_1s -2. .5 r; Bucket_02 .5 1.8 r ?.5
rosales | b_rosa_canina_0s 0 .5 r @.7; b_rosa_canina_0s 1.7 .5 r @.8; b_rosa_canina_0s -1.7 .5 r @.7; p_echium_vulgare_0s .9 1.1 r; c_achillea_millefolium_01 -.8 1.2 r
pila de ladrillos | BrickPileOld_01_Large 0 .3 0; BrickPileOld_01_Medium 2.5 .35 r; BrickPileOld_01_Small -2.4 .4 r; Bucket_01 1.4 1.8 r; p_carduus_acanthoides_0s 3.6 .5 r; p_artemisia_vulgaris_0s -3.4 .4 r
red y nasas | FishingNet_01 0 .3 r; LobsterTrapWooden_02 1.9 .3 r; LobsterTrapWooden_02 2.9 .35 r; LobsterTrapWooden_01 2.4 1.1 r; FishingBuoy_01 -1.7 .3 r; FishingBuoy_01 -2.1 .6 r; FishingRope_01 -1.6 1.1 r; Bucket_01 3.7 .4 r; Crate_01_white -2.7 .3 r
secadero | NetHanger_01_long 0 .8 90; FishingNet_02 .4 2.6 r; Crate_01_white 3.9 .7 r; Crate_01_white 4.6 .8 r ?.6; Bucket_02 -3.9 .8 r; FishingRope_01 -3. 2.3 r
# --- variedad de patio
bici | old_bike 0 .15 90; Stool_02 1.6 .2 r ?.3
retrete | Latrine_01 0 .5 0; p_urtica_dioica_0s 1.3 .3 r; p_artemisia_vulgaris_0s -1.4 .5 r; BoxWooden_01 1.2 1.1 r ?.3
semilleros | Hotbed_01_Closed 0 .5 0; Hotbed_01_Open 2.7 .5 0; Hotbed_01_Half_Open 5.4 .5 0 ?.6; WateringCan_01 1.3 2.3 r; SackUniversal_01 -1.7 .3 r ?.6
tomatera | TomatoCrop_01 0 .4 r x6; TomatoCrop_01 0 1.5 r x6; TomatoCrop_01 0 2.6 r x6 ?.7; WateringCan_01 -1. 1. r; BasketWicker_01_wood 4.4 2.3 r ?.6
pimientos | CapsicumCrop_01 0 .4 r x5; CapsicumCrop_01 0 1.6 r x5; CapsicumCrop_01 0 2.8 r x5 ?.7; Wheelbarrow_01 5. 1.2 60 ?.5
coles | CabbageCrop_01 0 .4 r x5; CabbageCrop_01 0 1.5 r x5; CabbageCrop_01 0 2.6 r x5; CabbageCrop_01 0 3.7 r x5 ?.6; Scythe_01 -1.1 .3 0 ?.4
patatal | PotatoCrop_01_Shortline 0 .5 0 x2; PotatoCrop_01_Shortline 0 1.7 0 x2; PotatoCrop_01_Shortline 0 2.9 0 x2; SackUniversal_01_Pile 4.6 1. 0 ?.6; SackUniversal_01 4.5 2.4 r ?.6
calabazas | PumpkinCrop_01 0 .6 r; PumpkinCrop_01 3. .8 r; PumpkinCrop_01 1.3 3.2 r ?.6; Cart_01 5.4 1. 20 ?.5
heno en caballetes | HaystackDryer_01 0 .3 0; HaystackDryer_01 2.7 .5 8; HaystackDryer_01 5.4 .3 -6 ?.7; HayPile_01 1.2 3.6 r @.6; RakeManure_01 -1.4 .4 0 /9 ?.6
serrar troncos | CartSawmill_01_log 0 .6 90; TableSaw_01 2.6 .5 0; WoodLog_01_A .3 2.6 86; WoodKindling_01 2.7 2.2 r; PlankPile_01_Medium -2.9 .4 90 ?.6
parrilla | SkewerGrill_01 0 0 0; TableOld_01/Table_01 2.3 .1 90; ChairOld_01 3.4 .1 270 ~9; ChairOld_02 2.3 1.6 180 ~9 ?.7; WoodKindling_Crate_01 -1.3 .3 r; Crate_Bottles_01 1. 1.2 r
colada al viento | Clothesline01 0 0 0; Clothesline01 0 1.7 0 ?.7; BasketLaundry_01 2.7 .6 r; Stool_02 -2.6 .8 r ?.5
rincón de juegos | PlaygroundSphere_01/PlaygroundClimber_01/PlaygroundSlide_01/PlaygroundSphere_USSR_01/PlaygroundSlide_USSR_01 0 0 0; BenchWooden_02_Painted/BenchStreet_02 0 3.6 180; old_bike 2.4 2.2 r ?.5
conejar grande | Hutch_02 0 .3 0; HayBale_01_square_small 3.2 .4 90; SackUniversal_01 -3.1 .3 r; WoodenBoxCluttered_04 3.3 1.4 r ?.5
rueda de repuestos | Tire_Ural4320_pile_01 0 .2 r; Tire_M998 1.5 .2 r; Tire_UAZ469_pile_01 -1.4 .2 r; Tire_BTR70 .7 1.7 r ?.6; Chock_01_red 1.5 1.2 r ?.5
taladro | BenchDrill_01_set 0 .15 0; Workbench_01 2.1 .12 0; ToolBox_01_red 0 0 9 ^; Stool_02 .2 1.5 r; Boiler_01 -1.2 .2 0 ?.4
barriles de cerveza | BeerKegMetal_01 0 .12 r x3; BeerKegMetal_01_big 0 .75 r x2; Crate_Bottles_01 -1. .15 0; Crate_01_ivory -1.7 .15 0 ?.6; SackTruck_01 2.6 .2 0 ?.6
chatarra doméstica | Boiler_01 0 .2 0; TVSet_01 1. .2 r; Freezer_01/WashingMachine_01 -1. .2 0; Heater_01_green 1.7 .25 r; Suitcase_01 .2 1.3 r; p_urtica_dioica_0s 2.3 .3 r
carretilla de leña | Cart_01 0 .3 90; WoodPile_02_end_A 1.9 .1 0; WoodKindling_Crate_01 -1.4 .2 r; Crate_Firewood_01 1.4 1.4 r ?.6
jardinera de piedra | FlowerpotStreet_01_octa_begonia_white/FlowerpotStreet_01_octa_begonia_pink/FlowerpotStreet_01_octa_Tagetes_yellow 0 .1 0; BenchWooden_02_Painted/BenchWooden_02_Worn 2.4 .15 0; Birdhouse_01 9 9 0 ?0
paraviento apilado | SnowBreaker_E_01_Stack_D 0 .5 0; SnowBreaker_E_01_Stack_D 3. .5 0 ?.7; p_artemisia_vulgaris_0s 1.6 .5 r
contador de la luz | ElectricityPole_01 0 .15 0; p_urtica_dioica_0s .7 .2 r
# --- en medio del patio
mesa de jardín C=red,white | TableRecreation_01_red 0 0 0; FlowerpotFlowers_01_begonia_white .1 0 r ^ ?.6; ChairRecreation_01_%C 0 -1.05 0 ~9; ChairRecreation_01_%C 0 1.05 180 ~9; ChairRecreation_01_%C -1.05 0 90 ~9; ChairRecreation_01_%C 1.05 0 270 ~9 ?.7; Sunshade_01_yellow/Sunshade_01_blue/Sunshade_01_rainbow 1. 1. 0 ?.65; BeerBottle_01_group -1.2 1.2 r ?.4
mesa de merienda | PicnicTable_01 0 0 0; Samovar_01 .1 .1 r ^ ?.4; BeerBottle_01_group 1.6 .6 r; BasketWicker_01 -1.5 .4 r; Bucket_01 -1.5 -.6 r ?.5
mesa vieja | TableOld_01 0 0 0; Samovar_01 .35 0 r ^; LitterInterior_USSR_01_newspaper_V1 -.3 0 r ^; ChairOld_01 -.45 -.95 0 ~8; ChairOld_01 .45 .95 180 ~8; ChairOld_02 .5 -.95 0 ~12 ?.6; ChairOld_02 -.4 .95 180 ~12 ?.5; BasketWicker_01 1.4 .2 r
tender la ropa | ClotheslinePole_01 -2.7 0 90; ClotheslinePole_01 2.7 0 270; BasketLaundry_01 .4 .7 r; Stool_01 1.1 .8 r; Bucket_02 -.5 .8 r ?.6
tendedero | ClotheslineFrame_01 0 0 0; ClotheslineFrame_01 0 1.5 0 ?.6; BasketLaundry_01 1.7 .5 r; Bucket_02 1.7 -.2 r ?.5
fuego | Fireplace_01 0 0 r; BenchWooden_03 0 1.7 180 ~6; BenchWooden_03 -1.75 0 90 ~6; WoodKindling_01 1.5 .8 r; LogChopping_01 1.7 -.4 r; WoodPile_02_end_A 2.9 .4 r ?.5; BeerBottle_01_group -1. 1.4 r ?.6; Bucket_01 1.1 -1.4 r
tumbonas C=red,blue,stripes | Lounger_01_%C 0 0 0; Lounger_01_%C 1.55 0 3; Sunshade_01_blue/Sunshade_01_yellow .77 .75 0; BoxWooden_01 -.9 .2 r; BeerBottle_01_group 0 0 r ^ ?.6; AirMattress_01_red 2.7 .2 12 ?.4
hamacas | DeckChair_01_ochre/DeckChair_01_turquoise 0 0 10; DeckChair_01_greenstripe 1.3 .1 -10; BoxWooden_01 .65 .75 r; LitterInterior_USSR_01_newspaper_V1 0 0 r ^; Bucket_02 -.9 .3 r ?.5
columpio | PlaygroundSwing_01 0 0 0; BenchWooden_03 2.2 0 270; Bucket_02 1.5 1.5 r; Bucket_01 1.8 1.9 r ?.5
pozo | Well_01/Well_02_blue/Well_02_red/Well_02_green 0 0 0; Bucket_01 1.25 .4 r; Bucket_02 1.3 -.2 r ?.5; BenchWooden_01 -1.7 0 90; WateringCan_01 .6 1.4 r; Trough_01 .2 -1.9 90 ?.35
coche averiado | S105_wreck_static 0 0 0; Tire_UAZ469_pile_01 2. .7 r; HydraulicCarJack_01 1.75 1.6 90; ToolBox_02_lightblue 1.75 -.2 r; Jerrycan_01 1.75 -1.1 r; EngineCrane_01 0 3.5 180 ?.7; Cardboard_01 -1.9 .4 90; S105_wheel_01 -1.7 1.5 r; Stool_01 -1.8 -.8 r ?.6
furgoneta varada | S1203_wreck_static 0 0 0; TireTractor_01_single -1.8 -.6 r; VehicleGarbage_01_pile_small 1.9 .8 r; BarrelMetal_01_rust 1.7 -1. r; Jerrycan_01 1.6 -.1 r; p_artemisia_vulgaris_0s -1.4 1.6 r; p_urtica_dioica_0s 1.4 2. r
todoterreno desguazado | UAZ469_wreck_rusty_static/UAZ469_wreck_blue_static 0 0 0; VehicleGarbage_01_pile_medium 2.6 .4 r; Tire_Stack_USSR_02 -1.8 .8 r; Jerrycan_01 -1.7 -.4 r; p_urtica_dioica_0s -1.5 1.8 r; p_arctium_lappa_0s 1.5 -2. r; Tire_M151A2 -2. -1.4 r ?.6
montón de arena | SandPile_01 0 0 r @.42; Wheelbarrow_01 2.5 .6 200; SackUniversal_01_Pile -2.6 1. r; Bucket_01 2.2 -.9 r; BrickPile_01_Medium -2.4 -1.1 0; Pallet_01 -3.7 -.6 0
barca en dique | BoatTrailer_01 0 0 0; Bucket_01 1.8 1. r; FishingBuoy_01 1.7 -.4 r; FishingRope_01 -1.8 .6 r; PaintCan_01 1.6 -1.3 r; Paddle_01 -1.7 -1. 8
barca vieja | BoatWreck_01 0 0 0; FishingNet_03 2.4 .5 r; LobsterTrapWooden_01 -1.5 .8 r; LobsterTrapWooden_02 -1.6 -.3 r; p_artemisia_vulgaris_0s 1. -2.2 r
caravana | Caravan_03 0 0 0; TableSmall_01_LightWood 2.3 .4 0; BeerBottle_01_group 0 0 r ^; ChairRecreation_01_white 2.3 1.35 180; ChairRecreation_01_red 2.3 -.6 0; GasTank_01_red -1.5 .6 r; GasTank_01_blue -1.5 .1 r; Bucket_02 1.6 -1.8 r
almiar | HaystackSmall_01/Haystack_01 0 0 r; RakeManure_01 2.9 .4 90; HayPile_01 .5 -3.6 r @.7 ?.6; Bucket_01 2.8 -.6 r
carro de heno | Cart_01 0 0 0; HayBale_01_square_small 1.5 .4 r; HayBale_01_square_small 1.4 -.9 r ?.6; Bucket_01 -1. .3 r
# --- granja
balas | HayBale_01_square_big_bottom 0 .4 0 x3; HayBale_01_square_big 5.6 .5 0; HayBale_01_square_big -2. .6 4 ?.7; HayBale_01 -4.1 .6 90; HayPile_01 2. 4.4 r @.8; HayBale_01_square_small -.6 4.3 r; HayBale_01_square_small .6 4.6 r ?.6
rollos | HayBale_01 0 .4 90 x3; HayBale_01 .8 2.4 90 x2; HayPile_01 -3.6 .8 r @.7; RakeManure_01 -2.2 .35 0 /9 ?.5
estercolero | ManurePile_01 0 .8 0; RakeManure_01 4.8 .9 r; Wheelbarrow_01 5.1 2.2 30; Bucket_01 -4.8 1. r; p_urtica_dioica_0s -4.7 .5 r; p_urtica_dioica_0s -5.3 1.1 r; p_urtica_dioica_0s 4.4 .4 r; p_arctium_lappa_0s -4.6 2.4 r
maquinaria | PlowWreck_01 0 .6 0; CultivatorWreck_01 2.8 .5 0; TireTractor_01_single 5. .5 0; BarrelMetal_01_rust -1.5 .5 r; Cartwheel_01 5.9 .3 0 /9 ?.6; CompressorTrailerWreck_01_Gray -4.2 .5 0 ?.45; Jerrycan_01 -1.6 1.5 r; p_urtica_dioica_0s 1.5 .4 r; p_artemisia_vulgaris_0s 4.3 2.6 r
abrevadero | Trough_01 0 .4 90; Trough_01 3.3 .4 90; WaterTank_01/WaterTank_01_v1 6.3 .5 90; Bucket_01 1.7 1.6 r; FeedRack_01 -2.9 .5 0; HayPile_01 -2.9 2.9 r @.6; MilkCan_01 1.6 .5 r ?.5
gasoil | BarrelFuel_01_closed 0 .15 r x3; BarrelFuel_01_closed_old .3 1. r x2; PalletFuel_01 -1.8 .2 0; Jerrycan_01 2.7 .2 r x2; BarrelMetal_01_blue_open 2.6 .9 r; Bucket_01 -.7 1.1 r; SignIndustrial_30x20_1_NoEntry 9 9 0 ?0
sacos y pienso | SackUniversal_01_Pile 0 .15 0; SackUniversal_01 1.6 .12 0 x2; Pallet_01 -1.6 .12 0; SackUniversal_01_Pile -1.6 1.6 0 ?.5; SackTruck_01 3.5 .15 0; Bucket_02 .9 1.8 r; BarrelMetal_01_blue_open -2.8 .2 r
cercado de carga | FeedRack_01 0 0 0; Trough_01 2.8 .2 0; HayPile_01 -2.9 .3 r @.7; HayBale_01_square_small -2.6 2.4 r; Bucket_01 2. 2.2 r
# --- industria
acopio de tubos | ConcretePipe_01_Long_Pile 0 .5 0; ConcretePipe_01_Short_Pile 6.1 .5 0; ConcretePipe_01_Short 6. 3.2 8; Pallet_01 -3.7 .6 0; ConcretePipe_01_Large -4.9 .6 90 ?.6
chapas | MetalSheetStack_mid/MetalSheetStack_low 0 .5 90; Pallet_01_Pile 5.3 .5 0; PalletJack_01 5.3 2.3 r; CableReelMetal_01 -5.7 .6 r; CableReelWooden_01 -5.6 2.9 r
paneles | ConcretePanel_01_stack 0 .5 0; ConcretePanel_01_A 4.6 .5 4; ConcretePanel_01_B 4.8 2.7 -6 ?.6; Pallet_01 -2.9 .5 0; WoodenPalletBox_01 -4.2 .5 0
bobinas | CableReelWooden_01 0 .4 r; CableReelWooden_01 1.35 .45 r; CableReelMetal_01 3.2 .5 r; CableReelWooden_Cluttered_01 -1.4 .5 r; Pallet_01 .4 2. r; Cardboard_Pile_02 2. 2.9 r
contenedores | CargoContainer_01_20ft_blue/CargoContainer_01_20ft_green 0 .5 0; CargoContainer_01_20ft_red_rusty/CargoContainer_01_20ft_olive 3. .6 0; CargoContainer_01_10ft_blue 6. .5 0 ?.7; Pallet_01_Pile -2.2 .5 0; BarrelMetal_01_blue 4.6 5. r; Junk_01_single_planks -2.6 3.1 r ?.6
muelle de carga | Pallet_01_Pile 0 .3 0 x2; PalletPile_Stacked_01 2.5 .3 0; PalletJack_01 1.2 2.1 200; WoodenPalletBox_01 -1.5 .3 0; WoodenPalletBox_01_Wood -2.8 .35 0; CrateWooden_02_1x1x2 4. .35 0; CrateWooden_02_1x1x1 5.2 .35 0; Cardboard_Pile_01 -.5 2.6 r; Cardboard_Pile_06 3.6 2. r; SackTruck_01 6.4 .3 0
residuos | ContainerMetal_01_green/ContainerMetal_01_blue 0 .4 0; ContainerMetal_01_low_grey 2.8 .4 0; GarbageStack_01_Short -3.6 .5 0; GarbageContainer_01 5.2 .4 0; Cardboard_Pile_03 2.6 4.6 r; GarbageGeneric_01_plentiful -1.8 3.2 r; Litter_01_large .6 5. r
bidones industriales | BarrelFuel_01_closed 0 .3 r x4; BarrelFuel_01_closed_old .2 1.1 r x3; BarrelMetal_01_rust 3.4 .4 r; PalletFuel_01 -2. .3 0; Jerrycan_01 2.7 1.2 r; ConeTraffic_01_red -1. 2.3 r; ConeTraffic_01_red 3.9 1.9 r
depósito | FuelTank_02_green/FuelTank_02_grey/FuelTank_02_yellow 0 .8 0; ConeTraffic_01_red -5. 1. r; ConeTraffic_01_red 5. 1. r; BarrelFuel_01_closed 5.9 1. r; Jerrycan_01 6.6 1.2 r; SandPile_01 -7.3 1. r @.3 ?.6
camión parado | Ural4320_wreck_static 0 0 0; Tire_Stack_USSR_02 -2.5 1. r; Jerrycan_01 2.4 .6 r; ToolBox_02_lightblue 2.3 -.7 r; Tire_M939A1 2.6 2.2 r ?.6; Cardboard_03 -2.4 -1. r
barras | BenchIndustrial_01 0 .15 0; AshtrayStreet_01 1.4 .15 0; BinStreet_01 1.9 .15 0; Litter_01_small .3 1. r; BenchIndustrial_01 -2.4 .15 0 ?.5
# --- monte
apeo | WoodPile_01_A 0 0 90; WoodPile_01_B 0 2.6 90; WoodPile_01_End_A 0 -2.9 90 ?.6; WoodLog_01_A 5.2 1. 20; WoodLog_01_A 5.9 -1. 76 ?.6; c_branches_debris_large_01 -5. 1. r; c_branches_debris_sparse_01 -4.6 -1.6 r; WoodKindling_01 4.3 3. r; LogChopping_01 -4.3 3. r
cebadero | FeedRack_01 0 0 0; HayPile_01 .3 2.4 r @.5; DeerSkull_01 9 9 0 ?0; LogChopping_01 -1.7 .8 r; c_branches_debris_sparse_01 1.9 -1. r
acampada C=blue,red | TentSmall_02_%C 0 0 0; TentSmall_02_blue 3.4 .8 -14 ?.6; Fireplace_01 .6 -4. r; WoodLog_01_A 9 9 0 ?0; BenchWooden_03 -1.2 -4.1 90; BenchWooden_03 .7 -5.9 0; WoodKindling_01 2.2 -3.6 r; BeerBottle_01_group -.3 -5.1 r; Bucket_01 -1.7 -2.6 r; LitterInterior_USSR_01_tincan_V2 1.5 -4.7 r; Cardboard_04 -2.3 -.6 r
descanso | ForestBench_01 0 0 0; TrashBin_01 1.9 .4 0; Litter_01_small -1.6 .5 r ?.5; MessageBoardSmall_01_pole_frame_filled_V2 -2.3 1. 0 ?.6
mirador | ForestBench_01 0 0 0; ForestBench_01 3.4 .5 -14; PicnicTable_01 -3.6 .4 10; BoardMap_01_base 6.2 1.4 -20; TrashBin_01 1.75 1.1 0; BinStreet_01 -5.6 1.2 0; Litter_01_small 1.4 -.9 r
tocón y madera | WoodPile_02_scattered 0 0 r; LogChopping_01 2.9 .7 r; c_branches_debris_large_01 .8 3. r; WoodKindling_01 -2.8 .4 r
# --- calle y plaza
marquesina | BusShed_E_01_blue/BusShed_E_01_green 0 .3 0; BinStreet_01 2.5 1. 0; MessageBoardSmall_01_pole_filled_V1/MessageBoardSmall_01_pole_filled_V5 -3.1 1. 0; Litter_01_small 1.2 2.9 r; Litter_01_long -1. 3. r ?.5
servicios públicos | PhoneBooth_E_01 0 .15 0; PostOfficeBox_01_Stand 1.6 .15 0; MessageBoard_02_filled_V1/MessageBoard_02_filled_V2 -2.4 .2 0; BinStreet_01 2.4 .2 0; FlowerpotStreet_01_octa_begonia_red -4.6 .15 0 ?.7
bancos de calle C=begonia_red,begonia_white,Tagetes_orange,Tagetes_yellow | BenchStreet_01_green/BenchStreet_01_red 0 .2 0; FlowerpotStreet_01_rect_long_%C 2.05 .2 0; FlowerpotStreet_01_rect_long_%C -2.05 .2 0; BinStreet_01 3.3 .25 0
quiosco de prensa | PosterColumn_01 0 .3 r; NewspaperStand_01 1.4 .3 0; BinStreet_01 2.1 .3 0; Litter_01_small .5 1.9 r
bancos simples | BenchStreet_02 0 .15 0; BinStreet_01 1.7 .2 0; Litter_01_small -.6 1.1 r ?.6
terraza C=red,white | TableRecreation_01_red 0 1. 0; ChairRecreation_01_%C 0 .3 0 ~8; ChairRecreation_01_%C -1.1 1.3 90 ~8; ChairRecreation_01_%C 1.1 1.3 270 ~8; Sunshade_01_rainbow/Sunshade_01_blue -.95 2.3 0; TableRecreation_01_redyellow 3.4 1. 0; ChairRecreation_01_%C 3.4 .3 0 ~8; ChairRecreation_01_%C 4.5 1.3 270 ~8; ChairRecreation_01_%C 3.4 2.4 180 ~8; FlowerpotStreet_01_octa_begonia_red -2.4 .3 0; AshtrayStreet_01 5.4 .2 0
escaparate | Crate_01_red/Crate_01_green 0 .12 0 x3; Crate_01_yellow .1 .65 0 x2; ShoppingBasket_01_pile -1. .2 0; ShoppingCart_01 -1.9 .3 0; ShoppingCart_01 -2.6 .3 0 ?.7; BinStreet_01 2.7 .2 0; FlowerpotStreet_01_octa_Tagetes_orange 4. .2 0; Cardboard_Pile_05 -1.2 1.7 r ?.4
avería en la calle | ConeTraffic_01_red -2. .4 r; ConeTraffic_01_red 2. .5 r; ConeTraffic_01_red 0 .3 r; DrainagePit_01 0 1.1 0; Cardboard_03 1.3 .9 r; ToolBox_02_lightblue -1.2 1. r; Bucket_01 -1.4 1.5 r
tumba | Grave_E_01_Covered/Grave_E_01_Covered_V1/Grave_E_01_Frame/Grave_E_01_Frame_V1 0 0 0; GraveStone_E_01_A/GraveStone_E_01_B/GraveStone_E_01_C/GraveStone_E_01_D 0 1.55 180 ?.9; FlowerpotFlowers_01_tagetes_yellow .25 -1.55 r ?.3; FlowerpotFlowers_01_begonia_red/FlowerpotFlowers_01_begonia_white 1. -.7 r ?.35
barca varada | BoatWreck_01 0 0 r; FishingNet_01 2.3 .6 r; FishingBuoy_01 1.6 -1. r; LobsterTrapWooden_01 -1.6 .5 r; Paddle_01 -1.4 -.9 r; p_fucus_fesiculosus_01 1.2 2.4 r; p_fucus_fesiculosus_02 -1.2 -2.6 r
"""


def _parse(texto=TEXTO):
    C, bad = {}, set()
    for ln in texto.strip().splitlines():
        if ln.startswith("#") or not ln.strip(): continue
        h, body = ln.split("|", 1); h = h.strip(); m = re.search(r" (\w)=(\S+)$", h); var = {m[1]: m[2].split(",")} if m else {}; name = h[:m.start()] if m else h; it = []
        for t in body.split(";"):
            p = t.split()
            if not p: continue
            fl = {}
            for a in p[4:]:
                k = a[0]; v = a[1:]; fl[k] = int(v) if k == "x" else float(v) if v else 1
            nm = [x for x in p[0].split("/")]
            for x in nm:
                for y in ([x] if "%" not in x else [x.replace("%" + k, v) for k, vs in var.items() for v in vs]):
                    if not has(y) or pf_box(y) is None: bad.add(y)
            nm = [x for x in nm if "%" in x or x not in bad]
            if not nm and not it: it = None; break             # sin su pieza principal no hay escena
            if not nm or fl.get("?") == 0: continue
            it.append((nm, float(p[1]), float(p[2]), None if p[3] == "r" else float(p[3]), fl))
        if it: C[name] = (it, {k: [v for v in vs] for k, vs in var.items()})
    return C, sorted(bad)


def pf_box(n):
    try: return box(n)
    except KeyError: return None


def todas():
    from . import espacios, patio
    return TEXTO.rstrip() + "\n" + espacios.ESCENAS.strip() + "\n" + patio.ESCENAS


COMP, FALTAN = _parse()          # con lo de los sitios públicos se completa al aplicar el entorno


def escenas(texto): return _parse(texto)[0]


# ------------------------------------------------------------------ quién vive aquí
# por oficio: (composición, dónde, probabilidad). F fachada · S costado · B trasera · A anexo · L cerca · C centro del fondo · D delante
COMUN = [("cubos", "SA", .45), ("butano", "BS", .2), ("agua de lluvia", "BSA", .25), ("cuadro", "S", .3), ("bici", "SBF", .22), ("retrete", "L", .16)]
OFICIOS = {
    "hortelano": (3.2, [("tomatera", "CL", .55), ("coles", "CL", .5), ("patatal", "CL", .4), ("calabazas", "CL", .3), ("pimientos", "CL", .3), ("semilleros", "LA", .55), ("banco sencillo", "F", .8), ("macetas", "F", .5), ("aperos", "A", .95), ("aperos", "B", .4), ("leña justa", "SB", .7), ("compost", "L", .8), ("mesa vieja", "D", .5), ("pozo", "DC", .5), ("frambuesas", "L", .7), ("setas y cestas", "BS", .5), ("tendedero", "C", .5), ("agua de lluvia", "A", .6), ("sacos y pienso", "A", .4), ("rueda vieja", "FS", .4)]),
    "mecánico": (1.3, [("rueda de repuestos", "AL", .6), ("taladro", "A", .6), ("coche averiado", "DC", .85), ("furgoneta varada", "CD", .35), ("banco de taller", "A", .9), ("ruedas", "AS", .85), ("piezas", "AB", .8), ("bidones", "AB", .7), ("todoterreno desguazado", "C", .35), ("tertulia vieja", "AB", .35), ("palés", "L", .4), ("trastero", "L", .5), ("perrera", "SA", .5), ("mesa vieja", "D", .3)]),
    "leñador": (1.8, [("serrar troncos", "LA", .75), ("carretilla de leña", "SB", .5), ("leñera", "SB", .9), ("leñera", "A", .7), ("troncos", "L", .8), ("tablones", "AS", .8), ("carpintero", "A", .7), ("tocón y madera", "C", .6), ("escalera", "BS", .4), ("perrera", "SA", .5), ("banco sencillo", "F", .6), ("mesa vieja", "D", .4), ("bidones", "A", .4)]),
    "jubilados": (2.6, [("semilleros", "L", .4), ("tomatera", "CL", .35), ("jardinera de piedra", "F", .4), ("calabazas", "C", .2), ("banco de casa", "F", .95), ("macetas", "FS", .85), ("macetas", "S", .4), ("mesa de jardín", "DC", .8), ("rosales", "L", .8), ("rosales", "L", .4), ("rueda vieja", "FS", .7), ("aperos", "A", .6), ("leña justa", "SB", .6), ("alfombras", "L", .45), ("tender la ropa", "C", .5), ("pozo", "D", .35), ("conejeras", "LA", .3)]),
    "familia": (1.6, [("parrilla", "CD", .4), ("colada al viento", "C", .4), ("rincón de juegos", "CD", .4), ("pimientos", "L", .2), ("mesa de jardín", "DC", .85), ("columpio", "CD", .65), ("tumbonas", "CD", .45), ("tender la ropa", "C", .75), ("banco de casa", "F", .55), ("perrera", "SA", .55), ("fuego", "C", .55), ("mesa de merienda", "C", .35), ("macetas", "F", .5), ("cajas", "A", .4), ("leña justa", "SB", .6), ("aperos", "A", .5), ("alfombras", "L", .3), ("hamacas", "C", .3)]),
    "de obras": (1., [("chatarra doméstica", "L", .3), ("obra", "S", .95), ("montón de arena", "DC", .8), ("palés", "L", .7), ("tablones", "SB", .7), ("pintura", "FS", .6), ("escalera", "S", .6), ("pila de ladrillos", "L", .7), ("carpintero", "A", .4), ("cajas", "A", .4), ("tertulia vieja", "B", .25), ("mesa vieja", "D", .3), ("bidones", "A", .4)]),
    "descuidada": (.6, [("chatarra doméstica", "BSL", .7), ("trastero", "L", .85), ("colchón y tablas", "L", .75), ("cacharros", "BA", .8), ("tertulia vieja", "FS", .7), ("todoterreno desguazado", "CD", .45), ("furgoneta varada", "C", .4), ("bidones", "S", .6), ("contenedor", "S", .3), ("ruedas", "A", .5), ("perrera", "A", .4), ("pila de ladrillos", "L", .5), ("colchón y tablas", "B", .3)]),
    "criador": (1.8, [("heno en caballetes", "LC", .5), ("conejar grande", "L", .45), ("patatal", "C", .3), ("gallinero", "LA", .9), ("conejeras", "LA", .85), ("heno al resguardo", "A", .8), ("sacos y pienso", "A", .7), ("lecheras", "AS", .6), ("compost", "L", .6), ("cercado de carga", "C", .5), ("carro de heno", "CD", .5), ("almiar", "C", .45), ("leñera", "BS", .5), ("banco sencillo", "F", .6), ("perrera", "SA", .6), ("abrevadero", "L", .3), ("aperos", "A", .6)]),
    "apicultor": (2.6, [("coles", "C", .3), ("semilleros", "L", .35), ("colmenas", "L", 1.), ("colmenas", "L", .5), ("macetas", "F", .7), ("banco sencillo", "F", .7), ("cajas", "A", .7), ("carpintero", "A", .6), ("rosales", "L", .7), ("aperos", "A", .6), ("mesa vieja", "DC", .6), ("leña justa", "SB", .6), ("frambuesas", "L", .5), ("agua de lluvia", "S", .5)]),
    "pescador": (1.2, [("red y nasas", "L", .95), ("secadero", "L", .8), ("barca en dique", "CD", .7), ("barca vieja", "C", .5), ("cajas", "AS", .6), ("mesa vieja", "D", .5), ("banco sencillo", "F", .7), ("leña justa", "SB", .5), ("bidones", "A", .5), ("red y nasas", "A", .5)]),
}
PESO = {"hortelano": 1.5, "mecánico": .9, "leñador": 1.1, "jubilados": 1.3, "familia": 1.6, "de obras": .6, "descuidada": .7, "criador": 1.1, "apicultor": .45, "pescador": 0.}
CERCAS = {"hortelano": "madera palos estacas tabla", "mecánico": "chapa malla tabla", "leñador": "palos madera tabla", "jubilados": "estacas ladrillo tapia madera forja", "familia": "malla estacas tabla ladrillo tapia", "de obras": "malla ladrillo chapa", "descuidada": "palos madera chapa", "criador": "madera palos malla", "apicultor": "estacas madera palos", "pescador": "madera estacas tabla"}
HIERBA = [("p_urtica_dioica_0s", 5), ("p_arctium_lappa_0s", 2), ("p_artemisia_vulgaris_0s", 2.5), ("p_carduus_acanthoides_0s", 1.5), ("c_arrhenatherum_elatius_01", 2), ("p_echium_vulgare_0s", .8), ("c_achillea_millefolium_01", 1.2)]
HIERBA = [h for h in HIERBA if has(h[0])]


class Pared(list):
    """Una pared: punto medio, rumbo hacia fuera, semilargo, normal y papel. Sabe de qué edificio es para dar con su paño real."""
    b = None; k = 0; sg = 1


def hondo(w, t):
    """Retranqueo de la pared real en los puntos t (medidos desde el punto medio, a lo largo de la pared); nan donde no la hay."""
    B = box(w.b["pf"]); c = (B[2] + B[5]) / 2 if w.k < 2 else (B[0] + B[3]) / 2; return fachada(w.b["pf"], w.k, c + w.sg * np.asarray(t, float))


def walls(b, to=None):
    """Las cuatro paredes de un edificio: punto medio, rumbo hacia fuera, semilargo y si es la que mira a «to»."""
    f = b["f"]; u = f[2:4]; w = np.array([-f[3], f[2]]); o = []
    for n, d, h in ((w, f[5], f[4]), (-w, f[5], f[4]), (u, f[4], f[5]), (-u, f[4], f[5])): q = Pared([f[:2] + n * (d + .03), bear(n), h, n]); q.b = b; q.k, q.sg = ((2, 1), (3, -1), (0, -1), (1, 1))[len(o)]; o.append(q)
    if to is not None:
        d = [q[3] @ to for q in o]; i = int(np.argmax(d)); j = int(np.argmin(d)); [q.append("F" if k == i else "B" if k == j else "S") for k, q in enumerate(o)]
    return o


def width(name):
    """Ancho aproximado que ocupa una composición a lo largo de la pared."""
    if name not in _W:
        lo, hi = 0., 0.
        for nm, u, v, dy, fl in COMP[name][0]:
            if "^" in fl: continue
            b = box(nm[0].replace("%C", next(iter(COMP[name][1].values()), [""])[0])); a = np.radians(dy or 0); w = (abs(np.cos(a)) * (b[3] - b[0]) + abs(np.sin(a)) * (b[5] - b[2])) * fl.get("@", 1); lo = min(lo, u - w / 2); hi = max(hi, u + w / 2 + (fl.get("x", 1) - 1) * w)
        _W[name] = (lo, hi)
    return _W[name]


def fila(name):
    """De dónde a dónde llega, a lo largo de la pared, la hilera principal de una composición."""
    nm, u, _, dy, fl = COMP[name][0][0]; b = box(nm[0].replace("%C", next(iter(COMP[name][1].values()), [""])[0])); a = np.radians(dy or 0); w = (abs(np.cos(a)) * (b[3] - b[0]) + abs(np.sin(a)) * (b[5] - b[2])) * fl.get("@", 1); return u - w / 2, u + w / 2 + (fl.get("x", 1) - 1) * (w + .06)


_W = {}


def on_wall(S, name, w, P, tries=9, **kw):
    """Prueba la composición contra el paño real de la pared: solo donde hay muro y va recto. La pared nunca queda tapada más allá de sus extremos."""
    lo, hi = width(name); m = max(-lo, hi); mi = kw.pop("mirror", None); mi = S.r.random() < .5 if mi is None else mi; z0, z1 = fila(name) if not mi else [-x for x in fila(name)][::-1]; free = max(w[2] + .3 - min(m, w[2]), 0); T = S.r.uniform(-free, free, 40); d = np.clip(np.linspace(-m, m, max(int(m / .2), 3))[None] + T[:, None], -w[2] + .1, w[2] - .1); D = hondo(w, d); ok = np.isfinite(D).all(1) & (T + z0 > -w[2] - .15) & (T + z1 < w[2] + .15) & (np.nan_to_num(D).max(1) - np.nan_to_num(D).min(1) < .32); R = rot(w[1])
    for t, e in list(zip(T[ok], D[ok].min(1)))[:tries]:
        n = S.comp(name, w[0] + R[:, 0] * t - w[3] * e, w[1], P, mirror=mi, salvo=w.b.get("g") if e > .02 else None, marca="pared", **kw)
        if n: return n
    return 0


def on_fence(S, name, u, tries=16, **kw):
    P, E = u["P"], u["E"]; n = len(P); L = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1); lo, hi = width(name); need = hi - lo; ok = [k for k in range(n) if L[k] > need + 1 and E[k][0] not in ("vía", "frente")] or [k for k in range(n) if L[k] > need + 1]; c = P.mean(0)
    if not ok: return 0
    p = L[ok] / L[ok].sum()
    for _ in range(tries):
        k = int(S.r.choice(ok, p=p)); a, b = P[k], P[(k + 1) % n]; v = (b - a) / L[k]; nn = np.array([-v[1], v[0]]); nn = nn if (c - a) @ nn > 0 else -nn; t = S.r.uniform(max(-lo, hi) + .3, L[k] - max(-lo, hi) - .3) if L[k] > 2 * max(-lo, hi) + .6 else L[k] / 2; m = S.comp(name, a + v * t + nn * .42, bear(nn), P, **kw)
        if m: return m
    return 0


def on_ground(S, name, u, where="C", tries=26, ang=None, **kw):
    """En suelo libre del solar, alineada con la casa. C prefiere el fondo y D la parte de la calle."""
    P = u["P"]; lo, hi = P.min(0), P.max(0); a = u["yaw"] if ang is None else ang
    for _ in range(tries):
        q = S.r.uniform(lo, hi); d = (q - u["c"]) @ u["e2"]
        if inside(P, q)[0] < 1.6 or (d < 0) != (where == "D") and S.r.random() < .85: continue
        n = S.comp(name, q, a + 90 * S.r.integers(4), P, free=True, **kw)
        if n: return n
    return 0


def weeds(S, u, k, layer="Plantas"):
    """Hierbas altas donde no llega la siega: pies de cerca, paredes traseras y rincones, en corros."""
    r = S.r; P, E = u["P"], u["E"]; nm = [h for h, _ in HIERBA]; w = np.array([h for _, h in HIERBA]); w = w * r.lognormal(0, .7, len(w)); w /= w.sum(); seg = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; v = b - a; L = np.linalg.norm(v)
        if L > 1.5: nn = np.array([-v[1], v[0]]) / L; nn = nn if (P.mean(0) - a) @ nn > 0 else -nn; seg.append((a, v / L, L, nn, .75 if E[i][0] in ("vía", "frente") else 1.2))
    for b in u["builds"]:
        for q in walls(b, -u["e2"]): t = rot(q[1])[:, 0]; seg.append((q[0] - t * q[2], t, 2 * q[2], q[3], {"F": .25, "S": .8, "B": 1.}[q[4]], q))
    for a, v, L, nn, f, *w_ in seg:
        ph = r.uniform(0, 6.28, 2); t = np.arange(.3, L - .2, .42); d = .5 + .5 * np.sin(t / 1.7 + ph[0]) * np.sin(t / 4.1 + ph[1]); t = t[r.random(len(t)) < d * f * k]; sp = r.choice(len(nm), p=w)
        en = hondo(w_[0], t - L / 2) if w_ else np.zeros(len(t)); t, en = t[np.isfinite(en)], en[np.isfinite(en)]
        for s, e_ in zip(t, en):
            if r.random() < .25: sp = r.choice(len(nm), p=w)
            o = .28 + abs(r.normal(0, .3)) - e_; S.spot(layer, nm[sp], *(a + v * s + nn * o), r.uniform(0, 360), r.uniform(.7, 1.15), P=P, skip=w_[0].b.get("g") if w_ and e_ > .02 else None)


def orchard(S, u, k):
    """Frutales en marco regular en el hueco que queda libre."""
    r = S.r; P = u["P"]; R = rot(u["yaw"]); g = r.uniform(4.4, 5.6); sp = str(r.choice([n for n in ("t_malus_domestica_2s", "t_prunus_domestica_2s") if has(n)])); lo, hi = -40, 40; o = r.uniform(0, g, 2); n = 0; Q = [(x, z) for z in np.arange(lo, hi, g) for x in np.arange(lo, hi, g)]
    for x, z in sorted(Q, key=lambda t: -t[1] + r.normal(0, 3)):
        p = u["c"] + R @ (np.array([x, z]) + o + r.normal(0, .25, 2))
        if n < k and inside(P, p)[0] > 1.5 and ((p - u["c"]) @ u["e2"] > 0 or r.random() < .25) and S.spot("Árboles", sp, *p, r.uniform(0, 360), r.uniform(.78, 1.08), P=P, m=.7) is not None: n += 1
    return n


def prep(S, u, doors=True):
    """Agrupa las paredes por papel y reserva los pasos: de la cancela a la puerta y del portón al garaje."""
    W = S.W; b0 = u["builds"][0]; H = walls(b0, -u["e2"]); by = {c: [q for q in H if q[4] == c] for c in "FSB"}; by["A"] = []; front = by["F"][0]; door = front[0] + front[3] * .4; T_ = umbral.salidas(b0)
    if not T_: f_ = np.array([*(front[0] + front[3] * .9), *rot(front[1])[:, 0], .8, .95]); S.cam.add(f_, OBJETO)          # de esta casa no se sabe dónde tiene la puerta: se supone en medio de su fachada
    if not u["pasos"]:                                         # sin cancela, la senda sale de la puerta hasta donde el patio esté libre
        t = rot(front[1])[:, 0]; x = next((x for x in (3., 2.6, 2.2, 1.8, 1.4) if not len(S.sol.hits(np.array([*(front[0] + front[3] * x), *t, 1.35, .45]), (EDIFICIO, CERCA, OBJETO, POSTE, TRONCO, ROCA)))), 1.4); u["pasos"].append((front[0] + front[3] * x, 1.8, t))
    g = max(u["pasos"], key=lambda t: t[1]); small = min(u["pasos"], key=lambda t: t[1])
    ruta = [door, small[0]]
    if T_:
        ruta = umbral.ruta(T_, front, small[0]); door = ruta[0]
        for c, p, d, w, y, e in T_:                            # el coche sale del garaje sin rozar nada
            if c == "portón" and d @ (g[0] - p) > .5 * np.linalg.norm(g[0] - p) and g[1] > 2.4: S.senda([p + d * .4, g[0]], 2.7, 2.); W.wear.append((p, g[0], 2.6))
    if doors: S.senda(ruta, 1.4); [W.wear.append((a, b, 1.3)) for a, b in zip(ruta[:-1], ruta[1:])]
    for b in u["builds"][1:]:
        Q = walls(b, -u["e2"]); big = b["pf"].startswith(("Garage", "Barn", "CowShed", "Hayloft", "Workshop", "Warehouse")) or b["pf"] == "Shed_02_big_V1"
        if big:
            q = max(Q, key=lambda t: (g[0] - t[0]) @ t[3] / max(np.linalg.norm(g[0] - t[0]), 1e-6)); V_ = [v for v in umbral.salidas(b) if v[0] == "portón"]; q = max(Q, key=lambda t: max(v[2] @ t[3] for v in V_) + .01 * ((g[0] - t[0]) @ t[3] > 0)) if V_ else q; w = 2.7 if b["type"] == "anexo" else 4.; e = q[0] + q[3] * (w + 1.6); S.path(q[0], e, w); S.path(e, g[0], w); W.wear.append((q[0], g[0], w)); Q = [t for t in Q if t is not q] if b["type"] == "anexo" else Q
        else: W.wear.append((door, b["f"][:2], 1.))
        by["A"] += Q
    return by


def run(S, u, by, L, layer="Detalle", **kw):
    """Reparte una lista (composición, dónde, probabilidad) probando los sitios en orden."""
    r, P = S.r, u["P"]; t = 0
    for name, where, p in L:
        if name not in COMP or r.random() > p * (.55 + .45 * S.W.cfg.detail): continue
        n = 0
        for w in where:
            if w in "CD": n = on_ground(S, name, u, w, layer=layer, **kw)
            elif w == "L": n = on_fence(S, name, u, layer=layer, **kw)
            elif by.get(w): n = on_wall(S, name, by[w][int(r.integers(len(by[w])))], P, layer=layer, **kw)
            if n: break
        t += n
        if not n: S.fail[name] = S.fail.get(name, 0) + 1
    return t


MENUDO = [(q, "SBAF", 1) for q in ("macetas", "banco sencillo", "setas y cestas", "leche y pan", "agua de lluvia", "butano", "cajas", "escalera", "leña justa", "bici", "carretilla de leña", "jardinera de piedra", "contador de la luz")] + [("semilleros", "L", 1), ("tomatera", "L", 1), ("coles", "L", 1), ("retrete", "L", 1)]


def top_up(S, u, by, L, goal, layer="Detalle"):
    """Completa hasta la densidad buscada con composiciones pequeñas del mismo oficio, sin repetir una más de dos veces."""
    from . import patio
    r, P, W = S.r, u["P"], S.W; L = [x for x in L if not set(x[1]) & set("CD")] + patio.menudo(W, u) + MENUDO; seen = {}
    for _ in range(30):
        if len(W.items.get(layer, [])) - u["d0"] >= goal: break
        name, where, _ = L[int(r.integers(len(L)))]
        if name not in COMP or seen.get(name, 0) >= 2: continue
        w = where[int(r.integers(len(where)))]; n = on_fence(S, name, u, 7, layer=layer) if w == "L" else on_wall(S, name, by[w][int(r.integers(len(by[w])))], P, 5, layer=layer) if by.get(w) else 0
        if n: seen[name] = seen.get(name, 0) + 1


def lot(S, u):
    """Viste un solar completo según el oficio de quien lo ocupa."""
    from . import patio
    r, W = S.r, S.W; P = u["P"]; of = S.tema = u["oficio"]; tidy, L = OFICIOS[of]; ar = area(P); by = prep(S, u); hay = patio.reparte(S, u)
    patio.fachada(S, u, by, float(np.clip((tidy - .4) / 2.6, .05, .9)))
    run(S, u, by, [(n, w, p * (.4 if hay and set(w) & set("CD") else 1.)) for n, w, p in [*L, *COMUN]])          # lo que ya tiene su rincón no se repite suelto por el patio
    if r.random() < (.3 if hay else .72): orchard(S, u, int(min(r.poisson(3.2 if of != "hortelano" else 6), ar / 85)))
    top_up(S, u, by, L, min(ar / 10., 48) * W.cfg.detail * r.uniform(.8, 1.25))
    for _ in range(r.poisson(2.2)):                            # arbustos de linde
        k = int(r.integers(len(P))); s = r.random(); q = P[k] * (1 - s) + P[(k + 1) % len(P)] * s; q = q + (P.mean(0) - q) / max(np.linalg.norm(P.mean(0) - q), 1e-6) * 1.2; S.spot("Arbustos", str(r.choice(["b_sambucus_nigra_1", "b_corylus_avellana_1", "b_rosa_canina_1s", "b_rosa_canina_0s"])), *q, r.uniform(0, 360), r.uniform(.6, 1.), P=P, m=.2)
    if of != "descuidada" and ar > 420 and r.random() < .35: shade(S, u, 1)
    weeds(S, u, float(np.clip(1.25 / tidy, .3, 1.5)))


def shade(S, u, n):
    """Árboles de sombra donde no estorban."""
    r, P = S.r, u["P"]
    for _ in range(9 * n):
        q = r.uniform(P.min(0), P.max(0))
        if n and inside(P, q)[0] > 2 and S.spot("Árboles", str(r.choice(["t_betula_pendula_2s", "t_tilia_cordata_3s", "t_sorbus_aucuparia_2s", "t_carpinus_betulus_2s"])), *q, r.uniform(0, 360), r.uniform(.7, .95), P=P, m=1.4) is not None: n -= 1


def area(P): x, z = P.T; return .5 * abs(x @ np.roll(z, 1) - z @ np.roll(x, 1))
