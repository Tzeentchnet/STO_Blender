"""3D Viewport N-Panel asset browser and import controls for Star Trek Online."""

from __future__ import annotations

import weakref

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Panel, PropertyGroup, UIList

from ..blender_io.ship_skins import KIT_SKIN_ACTIVE_KEY, kit_collection_of, kit_skin_list, vanity_shield_of
from .operators import sync_browser_list
from .preferences import draw_required_only_warning, get_addon_prefs, get_vfs


def _with_pref_default(name: str, fallback) -> dict:
    """``get`` / ``set`` of a scene option that follows the add-on preference ``name`` until it is changed.

    The scene's own value is kept in the hidden property ``<name>_own``.
    """
    own = f"{name}_own"

    def get(self):
        if self.is_property_set(own):
            return getattr(self, own)
        prefs = get_addon_prefs()
        return getattr(prefs, name) if prefs else fallback

    def set_(self, value):
        setattr(self, own, value)

    return {"get": get, "set": set_}


def _on_filter_changed(self, context) -> None:
    sync_browser_list(context)


def _on_browser_index_changed(self, context) -> None:
    scene = getattr(context, "scene", None) or self
    props = getattr(scene, "sto_importer", None)
    if props is None or props.browser_mode != "SHIP_KIT":
        return
    idx = scene.sto_browser_index
    items = scene.sto_browser_items
    if 0 <= idx < len(items) and items[idx].vfs_path:
        props.ship_prefix = items[idx].vfs_path


_ZONE_CATEGORY_ITEMS = [("ALL", "All", "All binned maps")]
_zone_category_source = None  # weak reference to the catalog the list was made from


def _zone_category_items(self, context):
    """Dynamic map categories (first folder below bin/geobin/maps/). Kept in a module list so
    Blender's enum keeps valid string references."""
    from .preferences import peek_zone_catalog

    global _zone_category_source
    catalog = peek_zone_catalog()
    if catalog is not None and (_zone_category_source is None or _zone_category_source() is not catalog):
        _zone_category_source = weakref.ref(catalog)
        del _ZONE_CATEGORY_ITEMS[1:]
        for cat in catalog.categories():
            label = cat.replace("_", " ").title()
            _ZONE_CATEGORY_ITEMS.append((cat, label, f"Maps under bin/geobin/maps/{cat}/"))
    return _ZONE_CATEGORY_ITEMS


class StoBrowserItem(PropertyGroup):
    name: StringProperty(name="Name")
    vfs_path: StringProperty(name="VFS Path")
    subtitle: StringProperty(name="Subtitle")
    anim_count: IntProperty(name="Animation Count", default=0)


class StoImporterSceneProps(PropertyGroup):
    browser_mode: EnumProperty(
        name="Mode",
        items=[
            ("RETAIL_SHIPS", "Ships", "Import assembled retail & NPC starships with exact parts and materials"),
            ("SHIP_KIT", "Ship Kits", "Browse selectable mix-and-match ship kit families"),
            ("CHARACTERS", "Characters", "Import preassembled NPCs, playable species, bridge officers, and creatures"),
            ("PROPS", "Props", "Import single props, weapons, and rigged animated props"),
            (
                "PREFABS",
                "Prefabs",
                "Import assembled Object Library prefabs (rooms, bridges, stations), with their looping "
                "animated parts",
            ),
            ("MAPS", "Maps", "Import whole maps / zones (placed static geometry from binned world cells)"),
            ("MODELS", "Models", "Browse individual .mset models in bins.hogg"),
            ("TEXTURES", "Textures", "Browse .wtex/.htex textures directly"),
            ("SKELETONS", "Skeletons", "Browse .skel armatures in data.hogg"),
            ("ANIMATIONS", "Anims", "Browse .atrk animations in data.hogg"),
        ],
        default="RETAIL_SHIPS",
        update=_on_filter_changed,
    )
    character_category: EnumProperty(
        name="Category",
        items=[
            ("ALL", "All", "All preassembled characters"),
            ("SPECIES", "Species", "Playable species and tailor presets"),
            ("BOFF", "BOFFs", "Bridge officer presets"),
            ("NPC", "NPCs", "Faction, mission, and civilian NPCs"),
            ("CREATURES", "Creatures", "Alien beasts and creatures"),
            ("OUTFITS", "Outfits", "Item and outfit overlays"),
        ],
        default="ALL",
        update=_on_filter_changed,
    )
    include_character_overlays: BoolProperty(
        name="Include Outfit/Item Overlays",
        default=False,
        update=_on_filter_changed,
    )
    include_test_characters: BoolProperty(
        name="Include Test Costumes",
        default=False,
        update=_on_filter_changed,
    )
    only_animated_characters: BoolProperty(
        name="Only Animated Characters",
        description="Show only characters with importable .Atrk animations",
        default=False,
        update=_on_filter_changed,
    )
    max_character_anims: IntProperty(
        name="Max Auto-Imported Anims",
        description="Limit auto-imported Actions per character/prop (0 = unlimited)",
        default=25,
        min=0,
        max=500,
    )
    prop_category: EnumProperty(
        name="Category",
        items=[
            ("ALL", "All", "All props, weapons, and animated objects (prefabs have their own tab)"),
            ("ANIMATED", "Animated", "Rigged & dynamic objects, drones, turrets, and FX props"),
            ("WEAPONS", "Weapons", "Hand weapons, rifles, and melee props"),
            ("ENVIRONMENT", "Environment", "Single-mesh static environment props"),
        ],
        default="ALL",
        update=_on_filter_changed,
    )
    only_animated_props: BoolProperty(
        name="Only Animated Props",
        description="Show only props with importable .Atrk animations",
        default=False,
        update=_on_filter_changed,
    )
    only_animated_prefabs: BoolProperty(
        name="Only Animated Prefabs",
        description="Show only prefabs with looping animated parts (spinning rings, swaying or pulsing parts)",
        default=False,
        update=_on_filter_changed,
    )
    import_loop_animations: BoolProperty(
        name="Looping Animations",
        description=(
            "Keyframe the looping motion of animated prefab parts and map entries (spin, sway, pulse, "
            "move). Each part gets keyframes for one cycle that repeat forever"
        ),
        default=True,
    )
    max_prefab_instances: IntProperty(
        name="Max Prefab Instances",
        description=(
            "Stop expanding an Object Library prefab after this many mesh instances (0 = unlimited). "
            "The largest prefabs expand to about 12,000; a warning is shown when one is cut short"
        ),
        default=25000,
        min=0,
        soft_max=50000,
    )
    skip_collision_meshes: BoolProperty(
        name="Skip Collision & Helper Meshes",
        description="Exclude collision proxies, Diffuse_Probes, and helper volumes in prefabs",
        default=True,
    )
    zone_category: EnumProperty(
        name="Category",
        description="Top-level map folder (planets, solar_system, sectors, ...)",
        items=_zone_category_items,
        update=_on_filter_changed,
    )
    zone_layers: EnumProperty(
        name="Layers",
        items=[
            (
                "DEFAULT",
                "Main Layers",
                "The zone's main map: its 'default' layer, or where that is empty (Genesis-built and "
                "multi-region maps), the generated or region layers that hold the map, without cutscenes",
            ),
            ("ALL", "All Layers", "Every layer, including cutscene, holoroom and event layers"),
        ],
        default="DEFAULT",
    )
    import_zone_terrain: BoolProperty(
        name="Terrain",
        description="Import the heightfield terrain of each imported layer as one mesh with its terrain materials",
        default=True,
    )
    terrain_shading: EnumProperty(
        name="Terrain Shading",
        items=[
            (
                "LAYERED",
                "Layered Materials",
                "Blend each terrain material's tiling detail and normal textures, tinted by the colour map, "
                "as the game's terrain shader does",
            ),
            ("COLOR_MAP", "Colour Map Only", "Show only the low-resolution baked colour map (lighter and faster)"),
        ],
        default="LAYERED",
    )
    terrain_lod: IntProperty(
        name="Terrain LOD",
        description="Terrain detail level: 0 = full detail, 3 = coarsest (each step halves the tile resolution)",
        default=0,
        min=0,
        max=3,
    )
    import_zone_lights: BoolProperty(
        name="Lights",
        description="Create Blender lights from the zone's point, spot and directional lights",
        default=True,
    )
    import_zone_volumes: BoolProperty(
        name="Volumes",
        description="Create box / sphere empties for the zone's water, sky fade, FX and occluder volumes. "
        "Playable-area, duel and beacon volumes go to the Gameplay collection",
        default=True,
    )
    import_zone_interactables: BoolProperty(
        name="Interactables",
        description="Create empties for doors, consoles and other interaction nodes in the Gameplay collection, "
        "and parent the models, lights and FX they own to them",
        default=True,
    )
    import_zone_fx: BoolProperty(
        name="FX Emitters",
        description="Create marker empties where the zone places FX (named after the FX)",
        default=True,
    )
    import_zone_sounds: BoolProperty(
        name="Sound Emitters",
        description="Create marker empties where the zone places sound events",
        default=True,
    )
    hide_technical_volumes: BoolProperty(
        name="Hide Technical Volumes",
        description="Hide occluder, sound-exclusion, terrain-filter, debris-exclusion and generator volumes "
        "in the viewport (they are still imported)",
        default=True,
    )
    max_zone_objects: IntProperty(
        name="Max Objects",
        description="Limit the number of placed objects (0 = all). Useful for a quick preview of large maps",
        default=0,
        min=0,
    )
    model_category: EnumProperty(
        name="Category",
        items=[
            ("SHIPS", "Ships", "Starship hulls, saucers, nacelles, pylons"),
            ("CHARACTERS", "Characters", "Character heads, torsos, limbs, outfits"),
            ("WEAPONS", "Weapons", "Hand weapons, rifles, melee"),
            ("PROPS", "Props", "Non-map props and objects"),
            ("ALL", "All", "All .mset models"),
        ],
        default="SHIPS",
        update=_on_filter_changed,
    )
    search_query: StringProperty(
        name="Search",
        description="Filter assets by name or path substring (e.g. Odyssey, Sovereign, Constitution, Fe5)",
        default="",
        update=_on_filter_changed,
    )
    ship_prefix: StringProperty(
        name="Ship Prefix",
        description="Ship kit to assemble: a kit id from the browser (e.g. ship_fc5fxhe) or a ship prefix (e.g. Ship_Fed_Fe5), which picks that prefix's largest kit",
        default="Ship_Fed_Fe5",
    )
    lod_index: IntProperty(name="LOD", default=0, min=0, max=4)
    import_scale_own: FloatProperty(default=0.3048, min=0.0001, max=100.0, options={"HIDDEN"})
    import_scale: FloatProperty(
        name="Scale",
        description="Blender units per game unit (foot). Starts at the value in the add-on preferences",
        min=0.0001,
        max=100.0,
        **_with_pref_default("import_scale", 0.3048),
    )
    import_materials: BoolProperty(name="Materials & Textures", default=True)
    import_normals: BoolProperty(name="Custom Normals", default=True)
    import_uvs: BoolProperty(name="UV Maps", default=True)
    import_vertex_colors: BoolProperty(name="Vertex Colors", default=True)
    import_weights: BoolProperty(name="Bone Weights", default=True)
    prefer_htex_own: BoolProperty(default=True, options={"HIDDEN"})
    prefer_htex: BoolProperty(
        name="Prefer High-Res (.htex)",
        description="Use the .htex version of a texture when there is one. Starts at the value in the add-on preferences",
        **_with_pref_default("prefer_htex", True),
    )
    game_shader_graphs: BoolProperty(
        name="Game Shader Graphs",
        description=(
            "Build each material from the game's own shader template and material values "
            "(Materials.Bin). Off: a simplified Principled BSDF wired from the texture channels"
        ),
        default=True,
    )
    refraction: BoolProperty(
        name="Refraction",
        description=(
            "See-through surfaces that show what is behind them (crystal shells, glass) use a "
            "Refraction BSDF that shifts the view through the facets, like the game. These materials "
            "become Dithered and the scene's EEVEE ray tracing is turned on; without ray tracing they "
            "look worse than the default. Needs Game Shader Graphs"
        ),
        default=False,
    )
    pack_textures_own: BoolProperty(default=True, options={"HIDDEN"})
    pack_textures: BoolProperty(
        name="Pack Textures (.blend)",
        description="Store generated textures inside the .blend. Starts at the value in the add-on preferences",
        **_with_pref_default("pack_textures", True),
    )
    include_winpods: BoolProperty(name="Include Windows/Winpods", default=True)
    include_decals: BoolProperty(name="Include Decals/Nameplates", default=False)
    include_npc_ships: BoolProperty(
        name="Include NPC/Mission Ships",
        default=True,
        update=_on_filter_changed,
    )
    only_animated_ships: BoolProperty(
        name="Only Animated Ships",
        description="Show only ships that have custom .Atrk animations",
        default=False,
        update=_on_filter_changed,
    )
    hide_alternate_variants: BoolProperty(
        name="Hide Alternate Kit Variants",
        description="Show one variant per slot in the viewport and hide alternate mix-and-match parts",
        default=True,
    )
    skip_hidden_meshes: BoolProperty(
        name="Skip Hidden Proxy Meshes",
        description="Exclude internal *_HIDDEN helper meshes when importing models",
        default=True,
    )
    import_skeleton: BoolProperty(name="Attach Matching Skeleton", default=True)
    import_animations: BoolProperty(
        name="Import Animations (Actions)",
        description="Import matching .Atrk animations as Blender Actions onto the attached Armature",
        default=True,
    )


class STO_UL_browser_list(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
        mode = context.scene.sto_importer.browser_mode
        if mode == "RETAIL_SHIPS":
            ic = "OUTLINER_OB_MESH"
        elif mode == "SHIP_KIT":
            ic = "OUTLINER_COLLECTION"
        elif mode == "CHARACTERS":
            ic = "OUTLINER_OB_ARMATURE"
        elif mode == "PROPS":
            ic = "OUTLINER_COLLECTION"
        elif mode == "PREFABS":
            ic = "OUTLINER_OB_GROUP_INSTANCE"
        elif mode == "MAPS":
            ic = "WORLD"
        elif mode == "MODELS":
            ic = "MESH_DATA"
        elif mode == "TEXTURES":
            ic = "TEXTURE"
        elif mode == "ANIMATIONS":
            ic = "ACTION"
        else:
            ic = "ARMATURE_DATA"
        if mode in ("RETAIL_SHIPS", "SHIP_KIT", "CHARACTERS", "PROPS", "PREFABS") and getattr(item, "anim_count", 0) > 0:
            row = layout.row(align=True)
            row.label(text=item.name, icon=ic)
            badge = row.row(align=True)
            badge.alignment = "RIGHT"
            badge.label(text=str(item.anim_count), icon="ACTION")
        else:
            layout.label(text=item.name, icon=ic)


class STO_PT_main_panel(Panel):
    bl_label = "Star Trek Online Importer"
    bl_idname = "STO_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "STO Importer"

    def draw(self, context) -> None:
        layout = self.layout
        scene = context.scene
        props = scene.sto_importer
        vfs = get_vfs()

        # Archive status header
        box = layout.box()
        row = box.row(align=True)
        row.operator("sto.refresh_index", text="Refresh Index", icon="FILE_REFRESH")
        row.operator("sto.autodetect_piggs", text="Auto-Detect", icon="VIEWZOOM")
        if vfs is not None:
            box.label(
                text=f"{len(vfs.mset_paths):,} models | {len(vfs.texture_paths):,} tex | "
                     f"{len(vfs.skel_paths):,} skels | {len(vfs.atrk_paths):,} anims",
                icon="CHECKMARK",
            )
        else:
            box.label(text="STO piggs folder not found (check Preferences)", icon="ERROR")

        # Mode selector (two clean rows)
        mode_col = layout.column(align=True)
        row1 = mode_col.row(align=True)
        for val in ("RETAIL_SHIPS", "SHIP_KIT", "CHARACTERS", "PROPS", "PREFABS"):
            row1.prop_enum(props, "browser_mode", val)
        row2 = mode_col.row(align=True)
        for val in ("MAPS", "MODELS", "TEXTURES", "SKELETONS", "ANIMATIONS"):
            row2.prop_enum(props, "browser_mode", val)

        # Mode-specific filters above the shared browser list
        if props.browser_mode == "RETAIL_SHIPS":
            layout.prop(props, "include_npc_ships")
            layout.prop(props, "only_animated_ships")
        elif props.browser_mode == "SHIP_KIT":
            layout.prop(props, "only_animated_ships")
        elif props.browser_mode == "CHARACTERS":
            layout.prop(props, "character_category")
            filter_row = layout.row(align=True)
            filter_row.prop(props, "only_animated_characters")
            filter_row.prop(props, "include_character_overlays", text="Overlays")
            filter_row.prop(props, "include_test_characters", text="Test")
        elif props.browser_mode == "PROPS":
            layout.prop(props, "prop_category")
            layout.prop(props, "only_animated_props")
        elif props.browser_mode == "PREFABS":
            layout.prop(props, "only_animated_prefabs")
        elif props.browser_mode == "MAPS":
            layout.prop(props, "zone_category")
        elif props.browser_mode == "MODELS":
            layout.prop(props, "model_category")

        layout.prop(props, "search_query", icon="VIEWZOOM", text="")
        layout.template_list(
            "STO_UL_browser_list",
            "",
            scene,
            "sto_browser_items",
            scene,
            "sto_browser_index",
            rows=8,
        )

        idx = scene.sto_browser_index
        items = scene.sto_browser_items
        if vfs is not None and len(items) == 0 and not props.search_query:
            layout.operator("sto.refresh_index", text="Load Asset List", icon="FILE_REFRESH")

        if len(items):
            layout.label(text=f"{len(items):,} item{'s' if len(items) != 1 else ''}")
        if 0 <= idx < len(items):
            info_text = items[idx].subtitle or items[idx].vfs_path
            if info_text:
                layout.label(text=info_text, icon="FILE")

        if props.browser_mode == "RETAIL_SHIPS":
            ship_box = layout.box()
            ship_box.label(text="Assembled Ship Options", icon="OUTLINER_OB_MESH")
            ship_box.prop(props, "include_winpods")
            ship_box.prop(props, "include_decals")
            ship_box.prop(props, "import_skeleton")
            anim_row = ship_box.row()
            anim_row.enabled = props.import_skeleton
            anim_row.prop(props, "import_animations")
            ship_box.operator("sto.import_retail_ship", text="Import Assembled Ship", icon="IMPORT")
        elif props.browser_mode == "SHIP_KIT":
            sk_box = layout.box()
            sk_box.label(text="Ship Kit Assembler", icon="OUTLINER_COLLECTION")
            sk_box.prop(props, "ship_prefix")
            sk_box.prop(props, "hide_alternate_variants")
            sk_box.prop(props, "include_decals")
            sk_box.prop(props, "import_skeleton")
            anim_row = sk_box.row()
            anim_row.enabled = props.import_skeleton
            anim_row.prop(props, "import_animations")
            op = sk_box.operator("sto.import_ship_kit", text="Assemble Ship Kit", icon="IMPORT")
            op.ship_prefix = props.ship_prefix
        elif props.browser_mode == "CHARACTERS":
            ch_box = layout.box()
            ch_box.label(text="Assembled Character Options", icon="OUTLINER_OB_ARMATURE")
            ch_box.prop(props, "import_skeleton")
            anim_row = ch_box.row()
            anim_row.enabled = props.import_skeleton
            anim_row.prop(props, "import_animations")
            cap_row = ch_box.row()
            cap_row.enabled = props.import_skeleton and props.import_animations
            cap_row.prop(props, "max_character_anims")
            ch_box.operator("sto.import_character", text="Import Assembled Character", icon="IMPORT")
        elif props.browser_mode == "PROPS":
            pr_box = layout.box()
            pr_box.label(text="Prop & Prefab Options", icon="OUTLINER_COLLECTION")
            pr_box.prop(props, "skip_collision_meshes")
            pr_box.prop(props, "max_prefab_instances")
            pr_box.prop(props, "import_skeleton")
            anim_row = pr_box.row()
            anim_row.enabled = props.import_skeleton
            anim_row.prop(props, "import_animations")
            cap_row = pr_box.row()
            cap_row.enabled = props.import_skeleton and props.import_animations
            cap_row.prop(props, "max_character_anims")
            pr_box.operator("sto.import_prop", text="Import Prop", icon="IMPORT")
        elif props.browser_mode == "PREFABS":
            pf_box = layout.box()
            pf_box.label(text="Prefab Options", icon="OUTLINER_OB_GROUP_INSTANCE")
            pf_box.prop(props, "import_loop_animations")
            pf_box.prop(props, "skip_collision_meshes")
            pf_box.prop(props, "max_prefab_instances")
            pf_box.operator("sto.import_prop", text="Import Prefab", icon="IMPORT")
        elif props.browser_mode == "MAPS":
            draw_required_only_warning(layout)
            zn_box = layout.box()
            zn_box.label(text="Map / Zone Options", icon="WORLD")
            zn_box.prop(props, "zone_layers")
            col = zn_box.column(heading="Include", align=True)
            col.prop(props, "import_zone_terrain")
            col.prop(props, "import_zone_lights")
            col.prop(props, "import_zone_volumes")
            col.prop(props, "import_zone_interactables")
            col.prop(props, "import_zone_fx")
            col.prop(props, "import_zone_sounds")
            col.prop(props, "import_loop_animations")
            hide_row = zn_box.row()
            hide_row.enabled = props.import_zone_volumes
            hide_row.prop(props, "hide_technical_volumes")
            terr_row = zn_box.row()
            terr_row.enabled = props.import_zone_terrain
            terr_row.prop(props, "terrain_lod")
            shade_row = zn_box.row()
            shade_row.enabled = props.import_zone_terrain and props.import_materials
            shade_row.prop(props, "terrain_shading", text="Shading")
            zn_box.prop(props, "max_zone_objects")
            zn_box.operator("sto.import_zone", text="Import Map", icon="IMPORT")
        elif props.browser_mode == "MODELS":
            layout.operator("sto.import_mset_vfs", text="Import Selected Model", icon="IMPORT")
        elif props.browser_mode == "TEXTURES":
            layout.operator("sto.import_texture_vfs", text="Import Texture (In-Memory)", icon="IMAGE_DATA")
        elif props.browser_mode == "SKELETONS":
            layout.operator("sto.import_skel_vfs", text="Import Skeleton", icon="ARMATURE_DATA")
        elif props.browser_mode == "ANIMATIONS":
            layout.operator("sto.import_atrk_vfs", text="Import Animation as Action", icon="ACTION")

        # Import options
        opt_box = layout.box()
        opt_box.label(text="Import Options", icon="PREFERENCES")
        col = opt_box.column(align=True)
        col.prop(props, "import_scale")
        col.prop(props, "lod_index")
        col.prop(props, "import_materials")
        col.prop(props, "game_shader_graphs")
        sub = col.row()
        sub.active = props.game_shader_graphs
        sub.prop(props, "refraction")
        col.prop(props, "prefer_htex")
        col.prop(props, "pack_textures")
        col.prop(props, "skip_hidden_meshes")
        col.prop(props, "import_normals")
        col.prop(props, "import_uvs")
        col.prop(props, "import_vertex_colors")
        col.prop(props, "import_weights")


class STO_PT_ship_skin(Panel):
    """Skins of the selected assembled ship or ship kit (shown once a part of one is active)."""

    bl_label = "Ship Skin"
    bl_idname = "STO_PT_ship_skin"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "STO Importer"

    @classmethod
    def poll(cls, context):
        return kit_collection_of(context.active_object) is not None

    def draw(self, context) -> None:
        layout = self.layout
        col = kit_collection_of(context.active_object)
        skins = kit_skin_list(col)
        cur = col.get(KIT_SKIN_ACTIVE_KEY, skins[0][0] if skins else "")
        label = next((lbl for k, lbl, _d in skins if k == cur), cur or "Default")
        layout.label(text=col.name, icon="OUTLINER_COLLECTION")
        row = layout.row(align=True)
        row.operator("sto.cycle_ship_skin", text="", icon="TRIA_LEFT").step = -1
        row.operator_menu_enum("sto.set_ship_skin", "skin", text=label, icon="MATERIAL")
        row.operator("sto.cycle_ship_skin", text="", icon="TRIA_RIGHT").step = 1
        presets = sum(1 for k, _l, _d in skins if k.startswith("preset:"))
        layout.label(text=f"{len(skins)} skins ({presets} presets, {len(skins) - presets} hull materials)", icon="INFO")

        layout.separator()
        layout.label(text="Vanity Shield", icon="MATSHADERBALL")
        vanity = vanity_shield_of(col)
        row = layout.row(align=True)
        row.operator("sto.cycle_vanity_shield", text="", icon="TRIA_LEFT").step = -1
        row.operator("sto.set_vanity_shield", text=vanity.get("label", vanity["material"]) if vanity else "None")
        row.operator("sto.cycle_vanity_shield", text="", icon="TRIA_RIGHT").step = 1
        if vanity:
            clear = row.row(align=True)
            clear.operator_context = "EXEC_DEFAULT"  # take it off directly, without the search popup
            clear.operator("sto.set_vanity_shield", text="", icon="X").shield = "NONE"
        layout.operator("sto.export_vanity_preview", text="Export Vanity Shield Preview...", icon="RENDER_STILL")


_CLASSES = (
    StoBrowserItem,
    StoImporterSceneProps,
    STO_UL_browser_list,
    STO_PT_main_panel,
    STO_PT_ship_skin,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.sto_importer = PointerProperty(type=StoImporterSceneProps)
    bpy.types.Scene.sto_browser_items = CollectionProperty(type=StoBrowserItem)
    bpy.types.Scene.sto_browser_index = IntProperty(
        name="Selected Asset Index",
        default=-1,
        update=_on_browser_index_changed,
    )


def unregister() -> None:
    del bpy.types.Scene.sto_browser_index
    del bpy.types.Scene.sto_browser_items
    del bpy.types.Scene.sto_importer
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
