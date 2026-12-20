# UE 5.8 bloom reference for Mirage WR: two unlit emissive squares on black, top-down camera, 512x512,
# SCS_FINAL_COLOR_HDR, manual exposure, no AA / vignette / lens flares. Captures bloom on, bloom off, bloom on again.
# Writes <OUT>/{on,off,on2}.f32 (512*512*4 float32 RGBA) and log.txt. Nothing is saved.
import unreal, os, struct, traceback
OUT = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/')
SIZE = 512
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
MEL = unreal.MaterialEditingLibrary
LOG = open(OUT + '/log.txt', 'w')
def log(*a): s = ' '.join(str(x) for x in a); LOG.write(s + '\n'); LOG.flush(); unreal.log('BLOOMREF ' + s)
state = {'step': 0, 'wait': 0}

def pp_set(st, pairs, tag):
    for k, v in pairs:
        try: st.set_editor_property(k, v)
        except Exception as e: log(tag, k, e)
    return st

BASE = [('override_auto_exposure_method', True), ('auto_exposure_method', unreal.AutoExposureMethod.AEM_MANUAL),
        ('override_auto_exposure_apply_physical_camera_exposure', True), ('auto_exposure_apply_physical_camera_exposure', False),
        ('override_auto_exposure_bias', True), ('auto_exposure_bias', 0.0),
        ('override_vignette_intensity', True), ('vignette_intensity', 0.0),
        ('override_lens_flare_intensity', True), ('lens_flare_intensity', 0.0),
        ('override_scene_fringe_intensity', True), ('scene_fringe_intensity', 0.0),
        ('override_film_grain_intensity', True), ('film_grain_intensity', 0.0),
        ('override_tone_curve_amount', True), ('tone_curve_amount', 0.0),
        ('override_expand_gamut', True), ('expand_gamut', 0.0), ('override_blue_correction', True), ('blue_correction', 0.0),
        ('override_dynamic_global_illumination_method', True), ('dynamic_global_illumination_method', unreal.DynamicGlobalIlluminationMethod.NONE),
        ('override_reflection_method', True), ('reflection_method', unreal.ReflectionMethod.NONE)]

def setup():
    w = unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    log('blank map', w.get_name() if w else None)
    world = unreal.EditorLevelLibrary.get_editor_world()
    for a in eas.get_all_level_actors():
        log('preexisting', a.get_name(), a.get_class().get_name())
        if a.get_class().get_name() not in ('WorldSettings', 'WorldDataLayers', 'Brush'): eas.destroy_actor(a)
    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset('M_BloomRef', '/Game/BloomRefTmp', unreal.Material, unreal.MaterialFactoryNew())
    mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_UNLIT)
    p = MEL.create_material_expression(mat, unreal.MaterialExpressionVectorParameter, -300, 0)
    p.set_editor_property('parameter_name', 'Col')
    MEL.connect_material_property(p, '', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    MEL.recompile_material(mat)
    # camera at z=500 looking down, FOV 90: 1000 cm across 512 px (1.95 cm/px). Plane = 100 cm.
    for loc, scale, e in [((0, 0, 0), 0.4, 20.0), ((300, 300, 0), 0.12, 5.0)]:
        a = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(*loc))
        smc = a.static_mesh_component
        smc.set_static_mesh(unreal.load_asset('/Engine/BasicShapes/Plane'))
        a.set_actor_scale3d(unreal.Vector(scale, scale, 1))
        mid = smc.create_dynamic_material_instance(0, mat)
        mid.set_vector_parameter_value('Col', unreal.LinearColor(e, e, e, 1))
        log('patch', loc, scale * 100 / (1000 / SIZE), 'px', 'emissive', e)
    ppv = eas.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0, 0, 0))
    ppv.set_editor_property('unbound', True)
    ppv.set_editor_property('settings', pp_set(ppv.settings, BASE, 'ppv'))
    cap = eas.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(0, 0, 500), unreal.Rotator(pitch=-90, yaw=0, roll=0))
    cc = cap.capture_component2d
    rt = unreal.RenderingLibrary.create_render_target2d(world, SIZE, SIZE, unreal.TextureRenderTargetFormat.RTF_RGBA32F)
    cc.set_editor_property('texture_target', rt)
    cc.set_editor_property('capture_source', unreal.SceneCaptureSource.SCS_FINAL_COLOR_HDR)
    cc.set_editor_property('fov_angle', 90.0)
    cc.set_editor_property('capture_every_frame', False)
    flags = []
    for n in ['AntiAliasing', 'TemporalAA', 'MotionBlur', 'EyeAdaptation', 'Grain', 'Vignette', 'LensFlares', 'SceneColorFringe']:
        f = unreal.EngineShowFlagsSetting(); f.set_editor_property('show_flag_name', n); f.set_editor_property('enabled', False); flags.append(f)
    cc.set_editor_property('show_flag_settings', flags)
    cc.set_editor_property('post_process_settings', pp_set(cc.get_editor_property('post_process_settings'), BASE, 'cap'))
    state.update(world=world, cc=cc, rt=rt, ppv=ppv)

def bloom_off():
    for tgt in ('ppv', 'cc'):
        o = state[tgt]
        key = 'settings' if tgt == 'ppv' else 'post_process_settings'
        st = pp_set(o.get_editor_property(key), [('override_bloom_intensity', True), ('bloom_intensity', 0.0)], 'off')
        o.set_editor_property(key, st)

def grab(name):
    state['cc'].capture_scene()
    unreal.RenderingLibrary.export_render_target(state['world'], state['rt'], OUT, name + '.exr')
    c = unreal.RenderingLibrary.read_render_target_raw_uv(state['world'], state['rt'], 0.5, 0.5, False)
    e = unreal.RenderingLibrary.read_render_target_raw_uv(state['world'], state['rt'], 0.5, 0.56, False)
    log(name, 'centre', c.r, c.g, c.b, 'off-patch', e.r, e.g, e.b)

def finish():
    log('DONE'); unreal.unregister_slate_post_tick_callback(state['h']); LOG.close(); unreal.SystemLibrary.quit_editor()

def tick(dt):
    try:
        if state.get('warm', True):
            state['frames'] = state.get('frames', 0) + 1
            if state['frames'] % 30: return
            state['cc'].capture_scene()
            c = unreal.RenderingLibrary.read_render_target_raw_uv(state['world'], state['rt'], 0.5, 0.5, False)
            if state['frames'] % 300 == 0: log('warm', state['frames'], c.r)
            if c.r > 5 or state['frames'] > 6000:
                log('warm done', state['frames'], c.r)
                for a in eas.get_all_level_actors(): log('actor', a.get_name(), a.get_class().get_name())
                state['warm'] = False; state['wait'] = 30
            return
        if state['wait'] > 0:
            state['wait'] -= 1
            if state['wait'] % 20 == 0: state['cc'].capture_scene()   # keep the capture warm while shaders compile
            return
        s = state['step']; state['step'] += 1
        if s == 0: grab('on'); state['wait'] = 30
        elif s == 1: grab('on2'); bloom_off(); state['wait'] = 30
        elif s == 2: grab('off'); finish()
    except Exception:
        log('error', traceback.format_exc()); unreal.unregister_slate_post_tick_callback(state['h']); LOG.close(); unreal.SystemLibrary.quit_editor()

try:
    setup()
    state['h'] = unreal.register_slate_post_tick_callback(tick)
except Exception:
    log('setup error', traceback.format_exc()); LOG.close(); unreal.SystemLibrary.quit_editor()
