"""Run in Blender to prepare ONLY the chosen full-scene beam mask for rendering.

Changes scene settings in memory; does not save the blend or start a render.
"""
import bpy
import re


def class_id(material):
    if material is None:
        return None
    if 'class_id' in material:
        return int(material['class_id'])
    match = re.fullmatch(r'(?:BeamMask_)?class_(\d+)(?:\.\d+)?', material.name)
    return int(match.group(1)) if match else None


def prepare(objects=None):
    if objects is None:
        candidates = [o for o in bpy.context.scene.objects if o.type == 'MESH' and
                      o.material_slots and all(class_id(s.material) is not None for s in o.material_slots)]
        selected = [o for o in candidates if o.select_get()]
        objects = selected or candidates
        if not selected and len(objects) != 1:
            raise RuntimeError('Select the full-scene beam mask to render; multiple/no candidates found.')
    if not objects or any(o.type != 'MESH' for o in objects):
        raise RuntimeError('A full-scene segmented mesh is required.')
    if not all(class_id(s.material) is not None for o in objects for s in o.material_slots):
        raise RuntimeError('Unknown class materials; use the segmented full-scene model.')
    scene = bpy.context.scene
    disabled = []
    for obj in scene.objects:
        if obj.type in {'MESH','CURVE','SURFACE','FONT','META','VOLUME','POINTCLOUD'}:
            obj.hide_render = obj not in objects
            if obj.hide_render:
                disabled.append(obj.name)
    materials = {}
    for obj in objects:
        for slot in obj.material_slots:
            cls = class_id(slot.material)
            if cls not in materials:
                mat = bpy.data.materials.new('BeamMask_class_%d' % cls)
                mat['class_id'] = cls
                mat.use_nodes = True
                mat.node_tree.nodes.clear()
                output = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
                emission = mat.node_tree.nodes.new('ShaderNodeEmission')
                value = 1.0 if cls == 1 else 0.0
                emission.inputs['Color'].default_value = (value,value,value,1)
                emission.inputs['Strength'].default_value = 1
                mat.node_tree.links.new(emission.outputs[0],output.inputs['Surface'])
                mat.diffuse_color = (value,value,value,1)
                materials[cls] = mat
            slot.material = materials[cls]
    world = bpy.data.worlds.new('BeamMaskBlackWorld')
    world.use_nodes = True
    world.node_tree.nodes.clear()
    background = world.node_tree.nodes.new('ShaderNodeBackground')
    output = world.node_tree.nodes.new('ShaderNodeOutputWorld')
    background.inputs['Color'].default_value = (0,0,0,1)
    background.inputs['Strength'].default_value = 0
    world.node_tree.links.new(background.outputs[0], output.inputs['Surface'])
    scene.world = world
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.render.film_transparent = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.use_border = False
    if hasattr(scene.render,'use_motion_blur'):
        scene.render.use_motion_blur = False
    scene.cycles.use_denoising = False
    if hasattr(scene.cycles,'use_motion_blur'):
        scene.cycles.use_motion_blur = False
    for obj in scene.objects:
        if obj.type == 'CAMERA':
            obj.data.dof.use_dof = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'BW'
    scene.render.image_settings.color_depth = '8'
    print('MASK_SETUP', [o.name for o in objects], 'disabled overlapping/other geometry:', disabled)
    return objects


if __name__ == '__main__':
    prepare()
