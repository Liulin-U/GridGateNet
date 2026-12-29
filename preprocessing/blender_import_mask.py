"""Run in the ORIGINAL Blender scene. Select beam_mask_scene.obj in the dialog."""
import bpy
import re
from pathlib import Path
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper


class IMPORT_OT_beam_mask(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.beam_mask_world"
    bl_label = "Import aligned beam_mask_scene.obj"
    filename_ext = ".obj"
    filter_glob: StringProperty(default="beam_mask_scene.obj", options={"HIDDEN"})

    def execute(self, context):
        path = Path(self.filepath)
        if path.name != "beam_mask_scene.obj":
            self.report({"ERROR"}, "Select the generated beam_mask_scene.obj")
            return {"CANCELLED"}
        if not path.with_suffix(".mtl").is_file():
            self.report({"ERROR"}, "Matching MTL is missing")
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            self.report({"ERROR"}, "Switch to Object Mode first")
            return {"CANCELLED"}
        before = set(bpy.data.objects)
        previous_selection = list(context.selected_objects)
        active = context.view_layer.objects.active
        kwargs = dict(filepath=str(path), forward_axis="Y", up_axis="Z",
                      global_scale=1.0, use_split_objects=False, use_split_groups=False)
        if "mtl_name_collision_mode" in bpy.ops.wm.obj_import.get_rna_type().properties.keys():
            kwargs["mtl_name_collision_mode"] = "MAKE_UNIQUE"
        bpy.ops.wm.obj_import(**kwargs)
        objects = set(bpy.data.objects) - before
        collection = bpy.data.collections.new("BeamMaskScene")
        context.scene.collection.children.link(collection)
        for obj in objects:
            for owner in list(obj.users_collection):
                owner.objects.unlink(obj)
            collection.objects.link(obj)
            obj["beam_mask_import"] = True
            obj["segmentation_source"] = str(path)
            obj.hide_render = True  # Avoid changing existing RGB renders.
            if obj.type != "MESH":
                continue
            for slot in obj.material_slots:
                match = re.fullmatch(r"class_(\d+)(?:\.\d+)?", slot.material.name)
                if not match:
                    raise RuntimeError("Unexpected imported class material: " + slot.material.name)
                cls = int(match.group(1))
                material = bpy.data.materials.new("BeamMask_class_%d" % cls)
                material.use_nodes = True
                material.node_tree.nodes.clear()
                output = material.node_tree.nodes.new("ShaderNodeOutputMaterial")
                emission = material.node_tree.nodes.new("ShaderNodeEmission")
                value = 1.0 if cls == 1 else 0.0
                emission.inputs["Color"].default_value = (value, value, value, 1)
                emission.inputs["Strength"].default_value = 1
                material.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])
                material.diffuse_color = (value, value, value, 1)
                material["class_id"] = cls
                slot.material = material
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in previous_selection:
            obj.select_set(True)
        context.view_layer.objects.active = active
        self.report({"INFO"}, "Imported in world coordinates; render disabled. Check alignment before mask rendering.")
        return {"FINISHED"}


if __name__ == "__main__":
    previous = getattr(bpy.types, "IMPORT_OT_beam_mask", None)
    if previous:
        bpy.utils.unregister_class(previous)
    bpy.utils.register_class(IMPORT_OT_beam_mask)
    bpy.ops.import_scene.beam_mask_world("INVOKE_DEFAULT")
