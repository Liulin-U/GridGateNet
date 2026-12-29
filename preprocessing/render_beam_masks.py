"""Headless CSV replay. Never saves .blend; output must be a NEW folder.

blender -b scene.blend --python render_beam_masks.py -- --poses poses.csv --output new_folder
Defaults to THREE smoke-test frames. --limit 0 renders all selected poses.
"""
import argparse
import bpy
import csv
import json
import runpy
import sys
from pathlib import Path
from mathutils import Matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--poses',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mask-obj',type=Path)
    parser.add_argument('--limit',type=int,default=3)
    parser.add_argument('--names',help='Comma-separated existing image_name entries')
    parser.add_argument('--device',choices=['CPU','CUDA'],default='CPU')
    parser.add_argument('--width',type=int,default=1920)
    parser.add_argument('--height',type=int,default=1080)
    parser.add_argument('--lens',type=float,default=12.0)
    parser.add_argument('--sensor-width',type=float,default=17.3)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    with args.poses.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream); fields=reader.fieldnames; rows=list(reader)
    if args.limit < 0:
        raise ValueError('limit must be >= 0')
    if args.names:
        wanted=set(args.names.split(',')); rows=[r for r in rows if r['image_name'] in wanted]
        if {r['image_name'] for r in rows} != wanted:
            raise ValueError('Some requested names are missing from CSV')
    if args.limit:
        rows=rows[:args.limit]
    if not rows or len({r['image_name'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate pose entries')
    for row in rows:
        name=row['image_name']
        if Path(name).name != name or not name.lower().endswith('.png'):
            raise ValueError('Unsafe/non-PNG filename in CSV')
    objects=None
    here=Path(__file__).resolve().parent
    if args.mask_obj:
        module=runpy.run_path(str(here/'blender_import_mask.py'))
        bpy.utils.register_class(module['IMPORT_OT_beam_mask'])
        before=set(bpy.data.objects)
        status=bpy.ops.import_scene.beam_mask_world('EXEC_DEFAULT',filepath=str(args.mask_obj.resolve()))
        if status != {'FINISHED'}:raise RuntimeError('Mask import failed')
        objects=[o for o in bpy.data.objects if o not in before and o.type=='MESH']
    runpy.run_path(str(here/'blender_prepare_mask_render.py'))['prepare'](objects)
    scene=bpy.context.scene
    scene.render.engine='CYCLES'
    scene.cycles.samples=1
    scene.cycles.use_adaptive_sampling=False
    scene.cycles.device='CPU'
    if args.device=='CUDA':
        prefs=bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type='CUDA';prefs.get_devices()
        enabled=False
        for device in prefs.devices:
            device.use=device.type=='CUDA'
            enabled=enabled or device.use
        if not enabled:raise RuntimeError('No CUDA device available')
        scene.cycles.device='GPU'
    scene.render.resolution_x=args.width;scene.render.resolution_y=args.height
    scene.render.resolution_percentage=100
    scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1
    camera=bpy.data.objects.new('BeamMaskReplayCamera',bpy.data.cameras.new('BeamMaskReplayCamera'))
    scene.collection.objects.link(camera);scene.camera=camera
    camera.data.type='PERSP';camera.data.lens=args.lens
    camera.data.sensor_width=args.sensor_width;camera.data.sensor_fit='HORIZONTAL'
    camera.data.clip_start=0.01;camera.data.clip_end=10000
    args.output.mkdir(parents=True,exist_ok=False)
    metadata=dict(blend=bpy.data.filepath,source_csv=str(args.poses),mask_obj=str(args.mask_obj),
                  resolution=[args.width,args.height],lens=args.lens,sensor_width=args.sensor_width,
                  sensor_fit='HORIZONTAL',pixel_aspect=[1,1],camera_shift=[0,0],dof=False,
                  samples=1,device=args.device,view_transform='Standard',limit=args.limit,
                  note='Defaults match this project. PNG may contain AA boundary values; threshold at 127 for binary use.')
    (args.output/'render_settings.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    with (args.output/'camera_poses.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            scene.frame_set(int(row['frame']))
            camera.matrix_world=Matrix([[float(row['m%d%d'%(i,j)]) for j in range(4)] for i in range(4)])
            bpy.context.view_layer.update()
            scene.render.filepath=str(args.output/row['image_name'])
            bpy.ops.render.render(write_still=True)
            writer.writerow(row);stream.flush()
            print('MASK_SAVED',row['image_name'],flush=True)


if __name__=='__main__':
    main()
