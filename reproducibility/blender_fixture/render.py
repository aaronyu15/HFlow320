"""Original procedural articulated fixture. Run from factory startup without loading any asset file."""
import bpy, sys, math, json, pathlib, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

out=pathlib.Path(sys.argv[sys.argv.index('--')+1])
out.mkdir(parents=True,exist_ok=True)
s=bpy.context.scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
char=[]
bpy.ops.object.camera_add()
cam=bpy.context.object;s.camera=cam
cam.data.lens=48
cam.data.sensor_fit='HORIZONTAL'
cam.data.sensor_width=36
s.render.resolution_x=s.render.resolution_y=N=320
s.render.resolution_percentage=100
s.render.image_settings.file_format='OPEN_EXR'
s.render.image_settings.color_depth='32'
s.render.image_settings.color_mode='RGB'
s.render.film_transparent=False
s.render.threads_mode='FIXED';s.render.threads=2
s.render.engine='CYCLES';s.cycles.device='CPU'
s.cycles.samples=1;s.cycles.use_denoising=False;s.cycles.seed=22
s.view_settings.view_transform='Standard'
s.world.use_nodes=True
s.world.node_tree.nodes.get('Background').inputs[0].default_value=(.045,.045,.045,1)
def mat(name,color):
 m=bpy.data.materials.new(name);m.use_nodes=True
 ns=m.node_tree.nodes;ns.clear()
 e=ns.new('ShaderNodeEmission');e.inputs[0].default_value=(*color,1)
 m.node_tree.links.new(e.outputs[0],ns.new('ShaderNodeOutputMaterial').inputs[0])
 return m
# All geometry and colors are original fixtures constructed here.
palette={k:mat(k,v) for k,v in {
 'skin':(.57,.23,.08),'hair':(.08,.026,.014),'collar':(.76,.66,.13),
 'shirt':(.055,.25,.44),'sleeve':(.10,.43,.47),'cuff':(.65,.56,.10),
 'pants':(.053,.078,.16),'boot':(.42,.085,.055),'eye':(.025,.036,.055)}.items()}
def ellipsoid(name,col):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8)
 o=bpy.context.object;o.name=name;o.data.materials.append(palette[col]);char.append(o);return o
body=ellipsoid('Torso','shirt'); waist=ellipsoid('Pelvis','pants')
head=ellipsoid('Head','skin'); hair=ellipsoid('Hair cap','hair')
neck=ellipsoid('Neck','collar'); nose=ellipsoid('Nose','skin')
eyes=[ellipsoid('Eye '+str(i),'eye') for i in range(2)]
pieces=[[ellipsoid(n+str(i),col) for n,col in [
 ('Upper arm','sleeve'),('Forearm','shirt'),('Wristband','cuff'),
 ('Hand','skin'),('Thigh','pants'),('Calf','pants'),('Shoe','boot')]]
 for i in range(2)]
def fixed(o,p,sz):
 o.location=p;o.scale=sz
def link(o,a,b,r):
 delta=b-a;o.location=(a+b)/2
 o.rotation_mode='QUATERNION';o.rotation_quaternion=delta.to_track_quat('Z','Y')
 o.scale=(r,r,delta.length*.58)
bpy.ops.mesh.primitive_cube_add(size=1)
occ=bpy.context.object;occ.name='ForegroundOccluder';occ.location=(.15,-.42,.99);occ.scale=(.30,.13,.69)
occ.data.materials.append(mat('OccGray',(.22,.22,.22)))
def pose(t,motion):
 speed,hz,phase=((.48,1.6,0),(-.36,1.15,.30),(.30,2.1,-.20))[motion]
 a=2*math.pi*hz*t+phase
 root=Vector((speed*t,.09*math.sin(2*math.pi*.7*t),.018*math.sin(2*a)))
 def xyz(x,y,z):return root+Vector((x,y,z))
 fixed(body,xyz(0,0,1.17),(.22,.128,.33))
 fixed(waist,xyz(0,0,.90),(.171,.116,.14))
 fixed(neck,xyz(0,0,1.48),(.078,.076,.071))
 fixed(head,xyz(0,0,1.61),(.13,.113,.151))
 fixed(hair,xyz(0,.013,1.685),(.123,.107,.083))
 fixed(nose,xyz(0,-.108,1.602),(.030,.039,.032))
 for i,sgn in enumerate((-1,1)):
  q=a+i*math.pi
  fixed(eyes[i],xyz(.050*sgn,-.100,1.628),(.020,.014,.016))
  u,v,c,h,th,ca,sh=pieces[i]
  shoulder=xyz(.19*sgn,0,1.34)
  elbow=shoulder+Vector((sgn*(.12+.078*math.sin(q)),.107*math.cos(q),-.235))
  wrist=elbow+Vector((sgn*(.095+.064*math.sin(q+.4)),-.103-.080*math.sin(q),-.159+.062*math.cos(q)))
  link(u,shoulder,elbow,.076);link(v,elbow,wrist,.059)
  fixed(c,wrist,(.061,.061,.053));fixed(h,wrist+(wrist-elbow)*.22,(.058,.046,.076))
  hip=xyz(.098*sgn,0,.90)
  knee=hip+Vector((.025*sgn,-.117*math.cos(q),-.365))
  ankle=knee+Vector((.004*sgn,.125*math.cos(q+.70),-.377+.042*math.sin(q)))
  link(th,hip,knee,.082);link(ca,knee,ankle,.064)
  fixed(sh,ankle+Vector((0,-.049,-.032)),(.066,.116,.060))
 bpy.context.view_layer.update()

def geometry(obs):
 dg=bpy.context.evaluated_depsgraph_get();v=[];f=[];kind=[]
 for o in obs:
  e=o.evaluated_get(dg);m=e.to_mesh()
  m.calc_loop_triangles()
  start=len(v)
  v.extend(e.matrix_world@x.co for x in m.vertices)
  for tri in m.loop_triangles:
   f.append(tuple(start+i for i in tri.vertices));kind.append(o!=occ)
  e.to_mesh_clear()
 return v,f,kind

def labels(a,b):
 v,f,k=a; w,g,_=b
 assert f==g
 T=BVHTree.FromPolygons(v,f,all_triangles=True)
 U=BVHTree.FromPolygons(w,f,all_triangles=True)
 W=cam.matrix_world;origin=W.translation;half=math.tan(cam.data.angle_x/2)
 flow=np.zeros((N,N,2),np.float32);foreground=np.zeros((N,N),bool);valid=np.zeros_like(foreground)
 for y in range(N):
  for x in range(N):
   ray=(W.to_3x3()@Vector(((2*(x+.5)/N-1)*half,(1-2*(y+.5)/N)*half,-1))).normalized()
   p,_,i,_=T.ray_cast(origin,ray)
   if i is None or not k[i]: continue
   foreground[y,x]=True
   three=f[i];A,B,C=[v[j] for j in three]
   u=B-A;z=C-A;d=p-A
   uu=u.dot(u);uz=u.dot(z);zz=z.dot(z);D=uu*zz-uz*uz
   if D<=1e-15:continue
   a1=(zz*d.dot(u)-uz*d.dot(z))/D;a2=(uu*d.dot(z)-uz*d.dot(u))/D
   q=(1-a1-a2)*w[three[0]]+a1*w[three[1]]+a2*w[three[2]]
   qcam=world_to_camera_view(s,cam,q)
   if qcam.z<=0 or not(0<=qcam.x<1 and 0<=qcam.y<1):continue
   d1=q-origin; dd=d1.length
   hit,_,_,ds=U.ray_cast(origin,d1.normalized(),dd+1e-4)
   if hit is None or abs(ds-dd)>3e-4:continue
   valid[y,x]=True
   flow[y,x]=(qcam.x*N-(x+.5),(1-qcam.y)*N-(y+.5))
 return flow,valid,foreground
arms=(('front',0,False),('yaw35',35,False),('occluded',0,True),('yaw35_occluded',35,True))
summary={}
for motion in range(3):
 for ti,t0 in enumerate((.08,.18,.28,.38)):
  t1=t0+1/30
  for name,deg,block in arms:
   d=out/f'm{motion}_w{ti}'/name;d.mkdir(parents=True,exist_ok=True)
   angle=math.radians(deg)
   cam.location=(4*math.sin(angle),-4*math.cos(angle),1.22);target=Vector((.06,0,.9))
   cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
   # Identical physical occluder across angles. Camera orientation is the only camera intervention.
   occ.hide_render=not block;obs=char+([occ] if block else [])
   lum=[]
   # Warm simulator with three prior frames; render through the endpoint at 300 fps.
   for i,t in enumerate(t0+np.arange(-3,11)/300):
    pose(float(t),motion)
    if i==3:a=geometry(obs)
    if i==13:b=geometry(obs)
    exr=d/'linear_tmp.exr';s.render.filepath=str(exr)
    bpy.ops.render.render(write_still=True)
    img=bpy.data.images.load(str(exr),check_existing=False)
    pix=np.empty(N*N*4,np.float32)
    img.pixels.foreach_get(pix)
    rgb=pix.reshape(N,N,4)[::-1,:,:3]
    lum.append((rgb@np.array([.30,.59,.11],np.float32)).copy())
    bpy.data.images.remove(img);exr.unlink()
   flow,valid,fg=labels(a,b)
   if motion==0 and ti==0 and name=='front':
    z,zvalid,_=labels(a,a)
    assert zvalid.sum()>1000 and float(np.linalg.norm(z[zvalid],axis=1).max())<.002
   assert valid.sum()>1000
   key=f'm{motion}_w{ti}/{name}'
   summary[key]=dict(camera_yaw_degrees=deg,occluder=block,actor_visible_pixels=int(fg.sum()),
                    flow_valid_pixels=int(valid.sum()),mean_flow_px=float(np.linalg.norm(flow[valid],axis=1).mean()),
                    t0=t0,t1=t1,frames=len(lum))
   assert summary[key]['mean_flow_px']>0.1
   np.savez_compressed(d/'stimulus.npz',luminance=np.stack(lum),flow=flow,valid=valid,source_visible_actor=fg)
assert len(summary)==48
(out/'GEOMETRY_SMOKE.json').write_text(json.dumps(summary,indent=2)+'\n')
print('GEOMETRY_SMOKE_PASS',len(summary),flush=True)
