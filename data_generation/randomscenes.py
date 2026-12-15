import bpy
import sys
import numpy as np

sys.path.insert(
    0,
    r"C:\Users\ferra\AppData\Roaming\Python\Python313\site-packages"
)

import trimesh
import scipy
import random
import math

# Configuration
RESOLUTION = 32
NUM_FRAMES = 16
DTYPE = np.uint8

WORLD_MIN = np.array([0, 0, 0])
WORLD_MAX = np.array([32, 32, 32])

PITCH = (WORLD_MAX[0] - WORLD_MIN[0]) / RESOLUTION


# Creating a Cube
def create_cube():

    size = random.randint(2,8)
    center = math.ceil(size / 2.0)

    locx = random.randint(WORLD_MIN[0] + center, WORLD_MAX[0] - center)
    locy = random.randint(WORLD_MIN[1] + center, WORLD_MAX[1] - center)
    locz = random.randint(WORLD_MIN[2] + center, WORLD_MAX[2] - center)

    bpy.ops.mesh.primitive_cube_add(
        size=size,
        enter_editmode=False,
        align='WORLD',
        location=(locx, locy, locz)
    )

    cube = bpy.context.object

    return cube


# Creating a Sphere
def create_sphere():

    radius = random.randint(2,8)

    locx = random.randint(WORLD_MIN[0] + radius, WORLD_MAX[0] - radius)
    locy = random.randint(WORLD_MIN[1] + radius, WORLD_MAX[1] - radius)
    locz = random.randint(WORLD_MIN[2] + radius, WORLD_MAX[2] - radius)

    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=radius,
        enter_editmode=False,
        align='WORLD',
        location=(locx, locy, locz)
    )

    sphere = bpy.context.object

    return sphere


# Creating a Cylinder
def create_cylinder():

    radius = random.randint(2,8)
    depth = random.randint(2,8)
    center_z = math.ceil(depth / 2.0)

    locx = random.randint(WORLD_MIN[0] + radius, WORLD_MAX[0] - radius)
    locy = random.randint(WORLD_MIN[1] + radius, WORLD_MAX[1] - radius)
    locz = random.randint(WORLD_MIN[2] + center_z, WORLD_MAX[2] - center_z)

    bpy.ops.mesh.primitive_cylinder_add(
        radius=radius,
        depth=depth,
        enter_editmode=False,
        align='WORLD',
        location=(locx, locy, locz)
    )

    cylinder = bpy.context.object

    return cylinder


# Creating a Pyramid
def create_pyramid():

    radius = random.randint(2,8)
    depth = random.randint(3,8)
    center_z = math.ceil(depth / 2.0)

    locx = random.randint(WORLD_MIN[0] + radius, WORLD_MAX[0] - radius)
    locy = random.randint(WORLD_MIN[1] + radius, WORLD_MAX[1] - radius)
    locz = random.randint(WORLD_MIN[2] + center_z, WORLD_MAX[2] - center_z)

    bpy.ops.mesh.primitive_cone_add(
        vertices=4,
        radius1=radius,
        radius2=0,
        depth=depth,
        enter_editmode=False,
        align='WORLD',
        location=(locx, locy, locz)
    )

    pyramid = bpy.context.object

    return pyramid


# Creating a Cone
def create_cone():

    radius = random.randint(2,8)
    depth = random.randint(2,8)
    center_z = math.ceil(depth / 2.0)
    
    locx = random.randint(WORLD_MIN[0] + radius, WORLD_MAX[0] - radius)
    locy = random.randint(WORLD_MIN[1] + radius, WORLD_MAX[1] - radius)
    locz = random.randint(WORLD_MIN[2] + center_z, WORLD_MAX[2] - center_z)

    bpy.ops.mesh.primitive_cone_add(
        radius1=radius,
        radius2=0,
        depth=depth,
        enter_editmode=False,
        align='WORLD',
        location=(locx, locy, locz)
    )

    cone = bpy.context.object

    return cone


def corners(obj):
    
    center = obj.location
    dimensions = obj.dimensions 
    
    min = center - (dimensions / 2)
    max = center + (dimensions / 2)
    
    return min, max


def do_obj_overlap(obj1, obj2):
    
    min1, max1 = corners(obj1)
    min2, max2 = corners(obj2)
    
    if max1[0] <= min2[0] or max2[0] <= min1[0]:    
        return False
    
    if max1[1] <= min2[1] or max2[1] <= min1[1]:
        return False
    
    if max1[2] <= min2[2] or max2[2] <= min1[2]:
        return False
    
    return True   
    

def generate_random_objects(max_shapes: int = 5, max_retries: int = 100):

    shapes = [
        create_cube,
        create_sphere,
        create_cylinder,
        create_pyramid,
        create_cone
    ]

    num_shapes = random.randint(2, max_shapes)
    objects = []

    for i in range(num_shapes):

        shape = random.choice(shapes)

        for attempt in range(max_retries):

            obj = shape()

            collision = any(
                do_obj_overlap(obj, existing_obj)
                for existing_obj in objects
            )

            if not collision:
                obj.name = f"{shape.__name__}_{i}"
                objects.append(obj)
                break

            bpy.data.objects.remove(obj, do_unlink=True)

    return objects
