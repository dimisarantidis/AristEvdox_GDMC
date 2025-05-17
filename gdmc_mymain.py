#!/usr/bin/env python3

#---------- README START ----------
# Dear reader, welcome to
# AristEvdox PcG
# a Minecraft Settlement Procedural Generator.

#Copyrights, Author Trivia, Requirements, Algorithm Short Description and Notes. Code starts from line XX.

# Copyright © Dimitrios G. Sarantidis 2025.
# This work is licensed under a Creative Commons Attribution 4.0 International License.
# The author has no conflict of interest to disclose regarding the research and publication of this research project.

# This Procedural Generator (PcG) was developed to compete in the international Generative Design in Minecraft Competition (GDMC) for 2025.
# This project also served as a basis for the author's Thesis for the Computer Science Master (MScCS) of 
# the Electrical and Computer Engineering (ECE) Department of the National Technical University of Athens (NTUA) in Greece.
# The generator was named after two greek female mythological figures, which also happen to be the two grandmothers of the author,
# Arestea, meaning "Excellence" and
# Evdoxea, meaning "Good Fame/Good Judgement/Glory",
# the contribution of whom (and their family lines) resulted in the survival and prosperity of the author,
# which in turn enabled this work.

# Requirements:
# CPU: Intel Core i3-3210, AMD A8-7600 APU, Apple M1 chip, or equivalent.
# MEMORY: 4 GB or more.
# STORAGE: 1 GB (SSD not required) or more.
# OS: Windows 7/macOS mojave or any modern Linux 64-bit distro from 2014 onward.
# JDKs: Java 17, Python 3.12.
# Minecraft Java Version 1.20.2.
# Minecraft Mods: Forge Mod Version 48.0, GDPC Mod Version 6.0.

# How to run this script:
# 0) Provided all requirements are met
# 1) Open Minecraft with the required mods and version
# 2) Enter a world (save) that you want to apply the generator, where cheats must be enabled (in advanced options)
# 3) Once ingame, open chat by pressing "T"
# 4) Designate a build area via the command "/setbuildarea ..." and press enter
#       for example: /setbuildarea ~-50 ~-50 ~-50 ~51 ~51 ~51 (tilde means from current player position)
#       meaning set an area to build from the player's position starting point P1 to player's position ending point P2
#       where P1 = (x=player.x-50, y=player.y-50, z=player.z-50) and P2 = (x=player.x+51, y=player.y+51, z=player.z+51) and
#       x is length with positives towards east, y is height with positives towards up and z is width with positives towards south
# 5) Open terminal in an other window and run this script.
#       example: python filename.py 

# Thank you for taking the time read all of this, you are awesome. I hope you to find my work helpfull.
# ---------- README FINISH ----------



# ---------- CODE START ----------
# First, we need to import some libraries with predefined functions and other utilities. 
# We start by noting the start time of script execution. Obvisouly, there is a similar part in the end to calculate the total runtime via the difference. total_time = end_time - start_time
import time
start_time = time.time()

# System library for debugging
import sys
import os
#import subprocess

# Math and Vector Libraries
import numpy as np
from glm import ivec2, ivec3
import random
import networkx as nx


# Libraries for graphics
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.axes3d import Axes3D
from matplotlib.colors import ListedColormap, Normalize
import seaborn as sns
from PIL import Image
from progress.bar import ChargingBar # or Bar

# GDMC libaries created to interact with Minecraft Java Version, with Forge mod and GDPC mod
from gdpc import __url__, Editor, Block, Box, Transform
from gdpc.exceptions import InterfaceConnectionError, BuildAreaNotSetError
from gdpc.vector_tools import addY, dropY, loop2D, loop3D, line3D, circle
from gdpc.minecraft_tools import signBlock
from gdpc.editor_tools import placeContainerBlock
from gdpc.transform import rotatedBoxTransform, flippedBoxTransform
from gdpc.geometry import placeBox, placeCheckeredBox

# Libraries inside the project
from ImageLib.gdmc_map_func import minecraft_map_to_image 
from BuildingsLib.place_air import place_air
from BuildingsLib.checkboard import generate_checkboard
from BuildingsLib.building_house_01_small import generate_house_01_small
#from BuildingsLib.building_house_02_med import generate_house_02_med


# Set a minimum build are size in the XZ-plane
MIN_BUILD_AREA_SIZE = ivec2(15, 15)

class PlateauClass:
    def __init__(self, plateauPoints, plateauHeight):
        self.plateau_height = plateauHeight
        self.plateau_size = len(plateauPoints)
        self.graph = nx.Graph()
        for point in plateauPoints:
            self.graph.add_node(point, height=plateauHeight)
        self._add_edges()
        self.rect_start, self.rect_end = self.get_rectangle()
        self.graph_to_list= list(self.graph.nodes())

    def _add_edges(self):
        # Add edges between neighboring points (4-neighbors)
        for node in self.graph.nodes:
            x, y = node
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor = (x + dx, y + dy)
                if neighbor in self.graph.nodes:
                    self.graph.add_edge(node, neighbor)

    def get_rectangle(self):
        nodes = list(self.graph.nodes)
        min_x = min(node[0] for node in nodes)
        max_x = max(node[0] for node in nodes)
        min_y = min(node[1] for node in nodes)
        max_y = max(node[1] for node in nodes)
        return (min_x, min_y), (max_x, max_y)

    def erode(self, erosion_strength=1):
        # Simulate erosion by reducing the height of nodes
        for node in self.graph.nodes:
            self.graph.nodes[node]['height'] -= erosion_strength

    def partition(self, num_partitions):
        # Partition the plateau into smaller regions using community detection
        partitions = nx.algorithms.community.greedy_modularity_communities(self.graph)
        
        # Convert frozensets to sets for mutability
        partitions = [set(partition) for partition in partitions]
        
        # If the number of partitions found is greater than num_partitions, merge smaller partitions
        if len(partitions) > num_partitions:
            # Sort partitions by size and merge the smallest ones
            partitions = sorted(partitions, key=lambda x: len(x), reverse=True)
            while len(partitions) > num_partitions:
                smallest_partition = partitions.pop()
                partitions[-1].update(smallest_partition)  # Merge the smallest partition into the largest one
        
        return [list(partition) for partition in partitions]

#Function that gets the build area and checks connection with game interface
def get_initial_build_area(editorInput):
    # Check if the editor can connect to the GDMC HTTP interface
    bar = ChargingBar("Editor connecting to Minecraft HTTP Interface", max=1)
    bar.next()
    bar.finish()
    try:
        editorInput.checkConnection()
        print("Connection Successful!")
    except InterfaceConnectionError:
        print(
            f"Error: Could not connect to the GDMC HTTP interface at {editorInput.host}!\n"
            "To use GDPC, you need to use a \"backend\" that provides the GDMC HTTP interface.\n"
            "For example, by running Minecraft with the GDMC HTTP mod installed.\n"
            f"See {__url__}/README.md for more information."
        )
        sys.exit(1)

    # Check if there is a specified build area
    bar = ChargingBar("Getting predefined Build Area", max=1)
    bar.next()
    bar.finish()
    try:
        buildArea = editorInput.getBuildArea()
    except BuildAreaNotSetError:
        print(
            "Error: failed to get the build area!\n"
            "Make sure to set the build area with the /setbuildarea command in-game.\n"
            "For example: /setbuildarea -80 62 248 -34 80 290\n"
            "Meaning a build area startin at (-80, 62, 248) and ending at (-34, 80, 290). Tilde (~) means current player position.\n"
        )
        sys.exit(1)
    #print("Build Area defined Successfully!")

    # Check if the build area is large enough in the XZ-plane.
    bar = ChargingBar("Checking Minimum Area Requirements", max=1)
    bar.next()
    bar.finish()
    print("(Minimum Area must be above ", MIN_BUILD_AREA_SIZE.x, "x", MIN_BUILD_AREA_SIZE.y, ")")
    if any(dropY(buildArea.size) < MIN_BUILD_AREA_SIZE):
        print(
            "Error: the build area is too small for this example!\n"
            f"It should be at least {tuple(MIN_BUILD_AREA_SIZE)} blocks large in the XZ-plane."
        )
        sys.exit(1)
    buildAreaSize2D = dropY(buildArea.size)
    buildAreaStart = buildArea.offset
    buildAreaLast = buildArea.last
    print("Build Area in 2D has dimensions: ", buildAreaSize2D.x, "x", buildAreaSize2D.y)
    print("Starts at POS (Offset) at: ", buildAreaStart.x, buildAreaStart.y, buildAreaStart.z)
    print("Ends at POS (Last) at: \t", buildAreaLast.x, buildAreaLast.y, buildAreaLast.z)

    return buildArea

#Fuction that turns 2D buildArea to WorldSlice 
def buildRect_to_worldSlice (editor, buildRect):
    # Load the build area as a world slice; a 2D representation with heightmaps, biomes, etc.
    # Note that changes made after loading it, are not updated.
    # Data is in MC's chunk format: https://minecraft.fandom.com/wiki/Chunk_format

    worldSlice = editor.loadWorldSlice(buildRect)
    bar = ChargingBar("Loading world slice", max=1)
    bar.next()
    bar.finish()
    #biome = worldSlice.getBiome((-94,60,-52))
    #print(worldSlice)

    return worldSlice

# Function that gets heightmap from worldSlice object
def worldSlice_to_hmapNoLeaves(worldSlice):
    # Select heightmap from the default ones: WORLD_SURFACE, MOTION_BLOCKING, MOTION_BLOCKING_NO_LEAVES, OCEAN_FLOOR.
    bar = ChargingBar("Calculating Heightmaps", max=1)
    heightmap = worldSlice.heightmaps["MOTION_BLOCKING_NO_LEAVES"]
    bar.next()
    bar.finish()
    #print(heightmap)
    return heightmap

# Function that gets surface map from worldSlice object
def worldSlice_to_surfaceMap(worldSlice):
    # Select heightmap from the default ones: WORLD_SURFACE, MOTION_BLOCKING, MOTION_BLOCKING_NO_LEAVES, OCEAN_FLOOR.
    bar = ChargingBar("Calculating Heightmaps", max=1)
    surfaceMap = worldSlice.heightmaps["WORLD_SURFACE"]
    bar.next()
    bar.finish()
    #print(heightmap)
    return surfaceMap

# Function that searches a heightmap and returns a list with all the plateaus as graphs, of given size and within given height range=
def detect_plateaus(heightmap, plateau_height_range=[10, 80], plateau_min_size=1):
    def filter_plateau_candidates(plateau_height_range):
        plateau_candidates = []
        for i, height in enumerate(heightmap):
            for j, block_height in enumerate(height):
                if plateau_height_range[0] <= block_height <= plateau_height_range[1]:
                    plateau_candidates.append((i, j))
        return plateau_candidates

    def search_plateau_neighbours(current_point, plateau_height):
        neighbours_with_that_height = []
        current_i, current_j = current_point

        # Check 4-neighbours
        neighbours_list = [(current_i-1, current_j), (current_i, current_j-1), (current_i+1, current_j), (current_i, current_j+1)]

        for neighbour_i, neighbour_j in neighbours_list:
            if 0 <= neighbour_i < len(heightmap) and 0 <= neighbour_j < len(heightmap[0]):
                neighbor_height = heightmap[neighbour_i][neighbour_j]
                if neighbor_height == plateau_height:
                    neighbours_with_that_height.append((neighbour_i, neighbour_j))

        return neighbours_with_that_height

    def search_for_new_plateau(global_frontier):
        points_list = []
        start_pos = global_frontier.pop()
        start_x, start_y = start_pos
        new_height = heightmap[start_x][start_y]
        points_list.append(start_pos)

        local_frontier = [start_pos]
        while local_frontier:
            current_point = local_frontier.pop()
            neighbours = search_plateau_neighbours(current_point, new_height)
            for neighbour in neighbours:
                if neighbour not in points_list:
                    points_list.append(neighbour)
                    local_frontier.append(neighbour)
                    if neighbour in global_frontier:
                        global_frontier.remove(neighbour)

        new_plateau = PlateauClass(points_list, new_height)
        return new_plateau

    plateaus_list = []
    visited_global = []
    plateau_candidates = filter_plateau_candidates(plateau_height_range)

    while plateau_candidates:
        new_plateau = search_for_new_plateau(plateau_candidates)
        if new_plateau.plateau_size >= plateau_min_size:
            plateaus_list.append(new_plateau)
            visited_global.extend(new_plateau.graph.nodes)

    return plateaus_list

def find_max_plateau(plateau_list_in):
    max_plateau_out = None
    max_length = 0

    for current_plateau in plateau_list_in:
        plateauLength = current_plateau.plateau_size
        if plateauLength > max_length:
            max_length = plateauLength
            max_plateau_out = current_plateau

    return max_plateau_out

def paint_plateau(heightmap_in, plateau_in):
    heightmap_out = np.copy(heightmap_in)  # Preserve the original heightmap
    for point in plateau_in.graph.nodes:
        heightmap_out[point[0], point[1]] = 100  # Use 10 to represent plateau points (will be mapped to red)
    return heightmap_out

def save_heightmap_image(heightmap_in, filename):
    min_height = np.min(heightmap_in)
    max_height = np.max(heightmap_in)
    
    # Flip the heightmap vertically to correct inversion
    heightmap_in = np.flipud(heightmap_in)  # <--- Fixes inversion
    
    cmap = plt.get_cmap('viridis')
    norm = Normalize(vmin=min_height, vmax=max_height)
    
    ax = sns.heatmap(
        heightmap_in, 
        linewidth=0.4, 
        cmap=cmap, 
        norm=norm,
        annot=False,
        cbar_kws={'ticks': np.arange(min_height, max_height + 1)}
    )
    
    cbar = ax.collections[0].colorbar
    cbar.set_ticks(np.arange(min_height, max_height + 1))
    
    plt.savefig(filename)
    plt.close()
    print(f"Image Saved as {filename}")
    return 0




# ---------- MAIN PROGRAM START
# ----- Get basic Minecraft Data
# open minecraft
# C:\Games\UltimMC\UltimMC.exe  -d "C:\Games\UltimMC" -l "Stable 1.20.2" -w "Empty World"

#Create an entity to interact with the Minecraft World
editor = Editor()

# Get the build area, defined by the player ingame
# Also, Check Connection to game interface, user's buildarea input and minimum 2D requirements. If any condition is not met, terminate.
buildArea = get_initial_build_area(editor)

# Get the buildArea's XZ-plane as a rect
buildRect = buildArea.toRect()

# Get the worldslice of that area. It contains info about that space. It is costly to use multiple times.
worldSlice = buildRect_to_worldSlice(editor, buildRect)

# Get heightmap (hmap) with no leaves of trees from that worldslice.
# The hmap is a sparse heightmap; a 2D array storing the height at each x,z coordinate
heightmap = worldSlice_to_hmapNoLeaves(worldSlice)
save_heightmap_image(heightmap, 'Plateau_Pic01_initialMap.png')

# surfaceMap = worldSlice_to_surfaceMap(worldSlice)
# print(len(surfaceMap))

heightmapOceanFloor = np.array(worldSlice.heightmaps["OCEAN_FLOOR"], dtype=int)  

initial_Surface_image = minecraft_map_to_image(buildRect, worldSlice, heightmapOceanFloor)

# TO DO:plot image to file

# ----- Get Specific Data for City placement
# Search for plateaus where a city could be built
plateau_search_range = [60, 100]
plateau_search_min_area = 11
plateaus_list = detect_plateaus(heightmap, plateau_search_range, plateau_search_min_area)
print("Number of plateaus found: ", len(plateaus_list))

# Sample plateau
# plateauTest = plateaus_list[0]
# print("\nA sample plateau with height", plateauTest.plateau_height, "spans the points:\n", plateauTest.graph_to_list, "\nIn the Rect Area from", plateauTest.rect_start, "to", plateauTest.rect_end, "\n")

# print("In Global Coordinates the Rect Area is located from (", plateauTest.rect_start[0]+buildArea.offset[0],",", plateauTest.rect_start[1]+buildArea.offset[2], ") to (", plateauTest.rect_end[0]+buildArea.offset[0],",", plateauTest.rect_end[1]+buildArea.offset[2], ").")

# Find largest plateau
# maxPlateau = find_max_plateau(plateaus_list)
# if maxPlateau:
#     print("Largest Plateau is at points: ", list(maxPlateau.graph.nodes()))
#     # Paint the largest plateau as an image
#     painted_heightmap = paint_plateau(heightmap, maxPlateau)
#     save_heightmap_image(painted_heightmap, 'Plateau_Pic02_largestPlateau.png')

# TO DO LIST: 
# 1) finish the detect plateau algorithm
# 2) finish the house_02 algorithm
# 3) figure out what to search for in the initial search algorithm 
# 4) figure out a way to create irregular fractal 2D shapes
# 5) Incorporate gdmc map function on main




# ----- Builder
# build a checkboard rectangle area in ground level
#generate_checkboard(editor, buildArea)


# build air blocks (delete other blocks)
#place_air(editor, buildArea)


#build 4 small houses in all four orientations
orientation_list = ["north", "west", "south", "east"]
orientIndex =0
buildPos = [0,0,0]
times = 2
offPos = [0,0,0]

for zPlacement in range(0, times*11, 11):
   for xPlacement in range(0, times*11, 11):
       buildPos = [xPlacement,buildPos[1],zPlacement]
       generate_house_01_small(editor, buildArea, buildPos, orientation_list[orientIndex])
       orientIndex =orientIndex +1





# build a medium building




# Notes -----------------------------
# cd C:\Users\dimis\Documents\AI-Thesis\01 Code\AristEvdox_MC_PcG
# python gdmc_mymain.py
# /setbuildarea ~-50 ~-50 ~-50 ~51 ~51 ~51
# /setbuildarea ~-20 ~-20 ~-20 ~21 ~21 ~21
# /setbuildarea -80 62 248 -34 80 290
# /setbuildarea -85 62 243 -39 80 295
# /time set day
# /weather clear

end_time = time.time()
total_time = round(end_time - start_time, 3)
print("Total Runtime: ", total_time, "seconds.\nExecution completed.")
# ---------- CODE FINISH ----------